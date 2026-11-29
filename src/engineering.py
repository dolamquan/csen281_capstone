"""Engineered discovery-time features for RQ1 (optimisation phase).

Every feature uses only information available when a fire is discovered:

* **Cell history**: how many fires the fire's grid cell had in *earlier years* and how often they became large,
  smoothed toward the national rate of those earlier years. The current year is never used, so a fire's own
  outcome and all later outcomes are excluded.
* **Recent load**: fires discovered in the same cell during the previous `window_days` days (same day excluded),
  a proxy for lightning busts and for crews already being busy.
"""
import numpy as np
import pandas as pd

from src.clustering import grid_index

HISTORY_CELL_KM = 25
HISTORY_SMOOTHING = 20.0       # pseudo-fires of prior weight for the smoothed large-fire rate
RECENT_WINDOW_DAYS = 7
RECENT_CELLS_KM = (25, 100)
ENGINEERED = ['LOG1P_PRIOR_FIRE_RATE', 'PRIOR_LARGE_RATE'] + [
    f'LOG1P_RECENT_{RECENT_WINDOW_DAYS}D_{km}KM' for km in RECENT_CELLS_KM]


def _cell_codes(fires: pd.DataFrame, cell_km: float) -> np.ndarray:
    cy, cx = grid_index(fires['LATITUDE'].to_numpy(), fires['LONGITUDE'].to_numpy(), cell_km)
    return pd.factorize(pd.MultiIndex.from_arrays([cy, cx]))[0]


def day_of_year(fires: pd.DataFrame) -> np.ndarray:
    """DISCOVERY_DOY, or recovered exactly from the DOY_SIN / DOY_COS pair of the cached feature table."""
    if 'DISCOVERY_DOY' in fires:
        return fires['DISCOVERY_DOY'].to_numpy(dtype=np.int64)
    angle = np.arctan2(fires['DOY_SIN'].to_numpy(), fires['DOY_COS'].to_numpy()) % (2 * np.pi)
    x = angle / (2 * np.pi) * 365.25
    # day 366 wraps past the 365.25-day circle to x = 0.75, while day 1 sits at x = 1.0
    return np.where(x < 0.875, 366, np.rint(x)).astype(np.int64)


def _day_number(fires: pd.DataFrame) -> np.ndarray:
    """Days since 1970-01-01 from FIRE_YEAR and the day of year (exact across year boundaries)."""
    year_start = pd.to_datetime(fires['FIRE_YEAR'].astype(int).astype(str), format='%Y').to_numpy()
    days = (year_start - np.datetime64('1970-01-01')).astype('timedelta64[D]').astype(np.int64)
    return days + day_of_year(fires) - 1


def prior_cell_history(fires: pd.DataFrame, cell_km: float = HISTORY_CELL_KM,
                       smoothing: float = HISTORY_SMOOTHING) -> pd.DataFrame:
    """Per fire: fires in its cell in all earlier years, their yearly rate, and their smoothed large-fire rate.

    PRIOR_LARGE_RATE = (prior large + smoothing * national rate of earlier years) / (prior fires + smoothing).
    It is NaN in the first year (no history anywhere) and when a cell has no earlier fires and smoothing is 0.
    """
    cell = _cell_codes(fires, cell_km)
    year_idx = fires['FIRE_YEAR'].to_numpy() - fires['FIRE_YEAR'].min()
    large = fires['LARGE'].to_numpy(dtype=float)
    shape = (cell.max() + 1, year_idx.max() + 1)

    counts, larges = np.zeros(shape), np.zeros(shape)
    np.add.at(counts, (cell, year_idx), 1)
    np.add.at(larges, (cell, year_idx), large)
    # exclusive cumulative sums: column y holds totals over the years before y
    prior_counts = np.cumsum(counts, axis=1) - counts
    prior_larges = np.cumsum(larges, axis=1) - larges

    nat_n = prior_counts.sum(axis=0)
    nat_rate = np.divide(prior_larges.sum(axis=0), nat_n, out=np.full(shape[1], np.nan), where=nat_n > 0)

    n_prior = prior_counts[cell, year_idx]
    k_prior = prior_larges[cell, year_idx]
    p0 = nat_rate[year_idx]
    denom = n_prior + smoothing
    rate = np.divide(k_prior + smoothing * np.nan_to_num(p0), denom, out=np.full(len(cell), np.nan),
                     where=denom > 0)
    rate[np.isnan(p0)] = np.nan
    years_before = year_idx.astype(float)
    fire_rate = np.divide(n_prior, years_before, out=np.full(len(cell), np.nan), where=years_before > 0)
    return pd.DataFrame({'PRIOR_FIRES': n_prior, 'PRIOR_FIRE_RATE': fire_rate, 'PRIOR_LARGE_RATE': rate},
                        index=fires.index)


def recent_fire_counts(fires: pd.DataFrame, cell_km: float, window_days: int = RECENT_WINDOW_DAYS) -> pd.Series:
    """Fires discovered in the same cell on the `window_days` days before each fire (its own day excluded)."""
    cell = _cell_codes(fires, cell_km).astype(np.int64)
    day = _day_number(fires)
    offset = day - day.min()
    span = int(offset.max()) + window_days + 2      # gap between cells, so windows never reach a neighbour cell
    key = cell * span + offset
    sorted_key = np.sort(key)
    before_today = np.searchsorted(sorted_key, key, side='left')
    window_start = np.searchsorted(sorted_key, key - window_days, side='left')
    return pd.Series(before_today - window_start, index=fires.index, name=f'RECENT_{window_days}D_{cell_km}KM')


def add_engineered_features(fires: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `fires` with the engineered discovery-time columns (ENGINEERED) added."""
    hist = prior_cell_history(fires)
    extra = {'LOG1P_PRIOR_FIRE_RATE': np.log1p(hist['PRIOR_FIRE_RATE']),
             'PRIOR_LARGE_RATE': hist['PRIOR_LARGE_RATE']}
    for km in RECENT_CELLS_KM:
        extra[f'LOG1P_RECENT_{RECENT_WINDOW_DAYS}D_{km}KM'] = np.log1p(recent_fire_counts(fires, km))
    return fires.assign(**extra)
