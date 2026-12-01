"""gridMET daily weather and fuel-moisture features for RQ1, for training and for live scoring.

gridMET (University of Idaho) is a daily 1/24-degree (~4 km) grid over the contiguous US since 1979. Every feature
uses the day BEFORE discovery (D-1): gridMET is published with a 1-2 day lag, so live scoring can always supply D-1,
and the discovery day's own weather partly reflects the fire period. Columns (prefix `wx_`):

* `wx_<var>`       value on D-1 for every variable;
* `wx_<var>_3d`    mean over D-3..D-1 for erc and vpd (NaN if any of the three days is missing);
* `wx_pr_30d`      precipitation sum over D-30..D-1.

Training (`sample_gridmet`) downloads each annual file once, samples the nearest grid cell for every fire and keeps
per-(variable, year) parquet results so re-runs skip the download. Live scoring (`latest_for_points`) samples a
small cached CONUS grid of the newest days, fetched from the THREDDS NetcdfSubset service by `refresh_latest`.
Points outside the grid (Alaska, Hawaii, Puerto Rico, ocean cells) come back NaN.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests
import xarray as xr
from scipy.io import netcdf_file

log = logging.getLogger(__name__)

VARIABLES: list[str] = ['erc', 'bi', 'fm100', 'fm1000', 'vpd', 'vs', 'pr']
THREE_DAY = ('erc', 'vpd')
PR_WINDOW_DAYS = 30
THREDDS = 'http://thredds.northwestknowledge.net:8080/thredds'
# the same annual files as https://www.northwestknowledge.net/metdata/data/, whose HTTPS certificate chain is
# incomplete (Python's certifi rejects it); the THREDDS file server serves identical bytes with Range support
ANNUAL_URL = THREDDS + '/fileServer/MET/{var}/{var}_{year}.nc'
AGG_ID = 'agg_met_{var}_1979_CurrentYear_CONUS.nc'
# data variable names inside the aggregated (NCSS) datasets
AGG_NAMES = {'erc': 'daily_mean_energy_release_component-g', 'bi': 'daily_mean_burning_index_g',
             'fm100': 'dead_fuel_moisture_100hr', 'fm1000': 'dead_fuel_moisture_1000hr',
             'vpd': 'daily_mean_vapor_pressure_deficit', 'vs': 'daily_mean_wind_speed', 'pr': 'precipitation_amount',
             'rmin': 'daily_minimum_relative_humidity', 'tmmx': 'daily_maximum_temperature'}
CONUS_BOX = {'north': 49.5, 'south': 25.0, 'west': -125.0, 'east': -67.0}
BLOCK_DAYS = 16              # days read from an annual file at once (~52 MB decoded)
STALE_AFTER_DAYS = 2         # live grid older than this (vs today) triggers one refresh attempt per day
HTTP_TIMEOUT = 120
RETRIES = 4


def default_cache_dir() -> Path:
    from src.features import repo_root
    return repo_root() / 'supervised_learning' / 'cache' / 'weather'


def lags(var: str) -> int:
    """How many days before discovery a variable's features reach back."""
    return PR_WINDOW_DAYS if var == 'pr' else 3 if var in THREE_DAY else 1


def feature_names(variables=VARIABLES) -> list[str]:
    names = []
    for v in variables:
        names.append(f'wx_{v}')
        if v in THREE_DAY:
            names.append(f'wx_{v}_3d')
        if v == 'pr':
            names.append(f'wx_pr_{PR_WINDOW_DAYS}d')
    return names


# ----------------------------------------------------------------------------- grids
def _decode(raw: np.ndarray, attrs: dict) -> np.ndarray:
    """CF-decode a raw packed array: _Unsigned, fill / missing values, scale_factor and add_offset -> float32."""
    raw = np.asarray(raw)
    if str(attrs.get('_Unsigned', '')).lower() == 'true' and raw.dtype.kind == 'i':
        raw = raw.view(raw.dtype.str.replace('i', 'u'))
    mask = np.zeros(raw.shape, dtype=bool)
    for key in ('_FillValue', 'missing_value'):
        for fill in np.atleast_1d(attrs.get(key, [])):
            mask |= raw == np.asarray(fill).astype(raw.dtype)
    if raw.dtype.kind == 'f':
        mask |= np.isnan(raw)
    out = raw.astype(np.float32) * np.float32(attrs.get('scale_factor', 1.0)) + np.float32(attrs.get('add_offset', 0.0))
    out[mask] = np.nan
    return out


class Grid:
    """A daily lat/lon grid: regular axes, a contiguous day axis and a reader of decoded day blocks."""

    def __init__(self, days, lats, lons, reader: Callable[[int, int], np.ndarray]):
        self.days = np.asarray(days).astype('datetime64[D]')
        self.lats, self.lons = np.asarray(lats, float), np.asarray(lons, float)
        self.read = reader

    @classmethod
    def from_array(cls, values, days, lats, lons) -> Grid:
        values = np.asarray(values, dtype=np.float32)
        return cls(days, lats, lons, lambda i0, i1: values[i0:i1])

    @classmethod
    def from_dataset(cls, ds: xr.Dataset) -> Grid:
        """From an xarray dataset opened with mask_and_scale=False (decoding is done per block here)."""
        da = ds[_data_var(ds)]
        tdim = next(d for d in da.dims if d not in ('lat', 'lon'))
        da = da.transpose(tdim, 'lat', 'lon')
        attrs = {**da.encoding, **da.attrs}
        return cls(ds[tdim].values, ds['lat'].values, ds['lon'].values,
                   lambda i0, i1: _decode(da.isel({tdim: slice(i0, i1)}).values, attrs))

    def cell_index(self, lat, lon) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nearest-cell (row, col) indices and a mask of points that fall inside the grid."""
        iy, oky = _axis_index(self.lats, np.asarray(lat, float))
        ix, okx = _axis_index(self.lons, np.asarray(lon, float))
        return iy, ix, oky & okx

    def day_index(self, days) -> tuple[np.ndarray, np.ndarray]:
        days = np.asarray(days).astype('datetime64[D]')
        idx = (days - self.days[0]).astype('timedelta64[D]').astype(np.int64)
        ok = ~np.isnat(days) & (idx >= 0) & (idx < len(self.days))
        return np.where(ok, idx, 0), ok

    def sample(self, iy, ix, days, out: np.ndarray) -> None:
        """Fill `out` (float32, NaN where unknown) with values at (day, iy, ix) for the days this grid holds."""
        t, ok = self.day_index(days)
        if not ok.any():
            return
        rows = np.flatnonzero(ok)
        order = rows[np.argsort(t[rows], kind='stable')]
        ts = t[order]
        start = 0
        while start < len(order):
            b0 = ts[start]
            end = np.searchsorted(ts, b0 + BLOCK_DAYS, side='left')
            block = xr.DataArray(self.read(int(b0), int(min(b0 + BLOCK_DAYS, len(self.days)))),
                                 dims=('day', 'lat', 'lon'))
            sel = order[start:end]
            picked = block.isel(day=xr.DataArray(ts[start:end] - b0, dims='p'),
                                lat=xr.DataArray(iy[sel], dims='p'), lon=xr.DataArray(ix[sel], dims='p'))
            out[sel] = picked.values
            start = end


def _axis_index(axis: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    step = (axis[-1] - axis[0]) / (len(axis) - 1)
    with np.errstate(invalid='ignore'):
        i = np.rint((x - axis[0]) / step)
    ok = np.isfinite(i) & (i >= 0) & (i < len(axis))
    i = np.where(ok, i, 0).astype(np.int64)
    ok &= np.abs(axis[i] - np.nan_to_num(x)) <= abs(step) / 2 + 1e-9
    return i, ok


def _data_var(ds: xr.Dataset) -> str:
    names = [n for n, v in ds.data_vars.items() if v.ndim == 3]
    if len(names) != 1:
        raise ValueError(f'expected one 3-D data variable, found {names}')
    return names[0]


def _days_from_units(values: np.ndarray, units: str) -> np.ndarray:
    m = re.match(r'\s*days since\s+(\S+)', units)
    if not m:
        raise ValueError(f'unsupported time units {units!r}')
    base = np.datetime64(m.group(1)[:10], 'D')
    return base + np.rint(np.asarray(values, float)).astype('timedelta64[D]')


def open_netcdf3(path: Path) -> Grid:
    """Read an NCSS netCDF-3 subset with scipy, in memory.

    xarray's scipy backend cannot open these files: gridMET variables carry an attribute named `dimensions`,
    which scipy exposes in place of the real dimension names. Axes are matched by length instead.
    """
    with netcdf_file(str(path), 'r', mmap=False) as f:
        v = f.variables
        tname = next(n for n in ('day', 'time') if n in v)
        units = v[tname]._attributes['units']
        days = _days_from_units(v[tname].data, units.decode() if isinstance(units, bytes) else units)
        lats, lons = v['lat'].data.astype(float).copy(), v['lon'].data.astype(float).copy()
        data_names = [n for n, x in v.items() if x.data.ndim == 3]
        if len(data_names) != 1:
            raise ValueError(f'{path}: expected one 3-D variable, found {data_names}')
        var = v[data_names[0]]
        raw = var.data.copy()
        attrs = {k: (a.decode() if isinstance(a, bytes) else a) for k, a in var._attributes.items()}
    want = (len(days), len(lats), len(lons))
    if raw.shape != want:                                  # NCSS writes (time, lat, lon); permute anything else
        sizes = {n: i for i, n in enumerate(want)}
        if len(sizes) != 3 or sorted(raw.shape) != sorted(want):
            raise ValueError(f'{path}: cannot match data shape {raw.shape} to axes {want}')
        raw = np.transpose(raw, np.argsort([sizes[n] for n in raw.shape]))
    return Grid.from_array(_decode(raw, attrs), days, lats, lons)


def open_annual(path: Path) -> tuple[xr.Dataset, Grid]:
    ds = xr.open_dataset(path, engine='h5netcdf', mask_and_scale=False)
    return ds, Grid.from_dataset(ds)


# ----------------------------------------------------------------------------- features from grids
def _features(grids: list[Grid], var: str, lat, lon, disc_days: np.ndarray) -> pd.DataFrame:
    """Feature columns for one variable, sampling day D-k for k = 1..lags(var) across the given grids."""
    n, k_max = len(disc_days), lags(var)
    offsets = np.arange(1, k_max + 1).astype('timedelta64[D]')
    want = (disc_days.astype('datetime64[D]')[:, None] - offsets[None, :]).ravel()   # every (fire, lag) at once
    vals = np.full(n * k_max, np.nan, dtype=np.float32)
    for g in grids:
        iy, ix, inside = g.cell_index(lat, lon)
        days = np.where(np.repeat(inside, k_max), want, np.datetime64('NaT'))
        g.sample(np.repeat(iy, k_max), np.repeat(ix, k_max), days, vals)
    vals = vals.reshape(n, k_max)
    out = {f'wx_{var}': vals[:, 0]}
    if var in THREE_DAY:
        out[f'wx_{var}_3d'] = vals[:, :3].mean(axis=1)                 # NaN if any day is missing
    if var == 'pr':
        out[f'wx_pr_{PR_WINDOW_DAYS}d'] = vals[:, :PR_WINDOW_DAYS].sum(axis=1)
    return pd.DataFrame(out).astype('float32')


def _as_days(dates) -> np.ndarray:
    return pd.to_datetime(pd.Series(np.asarray(dates)), errors='coerce').to_numpy().astype('datetime64[D]')


# ----------------------------------------------------------------------------- downloads
def download(url: str, dest: Path, retries: int = RETRIES, session=None) -> Path:
    """Stream `url` to `dest` through a `.part` file, resuming with HTTP Range after a dropped connection."""
    dest = Path(dest)
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + '.part')
    http = session or requests.Session()
    last_error = None
    for attempt in range(retries):
        try:
            total = int(http.head(url, timeout=HTTP_TIMEOUT, allow_redirects=True).headers.get('Content-Length', 0))
            done = part.stat().st_size if part.exists() else 0
            if not (total and done == total):
                headers = {'Range': f'bytes={done}-'} if done else {}
                with http.get(url, stream=True, timeout=HTTP_TIMEOUT, headers=headers) as r:
                    r.raise_for_status()
                    mode = 'ab' if done and r.status_code == 206 else 'wb'
                    with open(part, mode) as fh:
                        for chunk in r.iter_content(1 << 20):
                            fh.write(chunk)
            size = part.stat().st_size
            if total and size != total:
                raise OSError(f'incomplete download: {size} of {total} bytes')
            part.replace(dest)
            return dest
        except (requests.RequestException, OSError) as exc:
            last_error = exc
            log.warning('download %s failed (attempt %d/%d): %s', url, attempt + 1, retries, exc)
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f'could not download {url}: {last_error}')


def _ncss_subset(var: str, start: date, end: date, dest: Path, session=None) -> Path:
    """CONUS grid of `var` for start..end from the aggregated dataset, as netCDF-3 (netCDF-4 output fails there)."""
    params = {'var': AGG_NAMES[var], **CONUS_BOX, 'time_start': f'{start}T00:00:00Z',
              'time_end': f'{end}T00:00:00Z', 'accept': 'netcdf'}
    url = requests.Request('GET', f'{THREDDS}/ncss/{AGG_ID.format(var=var)}', params=params).prepare().url
    return download(url, dest, session=session)


def _latest_day(var: str, session=None) -> date:
    """Newest day in the aggregated dataset, from its NCSS dataset.xml description."""
    http = session or requests
    r = http.get(f'{THREDDS}/ncss/{AGG_ID.format(var=var)}/dataset.xml', timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    axis = re.search(r'<axis name="(?:day|time)".*?</axis>', r.text, re.S)
    if not axis:
        raise ValueError(f'no time axis in dataset.xml for {var}')
    units = re.search(r'name="units" value="([^"]+)"', axis.group(0)).group(1)
    vals = re.search(r'<values start="([\d.]+)" increment="([\d.]+)" npts="(\d+)"', axis.group(0))
    start, step, npts = float(vals.group(1)), float(vals.group(2)), int(vals.group(3))
    return _days_from_units(np.array([start + step * (npts - 1)]), units)[0].astype(object)


# ----------------------------------------------------------------------------- training
def _point_hash(lat, lon, days) -> str:
    h = hashlib.sha1()
    for a in (np.round(np.asarray(lat, float), 5), np.round(np.asarray(lon, float), 5),
              days.astype('datetime64[D]').astype(np.int64)):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def _tail_grid(var: str, year: int, cache: Path) -> Grid:
    """The last lags(var) days of `year`, from the tail store, the annual file, or an NCSS subset."""
    n = lags(var)
    store = cache / 'tail' / f'{var}_{year}_{n}d.npz'
    if not store.is_file():
        annual = cache / f'{var}_{year}.nc'
        if annual.is_file():
            ds, g = open_annual(annual)
            with ds:
                _save_tail(g, store, n)
        else:
            end = date(year, 12, 31)
            nc = cache / 'tail' / f'{var}_{year}_{n}d.nc'
            g = open_netcdf3(_ncss_subset(var, end - timedelta(days=n - 1), end, nc))
            _save_tail(g, store, n)
            nc.unlink(missing_ok=True)
    z = np.load(store)
    return Grid.from_array(z['values'], z['days'], z['lats'], z['lons'])


def _save_tail(g: Grid, store: Path, n: int) -> None:
    store.parent.mkdir(parents=True, exist_ok=True)
    i0 = max(len(g.days) - n, 0)
    np.savez_compressed(store, values=g.read(i0, len(g.days)), days=g.days[i0:], lats=g.lats, lons=g.lons)


def sample_gridmet(lats, lons, dates, variables=VARIABLES, cache_dir=None, keep_files: bool = False) -> pd.DataFrame:
    """gridMET features (feature_names(variables)) aligned row-for-row with the inputs; `dates` are discovery days."""
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    lat, lon = np.asarray(lats, float), np.asarray(lons, float)
    days = _as_days(dates)
    out = pd.DataFrame(np.nan, index=range(len(days)), columns=feature_names(variables), dtype='float32')
    years = pd.Series(days.astype('datetime64[Y]').astype(np.int64) + 1970).where(~np.isnat(days))
    for year in sorted(int(y) for y in years.dropna().unique()):
        rows = np.flatnonzero(years.to_numpy() == year)
        for var in variables:
            out.iloc[rows, [out.columns.get_loc(c) for c in feature_names([var])]] = \
                _sample_year(var, year, lat[rows], lon[rows], days[rows], cache, keep_files).to_numpy()
    return out


def _sample_year(var, year, lat, lon, days, cache: Path, keep_files: bool) -> pd.DataFrame:
    result = cache / 'samples' / f'{var}_{year}_{_point_hash(lat, lon, days)}.parquet'
    if result.is_file():
        return pd.read_parquet(result)
    grids = []
    if (days - np.timedelta64(lags(var), 'D')).min() < np.datetime64(f'{year}-01-01'):
        grids.append(_tail_grid(var, year - 1, cache))           # January fires reach into December
    nc = download(ANNUAL_URL.format(var=var, year=year), cache / f'{var}_{year}.nc')
    ds, annual = open_annual(nc)
    with ds:
        _save_tail(annual, cache / 'tail' / f'{var}_{year}_{lags(var)}d.npz', lags(var))
        frame = _features(grids + [annual], var, lat, lon, days)
    if not keep_files:
        nc.unlink(missing_ok=True)
    result.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(result, index=False)
    return frame


# ----------------------------------------------------------------------------- live
def _latest_files(cache: Path, variables) -> dict[str, dict[date, Path]]:
    found = {v: {} for v in variables}
    for p in (cache / 'latest').glob('*.nc'):
        m = re.fullmatch(r'(\w+)_(\d{8})_(\d+)d\.nc', p.name)
        if m and m.group(1) in found and int(m.group(3)) >= lags(m.group(1)):
            found[m.group(1)][pd.Timestamp(m.group(2)).date()] = p
    return found


def refresh_latest(cache_dir=None, variables=VARIABLES, session=None) -> dict:
    """Daily job: cache the newest days of each variable's CONUS grid so live lookups are local."""
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    folder = cache / 'latest'
    folder.mkdir(parents=True, exist_ok=True)
    try:
        newest = min(_latest_day(v, session) for v in variables)        # one common day for every variable
        for v in variables:
            dest = folder / f'{v}_{newest:%Y%m%d}_{lags(v)}d.nc'
            _ncss_subset(v, newest - timedelta(days=lags(v) - 1), newest, dest, session=session)
            for old in folder.glob(f'{v}_*_*d.nc'):
                if old != dest:
                    old.unlink(missing_ok=True)
    except (requests.RequestException, OSError, ValueError, RuntimeError) as exc:
        log.warning('gridMET refresh failed: %s', exc)
        return {'date': None, 'ok': False, 'message': str(exc)}
    return {'date': newest.isoformat(), 'ok': True, 'message': f'cached {len(variables)} variables for {newest}'}


def live_discovery_days(discovery_days, newest: date, n: int) -> np.ndarray:
    """Per-fire discovery day to sample weather for, given the newest cached gridMET day.

    Without discovery days every fire is treated as discovered the day after `newest` (newest = D-1). With them,
    a fire whose D-1 is not published yet (after `newest`) is clamped to newest + 1, as gridMET runs a day or two
    behind; an older fire keeps its own day, so its D-1 is read from the cache when held there and is NaN when not.
    Old fires never receive today's weather."""
    cap = np.datetime64(newest + timedelta(days=1), 'D')
    if discovery_days is None:
        return np.full(n, cap)
    days = _as_days(np.atleast_1d(np.asarray(discovery_days, dtype=object)))
    if len(days) != n:
        raise ValueError(f'{len(days)} discovery days for {n} points')
    return np.where(np.isnat(days) | (days > cap), cap, days)


def latest_for_points(lats, lons, variables=VARIABLES, cache_dir=None, today: date | None = None,
                      discovery_days=None) -> tuple[pd.DataFrame, date | None]:
    """Live features from the cached gridMET days, refreshing at most once a day.

    `discovery_days` (one per point, optional) are the fires' local discovery dates: each fire's D-1 is sampled
    when the cache holds it, the newest day stands in for a D-1 gridMET has not published yet, and a D-1 older
    than the cache gives NaN (see `live_discovery_days`). Returns the features and the newest cached day."""
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    today = today or date.today()

    def common_day():
        files = _latest_files(cache, variables)
        shared = set.intersection(*(set(f) for f in files.values())) if files else set()
        return (max(shared), files) if shared else (None, files)

    newest, files = common_day()
    marker = cache / 'latest' / f'attempt_{today:%Y%m%d}'
    if (newest is None or (today - newest).days > STALE_AFTER_DAYS) and not marker.exists():
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        refresh_latest(cache, variables)
        newest, files = common_day()
    n = len(np.atleast_1d(lats))
    if newest is None:
        log.warning('no gridMET grid cached for %s; weather features are NaN', variables)
        return pd.DataFrame(np.nan, index=range(n), columns=feature_names(variables), dtype='float32'), None
    disc = live_discovery_days(discovery_days, newest, n)
    parts = [_features([open_netcdf3(files[v][newest])], v, lats, lons, disc) for v in variables]
    return pd.concat(parts, axis=1), newest


# ----------------------------------------------------------------------------- CLI
def _fire_sample(years, limit: int, large_share: float, seed: int) -> pd.DataFrame:
    from src.engineering import day_of_year
    from src.features import repo_root
    table = pd.read_parquet(repo_root() / 'supervised_learning' / 'cache' / 'fire_features.parquet',
                            columns=['FIRE_YEAR', 'LARGE', 'FIRE_SIZE', 'LATITUDE', 'LONGITUDE', 'STATE',
                                     'DOY_SIN', 'DOY_COS'])
    table = table[table['FIRE_YEAR'].isin(years)]
    large = table[table['LARGE'] == 1]
    large = large.sample(min(len(large), int(limit * large_share)), random_state=seed)
    rest = table.drop(large.index)
    fires = pd.concat([large, rest.sample(min(len(rest), limit - len(large)), random_state=seed)])
    start = pd.to_datetime(fires['FIRE_YEAR'].astype(str), format='%Y')
    return fires.assign(DATE=start + pd.to_timedelta(day_of_year(fires) - 1, unit='D'))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog='python -m src.weather', description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sample', help='sample real fires as a quick coverage / sanity check')
    s.add_argument('--years', type=int, nargs='+', required=True)
    s.add_argument('--limit', type=int, default=2000)
    s.add_argument('--variables', nargs='+', default=['erc', 'fm100'])
    s.add_argument('--large-share', type=float, default=0.25, help='share of the sample drawn from large fires')
    s.add_argument('--seed', type=int, default=0)
    s.add_argument('--keep-files', action='store_true')
    s.add_argument('--cache-dir', type=Path)
    r = sub.add_parser('refresh', help='cache the newest CONUS grid for live scoring')
    r.add_argument('--variables', nargs='+', default=VARIABLES)
    r.add_argument('--cache-dir', type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')

    if args.cmd == 'refresh':
        print(refresh_latest(args.cache_dir, args.variables))
        return
    fires = _fire_sample(args.years, args.limit, args.large_share, args.seed)
    wx = sample_gridmet(fires['LATITUDE'], fires['LONGITUDE'], fires['DATE'], args.variables, args.cache_dir,
                        args.keep_files)
    wx.index = fires.index
    conus = ~fires['STATE'].isin(['AK', 'HI', 'PR'])
    print(f'{len(fires)} fires ({int(fires["LARGE"].sum())} large), {int(conus.sum())} in CONUS states')
    for c in wx.columns:
        print(f'{c:>12}: coverage {wx[c].notna().mean():6.1%} overall, {wx.loc[conus, c].notna().mean():6.1%} CONUS')
    print(wx.join(fires['LARGE']).groupby('LARGE').agg(['median', 'mean']).round(2).T.to_string())


if __name__ == '__main__':
    main()
