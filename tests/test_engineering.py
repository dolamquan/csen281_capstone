"""Unit tests for src/engineering.py: engineered features must only use information known at discovery."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.engineering import add_engineered_features, day_of_year, prior_cell_history, recent_fire_counts


def toy_fires():
    # two cells (A near 40N -110W, B far away), three years, known outcomes
    rows = [
        # year, doy, lat, lon, large
        (2000, 100, 40.0, -110.0, 1),
        (2000, 101, 40.0, -110.0, 0),
        (2001, 100, 40.0, -110.0, 0),
        (2001, 102, 40.0, -110.0, 1),
        (2002, 50, 40.0, -110.0, 0),
        (2000, 10, 30.0, -90.0, 0),
        (2002, 10, 30.0, -90.0, 1),
    ]
    return pd.DataFrame(rows, columns=['FIRE_YEAR', 'DISCOVERY_DOY', 'LATITUDE', 'LONGITUDE', 'LARGE'])


def test_prior_history_uses_only_earlier_years():
    fires = toy_fires()
    hist = prior_cell_history(fires, cell_km=25, smoothing=0.0)
    # first year of a cell has no history
    assert hist.loc[0, 'PRIOR_FIRES'] == 0 and np.isnan(hist.loc[0, 'PRIOR_LARGE_RATE'])
    # 2001 fires in cell A see only the two 2000 fires (one large)
    assert hist.loc[2, 'PRIOR_FIRES'] == 2 and hist.loc[2, 'PRIOR_LARGE_RATE'] == pytest.approx(0.5)
    # 2002 fire in cell A sees 2000-2001: 4 fires, 2 large
    assert hist.loc[4, 'PRIOR_FIRES'] == 4 and hist.loc[4, 'PRIOR_LARGE_RATE'] == pytest.approx(0.5)
    # cell B in 2002 sees its single 2000 fire, not cell A's fires
    assert hist.loc[6, 'PRIOR_FIRES'] == 1 and hist.loc[6, 'PRIOR_LARGE_RATE'] == pytest.approx(0.0)


def test_prior_history_ignores_own_and_future_outcomes():
    fires = toy_fires()
    before = prior_cell_history(fires, cell_km=25, smoothing=5.0)
    changed = fires.copy()
    changed.loc[changed['FIRE_YEAR'] == 2002, 'LARGE'] = 1 - changed.loc[changed['FIRE_YEAR'] == 2002, 'LARGE']
    after = prior_cell_history(changed, cell_km=25, smoothing=5.0)
    pd.testing.assert_frame_equal(before, after)


def test_smoothing_pulls_sparse_cells_towards_the_prior_rate():
    fires = toy_fires()
    raw = prior_cell_history(fires, cell_km=25, smoothing=0.0)
    smooth = prior_cell_history(fires, cell_km=25, smoothing=10.0)
    # cell B has one prior fire with rate 0; smoothing moves it up toward the earlier-years global rate
    assert smooth.loc[6, 'PRIOR_LARGE_RATE'] > raw.loc[6, 'PRIOR_LARGE_RATE']


def test_recent_counts_exclude_same_day_and_future():
    fires = toy_fires()
    recent = recent_fire_counts(fires, cell_km=25, window_days=7)
    # cell A, 2000: day 100 has nothing before it, day 101 sees day 100
    assert recent.iloc[0] == 0 and recent.iloc[1] == 1
    # cell A, 2001: day 100 sees nothing from a year earlier, day 102 sees day 100
    assert recent.iloc[2] == 0 and recent.iloc[3] == 1
    # fires in another cell do not count
    assert recent.iloc[5] == 0


def test_recent_counts_cross_year_boundary():
    fires = pd.DataFrame({'FIRE_YEAR': [2000, 2001], 'DISCOVERY_DOY': [365, 2],
                          'LATITUDE': [40.0, 40.0], 'LONGITUDE': [-110.0, -110.0], 'LARGE': [0, 0]})
    assert recent_fire_counts(fires, cell_km=25, window_days=7).tolist() == [0, 1]


def test_day_of_year_recovered_exactly_from_sine_cosine():
    doy = np.arange(1, 367)
    angle = 2 * np.pi * doy / 365.25
    frame = pd.DataFrame({'DOY_SIN': np.sin(angle), 'DOY_COS': np.cos(angle)})
    assert (day_of_year(frame) == doy).all()         # including day 366 of leap years


def test_add_engineered_features_returns_new_columns_without_mutating_input():
    fires = toy_fires()
    original = fires.copy()
    out = add_engineered_features(fires)
    pd.testing.assert_frame_equal(fires, original)
    for col in ('LOG1P_PRIOR_FIRE_RATE', 'PRIOR_LARGE_RATE', 'LOG1P_RECENT_7D_25KM', 'LOG1P_RECENT_7D_100KM'):
        assert col in out
    assert len(out) == len(fires)
