"""Tests for turning live NIFC/WFIGS incidents into the RQ1 model's discovery-time inputs (src/live_features.py)."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src.clustering import grid_index
from src.live_features import (History, local_time, normalise, owner_code, recent_counts, state_code,
                               time_features)

UTC = timezone.utc


def ms(*args) -> int:
    return int(datetime(*args, tzinfo=UTC).timestamp() * 1000)


def incident(**over) -> dict:
    base = {'IrwinID': '{ABC}', 'IncidentName': 'Test Fire', 'FireDiscoveryDateTime': ms(2026, 7, 4, 21, 30),
            'InitialLatitude': 38.5, 'InitialLongitude': -121.5, 'POOState': 'US-CA',
            'POOLandownerCategory': 'USFS', 'IncidentSize': 12.0, 'DiscoveryAcres': 0.1, 'FireCause': 'Human',
            'FireOutDateTime': None, 'ContainmentDateTime': None, 'PercentContained': None,
            'IncidentTypeCategory': 'WF'}
    return {**base, **over}


# ---------------------------------------------------------------- field mapping
@pytest.mark.parametrize('raw, code', [
    ('Private', 'PRIVATE'), ('USFS', 'USFS'), ('BLM', 'BLM'), ('BIA', 'BIA'), ('State', 'STATE'),
    ('County', 'COUNTY'), ('City', 'MUNICIPAL/LOCAL'), ('NPS', 'NPS'), ('USFWS', 'FWS'), ('FWS', 'FWS'),
    ('Tribal', 'TRIBAL'), ('DOD', 'OTHER FEDERAL'), ('ANCSA', 'PRIVATE'), (None, 'MISSING/NOT SPECIFIED'),
    ('Something new', 'MISSING/NOT SPECIFIED')])
def test_owner_code_maps_wfigs_categories_to_fpa_fod(raw, code):
    assert owner_code(raw) == code


def test_state_code_strips_prefix_and_rejects_unknown():
    assert state_code('US-CA') == 'CA'
    assert state_code('CA') == 'CA'
    assert state_code(None) is None
    assert state_code('MX-SON') is None


def test_normalise_keeps_a_complete_wildfire():
    row = normalise(incident())
    assert row['key'] == '{ABC}' and row['state'] == 'CA' and row['owner'] == 'USFS'
    assert row['lat'] == 38.5 and row['lon'] == -121.5
    assert row['discovered_ms'] == ms(2026, 7, 4, 21, 30)


@pytest.mark.parametrize('over', [{'InitialLatitude': None}, {'FireDiscoveryDateTime': None},
                                  {'IncidentTypeCategory': 'RX'}, {'POOState': 'MX-SON'}, {'IrwinID': None},
                                  {'InitialLatitude': 95.0}])
def test_normalise_drops_unusable_records(over):
    assert normalise(incident(**over)) is None


def test_normalise_keeps_where_the_fire_started():
    row = normalise(incident(POOCounty='Butte', POOCity='Chico', POOProtectingUnit='CABTU',
                             POOLegalDescTownship='22N', POOLegalDescRange='2E', POOLegalDescSection='14',
                             POOLegalDescPrincipalMeridian='Mount Diablo'))
    assert row['place'] == {'county': 'Butte', 'city': 'Chico', 'unit': 'CABTU',
                            'plss': 'T22N R2E Sec 14, Mount Diablo'}
    bare = normalise(incident())['place']
    assert bare == {'county': None, 'city': None, 'unit': None, 'plss': None}


def test_normalise_falls_back_to_geometry_for_coordinates():
    row = normalise(incident(InitialLatitude=None, InitialLongitude=None), geometry={'x': -120.0, 'y': 40.0})
    assert (row['lat'], row['lon']) == (40.0, -120.0)


# ---------------------------------------------------------------- time
def test_local_time_uses_the_state_zone_with_daylight_saving():
    t = local_time(ms(2026, 7, 4, 21, 30), 'CA', -121.5)       # PDT = UTC-7
    assert (t.hour, t.minute, t.day) == (14, 30, 4)
    t = local_time(ms(2026, 1, 5, 21, 30), 'CA', -121.5)       # PST = UTC-8
    assert t.hour == 13


def test_local_time_splits_states_that_span_zones_by_longitude():
    assert local_time(ms(2026, 1, 5, 18), 'TX', -97.0).hour == 12   # central
    assert local_time(ms(2026, 1, 5, 18), 'TX', -106.4).hour == 11  # El Paso, mountain
    assert local_time(ms(2026, 1, 5, 18), 'AZ', -111.9).hour == 11  # no daylight saving


def test_time_features_match_the_training_encoding():
    t = local_time(ms(2026, 7, 4, 21, 30), 'CA', -121.5)
    f = time_features(t)
    doy = 185
    assert f['DOY_SIN'] == pytest.approx(np.sin(2 * np.pi * doy / 365.25))
    assert f['DOY_COS'] == pytest.approx(np.cos(2 * np.pi * doy / 365.25))
    assert f['WEEKDAY'] == 5 and f['DISC_HOUR'] == 14 and f['HOUR_MISSING'] == 0


# ---------------------------------------------------------------- history
def test_history_rate_and_smoothed_large_rate():
    lat, lon = np.array([40.0, 40.01, 40.02, 30.0]), np.array([-119.95, -119.96, -119.97, -90.0])
    cy, cx = grid_index(lat, lon, 25)
    table = pd.DataFrame({'cy': cy, 'cx': cx, 'n': [1, 1, 1, 1], 'k': [1, 0, 0, 0]}).groupby(
        ['cy', 'cx'], as_index=False).sum()
    hist = History(table, n_years=10, smoothing=2.0)
    f = hist.features(40.0, -119.95)
    nat = 1 / 4
    assert f['LOG1P_PRIOR_FIRE_RATE'] == pytest.approx(np.log1p(3 / 10))
    assert f['PRIOR_LARGE_RATE'] == pytest.approx((1 + 2 * nat) / (3 + 2))
    empty = hist.features(45.0, -100.0)                          # no earlier fires: the national rate
    assert empty['LOG1P_PRIOR_FIRE_RATE'] == 0
    assert empty['PRIOR_LARGE_RATE'] == pytest.approx(nat)


# ---------------------------------------------------------------- recent fires
def test_recent_counts_same_cell_previous_seven_local_days_only():
    days = pd.to_datetime(['2026-07-10', '2026-07-09', '2026-07-03', '2026-07-02', '2026-07-10', '2026-07-09'])
    lat = np.array([40.0, 40.01, 40.02, 40.03, 40.0, 33.0])
    lon = np.array([-119.95, -119.96, -119.97, -119.98, -119.95, -110.0])
    counts = recent_counts(lat, lon, days.date, km=25)
    # fire 0 (Jul 10): Jul 9 and Jul 3 in its cell count; Jul 2 is 8 days back; same-day fire 4 does not count
    assert counts[0] == 2
    assert counts[5] == 0                                          # alone in its cell
    assert counts[3] == 0                                          # nothing before it
