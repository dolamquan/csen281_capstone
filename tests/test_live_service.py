"""Live mode: polling WFIGS (faked here), scoring each fire once at discovery, and the /api/live routes."""
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / 'app' / 'data' / 'history.parquet').is_file(),
                                reason='run `python -m app.prepare` first')

NOW = int(datetime(2026, 7, 12, 18, 0, tzinfo=timezone.utc).timestamp() * 1000)
DAY = 86_400_000


def feature(key, days_ago, lat, lon, size=1.0, out=None, kind='WF', owner='USFS', state='US-CA', name=None):
    return {'attributes': {'IrwinID': key, 'IncidentName': name or f'Fire {key}', 'IncidentTypeCategory': kind,
                           'FireDiscoveryDateTime': NOW - int(days_ago * DAY), 'InitialLatitude': lat,
                           'InitialLongitude': lon, 'POOState': state, 'POOLandownerCategory': owner,
                           'IncidentSize': size, 'DiscoveryAcres': 0.1, 'FireCause': 'Natural',
                           'FireOutDateTime': out, 'ContainmentDateTime': None, 'PercentContained': None},
            'geometry': None}


class FakeFeed:
    def __init__(self, batches):
        self.batches = list(batches)
        self.calls = 0

    def __call__(self, lookback_days):
        self.calls += 1
        batch = self.batches[min(self.calls - 1, len(self.batches) - 1)]
        if isinstance(batch, Exception):
            raise batch
        return batch


@pytest.fixture(scope='module')
def store():
    from app.server import get_store
    return get_store()


def make_service(store, tmp_path, batches):
    from app.live import LiveService
    return LiveService(store, tmp_path / 'live.sqlite', fetch=FakeFeed(batches), clock=lambda: NOW)


FIRST = [feature('A', 1, 40.00, -121.95, size=3), feature('B', 3, 40.01, -121.96, size=250),
         feature('C', 2, 39.0, -120.0, kind='RX'), feature('D', 1, None, None)]


def test_poll_scores_usable_wildfires_once(store, tmp_path):
    svc = make_service(store, tmp_path, [FIRST])
    status = svc.poll()
    assert status['ok'] and status['tracked'] == 2 and status['new'] == 2
    fires = svc.fires(days=7)
    assert [f['p'] for f in fires] == sorted([f['p'] for f in fires], reverse=True)
    for f in fires:
        assert 0 < f['p'] < 1 and f['flag'] == (f['p'] >= store.threshold)
    b = next(f for f in fires if f['key'] == 'B')
    assert b['large'] and b['acres'] == 250
    assert b['record'] == 'IRWIN B' and 'county' in b and b['lat'] == 40.01


def test_recent_fires_input_counts_the_earlier_fire_in_the_same_cell(store, tmp_path):
    svc = make_service(store, tmp_path, [FIRST])
    svc.poll()
    a, b = svc.detail('A'), svc.detail('B')
    assert a['inputs']['LOG1P_RECENT_7D_25KM'] == pytest.approx(0.6931, abs=1e-3)   # log1p(1): fire B, 2 days before
    assert b['inputs']['LOG1P_RECENT_7D_25KM'] == 0
    assert a['inputs']['OWNER'] == 'USFS' and a['inputs']['STATE'] == 'CA'
    assert len(a['curve']) == 11 and a['groups'][0]['group'] == 'Station access'


def test_prediction_is_frozen_but_outcome_updates(store, tmp_path):
    later = [feature('A', 1, 40.00, -121.95, size=500, out=NOW - 1000), feature('B', 3, 40.01, -121.96, size=250),
             feature('E', 2, 40.02, -121.97, size=1)]
    svc = make_service(store, tmp_path, [FIRST, later])
    svc.poll()
    p_before = svc.detail('A')['p']
    status = svc.poll()
    a = svc.detail('A')
    assert status['new'] == 1
    assert a['p'] == p_before                      # scored once at first sight, never re-scored
    assert a['acres'] == 500 and a['out'] and a['large']


def test_feed_error_keeps_data_and_reports(store, tmp_path):
    svc = make_service(store, tmp_path, [FIRST, ConnectionError('feed down')])
    svc.poll()
    status = svc.poll()
    assert not status['ok'] and 'feed down' in status['error']
    assert len(svc.fires(days=7)) == 2


def test_days_window_and_unknown_key(store, tmp_path):
    svc = make_service(store, tmp_path, [FIRST])
    svc.poll()
    assert [f['key'] for f in svc.fires(days=2)] == ['A']
    assert svc.detail('nope') is None


def test_live_check_uses_old_enough_fires_whatever_their_outcome(store, tmp_path):
    fires = [feature('A', 30, 40.0, -121.95, size=500), feature('B', 25, 40.01, -121.96, size=2, out=NOW),
             feature('C', 3, 40.02, -121.97, size=900, out=NOW), feature('D', 60, 41.0, -121.0, size=900)]
    svc = make_service(store, tmp_path, [fires])
    svc.poll()
    cal = svc.calibration()
    assert cal['tracked'] == 3                 # D is older than the tracking window: context only, never scored
    assert cal['checked'] == 2 and cal['large'] == 1      # C is too recent to count, open or not
    assert 0 < cal['expected'] < 2 and cal['at_discovery'] == 0   # backfilled on the first poll


def test_malformed_records_are_skipped_not_fatal(store, tmp_path):
    bad = [feature('A', 1, 40.0, -121.95), 'not a feature',
           {'attributes': {**feature('X', 1, 40.0, -121.0)['attributes'], 'InitialLatitude': 'forty'}},
           {'attributes': {**feature('Y', 1, 40.0, -121.0)['attributes'], 'FireDiscoveryDateTime': 'soon'}}]
    svc = make_service(store, tmp_path, [bad])
    status = svc.poll()
    assert status['ok'] and status['tracked'] == 1 and status['skipped'] == 3


def test_live_routes(store, tmp_path):
    from app.server import create_app, get_live
    svc = make_service(store, tmp_path, [FIRST])
    svc.poll()
    app = create_app(serve_frontend=False)
    app.dependency_overrides[get_live] = lambda: svc
    try:
        with TestClient(app) as client:
            assert client.get('/api/live/status').json()['tracked'] == 2
            fires = client.get('/api/live/fires', params={'days': 7}).json()
            assert len(fires) == 2
            detail = client.get('/api/live/fire', params={'key': fires[0]['key']}).json()
            assert detail['key'] == fires[0]['key'] and 'groups' in detail
            assert client.get('/api/live/fire', params={'key': 'nope'}).status_code == 404
            assert client.get('/api/live/fires', params={'days': 0}).status_code == 422
            assert client.post('/api/live/refresh').status_code == 200
    finally:
        app.dependency_overrides.clear()
