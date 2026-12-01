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


def test_live_check_leaves_out_fires_scored_late(store, tmp_path):
    fires = [feature('A', 30, 40.0, -121.95, size=500), feature('B', 25, 40.01, -121.96, size=2, out=NOW),
             feature('C', 3, 40.02, -121.97, size=900, out=NOW), feature('D', 60, 41.0, -121.0, size=900)]
    svc = make_service(store, tmp_path, [fires])
    svc.poll()
    cal = svc.calibration()
    assert cal['tracked'] == 3                 # D is older than the tracking window: context only, never scored
    # A and B are old enough but were backfilled weeks after discovery: not at-discovery predictions
    assert cal['late'] == 2 and cal['checked'] == 0 and cal['large'] == 0 and cal['expected'] == 0
    assert cal['at_discovery'] == cal['checked']
    assert {f['key']: f['late'] for f in svc.fires(days=45)} == {'A': True, 'B': True, 'C': True}


def test_live_check_uses_old_enough_on_time_fires_whatever_their_outcome(store, tmp_path):
    from app.live import LiveService
    clock = {'now': NOW}
    feeds = {'now': [feature('A', 0.2, 40.0, -121.95, size=500), feature('B', 0.5, 40.01, -121.96, size=2, out=NOW)]}
    svc = LiveService(store, tmp_path / 'live.sqlite', fetch=lambda _: feeds['now'], clock=lambda: clock['now'])
    svc.poll()                                  # both scored within a day of discovery
    assert [f['late'] for f in svc.fires(days=7)] == [False, False]
    assert svc.calibration()['checked'] == 0    # too recent to count yet
    clock['now'] = NOW + 25 * DAY
    feeds['now'] = []
    cal = svc.calibration()
    assert cal['checked'] == 2 and cal['late'] == 0 and cal['large'] == 1 and 0 < cal['expected'] < 2


IRWIN_G = '{11111111-2222-3333-4444-555555555555}'


def test_fires_past_the_window_are_followed_by_irwin_id_until_max_age(store, tmp_path):
    from app.live import MAX_TRACK_DAYS, LiveService
    clock = {'now': NOW}
    feeds = {'now': [feature(IRWIN_G, 0.5, 40.0, -121.95, size=5), feature('plain-key', 0.5, 40.01, -121.96)]}
    asked = []

    def by_id(ids):
        asked.append(list(ids))
        return [feature(IRWIN_G, (clock['now'] - NOW) / DAY + 0.5, 40.0, -121.95, size=800)]

    svc = LiveService(store, tmp_path / 'live.sqlite', fetch=lambda _: feeds['now'], clock=lambda: clock['now'],
                      fetch_ids=by_id)
    svc.poll()
    assert asked == []                          # still in the feed window: the main query covers it
    clock['now'] = NOW + 70 * DAY               # past LOOKBACK_DAYS + CONTEXT_DAYS: gone from the main query
    feeds['now'] = []
    status = svc.poll()
    assert status['ok'] and status['followed'] == 1
    assert asked == [[IRWIN_G]]                 # only well-formed IrwinIDs are looked up
    rows = {r['key']: r for r in svc.outcome_rows()}
    assert rows[IRWIN_G]['size'] == 800 and rows[IRWIN_G]['resolved_ms'] is None   # still growing, not cut off
    clock['now'] = NOW + (MAX_TRACK_DAYS + 1) * DAY
    svc.poll()
    rows = {r['key']: r for r in svc.outcome_rows()}
    assert rows[IRWIN_G]['resolved_reason'] == 'aged out' and rows[IRWIN_G]['final_acres'] == 800
    assert rows[IRWIN_G]['large'] == 1 and rows['plain-key']['resolved_reason'] == 'aged out'


def test_lookup_by_id_failure_does_not_fail_the_poll(store, tmp_path):
    from app.live import LiveService
    clock = {'now': NOW}
    feeds = {'now': [feature(IRWIN_G, 0.5, 40.0, -121.95, size=5)]}

    def broken(ids):
        raise ConnectionError('by-id lookup down')

    svc = LiveService(store, tmp_path / 'live.sqlite', fetch=lambda _: feeds['now'], clock=lambda: clock['now'],
                      fetch_ids=broken)
    svc.poll()
    clock['now'] = NOW + 70 * DAY
    feeds['now'] = []
    status = svc.poll()
    assert status['ok'] and status['followed'] == 0
    assert svc.outcome_rows()[0]['size'] == 5


def test_fake_feed_never_reaches_the_network_by_id(store, tmp_path):
    from app.live import fetch_wfigs, fetch_wfigs_ids
    assert make_service(store, tmp_path, [[]]).fetch_ids is None
    from app.live import LiveService
    real = LiveService.__new__(LiveService)          # the default only applies with the real feed
    LiveService.__init__(real, store, tmp_path / 'other.sqlite', fetch=fetch_wfigs, clock=lambda: NOW)
    assert real.fetch_ids is fetch_wfigs_ids


def test_fetch_by_id_sends_only_irwin_ids_in_batches(monkeypatch):
    from app import live
    sent = []
    monkeypatch.setattr(live, '_query_feed', lambda client, where: sent.append(where) or [])
    ids = [f'{{{i:08d}-2222-3333-4444-555555555555}}' for i in range(150)] + ["x' OR '1'='1", 'plain']
    assert live.fetch_wfigs_ids(ids) == []
    assert len(sent) == 2 and sent[0].startswith("IrwinID IN ('{00000000-") and "OR" not in ''.join(sent)
    assert sent[0].count(',') == live.ID_BATCH - 1
    sent.clear()
    assert live.fetch_wfigs_ids(['plain']) == [] and sent == []


def test_persistent_storage_flag(store, tmp_path, monkeypatch):
    from app import live
    svc = make_service(store, tmp_path, [[]])
    monkeypatch.setattr(live.sys, 'platform', 'win32')
    assert svc.status()['persistent'] is None                       # unknown off Linux
    monkeypatch.setattr(live.sys, 'platform', 'linux')
    mount = tmp_path.resolve()
    monkeypatch.setattr(live.os.path, 'ismount', lambda p: Path(p) == mount)
    assert svc.status()['persistent'] is True                       # the db folder is its own mount (a volume)
    monkeypatch.setattr(live.os.path, 'ismount', lambda p: False)
    assert svc.status()['persistent'] is False                      # on the root filesystem: lost on restart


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
