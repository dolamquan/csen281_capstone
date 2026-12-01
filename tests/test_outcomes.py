"""Outcome resolution of live fires, track-record metrics, drift, the labelled export and the /api/outcomes routes."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app import outcomes

ROOT = Path(__file__).resolve().parents[1]
HAS_DATA = (ROOT / 'app' / 'data' / 'history.parquet').is_file()
needs_data = pytest.mark.skipif(not HAS_DATA, reason='run `python -m app.prepare` first')

NOW = int(datetime(2026, 7, 12, 18, 0, tzinfo=timezone.utc).timestamp() * 1000)
DAY = 86_400_000
FEATURES = ['LATITUDE', 'STATE', 'LOG2_D1']


def row(key, p, large, resolved=True, version='v1', discovered=NOW - 40 * DAY, inputs=None):
    return {'key': key, 'discovered_ms': discovered, 'p': p, 'model_version': version,
            'inputs': json.dumps(inputs or {'LATITUDE': 40.0, 'STATE': 'CA', 'LOG2_D1': 2.0, 'D1_KM': 3.0}),
            'final_acres': (150.0 if large else 2.0) if resolved else None, 'large': large if resolved else None,
            'resolved_ms': NOW if resolved else None, 'resolved_reason': 'out' if resolved else None}


# ---------------------------------------------------------------- metrics (pure)
def test_score_block_matches_hand_computation():
    block = outcomes.score_block([0.9, 0.2, 0.1, 0.6], [1, 0, 0, 0], threshold=0.5)
    assert block['n'] == 4 and block['n_large'] == 1
    assert block['brier'] == pytest.approx(np.mean([0.01, 0.04, 0.01, 0.36]), abs=1e-5)
    assert block['roc_auc'] == 1.0 and block['pr_auc'] == 1.0
    assert block['flagged'] == 2 and block['precision'] == 0.5 and block['recall'] == 1.0


def test_auc_is_none_when_only_one_class_has_resolved():
    block = outcomes.score_block([0.1, 0.2], [0, 0], threshold=0.5)
    assert block['roc_auc'] is None and block['pr_auc'] is None and block['recall'] is None
    assert block['precision'] is None and block['brier'] == pytest.approx(0.025)


def test_calibration_bins_group_by_band_and_skip_empty_ones():
    bins = outcomes.calibration_bins(np.array([0.005, 0.008, 0.25, 0.27]), np.array([0, 0, 1, 0]))
    assert [(b['lo'], b['n']) for b in bins] == [(0, 2), (0.2, 2)]
    assert bins[1]['p_mean'] == pytest.approx(0.26) and bins[1]['observed'] == 0.5


def test_resolved_metrics_use_only_resolved_fires_and_split_by_version_and_month():
    rows = [row('a', 0.9, 1), row('b', 0.1, 0), row('c', 0.3, 0, version=None),
            row('d', 0.8, 1, resolved=False), row('e', 0.2, 1, discovered=NOW - 70 * DAY)]
    m = outcomes.resolved_metrics(rows, threshold=0.5)
    assert m['n'] == 4 and m['n_large'] == 2
    assert {v['version']: v['n'] for v in m['by_version']} == {'v1': 3, outcomes.UNRECORDED: 1}
    assert [b['month'] for b in m['by_month']] == ['2026-05', '2026-06']
    assert sum(b['n'] for b in m['calibration']) == 4


def test_resolved_metrics_leave_out_fires_scored_late():
    on_time = [{**row('a', 0.9, 1), 'scored_ms': NOW - 40 * DAY + 3_600_000},
               {**row('b', 0.1, 0), 'scored_ms': NOW - 40 * DAY + DAY}]          # exactly a day: on time
    late = [{**row('c', 0.05, 1), 'scored_ms': NOW - 40 * DAY + 2 * DAY}]
    m = outcomes.resolved_metrics(on_time + late, threshold=0.5)
    assert m['n'] == 2 and m['n_large'] == 1 and m['late_excluded'] == 1
    assert outcomes.resolved_metrics(late, threshold=0.5)['n'] == 0
    assert outcomes.resolved_metrics(late, threshold=0.5)['late_excluded'] == 1
    assert outcomes.resolved_metrics([row('d', 0.3, 0)], threshold=0.5)['late_excluded'] == 0   # no scored_ms
    assert not outcomes.is_late(None, NOW) and outcomes.is_late(NOW + DAY + 1, NOW)


def test_labelled_export_keeps_late_fires():
    rows = [{**row('a', 0.9, 1), 'scored_ms': NOW}]          # scored long after discovery
    assert len(outcomes.labelled_frame(rows, FEATURES)) == 1


def test_empty_rows_give_an_honest_empty_block():
    m = outcomes.resolved_metrics([], threshold=0.5)
    assert m['n'] == 0 and m['brier'] is None and m['calibration'] == [] and m['by_month'] == []


def test_drift_flags_inputs_outside_reference_ranges():
    ranges = {'numeric': {'LATITUDE': (20.0, 50.0), 'LOG2_D1': (0.0, 6.0)}, 'categorical': {'STATE': {'CA', 'OR'}}}
    rows = [row('a', 0.1, 0), row('b', 0.1, 0, inputs={'LATITUDE': 64.0, 'STATE': 'AK', 'LOG2_D1': 1.0}),
            {**row('c', 0.1, 0), 'inputs': 'not json'}]
    d = outcomes.drift(rows, FEATURES, ranges)
    assert d['n'] == 2 and d['share_outside'] == 0.5
    assert {x['input'] for x in d['by_input']} == {'LATITUDE', 'STATE'}
    assert outcomes.drift(rows, FEATURES, None)['available'] is False


def test_labelled_frame_has_training_columns_then_label():
    frame = outcomes.labelled_frame([row('a', 0.9, 1), row('b', 0.1, 0), row('c', 0.4, 0, resolved=False)], FEATURES)
    assert list(frame.columns[:3]) == FEATURES and 'D1_KM' not in frame
    assert frame['large'].tolist() == [1, 0] and frame['model_version'].tolist() == ['v1', 'v1']
    assert frame['final_acres'].tolist() == [150.0, 2.0]
    empty = outcomes.labelled_frame([], FEATURES)
    assert list(empty.columns[:3]) == FEATURES and len(empty) == 0


# ---------------------------------------------------------------- routes with fakes
class FakeLive:
    def __init__(self, rows):
        self.rows = rows

    def outcome_rows(self):
        return self.rows


def fake_store():
    return SimpleNamespace(meta_model={'family': 'XGBoost', 'version': 'v1', 'train_years': '1992-2016',
                                       'calibration_years': '2017-2018', 'test_metrics': {'ROC-AUC': 0.86}},
                           threshold=0.5, features=FEATURES, reference_path=ROOT / 'nope.parquet')


def client_for(live, jobs=None):
    from app.routes_outcomes import build_router
    app = FastAPI()
    app.include_router(build_router(fake_store, lambda: live() if callable(live) else live,
                                    (lambda: jobs) if jobs is not None else None))
    return TestClient(app)


def test_summary_route_reports_resolved_pending_and_limits():
    client = client_for(FakeLive([row('a', 0.9, 1), row('b', 0.1, 0), row('c', 0.4, 0, resolved=False)]))
    body = client.get('/api/outcomes/summary').json()
    assert body['model']['version'] == 'v1' and body['model']['test_metrics']['ROC-AUC'] == 0.86
    assert body['resolved']['n'] == 2 and body['pending'] == 1 and body['tracked'] == 3
    assert body['drift']['available'] is False and any('weather' in s for s in body['limits'])


def test_summary_route_when_live_mode_is_off():
    def off():
        raise HTTPException(status_code=503, detail='off')
    body = client_for(off).get('/api/outcomes/summary').json()
    assert body['live'] is False and body['resolved']['n'] == 0 and body['pending'] == 0


def test_export_csv_route_streams_labelled_rows():
    resp = client_for(FakeLive([row('a', 0.9, 1), row('b', 0.1, 0)])).get('/api/outcomes/export.csv')
    assert resp.status_code == 200 and resp.headers['content-type'].startswith('text/csv')
    lines = resp.text.strip().splitlines()
    assert lines[0].startswith('LATITUDE,STATE,LOG2_D1,large,final_acres,model_version') and len(lines) == 3


def test_jobs_status_route():
    jobs = SimpleNamespace(status=lambda: [{'name': 'x', 'interval_s': 60, 'last_run_ms': None, 'ok': None,
                                            'message': 'not run yet'}])
    assert client_for(FakeLive([]), jobs).get('/api/jobs/status').json()[0]['name'] == 'x'
    assert client_for(FakeLive([])).get('/api/jobs/status').json() == []


# ---------------------------------------------------------------- with the real model and LiveService
@pytest.fixture(scope='module')
def store():
    from app.server import get_store
    return get_store()


def feature(key, days_ago, size=1.0, out=None, contained=None, lat=40.0, lon=-121.95):
    return {'attributes': {'IrwinID': key, 'IncidentName': f'Fire {key}', 'IncidentTypeCategory': 'WF',
                           'FireDiscoveryDateTime': NOW - int(days_ago * DAY), 'InitialLatitude': lat,
                           'InitialLongitude': lon, 'POOState': 'US-CA', 'POOLandownerCategory': 'USFS',
                           'IncidentSize': size, 'DiscoveryAcres': 0.1, 'FireCause': 'Natural',
                           'FireOutDateTime': out, 'ContainmentDateTime': contained, 'PercentContained': None},
            'geometry': None}


@needs_data
def test_poll_resolves_out_stale_contained_and_aged_fires(store, tmp_path):
    from app.live import LiveService
    clock = {'now': NOW}
    feeds = [[feature('OUT', 10, size=300, out=NOW - DAY), feature('OPEN', 10, size=50),
              feature('CONT', 40, size=20, contained=NOW - 35 * DAY), feature('RECENT', 5, size=5,
                                                                           contained=NOW - 2 * DAY)]]
    svc = LiveService(store, tmp_path / 'live.sqlite', fetch=lambda _: feeds[0], clock=lambda: clock['now'],
                      model_version='test-1')
    svc.poll()
    rows = {r['key']: r for r in svc.outcome_rows()}
    assert rows['OUT']['resolved_reason'] == 'out' and rows['OUT']['large'] == 1 and rows['OUT']['final_acres'] == 300
    assert rows['CONT']['resolved_reason'] == 'contained' and rows['CONT']['large'] == 0
    assert rows['OPEN']['resolved_ms'] is None and rows['RECENT']['resolved_ms'] is None
    assert {r['model_version'] for r in rows.values()} == {'test-1'}
    # 60 days on, nothing new arrives: the open fire has left the feed window but is still followed, not resolved
    clock['now'] = NOW + 60 * DAY
    feeds[0] = []
    assert svc.resolve_outcomes() == 1                       # RECENT: contained for a month
    rows = {r['key']: r for r in svc.outcome_rows()}
    assert rows['RECENT']['resolved_reason'] == 'contained' and rows['OPEN']['resolved_ms'] is None
    # past MAX_TRACK_DAYS it resolves on its last size
    from app.live import MAX_TRACK_DAYS
    clock['now'] = NOW + (MAX_TRACK_DAYS + 1) * DAY
    assert svc.resolve_outcomes() == 1
    rows = {r['key']: r for r in svc.outcome_rows()}
    assert rows['OPEN']['resolved_reason'] == 'aged out' and rows['OPEN']['final_acres'] == 50
    assert svc.resolve_outcomes() == 0          # resolved once, never revisited


@needs_data
def test_migration_adds_columns_to_an_old_database_and_keeps_rows(store, tmp_path):
    from app.live import LiveService
    db = tmp_path / 'live.sqlite'
    con = sqlite3.connect(db)
    con.execute("""CREATE TABLE live_fires (key TEXT PRIMARY KEY, name TEXT, discovered_ms INTEGER, lat REAL,
        lon REAL, state TEXT, owner TEXT, owner_raw TEXT, cause TEXT, inputs TEXT, p REAL, scored_ms INTEGER,
        size REAL, discovery_acres REAL, out_ms INTEGER, contained_ms INTEGER, percent_contained REAL,
        last_seen_ms INTEGER)""")
    con.execute("INSERT INTO live_fires (key, discovered_ms, inputs, p, scored_ms, size, out_ms) "
                "VALUES ('old', ?, '{}', 0.2, ?, 120, ?)", (NOW - 5 * DAY, NOW - 5 * DAY, NOW - DAY))
    con.commit()
    con.close()
    svc = LiveService(store, db, fetch=lambda _: [], clock=lambda: NOW)
    assert svc.resolve_outcomes() == 1
    (r,) = svc.outcome_rows()
    assert r['model_version'] is None and r['large'] == 1 and r['final_acres'] == 120
    LiveService(store, db, fetch=lambda _: [], clock=lambda: NOW)     # reopening is a no-op


@needs_data
def test_export_cli_writes_bundle_feature_columns(store, tmp_path):
    from app.live import LiveService
    svc = LiveService(store, tmp_path / 'live.sqlite', clock=lambda: NOW,
                      fetch=lambda _: [feature('A', 10, size=300, out=NOW - DAY), feature('B', 3, size=1)])
    svc.poll()
    out = tmp_path / 'labelled.parquet'
    assert outcomes.main(['export', '--db', str(tmp_path / 'live.sqlite'), '--out', str(out)]) == 0
    frame = pd.read_parquet(out)
    assert list(frame.columns[:len(store.features)]) == list(store.features) == outcomes.bundle_features()
    assert len(frame) == 1 and frame['large'].tolist() == [1]
    assert frame['model_version'].iloc[0] == svc.model_version
    # the retrain pipeline's reader accepts it
    from src.retrain import load_live
    from src.serving import load_bundle
    from src.station_set import read_marker, resolve_model_dir
    bundle = load_bundle(resolve_model_dir(ROOT, read_marker(ROOT / 'app' / 'data')) / 'rq1_final.joblib')
    rows = load_live(out, bundle['features'], bundle['categories'])
    assert len(rows) == 1 and rows['LARGE'].tolist() == [1]


@needs_data
def test_drift_on_real_reference_ranges(store, tmp_path):
    ranges = outcomes.reference_ranges(str(ROOT / 'app' / 'data' / 'fires.parquet'))
    assert 'LOG2_D1' in ranges['numeric'] and 'CA' in ranges['categorical']['STATE']
    inside = row('a', 0.1, 0, inputs={'LATITUDE': 38.0, 'STATE': 'CA', 'LOG2_D1': 2.0})
    d = outcomes.drift([inside], list(store.features), ranges)
    assert d['share_outside'] == 0.0
