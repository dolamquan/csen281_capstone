"""API tests against the real prepared data and frozen model (skipped until `python -m app.prepare` has run)."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.server import create_app, get_store

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / 'app' / 'data' / 'fires.parquet').is_file(),
                                reason='run `python -m app.prepare` first')


@pytest.fixture(scope='module')
def client():
    with TestClient(create_app(serve_frontend=False)) as c:
        yield c


@pytest.fixture(scope='module')
def store():
    return get_store()


def test_meta_has_model_threshold_and_featured_days(client):
    body = client.get('/api/meta').json()
    assert 0 < body['threshold'] < 1
    assert body['n_stations'] == 52057
    assert {'year', 'doy', 'label'} <= set(body['featured'][0])


def test_day_fires_are_sorted_by_risk_and_flagged_at_threshold(client):
    meta = client.get('/api/meta').json()
    day = meta['featured'][0]
    fires = client.get('/api/fires', params={'year': day['year'], 'doy': day['doy']}).json()
    assert len(fires) > 100
    risks = [f['p'] for f in fires]
    assert risks == sorted(risks, reverse=True)
    assert all(f['flag'] == (f['p'] >= meta['threshold']) for f in fires)


def test_fire_detail_curve_never_rises_above_today(client):
    fires = client.get('/api/fires', params={'year': 2024, 'doy': 57}).json()
    detail = client.get(f"/api/fires/{fires[0]['id']}").json()
    assert detail['id'] == fires[0]['id']
    assert [g['group'] for g in detail['groups']][0] == 'Station access'
    assert len(detail['curve']) == 11
    assert detail['curve'][0]['p'] <= detail['p'] + 1e-6     # a station 0.5 km away cannot raise the risk much


def test_fires_carry_their_real_location(client):
    fires = client.get('/api/fires', params={'year': 2024, 'doy': 57}).json()
    smokehouse = [f for f in fires if f['name'] == 'Smokehouse Creek']
    assert smokehouse, 'the Smokehouse Creek fire started on 26 Feb 2024'
    s = smokehouse[0]
    assert s['county'] == 'Hutchinson County' and s['state'] == 'TX'
    assert s['lat'] == pytest.approx(35.84833, abs=1e-4) and s['lon'] == pytest.approx(-101.43306, abs=1e-4)
    assert s['record'].startswith('FPA-FOD ')


def test_unknown_fire_is_404(client):
    assert client.get('/api/fires/99999999').status_code == 404


@pytest.mark.parametrize('params', [{'year': 2018, 'doy': 1}, {'year': 2020, 'doy': 0}, {'year': 2020}])
def test_bad_day_parameters_are_422(client, params):
    assert client.get('/api/fires', params=params).status_code == 422


def test_plan_matches_the_notebook_score(client, store):
    body = client.get('/api/plan', params={'unit': 'fires', 'budget': 50}).json()
    assert body['budget'] == 50 and len(body['sites']) == 50
    assert body['fires'] == pytest.approx(store.placement['scored']['model-guided'][50], abs=0.01)
    assert body['vs_covering'] > 2


def test_plan_sites_carry_exact_points_when_refined(client, store):
    plan = client.get('/api/plan', params={'budget': 3}).json()
    for s in plan['sites']:
        assert {'cell_lat', 'cell_lon', 'point'} <= set(s)
        if s['point'] is not None:
            assert s['lat'] == s['point']['lat'] and s['point']['road_ok'] in (True, False, None)
            assert abs(s['lat'] - s['cell_lat']) < 0.5 and abs(s['lon'] - s['cell_lon']) < 0.5   # stays near its cell


def test_plan_carries_a_step_by_step_simulation(client, store):
    plan = client.get('/api/plan', params={'budget': 10}).json()
    n = len(plan['sites'])
    assert sum(s['avoided'] for s in plan['sites']) == pytest.approx(plan['fires'], abs=0.01)
    assert sum(s['avoided_acres'] for s in plan['sites']) == pytest.approx(plan['acres'], rel=1e-3)
    for h in plan['helped']:
        ks = [k for k, _ in h['steps']]
        assert ks == sorted(ks) and 0 <= ks[0] and ks[-1] < n
        assert h['steps'][-1][1] == pytest.approx(h['risk'], abs=1e-4)


def test_plan_coverage_counts_real_large_fires_reached(client, store):
    small = client.get('/api/plan', params={'budget': 5}).json()['coverage']
    big = client.get('/api/plan', params={'budget': 50}).json()['coverage']
    assert small['radius_km'] == 8 and small['total'] == big['total'] == len(big['fires'])
    assert all(len(f) == 4 for f in big['fires'])                      # [lon, lat, step, acres]
    steps = [f[2] for f in big['fires']]
    assert big['reached'] == sum(1 for k in steps if k >= 0) and all(-1 <= k < 50 for k in steps)
    assert big['reached'] >= small['reached'] > 0
    assert big['acres_reached'] == pytest.approx(sum(f[3] for f in big['fires'] if f[2] >= 0), rel=1e-6)


def test_federal_station_layer(client, store):
    rows = client.get('/api/layers/federal').json()
    assert client.get('/api/meta').json()['n_federal'] == len(rows)
    for lon, lat, name, agency, kind in rows:
        assert -180 <= lon <= -60 and 15 <= lat <= 72 and name and agency and kind


def test_acres_and_fit_only_plans(client, store):
    acres = client.get('/api/plan', params={'unit': 'acres', 'budget': 100}).json()
    assert acres['acres'] == pytest.approx(store.placement['acres_scored']['model-guided on acres'][100], rel=0.01)
    fit = client.get('/api/plan', params={'budget': 100, 'fit_only': True}).json()
    assert fit['budget'] == fit['max_budget'] == len(store.placement['restricted'])


def test_plan_budget_out_of_range_is_422(client):
    assert client.get('/api/plan', params={'budget': 0}).status_code == 422
    assert client.get('/api/plan', params={'unit': 'hectares'}).status_code == 422


def test_whatif_first_plan_site_matches_plan_marginal(client):
    plan = client.get('/api/plan', params={'budget': 3}).json()
    sites = [s['site'] for s in plan['sites']]
    body = client.post('/api/whatif', json={'sites': sites}).json()
    assert body['fires'] == pytest.approx(plan['fires'])
    assert [s['avoided'] for s in body['sites']] == [s['avoided'] for s in plan['sites']]
    assert body['helped'] and all(h['risk'] < h['before'] for h in body['helped'])


def test_whatif_rejects_unknown_and_negative_sites(client):
    assert client.post('/api/whatif', json={'sites': [10_000_000]}).status_code == 422
    assert client.post('/api/whatif', json={'sites': [-1]}).status_code == 422


def test_snap_finds_a_site_or_404(client):
    plan = client.get('/api/plan', params={'budget': 1}).json()
    s = plan['sites'][0]
    hit = client.get('/api/sites/snap', params={'lat': s['lat'] + 0.01, 'lon': s['lon']}).json()
    assert hit['site'] == s['site']
    assert client.get('/api/sites/snap', params={'lat': 0, 'lon': 0}).status_code == 404


def test_areas_lists_four_types_with_help(client):
    body = client.get('/api/areas').json()
    assert [t['name'] for t in body['types']] == body['type_order'][:4]
    assert sum(t['cells'] for t in body['types']) == 2016
    assert all(t['help'] for t in body['types'])


def test_health_and_layers(client):
    health = client.get('/api/model-health').json()
    assert health['metrics']['ROC-AUC'] > 0.8
    assert sum(b['n'] for b in health['calibration']['bins']) > 400_000
    cells = client.get('/api/layers/cells').json()
    assert cells['type'] == 'FeatureCollection' and len(cells['features']) == 8025
    assert len(client.get('/api/layers/stations').json()) == 52057


def test_old_health_path_is_gone_and_healthz_stays(client):
    assert client.get('/api/health').status_code == 404
    assert client.get('/api/healthz').json()['ok'] is True


def test_heavy_endpoints_are_rate_limited_when_configured():
    from app import limits
    try:
        with TestClient(create_app(serve_frontend=False, rate_limit=3)) as c:
            codes = [c.get('/api/plan', params={'budget': 5}).status_code for _ in range(4)]
            assert codes == [200, 200, 200, 429]
            assert c.post('/api/whatif', json={'sites': []}).status_code == 429     # shared per-client budget
            assert c.get('/api/meta').status_code == 200                            # light endpoints are not
    finally:
        limits.configure(0)


def test_live_refresh_needs_admin_token_when_set(client, monkeypatch):
    monkeypatch.setenv('FFH_ADMIN_TOKEN', 'tok')
    assert client.post('/api/live/refresh').status_code == 401
    # with the token it passes the guard; live mode is off in tests, so the endpoint itself answers 503
    assert client.post('/api/live/refresh', headers={'X-Admin-Token': 'tok'}).status_code == 503
