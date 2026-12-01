"""Regions, scenario schemas, the region-scoped plan engine and the region/scenario routes.

Most tests use a small synthetic store (fake model: risk rises with distance to help) and synthetic boundaries, so
they run without the prepared data. The last tests use the real app/data and skip until it exists.
"""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.build_regions import rings_to_geometry
from app.regions import (MAX_VERTICES, RegionCatalog, area_km2, boundary_km, contains, polygons_of, simplify,
                         validate_geometry, within_buffer)
from app.routes_regions import ScenarioDB, build_router
from app.scenarios import PlanEngine, ScenarioSpec
from src.clustering import grid_index
from src.features import station_features

ROOT = Path(__file__).resolve().parents[1]
SQUARE = {'type': 'Polygon', 'coordinates': [[[-120, 38], [-119, 38], [-119, 39], [-120, 39], [-120, 38]]]}


def box(w: float, s: float, e: float, n: float) -> list:
    return [[w, s], [e, s], [e, n], [w, n], [w, s]]


# ---------------------------------------------------------------- geometry
def test_validate_geometry_accepts_a_square_and_closes_open_rings():
    open_ring = {'type': 'Polygon', 'coordinates': [[[-120, 38], [-119, 38], [-119, 39], [-120, 39]]]}
    clean = validate_geometry(open_ring)
    assert clean['coordinates'][0][0] == clean['coordinates'][0][-1]
    assert 9000 < area_km2(polygons_of(clean)) < 10000          # 1 x 1 degree near 38.5 N


@pytest.mark.parametrize('geometry, message', [
    ({'type': 'Point', 'coordinates': [0, 0]}, 'Polygon'),
    ({'type': 'Polygon', 'coordinates': [box(-120, 38, -119, 39)[:2]]}, 'at least 3'),
    ({'type': 'Polygon', 'coordinates': [[[-120, 38], [-119, 39], [-119, 38], [-120, 39], [-120, 38]]]}, 'cross'),
    ({'type': 'Polygon', 'coordinates': [box(-125, 25, -65, 49)]}, 'area'),
    ({'type': 'Polygon', 'coordinates': [[[-200, 38], [-119, 38], [-119, 39], [-200, 38]]]}, 'within'),
    ({'type': 'Polygon', 'coordinates': [[['a', 38], [-119, 38], [-119, 39], ['a', 38]]]}, 'invalid'),
])
def test_validate_geometry_rejects_bad_shapes(geometry, message):
    with pytest.raises(ValueError, match=message):
        validate_geometry(geometry)


def test_validate_geometry_caps_vertices():
    t = np.linspace(0, 2 * np.pi, MAX_VERTICES + 10)
    ring = np.column_stack([-120 + 0.5 * np.cos(t), 38 + 0.5 * np.sin(t)]).tolist()
    with pytest.raises(ValueError, match='limit'):
        validate_geometry({'type': 'Polygon', 'coordinates': [ring]})


def test_contains_respects_holes_and_multipolygons():
    geom = {'type': 'MultiPolygon', 'coordinates': [[box(-120, 38, -119, 39), box(-119.7, 38.3, -119.3, 38.7)],
                                                    [box(-110, 40, -109, 41)]]}
    polys = polygons_of(geom)
    lat = np.array([38.1, 38.5, 40.5, 45.0])
    lon = np.array([-119.9, -119.5, -109.5, -100.0])
    assert contains(polys, lat, lon).tolist() == [True, False, True, False]


def test_boundary_distance_and_buffer():
    polys = polygons_of(SQUARE)
    km = boundary_km(polys, np.array([37.5]), np.array([-119.5]))
    assert km[0] == pytest.approx(55.3, abs=0.5)                   # half a degree of latitude south
    mask = within_buffer(polys, np.array([38.5, 37.8, 37.0]), np.array([-119.5, -119.5, -119.5]), 50)
    assert mask.tolist() == [True, True, False]


def test_simplify_keeps_closed_rings():
    t = np.linspace(0, 2 * np.pi, 400)
    ring = np.column_stack([-120 + 0.5 * np.cos(t), 38 + 0.5 * np.sin(t)])
    ring[-1] = ring[0]
    out = simplify({'type': 'Polygon', 'coordinates': [ring.tolist()]}, tol_deg=0.05)
    coords = out['coordinates'][0]
    assert 4 <= len(coords) < 400 and coords[0] == coords[-1]


def test_rings_to_geometry_groups_holes_and_orients_for_geojson():
    outer = box(0, 0, 10, 10)[::-1]               # shapefile outer rings are clockwise
    hole = box(2, 2, 4, 4)                         # holes counter-clockwise
    other = box(20, 0, 30, 10)[::-1]
    geom = rings_to_geometry([outer, hole, other])
    assert geom['type'] == 'MultiPolygon' and len(geom['coordinates'][0]) == 2
    assert area_km2(polygons_of(geom)) > 0


# ---------------------------------------------------------------- schemas
@pytest.mark.parametrize('region', [{'kind': 'state', 'id': 'California'}, {'kind': 'county', 'id': '6037'},
                                    {'kind': 'polygon'}, {'kind': 'city', 'id': 'SF'}])
def test_region_spec_validation(region):
    with pytest.raises(ValidationError):
        ScenarioSpec(region=region)


@pytest.mark.parametrize('extra', [{'budget': 0}, {'budget': 51}, {'unit': 'homes'}, {'stations_removed': [-1]},
                                   {'stations_added': [{'lat': 95, 'lon': 0}]}])
def test_scenario_spec_rejects_bad_values(extra):
    with pytest.raises(ValidationError):
        ScenarioSpec(region={'kind': 'state', 'id': 'ca'}, **extra)


def test_scenario_spec_normalises():
    spec = ScenarioSpec(region={'kind': 'state', 'id': 'ca'}, stations_removed=[3, 1, 3])
    assert spec.region.id == 'CA' and spec.stations_removed == [1, 3] and spec.budget == 10


# ---------------------------------------------------------------- synthetic store and boundaries
def fake_predict(frame: pd.DataFrame) -> np.ndarray:
    """Risk rises with distance to the nearest station and falls with stations within 25 km."""
    z = 1.2 * frame['LOG2_D1'].to_numpy(float) - 0.3 * frame['LOG1P_STATIONS_25KM'].to_numpy(float) - 6
    return 1 / (1 + np.exp(-z))


def make_store() -> SimpleNamespace:
    rng = np.random.default_rng(0)
    n = 1500
    lat, lon = rng.uniform(38.02, 38.98, n), rng.uniform(-119.98, -119.02, n)
    stations = [[-119.9, 38.1], [-119.85, 38.15], [-118.0, 38.5], [-115.0, 38.5], [-114.0, 38.5]]
    feats = station_features(lat, lon, pd.DataFrame({'lat': [s[1] for s in stations],
                                                      'lon': [s[0] for s in stations]}))
    cy, cx = grid_index(lat, lon, 25)
    fires = pd.DataFrame({'FIRE_YEAR': rng.integers(2019, 2025, n), 'STATE': pd.Categorical(['ZZ'] * n),
                          'LATITUDE': lat, 'LONGITUDE': lon, 'CY': cy, 'CX': cx,
                          'FIRE_SIZE': rng.choice([1.0, 150.0, 900.0], n, p=[0.9, 0.07, 0.03])})
    fires['LARGE'] = (fires['FIRE_SIZE'] >= 100).astype('int8')
    fires = pd.concat([fires, feats.rename(columns={'STATIONS_25KM': 'STATIONS_25KM'})], axis=1)
    fires['LOG2_D1'] = np.log2(fires['D1_KM'] + 1)
    fires['LOG2_D2'] = np.log2(fires['D2_KM'] + 1)
    fires['LOG2_D3'] = np.log2(fires['D3_KM'] + 1)
    fires['LOG1P_STATIONS_25KM'] = np.log1p(fires['STATIONS_25KM'])
    fires['P'] = fake_predict(fires)
    placement = {'candidates': [{'la': 38.8, 'lo': -119.2}, {'la': 38.5, 'lo': -119.5}, {'la': 45.0, 'lo': -100.0}],
                 'site_names': ['North-east', 'Middle', 'Far away']}
    return SimpleNamespace(fires=fires, stations=stations, federal=[], placement=placement, predict=fake_predict,
                           meta_model={'version': 'test', 'train_years': [1992, 2016], 'stations': 'hifld'})


@pytest.fixture(scope='module')
def regions_dir(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp('regions')
    state = {'type': 'Feature', 'id': 'ZZ', 'geometry': SQUARE, 'properties': {'code': 'ZZ', 'name': 'Zedland',
                                                                                 'fips': '99'}}
    county = {'type': 'Feature', 'id': '99001', 'geometry': {'type': 'Polygon',
                                                             'coordinates': [box(-120, 38, -119.5, 38.5)]},
              'properties': {'fips': '99001', 'name': 'South-west County', 'state': 'ZZ', 'state_fips': '99'}}
    (folder / 'states.geojson').write_text(json.dumps({'type': 'FeatureCollection', 'features': [state]}))
    (folder / 'counties.geojson').write_text(json.dumps({'type': 'FeatureCollection', 'features': [county]}))
    return folder


@pytest.fixture(scope='module')
def engine(regions_dir) -> PlanEngine:
    return PlanEngine(make_store(), RegionCatalog(regions_dir))


# ---------------------------------------------------------------- engine
def test_state_plan_uses_sites_inside_the_region(engine):
    r = engine.evaluate(ScenarioSpec(region={'kind': 'state', 'id': 'ZZ'}, budget=5))
    assert r.region.n_fires == 1500 and r.region.years == '2019-2024'
    assert {s.label for s in r.plan.sites} <= {'North-east', 'Middle'}
    assert r.plan.sites[0].avoided >= r.plan.sites[-1].avoided > 0
    assert r.plan.curve[0] == 0 and r.plan.curve == sorted(r.plan.curve)
    assert r.plan.avoided_total == pytest.approx(sum(s.avoided for s in r.plan.sites), abs=1e-3)
    assert r.baseline == r.edited
    assert r.baseline.large_per_year == pytest.approx(engine.store.fires['P'].sum() / 6, rel=1e-3)
    assert {s.id for s in r.stations} == {0, 1}                     # the third station is > 50 km away


def test_station_edits_change_risk_both_ways(engine):
    base = engine.evaluate(ScenarioSpec(region={'kind': 'state', 'id': 'ZZ'}))
    added = engine.evaluate(ScenarioSpec(region={'kind': 'state', 'id': 'ZZ'},
                                         stations_added=[{'lat': 38.8, 'lon': -119.2, 'label': 'New'}]))
    removed = engine.evaluate(ScenarioSpec(region={'kind': 'state', 'id': 'ZZ'}, stations_removed=[0, 1]))
    assert added.edited.large_per_year < base.baseline.large_per_year
    assert added.edited.median_km_to_help < base.baseline.median_km_to_help
    assert removed.edited.large_per_year > base.baseline.large_per_year
    assert added.stations[-1].source == 'user' and added.stations[-1].id is None
    assert all(s.id not in (0, 1) for s in removed.stations)
    assert added.plan.avoided_total < base.plan.avoided_total          # less left to gain near the new station


def test_user_candidates_and_acres(engine):
    spec = ScenarioSpec(region={'kind': 'state', 'id': 'ZZ'}, unit='acres', budget=2,
                        candidates=[{'lat': 38.1, 'lon': -119.9, 'label': 'Next to a station'},
                                    {'lat': 38.9, 'lon': -119.1, 'label': 'Our land'}])
    r = engine.evaluate(spec)
    assert r.plan.sites[0].label == 'Our land' and r.plan.sites[0].source == 'candidate'
    assert r.plan.curve[-1] == pytest.approx(r.plan.avoided_acres_total, abs=0.2)
    assert r.plan.sites[0].km_today > 50


def test_candidate_outside_region_is_rejected(engine):
    spec = ScenarioSpec(region={'kind': 'county', 'id': '99001'}, candidates=[{'lat': 38.9, 'lon': -119.1}])
    with pytest.raises(ValueError, match='outside'):
        engine.evaluate(spec)


def test_county_and_polygon_regions(engine):
    county = engine.evaluate(ScenarioSpec(region={'kind': 'county', 'id': '99001'}, budget=3))
    assert 0 < county.region.n_fires < 1500
    assert all(s.source == 'site' for s in county.plan.sites)       # no Part 7 site: cell centres are used
    poly = engine.evaluate(ScenarioSpec(region={'kind': 'polygon', 'geometry': {
        'type': 'Polygon', 'coordinates': [box(-119.5, 38.5, -119.0, 39.0)]}}, budget=1))
    assert poly.region.name == 'Drawn area' and poly.plan.sites[0].label == 'North-east'


def test_unknown_region_and_station(engine):
    with pytest.raises(KeyError):
        engine.evaluate(ScenarioSpec(region={'kind': 'state', 'id': 'QQ'}))
    with pytest.raises(ValueError, match='station'):
        engine.evaluate(ScenarioSpec(region={'kind': 'state', 'id': 'ZZ'}, stations_removed=[99]))


# ---------------------------------------------------------------- persistence
def test_scenario_db_round_trip(tmp_path):
    db = ScenarioDB(tmp_path / 's.sqlite')
    spec = ScenarioSpec(name='Plan A', region={'kind': 'state', 'id': 'ZZ'})
    row = db.create(spec)
    assert row['name'] == 'Plan A' and row['region']['id'] == 'ZZ'
    assert db.list()[0]['id'] == row['id']
    updated = db.update(row['id'], spec.model_copy(update={'name': 'Plan B', 'budget': 20}))
    assert updated['name'] == 'Plan B' and updated['budget'] == 20 and updated['updated_ms'] >= row['updated_ms']
    assert db.delete(row['id']) and db.get(row['id']) is None and not db.delete(row['id'])
    assert db.update(12345, spec) is None


# ---------------------------------------------------------------- routes
@pytest.fixture(scope='module')
def client(regions_dir, tmp_path_factory):
    store = make_store()
    app = FastAPI()
    app.include_router(build_router(lambda: store, db_path=tmp_path_factory.mktemp('db') / 's.sqlite',
                                    regions_dir=regions_dir))
    with TestClient(app) as c:
        yield c


def test_region_routes(client):
    assert client.get('/api/regions/states').json() == [{'code': 'ZZ', 'name': 'Zedland', 'n_fires': 1500,
                                                         'n_stations': 2}]
    assert client.get('/api/regions/counties', params={'state': 'zz'}).json()[0]['fips'] == '99001'
    shape = client.get('/api/regions/shape', params={'kind': 'county', 'id': '99001'}).json()
    assert shape['type'] == 'Feature' and shape['geometry']['type'] == 'Polygon'
    assert client.get('/api/regions/shape', params={'kind': 'state', 'id': 'QQ'}).status_code == 404
    stations = client.get('/api/regions/stations', params={'kind': 'state', 'id': 'ZZ'}).json()
    assert {s['id'] for s in stations} == {0, 1} and stations[0]['source'] == 'hifld'


def test_scenario_routes(client):
    spec = {'name': 'Test', 'region': {'kind': 'state', 'id': 'ZZ'}, 'stations_added': [], 'stations_removed': [],
            'candidates': None, 'budget': 3, 'unit': 'fires'}
    result = client.post('/api/scenarios/evaluate', json=spec).json()
    assert set(result) == {'spec', 'region', 'stations', 'baseline', 'edited', 'plan', 'model', 'generated_ms'}
    assert result['model']['version'] == 'test'
    saved = client.post('/api/scenarios', json=spec).json()
    sid = saved['id']
    assert client.get('/api/scenarios').json()[0] == {'id': sid, 'name': 'Test', 'region': saved['region'],
                                                      'updated_ms': saved['updated_ms']}
    assert client.put(f'/api/scenarios/{sid}', json={**spec, 'name': 'Renamed'}).json()['name'] == 'Renamed'
    again = client.get(f'/api/scenarios/{sid}/evaluate').json()
    assert again['plan']['avoided_total'] == result['plan']['avoided_total']
    assert client.delete(f'/api/scenarios/{sid}').status_code == 200
    assert client.get(f'/api/scenarios/{sid}').status_code == 404


def test_scenario_route_errors(client):
    base = {'region': {'kind': 'state', 'id': 'ZZ'}}
    assert client.post('/api/scenarios/evaluate', json={**base, 'budget': 99}).status_code == 422
    assert client.post('/api/scenarios/evaluate', json={'region': {'kind': 'state', 'id': 'QQ'}}).status_code == 404
    assert client.post('/api/scenarios/evaluate', json={**base, 'stations_removed': [99]}).status_code == 422
    assert client.put('/api/scenarios/999', json=base).status_code == 404


# ---------------------------------------------------------------- real data
REAL = (ROOT / 'app' / 'data' / 'fires.parquet').is_file() and (ROOT / 'app' / 'data' / 'regions' /
                                                                 'states.geojson').is_file()


@pytest.mark.skipif(not REAL, reason='run `python -m app.prepare` and `python -m app.build_regions` first')
def test_real_state_plan_is_fast_and_consistent():
    from app.server import get_store
    store = get_store()
    eng = PlanEngine(store, RegionCatalog(ROOT / 'app' / 'data' / 'regions'))
    t0 = time.perf_counter()
    r = eng.evaluate(ScenarioSpec(region={'kind': 'state', 'id': 'CA'}, budget=25))
    assert time.perf_counter() - t0 < 60
    ca = store.fires[store.fires['STATE'].astype(str) == 'CA']
    assert r.region.n_fires == len(ca)
    assert r.baseline.large_per_year == pytest.approx(ca['P'].sum() / 6, rel=1e-3)
    assert len(r.plan.sites) == 25 and r.plan.avoided_total > 0
    t0 = time.perf_counter()
    eng.evaluate(ScenarioSpec(region={'kind': 'state', 'id': 'CA'}, budget=10, unit='acres'))
    assert time.perf_counter() - t0 < 5                              # cached curves
