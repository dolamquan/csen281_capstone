"""Tests for road travel-time features (src/travel_time.py). No network: OSRM is mocked with httpx.MockTransport."""
import contextlib
from urllib.parse import parse_qs, urlsplit

import httpx
import numpy as np
import pandas as pd
import pytest

from src import travel_time as tt
from src.travel_time import (MAX_SNAP_KM, OsrmTable, build_grid, feature_names, haversine_km, resolve_url,
                             route_grid, travel_features, travel_for_point)

DETOUR, KMH = 1.3, 60.0
# a small square of stations around (39.5, -119.8)
ST_LAT = np.array([39.50, 39.60, 39.40, 39.55, 39.45, 39.70])
ST_LON = np.array([-119.80, -119.70, -119.90, -119.95, -119.65, -119.80])


class FakeOsrm:
    """Answers table requests with road = straight x DETOUR at KMH; records every request."""

    def __init__(self, fail_first: int = 0, unreachable: set | None = None, snap_m: float = 50.0,
                 status: int = 200, code: str = 'Ok'):
        self.calls: list[dict] = []
        self.fail_first, self.unreachable, self.snap_m = fail_first, unreachable or set(), snap_m
        self.status, self.code = status, code

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = urlsplit(str(request.url))
        coords = [tuple(map(float, c.split(','))) for c in url.path.split('/driving/')[1].split(';')]
        q = parse_qs(url.query)
        src = [int(x) for x in q['sources'][0].split(';')]
        dst = [int(x) for x in q['destinations'][0].split(';')]
        self.calls.append({'coords': coords, 'src': src, 'dst': dst})
        if len(self.calls) <= self.fail_first:
            return httpx.Response(503, text='busy')
        if self.status != 200 or self.code != 'Ok':
            return httpx.Response(self.status, json={'code': self.code, 'message': 'nope'})
        dur, dist = [], []
        for s in src:
            lon_s, lat_s = coords[s]
            row_d, row_m = [], []
            for d in dst:
                lon_d, lat_d = coords[d]
                if (round(lat_s, 4), round(lon_s, 4)) in self.unreachable:
                    row_d.append(None), row_m.append(None)
                    continue
                km = float(haversine_km(lat_s, lon_s, lat_d, lon_d)) * DETOUR
                row_m.append(km * 1000), row_d.append(km / KMH * 3600)
            dur.append(row_d), dist.append(row_m)
        dests = [{'location': list(coords[d]), 'distance': self.snap_m} for d in dst]
        return httpx.Response(200, json={'code': 'Ok', 'durations': dur, 'distances': dist, 'destinations': dests,
                                         'sources': [{'location': list(coords[s]), 'distance': 0} for s in src]})


def client_for(fake) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(fake))


def fires(n: int = 60, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return 39.5 + rng.uniform(-0.25, 0.25, n), -119.8 + rng.uniform(-0.25, 0.25, n)


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    for v in (tt.ENV_URL, tt.ENV_MAX_COORDS, tt.ENV_MIN_INTERVAL):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(tt.time, 'sleep', lambda s: None)
    tt._cached_pairs.cache_clear()


def run(fake, tmp_path, lat, lon, **kw):
    kw.setdefault('max_coords', 20)
    kw.setdefault('min_interval', 0.0)
    return travel_features(lat, lon, ST_LAT, ST_LON, 'http://osrm.test', tmp_path, spacing_km=3.0, k=3,
                           client=client_for(fake), **kw)


def test_feature_names_default_and_prefixes():
    names = feature_names()
    assert names[:3] == ['tt_min_1', 'road_km_1', 'detour_1']
    assert {'tt_min_3_mean', 'snap_km', 'tt_offroad', 'tt_estimated'} <= set(names)
    assert all(n.startswith(('tt_', 'road_', 'detour_', 'snap_')) for n in names)
    assert 'tt_min_5_mean' in feature_names(5) and 'tt_min_5' in feature_names(5)


def test_build_grid_dedups_cells_and_keeps_every_fire_near_its_point():
    lat, lon = fires(500)
    grid = build_grid(lat, lon, 3.0)
    assert grid['n_fires'].sum() == 500 and grid['cell'].is_unique
    assert len(grid) < 500 and set(grid.columns) == {'cell', 'lat', 'lon', 'n_fires', 'spacing_km'}
    i, j, lat_c, lon_c = tt._cells(lat, lon, 3.0)
    assert set(tt._cell_id(i, j)) == set(grid['cell'])
    assert haversine_km(lat, lon, lat_c, lon_c).max() <= 3.0 * np.sqrt(2) / 2 + 0.05


def test_build_grid_cells_do_not_depend_on_the_subset():
    lat, lon = fires(200)
    full = build_grid(lat, lon, 3.0).set_index('cell')
    part = build_grid(lat[:50], lon[:50], 3.0).set_index('cell')
    assert np.allclose(full.loc[part.index, ['lat', 'lon']], part[['lat', 'lon']])


def test_build_grid_rejects_bad_input():
    with pytest.raises(ValueError):
        build_grid([39.0], [-119.0], 0.1)
    with pytest.raises(ValueError):
        build_grid([np.nan], [-119.0], 3.0)
    with pytest.raises(ValueError):
        build_grid([39.0, 40.0], [-119.0], 3.0)


def test_resolve_url_env_and_table_suffix(monkeypatch):
    assert resolve_url() == tt.PUBLIC_OSRM
    monkeypatch.setenv(tt.ENV_URL, 'http://localhost:5000/')
    assert resolve_url() == 'http://localhost:5000'
    assert resolve_url('https://x.org/table/v1/driving/') == 'https://x.org'
    with pytest.raises(ValueError):
        resolve_url('localhost:5000')


def test_public_server_defaults_are_polite():
    o = OsrmTable(tt.PUBLIC_OSRM, client=client_for(FakeOsrm()))
    assert o.max_coords == 100 and o.min_interval >= 1.0
    local = OsrmTable('http://localhost:5000', client=client_for(FakeOsrm()))
    assert local.max_coords == tt.LOCAL_MAX_COORDS and local.min_interval == 0.0


def test_table_sends_lon_lat_and_parses_matrix():
    fake = FakeOsrm()
    o = OsrmTable('http://osrm.test', client=client_for(fake), min_interval=0.0)
    t = o.table(np.array([39.5]), np.array([-119.8]), np.array([39.6]), np.array([-119.7]))
    assert fake.calls[0]['coords'][0] == (-119.8, 39.5)
    assert t['road_km'][0, 0] == pytest.approx(float(haversine_km(39.5, -119.8, 39.6, -119.7)) * DETOUR)
    assert t['snap_km'][0] == pytest.approx(0.05)


def test_travel_features_align_and_look_like_roads(tmp_path):
    lat, lon = fires(80)
    fake = FakeOsrm()
    out = run(fake, tmp_path, lat, lon)
    assert list(out.columns) == feature_names() and len(out) == 80
    assert (out.index == np.arange(80)).all()
    assert (out['tt_estimated'] == 0).all() and (out['tt_reachable'] == 3).all()
    assert (out['tt_min_1'] <= out['tt_min_2']).all() and (out['tt_min_2'] <= out['tt_min_3']).all()
    assert out['detour_1'].median() == pytest.approx(DETOUR, abs=0.25)
    d1 = haversine_km(lat[:, None], lon[:, None], ST_LAT[None], ST_LON[None]).min(axis=1)
    assert np.corrcoef(out['tt_min_1'], d1)[0, 1] > 0.8
    for c in fake.calls:                                    # every request within the table limit
        assert len(c['coords']) <= 20


def test_route_grid_caches_and_resumes(tmp_path):
    lat, lon = fires(80)
    grid = build_grid(lat, lon, 3.0)
    first = FakeOsrm()
    kw = dict(client=client_for(first), max_coords=12, min_interval=0.0, flush_every=1)
    partial = route_grid(grid, ST_LAT, ST_LON, 'http://osrm.test', 3, tmp_path, max_requests=2, **kw)
    assert len(first.calls) == 2 and (partial['status'] == 'skipped').any()
    assert list(partial['cell']) == list(grid['cell'])
    second = FakeOsrm()
    full = route_grid(grid, ST_LAT, ST_LON, 'http://osrm.test', 3, tmp_path,
                      client=client_for(second), max_coords=12, min_interval=0.0)
    assert (full['status'] == 'ok').all() and 0 < len(second.calls)
    assert sum(len(c['dst']) for c in second.calls) == (partial['status'] == 'skipped').sum()
    third = FakeOsrm()
    again = route_grid(grid, ST_LAT, ST_LON, 'http://osrm.test', 3, tmp_path, client=client_for(third))
    assert third.calls == [] and np.allclose(again['st1_min'], full['st1_min'])


def test_retries_server_errors_then_succeeds(tmp_path):
    lat, lon = fires(10)
    fake = FakeOsrm(fail_first=2)
    out = run(fake, tmp_path, lat, lon)
    assert (out['tt_estimated'] == 0).all() and len(fake.calls) >= 3


def test_server_down_raises_after_retries(tmp_path):
    def down(request):
        raise httpx.ConnectError('refused')
    with pytest.raises(tt.OsrmUnavailable):
        travel_features(*fires(5), ST_LAT, ST_LON, 'http://osrm.test', tmp_path, client=httpx.Client(
            transport=httpx.MockTransport(down)), min_interval=0.0)


def test_refused_chunk_falls_back_to_estimate(tmp_path):
    out = run(FakeOsrm(status=400, code='InvalidQuery'), tmp_path, *fires(10))
    assert (out['tt_estimated'] == 1).all() and out['tt_min_1'].notna().all()
    assert out['detour_1'].median() == pytest.approx(tt.DEFAULT_DETOUR, rel=0.01)


def test_too_big_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match='max-table-size'):
        run(FakeOsrm(status=400, code='TooBig'), tmp_path, *fires(10))


def test_unreachable_station_is_skipped_not_estimated(tmp_path):
    lat, lon = np.array([39.5, 39.51]), np.array([-119.79, -119.80])
    fake = FakeOsrm(unreachable={(39.5, -119.8)})
    out = run(fake, tmp_path, lat, lon)
    assert (out['tt_reachable'] == 2).all() and (out['tt_estimated'] == 0).all()
    assert out['tt_min_3'].isna().all() and out['tt_min_3_mean'].notna().all()


def test_far_snap_is_flagged_offroad_and_adds_time(tmp_path):
    lat, lon = fires(10)
    near = run(FakeOsrm(snap_m=50), tmp_path / 'a', lat, lon)
    far = run(FakeOsrm(snap_m=(MAX_SNAP_KM + 1) * 1000), tmp_path / 'b', lat, lon)
    assert (near['tt_offroad'] == 0).all() and (far['tt_offroad'] == 1).all()
    assert (far['tt_min_1'] > near['tt_min_1']).all() and (far['snap_km'] > MAX_SNAP_KM).all()


def test_empty_input_gives_empty_frame(tmp_path):
    out = travel_features([], [], ST_LAT, ST_LON, 'http://osrm.test', tmp_path)
    assert out.empty and list(out.columns) == feature_names()


def test_travel_for_point_uses_one_request():
    fake = FakeOsrm()
    out = travel_for_point(39.52, -119.78, ST_LAT, ST_LON, 'http://osrm.test', client=client_for(fake))
    assert len(fake.calls) == 1 and out['estimated'] is False
    assert set(feature_names()) <= set(out)
    d = float(haversine_km(39.52, -119.78, out['station_lat'], out['station_lon']))
    assert out['road_km_1'] == pytest.approx(d * DETOUR + 0.05, rel=0.02)


def test_travel_for_point_falls_back_when_unreachable(tmp_path):
    def down(request):
        raise httpx.ConnectError('refused')
    out = travel_for_point(39.52, -119.78, ST_LAT, ST_LON, 'http://osrm.test', cache_dir=tmp_path,
                           client=httpx.Client(transport=httpx.MockTransport(down)))
    assert out['estimated'] is True and out['tt_estimated'] == 1 and 'unavailable' in out['note']
    assert out['detour_1'] == pytest.approx(tt.DEFAULT_DETOUR)
    assert out['tt_min_1'] == pytest.approx(out['road_km_1'] / tt.DEFAULT_KMH * 60, abs=1e-3)


def test_fallback_uses_nearby_cached_detour(tmp_path):
    lat, lon = fires(80)
    run(FakeOsrm(), tmp_path, lat, lon)                     # fills the cache with detour 1.3 routes
    tt._cached_pairs.cache_clear()

    def down(request):
        raise httpx.ConnectError('refused')
    out = travel_for_point(39.52, -119.78, ST_LAT, ST_LON, 'http://osrm.test', cache_dir=tmp_path,
                           client=httpx.Client(transport=httpx.MockTransport(down)))
    assert out['estimated'] is True and out['detour_1'] == pytest.approx(DETOUR, abs=0.01)


def test_chunks_respect_limit_and_cover_all_rows():
    idx = np.random.default_rng(1).integers(0, 50, size=(40, 3))
    chunks = list(tt._chunks(idx, 15))
    assert chunks[0][0] == 0 and chunks[-1][1] == 40
    assert all(b == c for (_, b), (c, _) in zip(chunks, chunks[1:]))
    for a, b in chunks:
        assert (b - a) + len(np.unique(idx[a:b])) <= 15 or b - a == 1


def test_cache_key_changes_with_stations():
    assert tt._station_key(ST_LAT, ST_LON) != tt._station_key(ST_LAT[:-1], ST_LON[:-1])


# ------------------------------------------------------------------------------------------- per-state local build

def test_cache_folder_includes_the_source_so_public_and_local_never_mix(tmp_path):
    lat, lon = fires(20)
    grid = build_grid(lat, lon, 3.0)
    route_grid(grid, ST_LAT, ST_LON, 'http://osrm.test', 3, tmp_path, client=client_for(FakeOsrm()), min_interval=0)
    route_grid(grid, ST_LAT, ST_LON, 'http://osrm.test', 3, tmp_path, client=client_for(FakeOsrm()), min_interval=0,
               source='osrm-nevada')
    names = sorted(p.name for p in tmp_path.glob('grid_*'))
    assert len(names) == 2 and names[0].endswith('_local') and names[1].endswith('_osrm-nevada')
    assert tt.source_tag(tt.PUBLIC_OSRM) == 'public' and tt.source_tag('http://localhost:5000') == 'local'


def test_table_returns_source_snap():
    o = OsrmTable('http://osrm.test', client=client_for(FakeOsrm()), min_interval=0.0)
    t = o.table(np.array([39.5, 39.6]), np.array([-119.8, -119.7]), np.array([39.6]), np.array([-119.7]))
    assert t['src_snap_km'].shape == (2,) and (t['src_snap_km'] == 0).all()


def _state_inputs(tmp_path, n=40):
    lat, lon = fires(n)
    grid = build_grid(lat, lon, 3.0)
    routes = route_grid(grid, ST_LAT, ST_LON, 'http://osrm.test', 3, tmp_path, client=client_for(FakeOsrm()),
                        min_interval=0.0, max_coords=20)
    return lat, lon, routes


def test_state_features_matches_travel_features_when_every_station_is_inside(tmp_path):
    lat, lon, routes = _state_inputs(tmp_path)
    snaps = pd.Series(0.01, index=np.arange(len(ST_LAT)))
    out = tt.state_features(lat, lon, ST_LAT, ST_LON, [routes], [snaps])
    ref = tt._features_from_routes(lat, lon, ST_LAT, ST_LON, routes, 3.0, 3)
    assert (out['tt_border_est'] == 0).all()
    assert np.allclose(out[feature_names()].to_numpy(float), ref.to_numpy(float), equal_nan=True)


def test_station_outside_the_extract_is_estimated_and_flagged(tmp_path):
    lat, lon, routes = _state_inputs(tmp_path)
    outside = int(routes['st1_id'].iloc[0])
    snaps = pd.Series(0.01, index=np.arange(len(ST_LAT)))
    snaps[outside] = 40.0                                   # snapped 40 km: not in this extract
    out = tt.state_features(lat, lon, ST_LAT, ST_LON, [routes], [snaps])
    assert (out['tt_border_est'] > 0).any() and out['tt_min_1'].notna().all()
    flagged = out['tt_border_est'] > 0
    assert (out.loc[flagged, 'tt_reachable'] == 3 - out.loc[flagged, 'tt_border_est']).all()
    all_out = tt.state_features(lat, lon, ST_LAT, ST_LON, [routes], [pd.Series(dtype=float)])
    assert (all_out['tt_estimated'] == 1).all() and (all_out['tt_border_est'] == 3).all()
    assert (all_out['tt_reachable'] == 0).all() and all_out['tt_min_1'].notna().all()


def test_each_point_uses_the_extract_it_snaps_closest_in(tmp_path):
    lat, lon, near = _state_inputs(tmp_path / 'a')
    _, _, far = _state_inputs(tmp_path / 'b')
    far = far.assign(snap_km=30.0, st1_min=far['st1_min'] * 5)
    snaps = pd.Series(0.01, index=np.arange(len(ST_LAT)))
    picked = tt.state_features(lat, lon, ST_LAT, ST_LON, [far, near], [snaps, snaps])
    ref = tt.state_features(lat, lon, ST_LAT, ST_LON, [near], [snaps])
    assert np.allclose(picked['tt_min_1'], ref['tt_min_1'])


class FakeBackend:
    def __init__(self, fail: set = frozenset()):
        self.fail, self.prepared, self.cleaned = fail, [], []

    def prepare(self, unit):
        self.prepared.append(unit)
        if tt._slug(unit) in self.fail:
            raise tt.OsrmBuildError(f'extract out of memory (exit 137) for {unit}')
        return {'seconds': {'extract': 1.0}, 'peak_mem_gb': 0.5}

    @contextlib.contextmanager
    def serve(self, unit):
        yield 'http://osrm.test'

    def cleanup(self, unit):
        self.cleaned.append(unit)


def _fire_table():
    lat, lon = fires(60)
    return pd.DataFrame({'LATITUDE': lat, 'LONGITUDE': lon, 'STATE': ['NV'] * 40 + ['DE'] * 20},
                        index=np.arange(100, 160))


def test_build_states_records_progress_resumes_and_survives_a_failed_state(tmp_path):
    table, backend = _fire_table(), FakeBackend(fail={'delaware'})
    progress = tt.build_states(table, ST_LAT, ST_LON, ['DE', 'NV'], backend, tmp_path,
                               client=client_for(FakeOsrm()))
    assert progress['states']['NV']['status'] == 'done' and progress['states']['DE']['status'] == 'failed'
    assert 'exit 137' in progress['states']['DE']['error']
    assert set(backend.cleaned) == {tt._US + 'nevada', tt._US + 'delaware'}     # files deleted either way
    nv = pd.read_parquet(tt.state_path(tmp_path, 'hifld', 3.0, 3, 'NV'))
    assert sorted(nv['row']) == list(range(100, 140)) and nv['tt_estimated'].eq(0).all()
    assert tt.load_progress(tmp_path / tt.PROGRESS_FILE)['states']['NV']['fires'] == 40

    again = FakeBackend()
    tt.build_states(table, ST_LAT, ST_LON, ['DE', 'NV'], again, tmp_path, client=client_for(FakeOsrm()))
    assert again.prepared == [tt._US + 'delaware']          # NV skipped, failed DE retried


def test_assemble_states_partial_then_filled(tmp_path):
    table = _fire_table()
    tt.build_states(table, ST_LAT, ST_LON, ['NV'], FakeBackend(), tmp_path, client=client_for(FakeOsrm()))
    out, part = tt.assemble_states(table, ST_LAT, ST_LON, tmp_path)
    assert out.name.endswith('_partial.parquet') and len(part) == 40
    out, full = tt.assemble_states(table, ST_LAT, ST_LON, tmp_path, fill_estimated=True)
    assert out.name == 'fire_travel_hifld_s3_k3.parquet' and list(full['row']) == list(table.index)
    filled = full['row'] >= 140
    assert full.loc[filled, 'tt_estimated'].eq(1).all() and full.loc[~filled, 'tt_estimated'].eq(0).all()
    assert full['tt_min_1'].notna().all()


def test_order_states_puts_many_fires_per_byte_first():
    sizes = {tt._US + 'nevada': 100, tt._US + 'delaware': 100, tt._US + 'texas': 10_000}
    assert tt.order_states({'DE': 10, 'NV': 500, 'TX': 2000, 'ZZ': 5}, sizes) == ['NV', 'TX', 'DE', 'ZZ']
    assert tt.STATE_EXTRACTS['CA'] == [tt._US + 'california/norcal', tt._US + 'california/socal']


def test_mem_watch_parses_docker_stats():
    assert tt._MemWatch.parse_gb('1.5GiB / 7.47GiB') == pytest.approx(1.5 * 2 ** 30 / 1e9)
    assert tt._MemWatch.parse_gb('512MiB / 7GiB') == pytest.approx(0.537, abs=0.001)
    assert tt._MemWatch.parse_gb('') == 0.0


POLY = """box
1
   -120.0   39.0
   -119.0   39.0
   -119.0   40.0
   -120.0   40.0
END
!hole
   -119.6   39.4
   -119.4   39.4
   -119.4   39.6
   -119.6   39.6
END
END
"""


def test_parse_poly_and_in_poly_handle_holes():
    rings = tt.parse_poly(POLY)
    assert len(rings) == 2 and rings[0].shape == (4, 2)
    got = tt.in_poly([39.2, 39.5, 41.0], [-119.8, -119.5, -119.5], rings)
    assert got.tolist() == [True, False, False]


def test_station_inside_the_boundary_is_trusted_even_off_road(tmp_path):
    lat, lon, routes = _state_inputs(tmp_path)
    snaps = pd.Series(5.0, index=np.arange(len(ST_LAT)))      # 5 km off road but inside the boundary
    box = [np.array([[-121, 38], [-118, 38], [-118, 41], [-121, 41]], dtype=float)]
    trusted = tt.state_features(lat, lon, ST_LAT, ST_LON, [routes], [snaps], unit_rings=[box])
    assert (trusted['tt_border_est'] == 0).all()
    far_box = [np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)]
    out = tt.state_features(lat, lon, ST_LAT, ST_LON, [routes], [snaps], unit_rings=[far_box])
    assert (out['tt_border_est'] == 3).all()                 # 5 km off road and outside the extract
    near_road = tt.state_features(lat, lon, ST_LAT, ST_LON, [routes], [snaps * 0], unit_rings=[far_box])
    assert (near_road['tt_border_est'] == 0).all()           # outside, but on a road the extract kept


def test_check_disk_refuses_an_extract_that_would_leave_under_the_minimum(tmp_path):
    gb = 10 ** 9
    assert tt.check_disk(tmp_path, int(0.5 * gb), 10, free_bytes=25 * gb) == pytest.approx(20.0)
    with pytest.raises(tt.OsrmBuildError, match='disk'):
        tt.check_disk(tmp_path, int(1.0 * gb), 10, free_bytes=19 * gb)       # 19 - 10 = 9 GB left
    with pytest.raises(tt.OsrmBuildError, match='unknown size'):
        tt.check_disk(tmp_path, None, 10, free_bytes=100 * gb)
