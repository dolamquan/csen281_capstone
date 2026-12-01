"""Tests for terrain / fuel / WUI features (src/terrain.py). No network: LANDFIRE is mocked with httpx.MockTransport,
tiles and the WUI layer are small synthetic files in tmp_path (the tile core is shrunk to 32 px)."""
import math

import httpx
import numpy as np
import pandas as pd
import pytest

rasterio = pytest.importorskip('rasterio')
from rasterio.io import MemoryFile  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

from src import terrain as t  # noqa: E402

LAT, LON = 39.53, -119.85            # Reno, CONUS


@pytest.fixture(autouse=True)
def small_tiles(monkeypatch):
    monkeypatch.setattr(t, 'CORE', 32)
    monkeypatch.setattr(t, 'HALO', 6)
    monkeypatch.setattr(t.time, 'sleep', lambda s: None)


def tiff_bytes(arr: np.ndarray, bounds=(0, 0, 1, 1)) -> bytes:
    arr = np.atleast_3d(arr) if arr.ndim == 2 else arr
    arr = arr[None] if arr.ndim == 2 else arr
    if arr.ndim == 3 and arr.shape[-1] == 1 and arr.shape[0] != 1:
        arr = np.moveaxis(arr, -1, 0)
    count, h, w = arr.shape
    with MemoryFile() as mem:
        with mem.open(driver='GTiff', width=w, height=h, count=count, dtype=arr.dtype, crs='EPSG:5070',
                      transform=from_origin(bounds[0], bounds[3], t.RES, t.RES)) as dst:
            dst.write(arr)
        return mem.read()


def write_tile(cache, layer, vintage, region, ti, tj, arr: np.ndarray) -> None:
    dest = t.tile_path(cache, layer, vintage, region, ti, tj)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arr = arr[None] if arr.ndim == 2 else arr
    x0, y0, x1, y1 = t.tile_bounds(ti, tj)
    with rasterio.open(dest, 'w', driver='GTiff', width=arr.shape[2], height=arr.shape[1], count=arr.shape[0],
                       dtype=arr.dtype, crs='EPSG:5070', transform=from_origin(x0, y1, t.RES, t.RES),
                       nodata=t.NODATA) as dst:
        dst.write(arr)


def size() -> int:
    return t.CORE + 2 * t.HALO


# ------------------------------------------------------------------------------------------------ pure helpers
def test_feature_names_unique_and_prefixed():
    names = t.feature_names()
    assert len(names) == len(set(names))
    assert all(n.split('_')[0] in ('terr', 'fuel', 'wui') for n in names)
    assert {'terr_slope_deg', 'terr_northness', 'fuel_grass', 'wui_interface', 'wui_huden'} <= set(names)


def test_fuel_vintage_is_newest_strictly_before_fire_year():
    got = t.fuel_vintage([1992, 2016, 2017, 2022, 2023, 2024, 2026, np.nan])
    assert got.tolist() == [2016, 2016, 2016, 2016, 2016, 2023, 2024, 2024]


def test_wui_decade_is_census_at_or_before_year():
    assert t.wui_decade([1985, 1992, 2000, 2009, 2010, 2024, np.nan]).tolist() == [1990, 1990, 2000, 2000, 2010,
                                                                                    2020, 2020]


def test_region_of_picks_conus_ak_hi_pr_and_outside():
    lat = np.array([39.5, 61.2, 19.6, 18.25, 10.0, np.nan])
    lon = np.array([-119.8, -149.9, -155.5, -66.5, 0.0, -100.0])
    names = [t.REGIONS[k].name if k >= 0 else None for k in t.region_of(lat, lon)]
    assert names == ['CONUS', 'AK', 'HI', None, None, None]                  # Puerto Rico is not sampled


def test_tile_index_round_trips_to_pixel_inside_core():
    x = np.array([10.0, -5.0, 32 * 90 * 3 + 45.0])
    y = np.array([10.0, -5.0, 89.0])
    ti, tj, col, row = t.tile_index(x, y)
    assert ti.tolist() == [0, -1, 3] and tj.tolist() == [0, -1, 0]
    x0, _, _, y1 = (np.array(v) for v in zip(*[t.tile_bounds(a, b) for a, b in zip(ti, tj)]))
    assert np.all(x0 + col * t.RES <= x) and np.all(x < x0 + (col + 1) * t.RES)
    assert np.all(y1 - (row + 1) * t.RES <= y) and np.all(y < y1 - row * t.RES)
    assert np.all((col >= t.HALO) & (col < t.HALO + t.CORE))


def plane(dx: float, dy: float, w: int = 11) -> np.ndarray:
    """(1, w, w) elevation rising dx m per pixel to the east and dy m per pixel to the north."""
    r, c = np.mgrid[0:w, 0:w]
    return (1000 + dx * c - dy * r).astype(float)[None]


def test_slope_and_aspect_of_planes():
    east_up = t.terrain_from_patches(plane(9.0, 0.0), np.zeros(1))           # faces (drains) west
    assert east_up['terr_slope_deg'][0] == pytest.approx(math.degrees(math.atan(0.1)))
    assert east_up['terr_eastness'][0] == pytest.approx(-1.0)
    assert east_up['terr_northness'][0] == pytest.approx(0.0, abs=1e-9)
    north_up = t.terrain_from_patches(plane(0.0, 9.0), np.zeros(1))          # faces south
    assert north_up['terr_northness'][0] == pytest.approx(-1.0)
    assert north_up['terr_tpi_m'][0] == pytest.approx(0.0)
    assert north_up['terr_rugged_m'][0] > 0


def test_aspect_corrected_for_grid_convergence():
    # true north lies 90 deg clockwise of grid north (grid east), so a slope draining to grid west drains true south
    got = t.terrain_from_patches(plane(9.0, 0.0), np.array([math.pi / 2]))
    assert got['terr_northness'][0] == pytest.approx(-1.0)
    assert got['terr_eastness'][0] == pytest.approx(0.0, abs=1e-9)


def test_flat_ground_has_zero_aspect_and_nan_centre_is_nan():
    flat = t.terrain_from_patches(plane(0.0, 0.0), np.zeros(1))
    assert flat['terr_slope_deg'][0] == 0 and flat['terr_northness'][0] == 0 and flat['terr_eastness'][0] == 0
    hole = plane(9.0, 0.0)
    hole[0, 5, 5] = np.nan
    assert all(np.isnan(v[0]) for v in t.terrain_from_patches(hole, np.zeros(1)).values())


def test_fuel_families_and_burnable_share():
    codes = np.full((3, 11, 11), 101, dtype=np.int16)        # grass everywhere
    codes[1, :, :] = 91                                       # urban everywhere
    codes[1, 5, 5] = 165                                      # ... but a timber-understory centre
    codes[2, 5, 5] = t.NODATA                                 # unknown centre
    got = t.fuel_from_patches(codes)
    assert got['fuel_grass'].tolist()[0] == 1 and got['fuel_burnable_1km'][0] == 1
    assert got['fuel_timber_understory'][1] == 1 and got['fuel_grass'][1] == 0
    assert got['fuel_burnable_1km'][1] == pytest.approx(1 / 121)
    assert np.isnan(got['fuel_grass'][2]) and np.isnan(got['fuel_burnable_1km'][2])
    assert sum(got[f'fuel_{f}'][0] for f in t.FAMILIES) == 1


def test_wui_values_pick_the_decade_band():
    bands = np.zeros((8, 3, 3), dtype=np.float32)
    bands[0], bands[3] = 0, 2                 # flag 1990 = non-WUI, 2020 = interface
    bands[4], bands[7] = 5.0, 300.0           # housing density 1990 / 2020
    bands[:, 2, 2] = t.NODATA
    got = t.wui_values(bands, np.array([1, 1, 2]), np.array([1, 1, 2]), np.array([1990, 2020, 2020]))
    assert got['wui_interface'].tolist()[:2] == [0, 1] and got['wui_intermix'].tolist()[:2] == [0, 0]
    assert got['wui_huden'].tolist()[:2] == [5.0, 300.0]
    assert np.isnan(got['wui_interface'][2]) and np.isnan(got['wui_huden'][2])


# ------------------------------------------------------------------------------------------ tiles end to end
def synthetic_cache(tmp_path, lat=LAT, lon=LON):
    loc = t._locate(np.array([lat]), np.array([lon]))
    ti, tj = int(loc['ti'][0]), int(loc['tj'][0])
    n = size()
    r, c = np.mgrid[0:n, 0:n]
    write_tile(tmp_path, 'elev', None, 'CONUS', ti, tj, (1500 + 9 * c).astype(np.int16))
    write_tile(tmp_path, 'fbfm40', 2016, 'CONUS', ti, tj, np.full((n, n), 102, np.int16))
    write_tile(tmp_path, 'fbfm40', 2023, 'CONUS', ti, tj, np.full((n, n), 145, np.int16))
    write_tile(tmp_path, 'cc', 2016, 'CONUS', ti, tj, np.full((n, n), 15, np.int16))
    write_tile(tmp_path, 'cc', 2023, 'CONUS', ti, tj, np.full((n, n), 45, np.int16))
    wui = np.zeros((8, n, n), np.float32)
    wui[3], wui[7] = 1, 42.0                   # 2020: intermix, 42 houses / km2
    write_tile(tmp_path, 'wui', None, 'CONUS', ti, tj, wui)
    return ti, tj


def test_terrain_features_aligned_with_vintages_and_outside_rows(tmp_path):
    synthetic_cache(tmp_path)
    lats = [LAT, LAT + 0.001, 10.0, LAT]
    lons = [LON, LON, 0.0, LON]
    out = t.terrain_features(lats, lons, [2005, 2024, 2020, 2021], cache_dir=tmp_path, fetch=False)
    assert list(out.columns) == t.feature_names() and len(out) == 4
    assert out['terr_elev_m'].notna().tolist() == [True, True, False, True]
    assert out['terr_slope_deg'][0] == pytest.approx(math.degrees(math.atan(0.1)), rel=1e-4)
    assert out['fuel_grass'].tolist()[:2] == [1, 0] and out['fuel_shrub'][1] == 1      # 2005 -> LF2016, 2024 -> 2023
    assert out['fuel_canopy_pct'].tolist()[:2] == [15, 45]
    assert out['wui_intermix'][0] == 0 and out['wui_intermix'][1] == 1 and out['wui_intermix'][3] == 1  # 2000 / 2020
    assert out['wui_huden'][3] == 42 and out.iloc[2].isna().all()


def test_terrain_features_dense_tile_reads_one_window(tmp_path, monkeypatch):
    synthetic_cache(tmp_path)
    lats, lons, years = [LAT, LAT + 0.001, LAT], [LON, LON, LON + 0.002], [2005, 2024, 2021]
    sparse = t.terrain_features(lats, lons, years, cache_dir=tmp_path, fetch=False)
    monkeypatch.setattr(t, 'SPARSE_POINTS', 0)
    dense = t.terrain_features(lats, lons, years, cache_dir=tmp_path, fetch=False)
    pd.testing.assert_frame_equal(sparse, dense)
    assert dense['fuel_shrub'][1] == 1 and dense['wui_intermix'][2] == 1


def test_terrain_features_missing_wui_tile_is_nan(tmp_path):
    ti, tj = synthetic_cache(tmp_path)
    t.tile_path(tmp_path, 'wui', None, 'CONUS', ti, tj).unlink()
    out = t.terrain_features([LAT], [LON], [2020], cache_dir=tmp_path, fetch=False)
    assert out[t.WUI_COLS].isna().all(axis=None) and out['terr_elev_m'].notna().all()


def test_terrain_features_empty_input():
    out = t.terrain_features([], [], [])
    assert list(out.columns) == t.feature_names() and len(out) == 0


# ------------------------------------------------------------------------------------------------- fetching
class FakeServer:
    def __init__(self, status=200, body=None, fail_first=0):
        self.calls, self.status, self.body, self.fail_first = [], status, body, fail_first

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if len(self.calls) <= self.fail_first:
            return httpx.Response(200, json={'error': {'code': 500, 'message': 'busy'}})
        if self.status != 200:
            return httpx.Response(self.status, text='gone')
        w, h = (int(v) for v in request.url.params['size'].split(','))
        layer = request.url.path.split('/')[-3]
        value = 1600 if 'Elev' in layer else 122
        return httpx.Response(200, content=self.body or tiff_bytes(np.full((h, w), value, np.int16)))


def client_for(server) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(server))


def test_ensure_tile_downloads_once_and_caches(tmp_path):
    server = FakeServer(fail_first=1)
    region = t.REGIONS[-1]
    with client_for(server) as client:
        p = t.ensure_tile(tmp_path, 'fbfm40', 2016, region, 0, 5, client)
        assert p is not None and p.is_file() and len(server.calls) == 2      # one retry
        assert t.ensure_tile(tmp_path, 'fbfm40', 2016, region, 0, 5, client) == p and len(server.calls) == 2
    with rasterio.open(p) as src:
        assert src.shape == (size(), size()) and src.read(1).max() == 122 and src.profile['compress'] == 'deflate'
    assert 'LF2016_FBFM40_CONUS' in str(server.calls[0].url)
    assert server.calls[0].url.params['size'] == f'{size()},{size()}'


def test_ensure_tile_missing_service_is_remembered(tmp_path):
    server = FakeServer(status=404)
    with client_for(server) as client:
        assert t.ensure_tile(tmp_path, 'cc', 2023, t.REGIONS[0], 1, 1, client) is None
        assert t.ensure_tile(tmp_path, 'cc', 2023, t.REGIONS[0], 1, 1, client) is None
    assert len(server.calls) == 1


def test_ensure_tile_raises_after_retries_and_leaves_nothing(tmp_path):
    server = FakeServer(fail_first=99)
    with client_for(server) as client, pytest.raises(RuntimeError, match='failed after'):
        t.ensure_tile(tmp_path, 'elev', None, t.REGIONS[-1], 0, 0, client)
    assert not list(tmp_path.rglob('*.tif')) and not list(tmp_path.rglob('*.missing'))


def test_terrain_features_fetches_needed_tiles(tmp_path, monkeypatch):
    server = FakeServer()
    monkeypatch.setattr(t, 'http_client', lambda timeout=t.TIMEOUT_S: client_for(server))
    out = t.terrain_features([LAT, LAT], [LON, LON], [2000, 2024], cache_dir=tmp_path, workers=2)
    layers = sorted(str(c.url.path).split('/')[-3] for c in server.calls)
    assert layers == ['LF2016_CC_CONUS', 'LF2016_FBFM40_CONUS', 'LF2020_Elev_CONUS', 'LF2023_CC_CONUS',
                      'LF2023_FBFM40_CONUS']
    assert out['terr_elev_m'].tolist() == [1600, 1600] and out['fuel_grass_shrub'].tolist() == [1, 1]
    assert out['terr_slope_deg'].tolist() == [0, 0]


# ---------------------------------------------------------------------------------------------- live point
def test_terrain_for_point_reads_cached_tiles(tmp_path):
    synthetic_cache(tmp_path)
    got = t.terrain_for_point(LAT, LON, 2024, cache_dir=tmp_path,
                              client=client_for(FakeServer(status=500)))
    assert got['source'] == {'terrain': 'tile', 'fuel': 'tile', 'wui': 'tile'}
    assert got['fuel_shrub'] == 1 and got['fuel_canopy_pct'] == 45 and got['wui_intermix'] == 1
    assert got['estimated'] is False and got['missing'] == [] and got['terr_elev_m'] is not None


def test_terrain_for_point_remote_window(tmp_path):
    server = FakeServer()
    got = t.terrain_for_point(LAT, LON, None, cache_dir=tmp_path, client=client_for(server))
    assert got['terr_elev_m'] == 1600 and got['fuel_grass_shrub'] == 1 and got['fuel_vintage'] == 2024
    assert got['source']['terrain'] == 'remote' and got['missing'] == ['wui'] and got['estimated'] is True
    assert all(c.url.params['size'] == f'{2 * t.RADIUS + 1},{2 * t.RADIUS + 1}' for c in server.calls)


def test_terrain_for_point_server_down_is_nan_and_flagged(tmp_path):
    got = t.terrain_for_point(LAT, LON, 2020, cache_dir=tmp_path, client=client_for(FakeServer(fail_first=99)))
    assert got['estimated'] is True and set(got['missing']) == {'terrain', 'fuel', 'wui'}
    assert all(got[c] is None for c in t.feature_names()) and 'failed' in got['note']


def test_terrain_for_point_outside_coverage():
    got = t.terrain_for_point(0.0, 0.0)
    assert got['estimated'] is True and got['terr_elev_m'] is None and 'outside' in got['note']


# ------------------------------------------------------------------------------------------------------ WUI
def test_build_wui_rasterises_blocks_per_decade(tmp_path):
    pyogrio = pytest.importorskip('pyogrio')
    shapely = pytest.importorskip('shapely')
    loc = t._locate(np.array([LAT]), np.array([LON]))
    ti, tj = int(loc['ti'][0]), int(loc['tj'][0])
    x0, y0, x1, y1 = t.tile_bounds(ti, tj)
    xm = (x0 + x1) / 2
    left, right = shapely.box(x0 - 1000, y0 - 1000, xm, y1 + 1000), shapely.box(xm, y0 - 1000, x1 + 1000, y1 + 1000)
    far = shapely.box(x1 + 1e6, y1, x1 + 1e6 + 100, y1 + 100)                # another tile: ignored
    fields = {f'WUIFLAG{d}': np.array([0, 1, 2], np.int32) + (d == 2020) for d in t.WUI_DECADES}
    fields.update({f'HUDEN{d}': np.array([1.0, 2.0, 3.0]) * (d - 1980) for d in t.WUI_DECADES})
    gpkg = tmp_path / 'raw' / 'wui.gpkg'
    gpkg.parent.mkdir()
    pyogrio.raw.write(gpkg, shapely.to_wkb(shapely.multipolygons([[g] for g in (left, right, far)])),
                      list(fields.values()), list(fields), driver='GPKG', geometry_type='MultiPolygon',
                      crs='EPSG:5070', layer='blocks')
    monkeypatch_gdb = str(gpkg)
    n = t.build_wui(tmp_path, [LAT], [LON], source=monkeypatch_gdb, batch=2)
    assert n == 1 and not (tmp_path / 'wui_work').exists()
    with rasterio.open(t.tile_path(tmp_path, 'wui', None, 'CONUS', ti, tj)) as src:
        bands = src.read()
    assert bands.shape == (8, size(), size())
    assert bands[0, 3, 2] == 0 and bands[0, 3, -3] == 1                       # 1990 flags: left 0, right 1
    assert bands[3, 3, 2] == 1 and bands[7, 3, -3] == pytest.approx(80.0)    # 2020: flag +1, huden 2 x 40
    assert t.build_wui(tmp_path, [LAT], [LON], source=monkeypatch_gdb) == 0  # already built


# ----------------------------------------------------------------------------------------------- build parts
def test_build_writes_one_part_per_tile_and_resumes(tmp_path, monkeypatch):
    table = pd.DataFrame({'LATITUDE': [LAT, 10.0, LAT], 'LONGITUDE': [LON, 0.0, LON], 'FIRE_YEAR': [2001, 2002, 2024],
                          'STATE': ['NV', 'XX', 'NV'], 'STACKED': False, 'LARGE': [0, 0, 1], 'FIRE_SIZE': 1.0})
    synthetic_cache(tmp_path)
    monkeypatch.setattr(t, '_fire_table', lambda: table)
    monkeypatch.setattr(t, 'build_wui', lambda *a, **k: 0)
    calls = []
    real = t.terrain_features
    monkeypatch.setattr(t, 'terrain_features', lambda *a, **k: calls.append(1) or real(*a, **{**k, 'fetch': False}))
    out = pd.read_parquet(t.build(tmp_path))
    assert out['row'].tolist() == [0, 1, 2] and out['fuel_shrub'].tolist()[2] == 1 and np.isnan(out['terr_elev_m'][1])
    assert len(calls) == 2 and len(list((tmp_path / 'fires').glob('*.parquet'))) == 2
    t.build(tmp_path)
    assert len(calls) == 2                                                    # resumed: nothing recomputed


# ------------------------------------------------------------------------------------------- retrain provider
def test_retrain_registers_terrain_provider(tmp_path, monkeypatch):
    from src import retrain
    assert 'terrain' in retrain.KNOWN_GROUPS
    assert retrain.parse_feature_set('base,weather,terrain') == ['base', 'weather', 'terrain']
    provider = retrain.default_providers(tmp_path)['terrain']
    assert provider.columns() == t.feature_names()
    seen = {}

    def fake(lats, lons, years=None, **kw):
        seen['years'] = list(years)
        return pd.DataFrame(0.0, index=range(len(lats)), columns=t.feature_names())

    monkeypatch.setattr(t, 'terrain_features', fake)
    frame = pd.DataFrame({'LATITUDE': [LAT, 40.0], 'LONGITUDE': [LON, -120.0], 'FIRE_YEAR': [2001, 2023]})
    out = provider.compute(frame)
    assert len(out) == 2 and seen['years'] == [2001, 2023]
