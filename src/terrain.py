"""Static terrain, fuel and wildland-urban-interface (WUI) features for every fire, for training and live scoring.

Columns (prefix `terr_` / `fuel_` / `wui_`, see `feature_names`):

* terr_elev_m, terr_slope_deg, terr_northness / terr_eastness (cos / sin of the downslope aspect relative to TRUE
  north, 0 on flat ground), terr_rugged_m (std of elevation over an 11 x 11 window = ~1 km), terr_tpi_m (point minus
  window mean: + ridge, - valley);
* fuel_<family>: one-hot Scott & Burgan (FBFM40) family at the point - grass (GR 101-109), grass_shrub (GS 121-124),
  shrub (SH 141-149), timber_understory (TU 161-165), timber_litter (TL 181-189), slash (SB 201-204),
  nonburnable (NB 91-99: urban, snow, agriculture, water, barren); fuel_burnable_1km (burnable share of the ~1 km
  window); fuel_canopy_pct (LANDFIRE forest canopy cover);
* wui_interface / wui_intermix (SILVIS WUI flag; both 0 = non-WUI), wui_huden (housing units per km2 of the census
  block), for the census decade at or before the fire year (1990 / 2000 / 2010 / 2020).

Sources and choices
-------------------
* Terrain and fuels: LANDFIRE ImageServers (lfps.usgs.gov, EPSG:5070 for CONUS, 3338 for Alaska,
  ESRI:102007 for Hawaii). `exportImage` returns any window resampled server-side, so instead of the 3+ GB full-extent
  zips each layer is fetched as 4112 x 4112 px tiles at 90 m (4096 px core + 8 px halo so the 1 km window never
  crosses a tile edge), only for tiles that contain fires; ~5 MB (fuel) to ~20 MB (elevation) per download, ~2-8 MB
  stored. Tiles are re-compressed (deflate) under `cache_dir/tiles` and are the cache: an interrupted run resumes
  with the tiles it has. 90 m keeps slope / aspect / ruggedness meaningful (computed locally with Horn's method on
  the 90 m LF2020 Elev) while the whole cache stays ~3.5 GB (~120 tiles x 5 layers + WUI). Alaska and Hawaii use
  the same services; Puerto Rico is not sampled (see REGIONS) and gets NaN.
* Fuel vintage: LANDFIRE fuels after a fire show the burn scar (a large timber fire becomes grass/shrub), which leaks
  the outcome. Served vintages are LF2016 (Remap), 2022, 2023, 2024 (older LF 2001-2014 fuels are not served and LF
  2020 fuels are not online); to stay within the disk budget only LF2016, LF2023 (fires of 2024) and LF2024 (live)
  are used. Each fire uses the newest of these strictly BEFORE its year, else LF2016: fires 2017-2024 (incl. the
  whole 2019-2024 test period) get a pre-fire map, as live scoring does (newest vintage); fires 1992-2016 get
  LF2016, so large fires of those years can show their own scar (documented leakage, training only).
* WUI: SILVIS Lab / USFS "1990-2020 WUI of the conterminous US" 4th ed. (Radeloff et al. 2023, RDS-2015-0012-4),
  census-block polygons with WUI flags and housing density for 1990, 2000, 2010, 2020 - so each fire gets its own
  decade (no look-ahead). The 4.65 GB geodatabase zip is rasterised once onto the same 90 m tiles (`wui` tiles,
  8 bands) and can then be deleted (`python -m src.terrain wui --delete-raw`). CONUS only: WUI is NaN in AK/HI.

`terrain_features` samples many fires (grouped by tile, tiles fetched in parallel); `terrain_for_point` scores one
live fire from cached tiles or, if its tile is not cached, a tiny remote window of the same grid (NaN + flagged when
the server cannot be reached). LANDFIRE's TLS chain is incomplete for certifi, so the OS trust store (truststore) is
used when installed.

CLI:
    python -m src.terrain wui [--delete-raw]       # rasterise the WUI geodatabase onto the tiles that hold fires
    python -m src.terrain sample --limit 5000      # random fires from the feature table: coverage, large vs small
    python -m src.terrain build                    # every fire, one part per tile (resumable) -> fire_terrain.parquet
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import ssl
import time
import zipfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / 'supervised_learning' / 'cache' / 'terrain'
SERVER = 'https://lfps.usgs.gov/arcgis/rest/services'
RES = 90.0                      # metres per pixel of every tile
CORE = 4096                     # tile core in pixels (368.64 km)
HALO = 8                        # extra pixels on each side so window patches never leave the tile
RADIUS = 5                      # window half-width in pixels: 11 x 11 x 90 m = ~1 km
FLAT_DEG = 1.0                  # below this slope the aspect is undefined: northness = eastness = 0
NODATA = -9999
FUEL_VINTAGES = (2016, 2023, 2024)      # LF2022 dropped to save disk; LF2016 is still pre-fire for 2017-2023
WUI_DECADES = (1990, 2000, 2010, 2020)
WORKERS = 4
RETRIES = 3
TIMEOUT_S = 180.0
LIVE_TIMEOUT_S = 15.0
WUI_ZIP = 'wui_1990_2020.zip'
WUI_URL = 'https://usfs-public.box.com/shared/static/bjupat9dkwln7yanslfls0zb4n949qv2.zip'
SPARSE_POINTS = 500             # fewer points than this in a tile: windowed reads per point
WUI_BATCH = 100_000             # census blocks per streamed batch

FAMILIES = {'nonburnable': (91, 99), 'grass': (101, 109), 'grass_shrub': (121, 124), 'shrub': (141, 149),
            'timber_understory': (161, 165), 'timber_litter': (181, 189), 'slash': (201, 204)}
TERRAIN_COLS = ['terr_elev_m', 'terr_slope_deg', 'terr_northness', 'terr_eastness', 'terr_rugged_m', 'terr_tpi_m']
FUEL_COLS = [f'fuel_{f}' for f in FAMILIES] + ['fuel_burnable_1km', 'fuel_canopy_pct']
WUI_COLS = ['wui_interface', 'wui_intermix', 'wui_huden']


@dataclass(frozen=True)
class Region:
    name: str           # LANDFIRE service suffix
    crs: str
    south: float
    north: float
    west: float
    east: float


# checked in order; the first box that holds the point wins. Puerto Rico / Virgin Islands are left out: the LF2016
# PRVI fuel service times out even on tiny windows (checked 2026-11-30); PR holds 0.8% of fires -> NaN, as in live.
REGIONS = (Region('HI', 'ESRI:102007', 18.5, 22.5, -160.5, -154.5),
           Region('AK', 'EPSG:3338', 51.0, 72.0, -180.0, -129.0),
           Region('CONUS', 'EPSG:5070', 24.0, 49.6, -125.0, -66.5))


def feature_names() -> list[str]:
    """Model input columns of `terrain_features` (and the numeric keys of `terrain_for_point`)."""
    return TERRAIN_COLS + FUEL_COLS + WUI_COLS


def default_cache_dir() -> Path:
    return DEFAULT_CACHE


# ------------------------------------------------------------------------------------------------ layers and grid
def service(layer: str, region: str, vintage: int | None) -> str:
    if layer == 'elev':
        return f'Landfire_Topo/LF2020_Elev_{region}'
    code = {'fbfm40': 'FBFM40', 'cc': 'CC'}[layer]
    return f'Landfire_LF{vintage}/LF{vintage}_{code}_{region}'


def fuel_vintage(years) -> np.ndarray:
    """Newest fuel vintage strictly before each fire year (LF2016 for earlier fires; NaN year -> newest)."""
    y = np.asarray(years, dtype=float)
    v = np.full(y.shape, FUEL_VINTAGES[-1], dtype=np.int64)
    known = np.isfinite(y)
    v[known] = FUEL_VINTAGES[0]
    for vint in FUEL_VINTAGES[1:]:
        v[known & (y > vint)] = vint
    return v


def wui_decade(years) -> np.ndarray:
    """Census decade at or before each fire year (1990 for earlier years, 2020 for NaN / later)."""
    y = np.asarray(years, dtype=float)
    d = np.full(y.shape, WUI_DECADES[-1], dtype=np.int64)
    known = np.isfinite(y)
    d[known] = WUI_DECADES[0]
    for dec in WUI_DECADES[1:]:
        d[known & (y >= dec)] = dec
    return d


def region_of(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Index into REGIONS per point, -1 outside every region or for non-finite coordinates."""
    out = np.full(lat.shape, -1, dtype=np.int64)
    for k, r in enumerate(REGIONS):
        inside = (out < 0) & (lat >= r.south) & (lat <= r.north) & (lon >= r.west) & (lon <= r.east)
        out[inside] = k
    return out


def project(lat: np.ndarray, lon: np.ndarray, crs: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Projected x, y and the grid convergence (radians from grid north to true north, clockwise) per point."""
    from rasterio.warp import transform
    if len(lat) == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    xs, ys = transform('EPSG:4326', crs, np.concatenate([lon, lon]), np.concatenate([lat, lat + 0.01]))
    xs, ys = np.asarray(xs), np.asarray(ys)
    n = len(lat)
    x, y = xs[:n], ys[:n]
    gamma = np.arctan2(xs[n:] - x, ys[n:] - y)       # grid azimuth of true north
    return x, y, gamma


def tile_index(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tile column / row and the point's pixel column / row inside that tile (halo included)."""
    span = CORE * RES
    ti, tj = np.floor(x / span).astype(np.int64), np.floor(y / span).astype(np.int64)
    col = np.floor((x - ti * span) / RES).astype(np.int64) + HALO
    row = np.floor(((tj + 1) * span - y) / RES).astype(np.int64) + HALO
    return ti, tj, np.clip(col, HALO, HALO + CORE - 1), np.clip(row, HALO, HALO + CORE - 1)


def tile_bounds(ti: int, tj: int) -> tuple[float, float, float, float]:
    span = CORE * RES
    return (ti * span - HALO * RES, tj * span - HALO * RES, (ti + 1) * span + HALO * RES, (tj + 1) * span + HALO * RES)


def tile_path(cache_dir: Path, layer: str, vintage: int | None, region: str, ti: int, tj: int) -> Path:
    folder = layer if vintage is None else f'{layer}_{vintage}'
    return Path(cache_dir) / 'tiles' / folder / f'{region}_{ti}_{tj}.tif'


# ------------------------------------------------------------------------------------------------------- fetching
class TileUnavailable(RuntimeError):
    """The server cannot deliver a layer (service missing); permanent, not a network hiccup."""


def http_client(timeout: float = TIMEOUT_S) -> httpx.Client:
    try:
        import truststore
        verify: ssl.SSLContext | bool = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:                                  # certifi; fails on lfps.usgs.gov's incomplete chain
        verify = True
    return httpx.Client(verify=verify, timeout=timeout, follow_redirects=True,
                        headers={'User-Agent': 'far-from-help/1.0 (capstone research)'})


def _export_params(bounds, width: int, height: int, crs: str, layer: str) -> dict:
    wkid = crs.split(':')[1]
    return {'bbox': ','.join(f'{b:.3f}' for b in bounds), 'bboxSR': wkid, 'imageSR': wkid, 'size': f'{width},{height}',
            'format': 'tiff', 'pixelType': 'S16', 'noData': NODATA, 'compression': 'LZW', 'f': 'image',
            'interpolation': 'RSP_BilinearInterpolation' if layer == 'elev' else 'RSP_NearestNeighbor'}


def export_image(client: httpx.Client, svc: str, params: dict, retries: int = RETRIES) -> bytes:
    """GeoTIFF bytes of an exportImage call; TileUnavailable for a missing service, RuntimeError after retries."""
    url = f'{SERVER}/{svc}/ImageServer/exportImage'
    err: Exception | None = None
    for attempt in range(retries):
        try:
            r = client.get(url, params=params)
            if r.status_code == 404:
                raise TileUnavailable(f'{svc}: HTTP 404')
            r.raise_for_status()
            if r.content[:4] in (b'II*\x00', b'MM\x00*'):
                return r.content
            text = r.text[:300]
            if 'not found' in text.lower() or 'does not exist' in text.lower():
                raise TileUnavailable(f'{svc}: {text}')
            err = RuntimeError(f'{svc}: not a GeoTIFF: {text}')
        except httpx.HTTPError as exc:
            err = exc
        if attempt + 1 < retries:
            time.sleep(2.0 * 2 ** attempt)
    raise RuntimeError(f'exportImage {svc} failed after {retries} tries: {err}')


def _write_tile(raw: bytes, dest: Path) -> None:
    """Re-compress the server's GeoTIFF (deflate, predictor) and move it into place atomically."""
    import rasterio
    from rasterio.io import MemoryFile
    with MemoryFile(raw) as mem, mem.open() as src:
        data, profile = src.read(), src.profile
    profile.update(driver='GTiff', compress='deflate', predictor=2, tiled=True, blockxsize=256, blockysize=256,
                   nodata=NODATA)
    part = dest.with_suffix('.part.tif')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(part, 'w', **profile) as dst:
        dst.write(data)
    os.replace(part, dest)


def ensure_tile(cache_dir: Path, layer: str, vintage: int | None, region: Region, ti: int, tj: int,
                client: httpx.Client | None = None) -> Path | None:
    """Path of the cached tile (downloaded if missing); None when the service does not exist for this region."""
    dest = tile_path(cache_dir, layer, vintage, region.name, ti, tj)
    missing = dest.with_suffix('.missing')
    if dest.is_file():
        return dest
    if missing.is_file():
        return None
    own = client is None
    client = client or http_client()
    try:
        size = CORE + 2 * HALO
        raw = export_image(client, service(layer, region.name, vintage),
                           _export_params(tile_bounds(ti, tj), size, size, region.crs, layer))
        _write_tile(raw, dest)
        return dest
    except TileUnavailable as exc:
        log.warning('%s', exc)
        missing.parent.mkdir(parents=True, exist_ok=True)
        missing.write_text(str(exc))
        return None
    finally:
        if own:
            client.close()


# ------------------------------------------------------------------------------------------------------- sampling
def patches(arr: np.ndarray, rows: np.ndarray, cols: np.ndarray, radius: int = RADIUS) -> np.ndarray:
    """(n, 2r+1, 2r+1) windows of `arr` centred on each (row, col); the windows must lie inside `arr`."""
    off = np.arange(-radius, radius + 1)
    return arr[rows[:, None, None] + off[None, :, None], cols[:, None, None] + off[None, None, :]]


def terrain_from_patches(elev: np.ndarray, gamma: np.ndarray, res: float = RES) -> dict[str, np.ndarray]:
    """Terrain columns from (n, w, w) elevation windows (NaN = no data) and the grid convergence per point."""
    n, w, _ = elev.shape
    c = w // 2
    z = elev[:, c - 1:c + 2, c - 1:c + 2]
    a, b, cc, d, f, g, h, i = (z[:, 0, 0], z[:, 0, 1], z[:, 0, 2], z[:, 1, 0], z[:, 1, 2], z[:, 2, 0], z[:, 2, 1],
                               z[:, 2, 2])
    dzdx = ((cc + 2 * f + i) - (a + 2 * d + g)) / (8 * res)          # towards grid east
    dzdy = ((a + 2 * b + cc) - (g + 2 * h + i)) / (8 * res)          # towards grid north (row 0 is north)
    grad = np.hypot(dzdx, dzdy)
    slope = np.degrees(np.arctan(grad))
    aspect = np.arctan2(-dzdx, -dzdy) - gamma                         # downslope azimuth from true north
    flat = ~(slope >= FLAT_DEG)
    north = np.where(flat, 0.0, np.cos(aspect))
    east = np.where(flat, 0.0, np.sin(aspect))
    centre = elev[:, c, c]
    flat_w = elev.reshape(n, -1)
    with np.errstate(all='ignore'), _quiet():
        rugged, mean = np.nanstd(flat_w, axis=1), np.nanmean(flat_w, axis=1)
    bad = ~np.isfinite(centre)
    out = {'terr_elev_m': centre, 'terr_slope_deg': slope, 'terr_northness': north, 'terr_eastness': east,
           'terr_rugged_m': rugged, 'terr_tpi_m': centre - mean}
    return {k: np.where(bad | ~np.isfinite(v), np.nan, v) for k, v in out.items()}


def fuel_from_patches(codes: np.ndarray) -> dict[str, np.ndarray]:
    """Family one-hots of the centre pixel and the burnable share of the window, from (n, w, w) FBFM40 codes."""
    c = codes.shape[1] // 2
    centre = codes[:, c, c]
    known = np.zeros(centre.shape, dtype=bool)
    out = {}
    for fam, (lo, hi) in FAMILIES.items():
        hit = (centre >= lo) & (centre <= hi)
        known |= hit
        out[f'fuel_{fam}'] = hit.astype(float)
    valid = codes >= FAMILIES['nonburnable'][0]
    burn = (codes >= FAMILIES['grass'][0]) & valid
    with np.errstate(all='ignore'):
        share = burn.sum(axis=(1, 2)) / valid.sum(axis=(1, 2))
    out = {k: np.where(known, v, np.nan) for k, v in out.items()}
    out['fuel_burnable_1km'] = np.where(known, share, np.nan)
    return out


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter('ignore', RuntimeWarning)

    def __exit__(self, *exc):
        self._w.__exit__(*exc)


def _as_float(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float32)
    out[arr == NODATA] = np.nan
    return out


def _check(lats, lons, years) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat, lon = np.asarray(lats, dtype=float).ravel(), np.asarray(lons, dtype=float).ravel()
    yrs = np.full(lat.shape, np.nan) if years is None else np.asarray(years, dtype=float).ravel()
    if not (lat.shape == lon.shape == yrs.shape):
        raise ValueError('lats, lons (and years) must have the same length')
    return lat, lon, yrs


def _locate(lat, lon) -> pd.DataFrame:
    """Region, tile and pixel of every point (region -1 = outside every LANDFIRE region)."""
    reg = region_of(lat, lon)
    loc = pd.DataFrame({'region': reg, 'ti': 0, 'tj': 0, 'col': 0, 'row': 0, 'gamma': 0.0})
    for k, r in enumerate(REGIONS):
        sel = np.flatnonzero(reg == k)
        if len(sel):
            x, y, gamma = project(lat[sel], lon[sel], r.crs)
            ti, tj, col, row = tile_index(x, y)
            loc.loc[sel, ['ti', 'tj', 'col', 'row']] = np.column_stack([ti, tj, col, row])
            loc.loc[sel, 'gamma'] = gamma
    return loc


def _needed(loc: pd.DataFrame, vint: np.ndarray) -> list[tuple]:
    jobs = set()
    for (k, ti, tj), idx in loc[loc['region'] >= 0].groupby(['region', 'ti', 'tj']).groups.items():
        jobs.add(('elev', None, k, ti, tj))
        for v in np.unique(vint[np.asarray(idx)]):
            jobs.update({('fbfm40', int(v), k, ti, tj), ('cc', int(v), k, ti, tj)})
    conus = [k for k, r in enumerate(REGIONS) if r.name == 'CONUS'][0]       # most fires: fetch first
    return sorted(jobs, key=lambda j: (j[2] != conus, j[2], j[3], j[4], j[0], j[1] or 0))


def prefetch(cache_dir: Path, jobs: Iterable[tuple], workers: int = WORKERS) -> None:
    """Download every (layer, vintage, region index, ti, tj) tile not cached yet, `workers` at a time."""
    todo = [j for j in jobs if not tile_path(cache_dir, j[0], j[1], REGIONS[j[2]].name, j[3], j[4]).is_file()
            and not tile_path(cache_dir, j[0], j[1], REGIONS[j[2]].name, j[3], j[4]).with_suffix('.missing').is_file()]
    if not todo:
        return
    log.info('fetching %d LANDFIRE tiles (%d workers)', len(todo), workers)
    t0 = time.perf_counter()
    with http_client() as client, ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(ensure_tile, cache_dir, lay, v, REGIONS[k], ti, tj, client) for lay, v, k, ti, tj in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            fut.result()
            if n % 10 == 0 or n == len(futures):
                log.info('tiles %d / %d (%.0fs)', n, len(futures), time.perf_counter() - t0)


def terrain_features(lats, lons, years=None, cache_dir=DEFAULT_CACHE, fetch: bool = True,
                     workers: int = WORKERS) -> pd.DataFrame:
    """Terrain / fuel / WUI features per fire, aligned row-for-row with the inputs (RangeIndex), columns
    feature_names(). `years` picks the fuel vintage and WUI decade (None = newest, as for a live fire).

    Missing tiles are downloaded (fetch=True) and cached; a network failure raises instead of returning NaN so that
    callers which cache results never store a transient gap. WUI needs the rasterised wui tiles (`build_wui`); without
    them the WUI columns are NaN. Points outside every LANDFIRE region get NaN.
    """
    lat, lon, yrs = _check(lats, lons, years)
    cache_dir = Path(cache_dir)
    n = len(lat)
    out = {c: np.full(n, np.nan, dtype=np.float32) for c in feature_names()}
    if n == 0:
        return pd.DataFrame(out)
    loc = _locate(lat, lon)
    vint, dec = fuel_vintage(yrs), wui_decade(yrs)
    if fetch:
        prefetch(cache_dir, _needed(loc, vint), workers)
    for (k, ti, tj), idx in loc[loc['region'] >= 0].groupby(['region', 'ti', 'tj']).groups.items():
        idx = np.asarray(idx)
        _sample_tile(cache_dir, REGIONS[k], ti, tj, idx, loc, vint, dec, out)
    return pd.DataFrame(out)


def _sample_tile(cache_dir, region: Region, ti, tj, idx, loc, vint, dec, out) -> None:
    rows, cols = loc['row'].to_numpy()[idx], loc['col'].to_numpy()[idx]
    elev = _patches(_existing(cache_dir, 'elev', None, region, ti, tj), rows, cols)
    if elev is not None:
        t = terrain_from_patches(_as_float(elev), loc['gamma'].to_numpy()[idx])
        for c, v in t.items():
            out[c][idx] = v
    del elev
    for v in np.unique(vint[idx]):
        sub = idx[vint[idx] == v]
        r, c_ = loc['row'].to_numpy()[sub], loc['col'].to_numpy()[sub]
        codes = _patches(_existing(cache_dir, 'fbfm40', int(v), region, ti, tj), r, c_)
        if codes is not None:
            for c, val in fuel_from_patches(codes).items():
                out[c][sub] = val
        cc = _patches(_existing(cache_dir, 'cc', int(v), region, ti, tj), r, c_, radius=0)
        if cc is not None:
            out['fuel_canopy_pct'][sub] = _as_float(cc)[:, 0, 0]
    wpath = _existing(cache_dir, 'wui', None, region, ti, tj) if region.name == 'CONUS' else None
    if wpath is None:
        return
    k = np.searchsorted(WUI_DECADES, dec[idx])
    for kk in np.unique(k):                            # only the bands of the decades present
        sel = k == kk
        flag = _patches(wpath, rows[sel], cols[sel], radius=0, band=int(kk) + 1)[:, 0, 0]
        huden = _patches(wpath, rows[sel], cols[sel], radius=0, band=len(WUI_DECADES) + int(kk) + 1)[:, 0, 0]
        for c, val in _wui_columns(flag, huden).items():
            out[c][idx[sel]] = val


def _patches(path: Path | None, rows: np.ndarray, cols: np.ndarray, radius: int = RADIUS,
             band: int = 1) -> np.ndarray | None:
    """(n, 2r+1, 2r+1) windows of one band around each pixel: per-point windowed reads when the points are few
    (cheap, a few blocks each), else one read of the points' bounding window (never more than one tile)."""
    import rasterio
    from rasterio.windows import Window
    if path is None:
        return None
    w = 2 * radius + 1
    with rasterio.open(path) as src:
        if len(rows) <= SPARSE_POINTS:
            out = np.empty((len(rows), w, w), dtype=src.dtypes[band - 1])
            for n, (r, c) in enumerate(zip(rows, cols)):
                out[n] = src.read(band, window=Window(int(c) - radius, int(r) - radius, w, w))
            return out
        r0, c0 = int(rows.min()) - radius, int(cols.min()) - radius
        arr = src.read(band, window=Window(c0, r0, int(cols.max()) + radius + 1 - c0, int(rows.max()) + radius + 1 - r0))
    return patches(arr, rows - r0, cols - c0, radius)


def _existing(cache_dir, layer, vintage, region: Region, ti, tj) -> Path | None:
    p = tile_path(cache_dir, layer, vintage, region.name, ti, tj)
    return p if p.is_file() else None


def wui_values(bands: np.ndarray, rows, cols, decades) -> dict[str, np.ndarray]:
    """WUI columns from an 8-band wui tile (flag 1990..2020, housing density 1990..2020) at each point's decade."""
    k = np.searchsorted(WUI_DECADES, decades)
    return _wui_columns(bands[k, rows, cols], bands[len(WUI_DECADES) + k, rows, cols])


def _wui_columns(flag: np.ndarray, huden: np.ndarray) -> dict[str, np.ndarray]:
    flag, huden = np.asarray(flag, dtype=float).copy(), np.asarray(huden, dtype=float).copy()
    flag[flag == NODATA] = np.nan
    huden[(huden == NODATA) | ~np.isfinite(flag)] = np.nan
    known = np.isfinite(flag)
    return {'wui_interface': np.where(known, (flag == 2).astype(float), np.nan),
            'wui_intermix': np.where(known, (flag == 1).astype(float), np.nan), 'wui_huden': huden}


# ------------------------------------------------------------------------------------------------------ live point
def _window_bounds(x: float, y: float) -> tuple[tuple[float, float, float, float], int]:
    """Bounds of the (2R+1)-pixel window of the tile grid around (x, y) and its width in pixels."""
    c, r = math.floor(x / RES), math.floor(y / RES)
    return ((c - RADIUS) * RES, (r - RADIUS) * RES, (c + RADIUS + 1) * RES, (r + RADIUS + 1) * RES), 2 * RADIUS + 1


def _remote_window(client, layer, vintage, region: Region, x, y) -> np.ndarray:
    from rasterio.io import MemoryFile
    bounds, w = _window_bounds(x, y)
    raw = export_image(client, service(layer, region.name, vintage), _export_params(bounds, w, w, region.crs, layer),
                       retries=1)
    with MemoryFile(raw) as mem, mem.open() as src:
        return src.read(1)


def _local_window(path: Path, row: int, col: int, band: int | None = None) -> np.ndarray:
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(path) as src:
        win = Window(col - RADIUS, row - RADIUS, 2 * RADIUS + 1, 2 * RADIUS + 1)
        return src.read(band, window=win) if band else src.read(window=win)


def terrain_for_point(lat: float, lon: float, year: int | None = None, cache_dir=DEFAULT_CACHE,
                      client: httpx.Client | None = None, timeout: float = LIVE_TIMEOUT_S) -> dict:
    """Features for one live fire: feature_names() values (None = unknown) plus 'estimated' (True when any group
    is missing), 'missing' (groups without data), 'source' per group ('tile' / 'remote') and 'note'."""
    out: dict = {c: None for c in feature_names()}
    missing, source, notes = [], {}, []
    lat_a, lon_a = np.array([float(lat)]), np.array([float(lon)])
    k = int(region_of(lat_a, lon_a)[0])
    if k < 0 or not (np.isfinite(lat_a).all() and np.isfinite(lon_a).all()):
        return {**out, 'estimated': True, 'missing': ['terrain', 'fuel', 'wui'], 'source': {}, 'fuel_vintage': None,
                'wui_decade': None, 'note': 'outside LANDFIRE coverage'}
    region = REGIONS[k]
    x, y, gamma = project(lat_a, lon_a, region.crs)
    ti, tj, col, row = (int(v[0]) for v in tile_index(x, y))
    vint = int(fuel_vintage([np.nan if year is None else year])[0])
    dec = int(wui_decade([np.nan if year is None else year])[0])
    own = client is None
    client = client or http_client(timeout)

    def window(layer: str, vintage: int | None, group: str) -> np.ndarray | None:
        path = _existing(cache_dir, layer, vintage, region, ti, tj)
        try:
            if path is not None:
                source[group] = 'tile'
                return _local_window(path, row, col, 1)
            source[group] = 'remote'
            return _remote_window(client, layer, vintage, region, float(x[0]), float(y[0]))
        except Exception as exc:                       # live scoring never fails on a data gap
            notes.append(f'{layer}: {exc}')
            return None

    try:
        elev = window('elev', None, 'terrain')
        if elev is not None:
            out.update(terrain_from_patches(_as_float(elev)[None], gamma))
        codes = window('fbfm40', vint, 'fuel')
        if codes is not None:
            out.update(fuel_from_patches(codes[None]))
        cc = window('cc', vint, 'fuel')
        if cc is not None:
            out['fuel_canopy_pct'] = float(_as_float(cc)[RADIUS, RADIUS])
    finally:
        if own:
            client.close()
    wpath = _existing(cache_dir, 'wui', None, region, ti, tj) if region.name == 'CONUS' else None
    if wpath is not None:
        source['wui'] = 'tile'
        bands = _local_window(wpath, row, col)
        out.update(wui_values(bands, np.array([RADIUS]), np.array([RADIUS]), np.array([dec])))
    else:
        notes.append('no WUI tile cached for this location')
    out = {c: _scalar(v) for c, v in out.items()}
    for group, cols in (('terrain', TERRAIN_COLS), ('fuel', FUEL_COLS), ('wui', WUI_COLS)):
        if all(out[c] is None for c in cols):
            missing.append(group)
    if notes:
        log.warning('terrain_for_point(%.4f, %.4f): %s', lat, lon, '; '.join(notes))
    return {**out, 'estimated': bool(missing or notes), 'missing': missing, 'source': source, 'fuel_vintage': vint,
            'wui_decade': dec, 'note': '; '.join(notes)}


def _scalar(v):
    if v is None:
        return None
    f = float(np.asarray(v).ravel()[0])
    return None if not np.isfinite(f) else round(f, 4)


# ----------------------------------------------------------------------------------------------------------- WUI
def wui_gdb(cache_dir: Path) -> str:
    """GDAL path of the WUI geodatabase: the extracted folder under raw/, else extracted from the zip there."""
    raw = Path(cache_dir) / 'raw'
    found = sorted(raw.glob('**/*.gdb'))
    if found:
        return str(found[0])
    z = raw / WUI_ZIP
    if not z.is_file():
        raise FileNotFoundError(f'{z} missing: download {WUI_URL} there (curl -L -C - -o ...)')
    with zipfile.ZipFile(z) as zf:
        gdbs = sorted({n.split('.gdb/')[0] + '.gdb' for n in zf.namelist() if '.gdb/' in n})
        if not gdbs:
            raise FileNotFoundError(f'no .gdb inside {z}')
        members = [n for n in zf.namelist() if n.startswith(gdbs[0] + '/')]
        log.info('extracting %s (%d files)', gdbs[0], len(members))
        zf.extractall(raw, members)
    return str(raw / gdbs[0])


def _wui_fields(source: str, layer: str) -> list[str]:
    """Layer field names (any case) for wuiflag1990..2020 then huden1990..2020."""
    import pyogrio
    names = {str(f).upper(): str(f) for f in pyogrio.read_info(source, layer=layer)['fields']}
    want = [f'WUIFLAG{d}' for d in WUI_DECADES] + [f'HUDEN{d}' for d in WUI_DECADES]
    lost = [w for w in want if w not in names]
    if lost:
        raise ValueError(f'{source} lacks {lost}')
    return [names[w] for w in want]


def build_wui(cache_dir: Path, lats, lons, source: str | None = None, batch: int = WUI_BATCH) -> int:
    """Rasterise the WUI census blocks onto every CONUS tile that holds one of the points; returns tiles built.

    The geodatabase's spatial index is unusable (GDAL rejects it), so a bbox read scans all 9.2M blocks. Instead one
    sequential pass streams the blocks in batches and burns each block's row number into an int32 index raster
    per tile (memory-mapped .npy under cache_dir/wui_work); then every tile's 8 bands (flag and housing density per
    decade) are looked up from the block attributes and written as float32. A rerun restarts the pass.
    """
    import pyogrio
    import shapely
    from pyogrio.raw import open_arrow
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    cache_dir = Path(cache_dir)
    lat, lon, _ = _check(lats, lons, None)
    loc = _locate(lat, lon)
    conus = [k for k, r in enumerate(REGIONS) if r.name == 'CONUS'][0]
    keys = sorted(set(map(tuple, loc.loc[loc['region'] == conus, ['ti', 'tj']].to_numpy().tolist())))
    todo = [(ti, tj) for ti, tj in keys if not tile_path(cache_dir, 'wui', None, 'CONUS', ti, tj).is_file()]
    if not todo:
        return 0
    source = source or wui_gdb(cache_dir)
    layer = str(pyogrio.list_layers(source)[0][0])
    fields = _wui_fields(source, layer)
    work = cache_dir / 'wui_work'
    work.mkdir(parents=True, exist_ok=True)
    n = CORE + 2 * HALO
    bounds = np.array([tile_bounds(ti, tj) for ti, tj in todo])
    index = [np.lib.format.open_memmap(work / f'idx_{ti}_{tj}.npy', mode='w+', dtype=np.int32, shape=(n, n))
             for ti, tj in todo]
    attrs: list[np.ndarray] = []
    seen, t0 = 0, time.perf_counter()
    with open_arrow(source, layer=layer, columns=fields, batch_size=batch, use_pyarrow=True) as (meta, reader):
        geom_col = meta['geometry_name'] or 'wkb_geometry'
        for rb in reader:
            geoms = shapely.from_wkb(rb.column(geom_col).to_numpy(zero_copy_only=False))
            attrs.append(np.column_stack([rb.column(f).to_numpy(zero_copy_only=False).astype(np.float32)
                                          for f in fields]))
            gb = shapely.bounds(geoms)
            for k in range(len(todo)):
                x0, y0, x1, y1 = bounds[k]
                hit = np.flatnonzero((gb[:, 0] < x1) & (gb[:, 2] > x0) & (gb[:, 1] < y1) & (gb[:, 3] > y0))
                if len(hit) == 0:
                    continue
                c0 = max(int((gb[hit, 0].min() - x0) // RES), 0)
                c1 = min(int(math.ceil((gb[hit, 2].max() - x0) / RES)), n)
                r0 = max(int((y1 - gb[hit, 3].max()) // RES), 0)
                r1 = min(int(math.ceil((y1 - gb[hit, 1].min()) / RES)), n)
                if c1 <= c0 or r1 <= r0:
                    continue
                burnt = rasterize(zip(geoms[hit], (seen + hit + 1).tolist()), out_shape=(r1 - r0, c1 - c0),
                                  transform=from_origin(x0 + c0 * RES, y1 - r0 * RES, RES, RES), fill=0,
                                  dtype='int32')
                np.copyto(index[k][r0:r1, c0:c1], burnt, where=burnt > 0)
            seen += len(geoms)
            log.info('wui blocks %d (%.0fs)', seen, time.perf_counter() - t0)
    table = np.concatenate(attrs) if attrs else np.empty((0, len(fields)), np.float32)
    for k, (ti, tj) in enumerate(todo):
        index[k].flush()
        _write_wui_tile(cache_dir, ti, tj, np.array(index[k]), table)
    index.clear()                                     # release the memory maps before deleting them (Windows)
    import gc
    import shutil
    gc.collect()
    shutil.rmtree(work, ignore_errors=True)
    return len(todo)


def _write_wui_tile(cache_dir: Path, ti: int, tj: int, idx: np.ndarray, table: np.ndarray) -> None:
    import rasterio
    from rasterio.transform import from_origin
    n = idx.shape[0]
    hit = idx > 0
    bands = np.full((table.shape[1], n, n), NODATA, dtype=np.float32)
    for b in range(table.shape[1]):
        bands[b][hit] = table[idx[hit] - 1, b]
    x0, _, _, y1 = tile_bounds(ti, tj)
    dest = tile_path(cache_dir, 'wui', None, 'CONUS', ti, tj)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix('.part.tif')
    with rasterio.open(part, 'w', driver='GTiff', width=n, height=n, count=len(bands), dtype='float32',
                       crs='EPSG:5070', transform=from_origin(x0, y1, RES, RES), nodata=NODATA, compress='deflate',
                       predictor=3, tiled=True, blockxsize=256, blockysize=256) as dst:
        dst.write(bands)
    os.replace(part, dest)


# ----------------------------------------------------------------------------------------------------------- CLI
def _fire_table() -> pd.DataFrame:
    from src.station_set import feature_cache_path
    return pd.read_parquet(feature_cache_path(ROOT), columns=['LATITUDE', 'LONGITUDE', 'FIRE_YEAR', 'STATE',
                                                              'STACKED', 'LARGE', 'FIRE_SIZE'])


def summary(fires: pd.DataFrame, feats: pd.DataFrame) -> str:
    feats = feats.set_axis(fires.index)
    conus = ~fires['STATE'].astype(str).isin(['AK', 'HI', 'PR', 'VI', 'GU'])
    lines = [f'{len(fires)} fires ({int(fires["LARGE"].sum())} large), {int(conus.sum())} in CONUS states']
    for c in feats.columns:
        lines.append(f'{c:>24}: coverage {feats[c].notna().mean():6.1%} overall, '
                     f'{feats.loc[conus, c].notna().mean():6.1%} CONUS')
    g = feats.join(fires['LARGE']).groupby('LARGE')
    lines.append('\nmedian / mean by LARGE (fuel_* and wui_* means are shares):')
    lines.append(g.agg(['median', 'mean']).round(3).T.to_string())
    return '\n'.join(lines)


def build(cache_dir: Path, workers: int = WORKERS) -> Path:
    """Every fire of the feature table, one parquet part per tile under cache_dir/fires (resumable)."""
    table = _fire_table().reset_index(drop=True)
    lat, lon = table['LATITUDE'].to_numpy(float), table['LONGITUDE'].to_numpy(float)
    build_wui(cache_dir, lat, lon)
    loc = _locate(lat, lon)
    parts_dir = Path(cache_dir) / 'fires'
    parts_dir.mkdir(parents=True, exist_ok=True)
    groups = loc.groupby(['region', 'ti', 'tj']).groups
    t0 = time.perf_counter()
    for n, ((k, ti, tj), idx) in enumerate(sorted(groups.items()), 1):
        name = 'outside' if k < 0 else f'{REGIONS[k].name}_{ti}_{tj}'
        dest = parts_dir / f'{name}.parquet'
        if dest.is_file():
            continue
        idx = np.asarray(idx)
        sub = table.iloc[idx]
        feats = terrain_features(sub['LATITUDE'], sub['LONGITUDE'], sub['FIRE_YEAR'], cache_dir, workers=workers)
        feats.insert(0, 'row', idx)
        feats.to_parquet(dest.with_suffix('.part'), index=False)
        os.replace(dest.with_suffix('.part'), dest)
        log.info('part %d / %d %s: %d fires (%.0fs)', n, len(groups), name, len(idx), time.perf_counter() - t0)
    allp = pd.concat([pd.read_parquet(p) for p in sorted(parts_dir.glob('*.parquet'))], ignore_index=True)
    allp = allp.sort_values('row').reset_index(drop=True)
    if len(allp) != len(table) or not (allp['row'].to_numpy() == np.arange(len(table))).all():
        raise RuntimeError(f'parts hold {len(allp)} rows for {len(table)} fires; delete {parts_dir} and rerun')
    out = Path(cache_dir) / 'fire_terrain.parquet'
    allp.to_parquet(out, index=False)
    log.info('wrote %s (%d fires)\n%s', out, len(allp), summary(table, allp.drop(columns='row')))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='python -m src.terrain', description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    for name in ('sample', 'build', 'wui'):
        p = sub.add_parser(name)
        p.add_argument('--cache-dir', type=Path, default=DEFAULT_CACHE)
        p.add_argument('--workers', type=int, default=WORKERS)
    sub.choices['sample'].add_argument('--limit', type=int, default=5000)
    sub.choices['sample'].add_argument('--seed', type=int, default=281)
    sub.choices['wui'].add_argument('--delete-raw', action='store_true', help='remove the WUI zip / gdb afterwards')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    logging.getLogger('httpx').setLevel(logging.WARNING)
    if args.cmd == 'build':
        build(args.cache_dir, args.workers)
        return
    table = _fire_table()
    if args.cmd == 'wui':
        n = build_wui(args.cache_dir, table['LATITUDE'].to_numpy(float), table['LONGITUDE'].to_numpy(float))
        print(f'built {n} wui tiles')
        if args.delete_raw:
            import shutil
            shutil.rmtree(args.cache_dir / 'raw', ignore_errors=True)
        return
    fires = table[~table['STACKED']].sample(n=min(args.limit, len(table)), random_state=args.seed)
    build_wui(args.cache_dir, fires['LATITUDE'].to_numpy(float), fires['LONGITUDE'].to_numpy(float))
    t0 = time.perf_counter()
    feats = terrain_features(fires['LATITUDE'], fires['LONGITUDE'], fires['FIRE_YEAR'], args.cache_dir,
                             workers=args.workers)
    print(f'sampled in {time.perf_counter() - t0:.0f}s')
    print(summary(fires, feats))


if __name__ == '__main__':
    main()
