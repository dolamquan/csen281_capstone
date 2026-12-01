"""Road travel time from the nearest fire stations to each fire, as model inputs (step 2 of the RQ1 plan).

The RQ1 model measures straight-line distance (D1_KM..D3_KM). Roads bend around canyons, lakes and missing bridges,
so here each fire also gets the driving time and road distance from its nearest stations, from an OSRM server.

2.6M fires cannot each be routed, so routing runs on a grid instead:

1. ``build_grid`` puts every fire in a square cell of ``spacing_km`` (3 km by default) and keeps one point per
   occupied cell, so only areas with fires are routed.
2. ``route_grid`` routes each grid point from its ``k`` straight-line-nearest stations with the OSRM Table service
   (many stations x many points per request, sized to the server's table limit), with retries and backoff, and caches
   the results as parquet parts under ``cache_dir`` so an interrupted build resumes where it stopped.
3. ``travel_features`` gives each fire its cell's routed values plus a local term: the signed straight-line
   difference between the fire's and the grid point's distance to that station, driven at LOCAL_KMH, plus the
   off-road leg from the road OSRM snapped to (OFFROAD_KMH). Points that snap more than MAX_SNAP_KM from any road are
   flagged ``tt_offroad``.

``travel_for_point`` does the same for one live fire with a single request; when OSRM cannot be reached it falls back
to straight-line distance x the median detour of nearby routed grid points (or a national default), flagged
``estimated``.

The server is $OSRM_URL (default: the public demo server, which allows about one request a second and 100
coordinates per table; the full build is meant for a local OSRM, see docs/osrm.md). OSRM takes lon,lat.

CLI:
    python -m src.travel_time sample --state NV --limit 200     # small real check, prints a summary
    python -m src.travel_time build                             # every fire in the feature table (local OSRM)
"""
import argparse
import contextlib
import functools
import hashlib
import json
import logging
import os
import re
import shutil
import ssl
import subprocess
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

EARTH_KM = 6371.0
KM_PER_DEG_LAT = np.pi * EARTH_KM / 180
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / 'supervised_learning' / 'cache' / 'travel'

PUBLIC_OSRM = 'https://router.project-osrm.org'
ENV_URL = 'OSRM_URL'
ENV_MAX_COORDS = 'OSRM_MAX_COORDS'            # coordinates per table request (osrm-routed --max-table-size)
ENV_MIN_INTERVAL = 'OSRM_MIN_INTERVAL'        # seconds between requests
PUBLIC_MAX_COORDS = 100
LOCAL_MAX_COORDS = 1000
PUBLIC_MIN_INTERVAL = 1.1
USER_AGENT = 'far-from-help/1.0 (capstone research)'

MAX_SNAP_KM = 2.0             # grid point further than this from a road = off-road start (same as src/siting.py)
OFFROAD_KMH = 15.0            # speed over the off-road leg between the snapped road point and the fire
LOCAL_KMH = 40.0              # speed for the straight-line remainder between the grid point and the fire
MAX_KMH = 110.0               # no fire is reached faster than this straight-line speed
MIN_STRAIGHT_KM = 0.5         # detour ratios use at least this straight distance (no blow-up next to a station)
MIN_SPACING_KM = 0.5
DEFAULT_DETOUR = 1.35         # fallback road km / straight km when nothing nearby has been routed
DEFAULT_KMH = 55.0            # fallback average road speed
MIN_PAIRS = 20                # routed station-point pairs needed before their medians replace the defaults
FALLBACK_RADIUS_KM = 150.0    # routed grid points this close inform a live fire's fallback
RETRIES = 5
BACKOFF_S = 2.0
FLUSH_EVERY = 25              # table requests between parquet writes
CELL_BASE = 10 ** 7           # cell id = row * CELL_BASE + (column + CELL_BASE // 2)
BLOCK = 8                     # cells are routed in BLOCK x BLOCK groups so neighbours share stations
LIVE_TIMEOUT_S = 10.0
log = logging.getLogger('travel_time')


def feature_names(k: int = 3) -> list[str]:
    """Model input columns produced by `travel_features` (and the numeric keys of `travel_for_point`)."""
    return (['tt_min_1', 'road_km_1', 'detour_1'] + [f'tt_min_{r}' for r in range(2, k + 1)]
            + [f'tt_min_{k}_mean', 'snap_km', 'tt_offroad', 'tt_reachable', 'tt_estimated'])


# --------------------------------------------------------------------------------------------------------- geometry

def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    la1, lo1, la2, lo2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def _check_coords(lats, lons) -> tuple[np.ndarray, np.ndarray]:
    lat, lon = np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)
    if lat.shape != lon.shape or lat.ndim != 1:
        raise ValueError('lats and lons must be 1-D arrays of the same length')
    if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
        raise ValueError('lats and lons must be finite')
    if (np.abs(lat) > 89).any() or (np.abs(lon) > 180).any():
        raise ValueError('coordinates out of range (lat within +-89, lon within +-180)')
    return lat, lon


def _cells(lat: np.ndarray, lon: np.ndarray, spacing_km: float):
    """Cell row/column and the cell centre for each point; a row's columns are spaced at the row's own latitude."""
    i = np.floor(lat * KM_PER_DEG_LAT / spacing_km).astype(np.int64)
    lat_c = (i + 0.5) * spacing_km / KM_PER_DEG_LAT
    km_per_deg_lon = KM_PER_DEG_LAT * np.cos(np.radians(lat_c))
    j = np.floor(lon * km_per_deg_lon / spacing_km).astype(np.int64)
    lon_c = (j + 0.5) * spacing_km / km_per_deg_lon
    return i, j, lat_c, lon_c


def _cell_id(i: np.ndarray, j: np.ndarray) -> np.ndarray:
    return i * CELL_BASE + (j + CELL_BASE // 2)


def build_grid(lats, lons, spacing_km: float = 3.0) -> pd.DataFrame:
    """One point per occupied `spacing_km` square cell: columns cell, lat, lon, n_fires, spacing_km.

    Cells are fixed on the globe (not on the input), so any subset of fires maps to the same cells and the route
    cache is shared. Rows are ordered in BLOCK x BLOCK groups so consecutive points share nearby stations.
    """
    if not spacing_km >= MIN_SPACING_KM:
        raise ValueError(f'spacing_km must be at least {MIN_SPACING_KM}')
    lat, lon = _check_coords(lats, lons)
    i, j, lat_c, lon_c = _cells(lat, lon, spacing_km)
    df = pd.DataFrame({'cell': _cell_id(i, j), 'i': i, 'j': j, 'lat': lat_c, 'lon': lon_c})
    grid = df.groupby('cell', sort=False).agg(i=('i', 'first'), j=('j', 'first'), lat=('lat', 'first'),
                                              lon=('lon', 'first'), n_fires=('lat', 'size')).reset_index()
    grid = grid.assign(bi=grid['i'] // BLOCK, bj=grid['j'] // BLOCK).sort_values(['bi', 'bj', 'i', 'j'])
    return grid[['cell', 'lat', 'lon', 'n_fires']].assign(spacing_km=float(spacing_km)).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------------- OSRM

def resolve_url(osrm_url: str | None = None) -> str:
    """Server root: `osrm_url`, else $OSRM_URL, else the public demo server (a trailing /table/... is dropped)."""
    url = (osrm_url or os.environ.get(ENV_URL) or PUBLIC_OSRM).strip().rstrip('/')
    if '/table/' in url:
        url = url.split('/table/')[0]
    if not url.startswith(('http://', 'https://')):
        raise ValueError(f'OSRM url must start with http:// or https://, got {url!r}')
    return url


def _is_public(url: str) -> bool:
    return 'router.project-osrm.org' in url


class OsrmTable:
    """OSRM Table requests with a polite rate limit, retries with exponential backoff, and a request counter."""

    def __init__(self, osrm_url: str | None = None, client: httpx.Client | None = None,
                 max_coords: int | None = None, min_interval: float | None = None, timeout: float = 120.0,
                 retries: int = RETRIES, sleep=None) -> None:
        self.url = resolve_url(osrm_url)
        public = _is_public(self.url)
        self.max_coords = int(max_coords or os.environ.get(ENV_MAX_COORDS)
                              or (PUBLIC_MAX_COORDS if public else LOCAL_MAX_COORDS))
        if self.max_coords < 2:
            raise ValueError('max_coords must be at least 2')
        env_interval = os.environ.get(ENV_MIN_INTERVAL)
        self.min_interval = float(min_interval if min_interval is not None
                                  else env_interval if env_interval else PUBLIC_MIN_INTERVAL if public else 0.0)
        self.client = client or httpx.Client(timeout=timeout, headers={'User-Agent': USER_AGENT},
                                             verify=ssl.create_default_context())
        self.retries, self.sleep = retries, sleep or (lambda s: time.sleep(s))
        self.requests, self._last = 0, 0.0

    def _get(self, url: str, params: dict) -> dict:
        for attempt in range(self.retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self.sleep(wait)
            self._last = time.monotonic()
            self.requests += 1
            try:
                resp = self.client.get(url, params=params)
            except httpx.TransportError as err:
                problem = f'{type(err).__name__}: {err}'
            else:
                if resp.status_code == 429 or resp.status_code >= 500:
                    problem = f'HTTP {resp.status_code}'
                else:
                    body = resp.json() if resp.headers.get('content-type', '').startswith('application/json') \
                        else {}
                    if resp.status_code >= 400 or body.get('code') != 'Ok':
                        raise OsrmError(body.get('code') or f'HTTP {resp.status_code}', body.get('message', ''))
                    return body
            if attempt + 1 < self.retries:
                delay = BACKOFF_S * 2 ** attempt
                log.warning('OSRM %s, retrying in %.0f s (%d/%d)', problem, delay, attempt + 1, self.retries)
                self.sleep(delay)
        raise OsrmUnavailable(f'OSRM at {self.url} failed {self.retries} times: {problem}')

    def table(self, src_lat, src_lon, dst_lat, dst_lon) -> dict:
        """Durations (min) and road distances (km) from every source to every destination, NaN where unreachable,
        plus each destination's snap distance (km) and snapped lat/lon."""
        n_src = len(src_lat)
        lats = np.concatenate([src_lat, dst_lat])
        lons = np.concatenate([src_lon, dst_lon])
        if len(lats) > self.max_coords:
            raise ValueError(f'{len(lats)} coordinates exceed the table limit of {self.max_coords}')
        coords = ';'.join(f'{x:.6f},{y:.6f}' for x, y in zip(lons, lats))       # OSRM wants lon,lat
        params = {'sources': ';'.join(map(str, range(n_src))),
                  'destinations': ';'.join(map(str, range(n_src, len(lats)))),
                  'annotations': 'duration,distance'}
        body = self._get(f'{self.url}/table/v1/driving/{coords}', params)

        def matrix(key: str, scale: float) -> np.ndarray:
            rows = body.get(key) or [[None] * len(dst_lat)] * n_src
            return np.array([[np.nan if v is None else v / scale for v in row] for row in rows], dtype=float)

        dests, srcs = body['destinations'], body.get('sources') or []
        src_snap = np.array([(d.get('distance') or 0.0) / 1000 for d in srcs]) if len(srcs) == n_src             else np.full(n_src, np.nan)
        return {'minutes': matrix('durations', 60.0), 'road_km': matrix('distances', 1000.0),
                'src_snap_km': src_snap,
                'snap_km': np.array([(d.get('distance') or 0.0) / 1000 for d in dests]),
                'snap_lat': np.array([d['location'][1] for d in dests]),
                'snap_lon': np.array([d['location'][0] for d in dests])}


class OsrmError(RuntimeError):
    """OSRM answered but refused the request (bad query, too big, no route data)."""

    def __init__(self, code: str, message: str = '') -> None:
        super().__init__(f'OSRM {code}: {message}'.rstrip(': '))
        self.code = code


class OsrmUnavailable(RuntimeError):
    """OSRM could not be reached (or kept failing) after all retries."""


# ------------------------------------------------------------------------------------------------------- grid routes

def _station_key(stations_lat: np.ndarray, stations_lon: np.ndarray) -> str:
    coords = np.round(np.column_stack([stations_lat, stations_lon]), 5)
    return hashlib.sha1(coords.tobytes()).hexdigest()[:10]


def _nearest(lat, lon, stations_lat, stations_lon, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(straight km, station index) to the k nearest stations, nearest first."""
    if len(stations_lat) < k:
        raise ValueError(f'need at least k={k} stations, got {len(stations_lat)}')
    tree = BallTree(np.radians(np.column_stack([stations_lat, stations_lon])), metric='haversine')
    dist, idx = tree.query(np.radians(np.column_stack([lat, lon])), k=k)
    return dist * EARTH_KM, idx


def _route_columns(k: int) -> list[str]:
    per = [f'st{r}_{c}' for r in range(1, k + 1) for c in ('id', 'km', 'road_km', 'min')]
    return ['cell', 'lat', 'lon', 'snap_km', 'snap_lat', 'snap_lon', 'status'] + per


def _chunks(st_idx: np.ndarray, max_coords: int):
    """Split grid rows into requests: each holds its points plus the union of their stations, within max_coords."""
    start, stations = 0, set()
    for r in range(len(st_idx)):
        new = stations | set(st_idx[r].tolist())
        if r > start and (r - start + 1) + len(new) > max_coords:
            yield start, r
            start, new = r, set(st_idx[r].tolist())
        stations = new
    if len(st_idx):
        yield start, len(st_idx)


def _route_chunk(osrm: OsrmTable, lat, lon, st_idx, st_km, stations_lat, stations_lon) -> dict:
    """Route one chunk of grid points; returns the per-point columns of `_route_columns`."""
    uniq = np.unique(st_idx)
    pos = np.searchsorted(uniq, st_idx)                              # station column of each (point, rank)
    t = osrm.table(stations_lat[uniq], stations_lon[uniq], lat, lon)  # stations -> points (the engine's direction)
    rows = np.arange(len(lat))[:, None]
    minutes, road = t['minutes'].T[rows, pos], t['road_km'].T[rows, pos]
    out = {'snap_km': t['snap_km'], 'snap_lat': t['snap_lat'], 'snap_lon': t['snap_lon'],
           'status': np.full(len(lat), 'ok', dtype=object)}
    for r in range(st_idx.shape[1]):
        out.update({f'st{r + 1}_id': st_idx[:, r], f'st{r + 1}_km': st_km[:, r],
                    f'st{r + 1}_road_km': road[:, r], f'st{r + 1}_min': minutes[:, r]})
    return out


def _failed_chunk(n: int, st_idx, st_km, status: str) -> dict:
    nan = np.full(n, np.nan)
    out = {'snap_km': nan, 'snap_lat': nan, 'snap_lon': nan, 'status': np.full(n, status, dtype=object)}
    for r in range(st_idx.shape[1]):
        out.update({f'st{r + 1}_id': st_idx[:, r], f'st{r + 1}_km': st_km[:, r],
                    f'st{r + 1}_road_km': nan, f'st{r + 1}_min': nan})
    return out


def source_tag(osrm_url: str | None = None) -> str:
    """Cache tag for a server: 'public' for the demo server, else 'local' (state builds pass 'osrm-<extract>')."""
    return 'public' if _is_public(resolve_url(osrm_url)) else 'local'


def _cache_folder(cache_dir, spacing_km: float, k: int, key: str, source: str | None = None) -> Path:
    """Route cache folder; `source` keeps results from different servers / extracts apart."""
    return Path(cache_dir) / (f'grid_s{spacing_km:g}_k{k}_{key}' + (f'_{source}' if source else ''))


def _read_parts(folder: Path, k: int) -> pd.DataFrame:
    parts = sorted(folder.glob('part-*.parquet'))
    if not parts:
        return pd.DataFrame(columns=_route_columns(k))
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).drop_duplicates('cell', keep='last')


def route_grid(grid: pd.DataFrame, stations_lat, stations_lon, osrm_url: str | None = None, k: int = 3,
               cache_dir=DEFAULT_CACHE, *, client: httpx.Client | None = None, max_coords: int | None = None,
               min_interval: float | None = None, flush_every: int = FLUSH_EVERY,
               max_requests: int | None = None, osrm: OsrmTable | None = None,
               source: str | None = None) -> pd.DataFrame:
    """Route every grid point from its k straight-line-nearest stations; one row per grid row, in grid order.

    Columns: cell, lat, lon, snap_km (grid point to the road OSRM snapped it to), snap_lat, snap_lon, status ('ok',
    'failed' = OSRM refused that request, 'skipped' = not routed because max_requests ran out) and per station rank r
    (straight-line order): st{r}_id (row in the station arrays), st{r}_km (straight), st{r}_road_km and st{r}_min
    (OSRM road distance and driving time to the snapped point, NaN when unreachable).

    Results are cached in parquet parts under cache_dir/grid_s{spacing}_k{k}_{station hash}_{source}/ every
    `flush_every` requests, so a stopped build resumes with the cells still missing. `source` defaults to
    `source_tag` of the server, so public-server samples never mix with a local build. Raises OsrmUnavailable when the server cannot
    be reached after retries (what was routed so far is saved first).
    """
    if k < 1:
        raise ValueError('k must be at least 1')
    s_lat, s_lon = _check_coords(stations_lat, stations_lon)
    spacing = float(grid['spacing_km'].iloc[0]) if len(grid) else 0.0
    source = source or source_tag(osrm.url if osrm else osrm_url)
    folder = _cache_folder(cache_dir, spacing, k, _station_key(s_lat, s_lon), source)
    folder.mkdir(parents=True, exist_ok=True)
    done = _read_parts(folder, k)
    done = done[done['status'] != 'skipped']
    todo = grid[~grid['cell'].isin(done['cell'])].reset_index(drop=True)
    skipped = pd.DataFrame(columns=_route_columns(k))
    if len(todo):
        osrm = osrm or OsrmTable(osrm_url, client=client, max_coords=max_coords, min_interval=min_interval)
        log.info('%d of %d grid points cached; routing %d with %s (k=%d, %d coords/request)',
                 len(grid) - len(todo), len(grid), len(todo), osrm.url, k, osrm.max_coords)
        skipped = _route_todo(todo, s_lat, s_lon, k, osrm, folder, flush_every, max_requests)
        done = _read_parts(folder, k)
    routed = pd.concat([done, skipped], ignore_index=True) if len(skipped) else done
    out = grid[['cell']].merge(routed.drop(columns=['lat', 'lon']), on='cell', how='left')
    out.insert(1, 'lat', grid['lat'].to_numpy())
    out.insert(2, 'lon', grid['lon'].to_numpy())
    return out[_route_columns(k)]


def _route_todo(todo: pd.DataFrame, s_lat, s_lon, k: int, osrm: OsrmTable, folder: Path, flush_every: int,
                max_requests: int | None) -> pd.DataFrame:
    """Route `todo` chunk by chunk, flushing parts to `folder`; returns the rows left unrouted (status 'skipped')."""
    lat, lon = todo['lat'].to_numpy(), todo['lon'].to_numpy()
    st_km, st_idx = _nearest(lat, lon, s_lat, s_lon, k)
    # one request also holds the station coordinates, so leave room for at least k of them
    chunks = list(_chunks(st_idx, max(osrm.max_coords, k + 1)))
    pending: list[pd.DataFrame] = []
    t0, start_requests = time.time(), osrm.requests

    def flush() -> None:
        if pending:
            pd.concat(pending, ignore_index=True).to_parquet(folder / f'part-{time.time_ns()}.parquet', index=False)
            pending.clear()

    for n, (a, b) in enumerate(chunks, 1):
        if max_requests is not None and osrm.requests - start_requests >= max_requests:
            log.warning('stopped after %d requests (max_requests); %d grid points left unrouted',
                        max_requests, len(todo) - a)
            flush()
            rest = todo.iloc[a:]
            return pd.DataFrame({'cell': rest['cell'].to_numpy(), 'lat': lat[a:], 'lon': lon[a:],
                                 **_failed_chunk(len(rest), st_idx[a:], st_km[a:], 'skipped')})
        try:
            cols = _route_chunk(osrm, lat[a:b], lon[a:b], st_idx[a:b], st_km[a:b], s_lat, s_lon)
        except OsrmError as err:
            if err.code == 'TooBig':
                flush()
                raise ValueError(f'{err}: lower {ENV_MAX_COORDS} or raise osrm-routed --max-table-size') from err
            log.warning('chunk %d (%d points) refused: %s', n, b - a, err)
            cols = _failed_chunk(b - a, st_idx[a:b], st_km[a:b], 'failed')
        except OsrmUnavailable:
            flush()
            raise
        pending.append(pd.DataFrame({'cell': todo['cell'].to_numpy()[a:b], 'lat': lat[a:b], 'lon': lon[a:b],
                                     **cols}))
        if n % flush_every == 0 or n == len(chunks):
            flush()
            rate = (time.time() - t0) / n
            log.info('routed %d/%d requests, %d/%d points (%.0f s elapsed, ~%.0f s left)',
                     n, len(chunks), b, len(todo), time.time() - t0, rate * (len(chunks) - n))
    flush()
    return pd.DataFrame(columns=_route_columns(k))


# ---------------------------------------------------------------------------------------------------------- features

def _fallback_rates(detour_pairs: np.ndarray, kmh_pairs: np.ndarray) -> tuple[float, float]:
    """Median detour and road speed from routed pairs, or the national defaults when there are too few."""
    detour_pairs, kmh_pairs = detour_pairs[np.isfinite(detour_pairs)], kmh_pairs[np.isfinite(kmh_pairs)]
    detour = float(np.median(detour_pairs)) if len(detour_pairs) >= MIN_PAIRS else DEFAULT_DETOUR
    kmh = float(np.median(kmh_pairs)) if len(kmh_pairs) >= MIN_PAIRS else DEFAULT_KMH
    return detour, kmh


def _pair_rates(straight_km: np.ndarray, road_km: np.ndarray, minutes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per routed pair: road km / straight km and road km/h (pairs closer than 1 km are left out)."""
    ok = np.isfinite(road_km) & np.isfinite(minutes) & (straight_km >= 1.0) & (minutes > 0)
    return road_km[ok] / straight_km[ok], road_km[ok] / (minutes[ok] / 60)


def _assemble(d_fire: np.ndarray, road: np.ndarray, minutes: np.ndarray, snap_km: np.ndarray,
              detour: float, kmh: float, k: int) -> pd.DataFrame:
    """Feature table from (n, k) fire-level road km and minutes (NaN = unreachable) and the straight km d_fire."""
    reachable = np.isfinite(minutes)
    n_reach = reachable.sum(axis=1)
    estimated = n_reach == 0
    road = np.where(estimated[:, None], d_fire * detour, road)
    minutes = np.where(estimated[:, None], d_fire * detour / kmh * 60, minutes)
    order = np.argsort(np.where(np.isfinite(minutes), minutes, np.inf), axis=1)
    rows = np.arange(len(d_fire))[:, None]
    m_sorted, road_sorted, d_sorted = minutes[rows, order], road[rows, order], d_fire[rows, order]
    out = {'tt_min_1': m_sorted[:, 0], 'road_km_1': road_sorted[:, 0],
           'detour_1': road_sorted[:, 0] / np.maximum(d_sorted[:, 0], MIN_STRAIGHT_KM)}
    out.update({f'tt_min_{r}': m_sorted[:, r - 1] for r in range(2, k + 1)})
    with np.errstate(invalid='ignore'):
        out[f'tt_min_{k}_mean'] = np.nanmean(np.where(np.isfinite(minutes), minutes, np.nan), axis=1)
    snap = np.where(np.isfinite(snap_km), snap_km, np.nan)
    out.update({'snap_km': snap, 'tt_offroad': (np.nan_to_num(snap) > MAX_SNAP_KM).astype('int8'),
                'tt_reachable': np.where(estimated, 0, n_reach).astype('int8'),
                'tt_estimated': estimated.astype('int8')})
    return pd.DataFrame(out)[feature_names(k)]


def _fire_level(d_fire, d_grid, road_grid, min_grid, snap_km) -> tuple[np.ndarray, np.ndarray]:
    """Carry routed grid values to the fire: + off-road snap leg + signed straight-line remainder."""
    snap = np.nan_to_num(snap_km)[:, None]
    delta = d_fire - d_grid
    road = np.maximum(road_grid + snap + delta, d_fire)
    minutes = np.maximum(min_grid + snap / OFFROAD_KMH * 60 + delta / LOCAL_KMH * 60, d_fire / MAX_KMH * 60)
    return road, minutes        # NaN stays NaN (unreachable)


def travel_features(lats, lons, stations_lat, stations_lon, osrm_url: str | None = None, cache_dir=DEFAULT_CACHE,
                    spacing_km: float = 3.0, k: int = 3, **route_kw) -> pd.DataFrame:
    """Road travel features for each fire, aligned row-for-row with the inputs (RangeIndex), columns feature_names(k).

    Extra keyword arguments go to `route_grid` (client, max_coords, min_interval, max_requests, ...). Fires whose
    cell could not be routed or reach none of its k stations get straight-line x the run's median detour, at its
    median road speed, with tt_estimated = 1.
    """
    lat, lon = _check_coords(lats, lons)
    s_lat, s_lon = _check_coords(stations_lat, stations_lon)
    if len(lat) == 0:
        return pd.DataFrame(columns=feature_names(k))
    grid = build_grid(lat, lon, spacing_km)
    routes = route_grid(grid, s_lat, s_lon, osrm_url, k, cache_dir, **route_kw)
    return _features_from_routes(lat, lon, s_lat, s_lon, routes, spacing_km, k)


def _fire_routes(lat, lon, s_lat, s_lon, routes: pd.DataFrame, spacing_km: float, k: int) -> dict:
    """Each fire's cell row of `routes` as (n, k) arrays: ids, d_fire, d_grid, road_grid, min_grid, plus snap."""
    i, j, _, _ = _cells(lat, lon, spacing_km)
    pos = pd.Index(routes['cell']).get_indexer(_cell_id(i, j))
    r = routes.iloc[pos].reset_index(drop=True)
    ids = np.column_stack([r[f'st{q}_id'].to_numpy(dtype=np.int64) for q in range(1, k + 1)])
    out = {c: np.column_stack([r[f'st{q}_{c}'].to_numpy(dtype=float) for q in range(1, k + 1)])
           for c in ('km', 'road_km', 'min')}
    return {'pos': pos, 'ids': ids, 'd_fire': haversine_km(lat[:, None], lon[:, None], s_lat[ids], s_lon[ids]),
            'd_grid': out['km'], 'road_grid': out['road_km'], 'min_grid': out['min'],
            'snap': r['snap_km'].to_numpy(dtype=float)}


def _features_from_routes(lat, lon, s_lat, s_lon, routes: pd.DataFrame, spacing_km: float, k: int) -> pd.DataFrame:
    f = _fire_routes(lat, lon, s_lat, s_lon, routes, spacing_km, k)
    road, minutes = _fire_level(f['d_fire'], f['d_grid'], f['road_grid'], f['min_grid'], f['snap'])
    detour, kmh = _fallback_rates(*_pair_rates(f['d_grid'].ravel(), f['road_grid'].ravel(), f['min_grid'].ravel()))
    return _assemble(f['d_fire'], road, minutes, f['snap'], detour, kmh, k)


@functools.lru_cache(maxsize=4)
def _cached_pairs(cache_dir: str) -> pd.DataFrame:
    """Every routed (grid point, station) pair under cache_dir: lat, lon, detour, kmh (read once per process)."""
    frames = []
    for part in Path(cache_dir).glob('grid_*/part-*.parquet'):
        g = pd.read_parquet(part)
        for q in range(1, 10):
            if f'st{q}_km' not in g:
                break
            det, kmh = _pair_rates(g[f'st{q}_km'].to_numpy(float), g[f'st{q}_road_km'].to_numpy(float),
                                   g[f'st{q}_min'].to_numpy(float))
            ok = (np.isfinite(g[f'st{q}_road_km']) & np.isfinite(g[f'st{q}_min']) & (g[f'st{q}_km'] >= 1.0)
                  & (g[f'st{q}_min'] > 0)).to_numpy()
            frames.append(pd.DataFrame({'lat': g['lat'].to_numpy()[ok], 'lon': g['lon'].to_numpy()[ok],
                                        'detour': det, 'kmh': kmh}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=['lat', 'lon', 'detour', 'kmh'])


def regional_rates(lat: float, lon: float, cache_dir=DEFAULT_CACHE) -> tuple[float, float]:
    """Median detour and road speed of routed grid points within FALLBACK_RADIUS_KM, else the national defaults."""
    try:
        pairs = _cached_pairs(str(cache_dir))
    except (OSError, ValueError) as err:
        log.warning('could not read travel cache %s: %s', cache_dir, err)
        return DEFAULT_DETOUR, DEFAULT_KMH
    if pairs.empty:
        return DEFAULT_DETOUR, DEFAULT_KMH
    near = haversine_km(lat, lon, pairs['lat'].to_numpy(float), pairs['lon'].to_numpy(float)) <= FALLBACK_RADIUS_KM
    return _fallback_rates(pairs['detour'].to_numpy(float)[near], pairs['kmh'].to_numpy(float)[near])


def travel_for_point(lat: float, lon: float, stations_lat, stations_lon, osrm_url: str | None = None, *, k: int = 3,
                     cache_dir=DEFAULT_CACHE, client: httpx.Client | None = None,
                     timeout: float = LIVE_TIMEOUT_S) -> dict:
    """Travel features for one live fire with one table request (no grid, no rate-limit wait).

    Returns the feature_names(k) values plus 'estimated' (True when OSRM was unreachable or refused, or no station
    is reachable: straight-line x the regional median detour), 'offroad', 'snap_lat', 'snap_lon', 'station_lat',
    'station_lon' (the fastest station) and 'note'.
    """
    p_lat, p_lon = _check_coords([lat], [lon])
    s_lat, s_lon = _check_coords(stations_lat, stations_lon)
    d_km, idx = _nearest(p_lat, p_lon, s_lat, s_lon, k)
    road = minutes = np.full((1, k), np.nan)
    snap, snap_lat, snap_lon, note = np.array([np.nan]), None, None, ''
    try:
        osrm = OsrmTable(osrm_url, client=client, max_coords=max(k + 1, PUBLIC_MAX_COORDS), min_interval=0.0,
                         timeout=timeout, retries=1)
        t = osrm.table(s_lat[idx[0]], s_lon[idx[0]], p_lat, p_lon)
        snap, snap_lat, snap_lon = t['snap_km'], float(t['snap_lat'][0]), float(t['snap_lon'][0])
        road, minutes = _fire_level(d_km, d_km, t['road_km'].T, t['minutes'].T, snap)
    except (OsrmError, OsrmUnavailable, httpx.HTTPError, ValueError, KeyError) as err:
        note = f'OSRM unavailable, estimated from straight-line distance: {err}'
        log.warning('%s', note)
    detour, kmh = regional_rates(float(p_lat[0]), float(p_lon[0]), cache_dir)
    feats = _assemble(d_km, road, minutes, snap, detour, kmh, k).iloc[0]
    best = int(np.argmin(np.where(np.isfinite(minutes[0]), minutes[0], d_km[0] * 1e6)))
    out = {c: (int(v) if c in ('tt_offroad', 'tt_reachable', 'tt_estimated') else
               None if not np.isfinite(v) else round(float(v), 4)) for c, v in feats.items()}
    if out['tt_estimated'] and not note:
        note = 'no nearby station reachable by road; estimated from straight-line distance'
    return {**out, 'estimated': bool(out['tt_estimated']), 'offroad': bool(out['tt_offroad']),
            'snap_lat': snap_lat, 'snap_lon': snap_lon, 'station_lat': float(s_lat[idx[0, best]]),
            'station_lon': float(s_lon[idx[0, best]]), 'note': note}


# ------------------------------------------------------------------------------------------- per-state local build
# A US-wide OSRM needs ~64 GB RAM. `build_states` instead builds one Geofabrik state extract at a time (download ->
# extract/partition/customize -> serve -> route that state's grid -> stop -> delete), records progress in a JSON file
# and writes one parquet per state; `assemble_states` joins them. See docs/osrm.md.

GEOFABRIK = 'https://download.geofabrik.de'
OSRM_IMAGE = 'ghcr.io/project-osrm/osrm-backend:latest'
DEFAULT_WORKDIR = Path(os.environ.get('OSRM_WORKDIR', r'C:\osrm'))
STATES_DIR = 'states'                       # per-state parquets under the cache dir
PROGRESS_FILE = 'build_states_progress.json'
STATION_MAX_SNAP_KM = 2.0     # a station snapping further than this is outside the extract: its pair is estimated
POINT_MAX_SNAP_KM = 25.0      # a grid point snapping further than this is outside the extract: all pairs estimated
READY_TIMEOUT_S = 900.0
STEP_TIMEOUT_S = 6 * 3600
MIN_FREE_GB = 10.0            # never let a build take the disk below this
DISK_FACTOR = 10.0            # an extract's .osrm files take up to ~10x its .osm.pbf (measured ~6-8x)
BUILD_PORT = 5055              # not 5000, which other local services often hold
_US = 'north-america/us/'
_STATE_NAMES = {
    'AL': 'alabama', 'AK': 'alaska', 'AZ': 'arizona', 'AR': 'arkansas', 'CO': 'colorado', 'CT': 'connecticut',
    'DE': 'delaware', 'DC': 'district-of-columbia', 'FL': 'florida', 'GA': 'georgia', 'HI': 'hawaii', 'ID': 'idaho',
    'IL': 'illinois', 'IN': 'indiana', 'IA': 'iowa', 'KS': 'kansas', 'KY': 'kentucky', 'LA': 'louisiana',
    'ME': 'maine', 'MD': 'maryland', 'MA': 'massachusetts', 'MI': 'michigan', 'MN': 'minnesota',
    'MS': 'mississippi', 'MO': 'missouri', 'MT': 'montana', 'NE': 'nebraska', 'NV': 'nevada',
    'NH': 'new-hampshire', 'NJ': 'new-jersey', 'NM': 'new-mexico', 'NY': 'new-york', 'NC': 'north-carolina',
    'ND': 'north-dakota', 'OH': 'ohio', 'OK': 'oklahoma', 'OR': 'oregon', 'PA': 'pennsylvania', 'PR': 'puerto-rico',
    'RI': 'rhode-island', 'SC': 'south-carolina', 'SD': 'south-dakota', 'TN': 'tennessee', 'TX': 'texas',
    'UT': 'utah', 'VT': 'vermont', 'VA': 'virginia', 'WA': 'washington', 'WV': 'west-virginia', 'WI': 'wisconsin',
    'WY': 'wyoming', 'VI': 'us-virgin-islands'}
# Geofabrik extract paths per state. California (1.3 GB) is too big for a 16 GB machine, so it uses its two halves;
# each CA grid point takes the half it snaps closest in.
STATE_EXTRACTS = {code: [_US + name] for code, name in _STATE_NAMES.items()}
STATE_EXTRACTS['CA'] = [_US + 'california/norcal', _US + 'california/socal']
STATE_EXTRACTS['GU'] = ['australia-oceania/american-oceania']


class OsrmBuildError(RuntimeError):
    """Building or serving one extract failed (e.g. osrm-extract ran out of memory)."""


def _slug(unit: str) -> str:
    return unit.rstrip('/').split('/')[-1]


def order_states(fire_counts: dict, sizes: dict) -> list[str]:
    """States ordered by fires per extract byte (most fires, lightest extracts first); unknown sizes go last."""
    def ratio(code):
        size = sum(sizes.get(u) or 0 for u in STATE_EXTRACTS.get(code, []))
        return fire_counts[code] / size if size else -1.0
    return sorted(fire_counts, key=lambda c: (-ratio(c), -fire_counts[c], c))


def load_progress(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {'units': {}, 'states': {}, 'sizes': {}}
    data = json.loads(path.read_text(encoding='utf-8'))
    return {key: data.get(key, {}) for key in ('units', 'states', 'sizes')}


def save_progress(path: Path, progress: dict) -> None:
    """Atomic write so a crash never leaves a half-written progress file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(progress, indent=1, sort_keys=True, default=float), encoding='utf-8')
    os.replace(tmp, path)


def station_snaps(osrm: OsrmTable, ids: np.ndarray, s_lat, s_lon, anchor_lat: float, anchor_lon: float) -> pd.Series:
    """Snap distance (km) of each station id to the served extract (sources of a table to one anchor point)."""
    ids = np.unique(np.asarray(ids, dtype=np.int64))
    out, step = [], max(osrm.max_coords - 1, 1)
    for a in range(0, len(ids), step):
        part = ids[a:a + step]
        t = osrm.table(s_lat[part], s_lon[part], np.array([anchor_lat]), np.array([anchor_lon]))
        out.append(t['src_snap_km'])
    return pd.Series(np.concatenate(out) if out else np.array([]), index=ids, name='snap_km')


def parse_poly(text: str) -> list[np.ndarray]:
    """Rings of an Osmosis .poly file (Geofabrik extract boundary) as (n, 2) lon, lat arrays (holes included)."""
    rings, ring, lines = [], None, [ln.strip() for ln in text.splitlines()]
    for ln in lines[1:]:                                   # first line is the polygon name
        if not ln:
            continue
        if ln == 'END':
            if ring is not None:
                rings.append(np.array(ring, dtype=float).reshape(-1, 2))
            ring = None
        elif ring is None:
            ring = []                                      # section header (name, '!' = hole)
        else:
            ring.append([float(v) for v in ln.split()[:2]])
    return [r for r in rings if len(r) >= 3]


def in_poly(lat, lon, rings: list[np.ndarray]) -> np.ndarray:
    """Even-odd point-in-polygon over all rings (so holes are excluded)."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    inside = np.zeros(lat.shape, dtype=bool)
    for ring in rings:
        x1, y1 = ring[:, 0], ring[:, 1]
        x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
        for a, b, c, d in zip(x1, y1, x2, y2):
            crosses = (b > lat) != (d > lat)
            with np.errstate(divide='ignore', invalid='ignore'):
                x_at = a + (lat - b) * (c - a) / (d - b)
            inside ^= crosses & (lon < x_at)
    return inside


def _pick_units(unit_routes: list[pd.DataFrame]) -> tuple[pd.DataFrame, np.ndarray]:
    """Per grid row, the unit whose snap is smallest (rows aligned across units); returns routes and unit index."""
    snaps = np.column_stack([np.nan_to_num(r['snap_km'].to_numpy(float), nan=np.inf) for r in unit_routes])
    best = snaps.argmin(axis=1)
    picked = unit_routes[0].copy()
    for u, r in enumerate(unit_routes[1:], 1):
        rows = best == u
        for col in picked.columns:
            picked.loc[rows, col] = r.loc[rows, col]
    return picked, best


def state_features(lat, lon, stations_lat, stations_lon, unit_routes: list[pd.DataFrame],
                   unit_snaps: list[pd.Series], spacing_km: float = 3.0, k: int = 3,
                   unit_rings: list | None = None) -> pd.DataFrame:
    """Fire features from one or more extracts' routes for the same grid (one row per fire, RangeIndex).

    Each grid point uses the extract it snaps closest in. A pair whose station is not in that extract or whose point
    is not (snap > POINT_MAX_SNAP_KM) is not trusted: it gets the
    state's median detour and speed x straight-line distance and counts in `tt_border_est`. `tt_reachable` counts
    only routed pairs; `tt_estimated` = 1 when no pair was routed. A station counts as in the extract when it snaps
    within STATION_MAX_SNAP_KM, or lies inside the extract's boundary (`unit_rings`, Geofabrik .poly) and snaps within
    POINT_MAX_SNAP_KM (remote in-state stations).
    """
    lat, lon = _check_coords(lat, lon)
    s_lat, s_lon = _check_coords(stations_lat, stations_lon)
    routes, best = _pick_units(unit_routes)
    f = _fire_routes(lat, lon, s_lat, s_lon, routes, spacing_km, k)
    unit = best[f['pos']]
    st_snap = np.full(f['ids'].shape, np.inf)
    st_limit = np.full(f['ids'].shape, STATION_MAX_SNAP_KM)
    for u, snaps in enumerate(unit_snaps):
        rows = unit == u
        ids = f['ids'][rows]
        st_snap[rows] = snaps.reindex(ids.ravel()).fillna(np.inf).to_numpy().reshape(-1, k)
        rings = unit_rings[u] if unit_rings else None
        if rings:
            inside = in_poly(s_lat[ids], s_lon[ids], rings)
            st_limit[rows] = np.where(inside, POINT_MAX_SNAP_KM, STATION_MAX_SNAP_KM)
    point_out = np.nan_to_num(f['snap'], nan=0.0) > POINT_MAX_SNAP_KM
    outside = (st_snap > st_limit) | point_out[:, None]
    road_grid = np.where(outside, np.nan, f['road_grid'])
    min_grid = np.where(outside, np.nan, f['min_grid'])
    snap = np.where(point_out, np.nan, f['snap'])
    road, minutes = _fire_level(f['d_fire'], f['d_grid'], road_grid, min_grid, snap)
    detour, kmh = _fallback_rates(*_pair_rates(f['d_grid'].ravel(), road_grid.ravel(), min_grid.ravel()))
    routed = np.isfinite(minutes)
    road = np.where(outside, f['d_fire'] * detour, road)
    minutes = np.where(outside, f['d_fire'] * detour / kmh * 60, minutes)
    feats = _assemble(f['d_fire'], road, minutes, snap, detour, kmh, k)
    n_routed = routed.sum(axis=1)
    return feats.assign(tt_reachable=n_routed.astype('int8'), tt_estimated=(n_routed == 0).astype('int8'),
                        tt_border_est=outside.sum(axis=1).astype('int8'))


class DockerOsrm:
    """Builds and serves one Geofabrik extract at a time with the official OSRM image (MLD, car profile)."""

    def __init__(self, workdir=DEFAULT_WORKDIR, image: str = OSRM_IMAGE, port: int = BUILD_PORT, threads: int = 8,
                 max_table: int = LOCAL_MAX_COORDS, keep_files: bool = False,
                 min_free_gb: float = MIN_FREE_GB) -> None:
        self.workdir, self.image, self.port = Path(workdir), image, int(port)
        self.min_free_gb = float(min_free_gb)
        self.threads, self.max_table, self.keep_files = int(threads), int(max_table), keep_files
        self.url = f'http://127.0.0.1:{self.port}'
        self.name = f'osrm-build-{self.port}'

    def size(self, unit: str) -> int | None:
        try:
            r = httpx.head(f'{GEOFABRIK}/{unit}-latest.osm.pbf', follow_redirects=True, timeout=30,
                           headers={'User-Agent': USER_AGENT}, verify=ssl.create_default_context())
            return int(r.headers['content-length']) if r.status_code == 200 else None
        except (httpx.HTTPError, KeyError, ValueError) as err:
            log.warning('size of %s unknown: %s', unit, err)
            return None

    def poly(self, unit: str) -> str:
        """The extract's boundary (.poly text) from Geofabrik."""
        r = httpx.get(f'{GEOFABRIK}/{unit}.poly', follow_redirects=True, timeout=60,
                      headers={'User-Agent': USER_AGENT}, verify=ssl.create_default_context())
        r.raise_for_status()
        return r.text

    def _download(self, unit: str, folder: Path) -> Path:
        pbf = folder / f'{_slug(unit)}-latest.osm.pbf'
        if pbf.exists():
            return pbf
        url = f'{GEOFABRIK}/{unit}-latest.osm.pbf'
        tls = ssl.create_default_context()                 # OS trust store, as for OSRM requests
        md5 = httpx.get(url + '.md5', follow_redirects=True, timeout=60, headers={'User-Agent': USER_AGENT},
                        verify=tls).text.split()[0]
        part, digest = pbf.with_suffix('.part'), hashlib.md5()
        with httpx.stream('GET', url, follow_redirects=True, timeout=120, headers={'User-Agent': USER_AGENT},
                          verify=tls) as r:
            r.raise_for_status()
            with open(part, 'wb') as fh:
                for block in r.iter_bytes(1 << 20):
                    fh.write(block)
                    digest.update(block)
        if digest.hexdigest() != md5:
            part.unlink()
            raise OsrmBuildError(f'{unit}: md5 mismatch after download')
        os.replace(part, pbf)
        return pbf

    def _run(self, folder: Path, step: str, args: list[str]) -> float:
        """One osrm-* step in a throwaway container; returns peak memory GB. Raises OsrmBuildError on failure."""
        name = f'{self.name}-{step}'
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True)
        cmd = ['docker', 'run', '--rm', '--name', name, '-v', f'{folder}:/data', self.image, *args]
        with open(folder / f'{step}.log', 'w', encoding='utf-8') as out, _MemWatch(name) as mem:
            code = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, timeout=STEP_TIMEOUT_S).returncode
        if code != 0:
            tail = (folder / f'{step}.log').read_text(encoding='utf-8', errors='replace').strip()[-300:]
            why = 'out of memory (exit 137)' if code == 137 else f'exit {code}'
            raise OsrmBuildError(f'{step} {why}: {tail}')
        return mem.peak_gb

    def prepare(self, unit: str) -> dict:
        """Download and preprocess; skips steps already done (marker files). Returns timings and peak memory."""
        folder = self.workdir / _slug(unit)
        folder.mkdir(parents=True, exist_ok=True)
        check_disk(folder, self.size(unit), self.min_free_gb)
        stats, t0 = {'seconds': {}, 'peak_mem_gb': 0.0}, time.time()
        pbf = self._download(unit, folder)
        stats['seconds']['download'] = round(time.time() - t0, 1)
        stats['pbf_mb'] = round(pbf.stat().st_size / 1e6, 1)
        base = f'/data/{pbf.name[:-len(".osm.pbf")]}.osrm'
        steps = [('extract', ['osrm-extract', '-p', '/opt/car.lua', '-t', str(self.threads), f'/data/{pbf.name}']),
                 ('partition', ['osrm-partition', '-t', str(self.threads), base]),
                 ('customize', ['osrm-customize', '-t', str(self.threads), base])]
        for step, args in steps:
            marker = folder / f'.{step}.done'
            if marker.exists():
                continue
            t = time.time()
            stats['peak_mem_gb'] = max(stats['peak_mem_gb'], self._run(folder, step, args))
            stats['seconds'][step] = round(time.time() - t, 1)
            marker.touch()
        return stats

    @contextlib.contextmanager
    def serve(self, unit: str):
        """Serve the prepared extract on localhost:port; yields the url and stops the container afterwards."""
        folder = self.workdir / _slug(unit)
        subprocess.run(['docker', 'rm', '-f', self.name], capture_output=True)
        cmd = ['docker', 'run', '-d', '--rm', '--name', self.name, '-p', f'127.0.0.1:{self.port}:5000',
               '-v', f'{folder}:/data', self.image, 'osrm-routed', '--algorithm', 'mld',
               '--max-table-size', str(self.max_table), f'/data/{_slug(unit)}-latest.osrm']
        started = subprocess.run(cmd, capture_output=True, text=True)
        if started.returncode != 0:
            raise OsrmBuildError(f'osrm-routed did not start: {started.stderr.strip()[-300:]}')
        try:
            self._wait_ready()
            yield self.url
        finally:
            subprocess.run(['docker', 'rm', '-f', self.name], capture_output=True)

    def _wait_ready(self) -> None:
        deadline = time.time() + READY_TIMEOUT_S
        while time.time() < deadline:
            try:
                httpx.get(f'{self.url}/nearest/v1/driving/0,0', timeout=5)
                return                                    # any HTTP answer means the data is loaded
            except httpx.TransportError:
                running = subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}}', self.name],
                                         capture_output=True, text=True).stdout.strip()
                if running != 'true':
                    raise OsrmBuildError('osrm-routed exited while loading (out of memory?)') from None
                time.sleep(2)
        raise OsrmBuildError(f'osrm-routed not ready after {READY_TIMEOUT_S:.0f} s')

    def cleanup(self, unit: str) -> None:
        if not self.keep_files:
            shutil.rmtree(self.workdir / _slug(unit), ignore_errors=True)


def check_disk(folder: Path, pbf_bytes: int | None, min_free_gb: float = MIN_FREE_GB, free_bytes=None) -> float:
    """Raise OsrmBuildError when building this extract (pbf x DISK_FACTOR, less what is already on disk) would leave
    less than `min_free_gb` free. Returns the GB expected to be left."""
    free = shutil.disk_usage(folder).free if free_bytes is None else free_bytes
    have = sum(f.stat().st_size for f in Path(folder).glob('*') if f.is_file())
    need = max((pbf_bytes or 0) * DISK_FACTOR - have, 0)
    left_gb = (free - need) / 1e9
    if pbf_bytes is None or left_gb < min_free_gb:
        size = 'unknown size' if pbf_bytes is None else f'{pbf_bytes / 1e9:.2f} GB pbf'
        raise OsrmBuildError(f'disk: {size} would leave {left_gb:.1f} GB free (< {min_free_gb:g} GB); skipped')
    log.info('disk: %.1f GB free, ~%.1f GB after this extract', free / 1e9, left_gb)
    return left_gb


class _MemWatch:
    """Polls `docker stats` for one container in a thread and keeps the peak memory (GB)."""

    UNITS = {'B': 1e-9, 'KIB': 2 ** 10 / 1e9, 'MIB': 2 ** 20 / 1e9, 'GIB': 2 ** 30 / 1e9, 'KB': 1e-6, 'MB': 1e-3,
             'GB': 1.0}

    def __init__(self, name: str, every: float = 2.0) -> None:
        self.name, self.every, self.peak_gb = name, every, 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    @classmethod
    def parse_gb(cls, text: str) -> float:
        """'1.5GiB / 7.47GiB' -> 1.61 (GB used); 0 when it cannot be read."""
        m = re.match(r'\s*([\d.]+)\s*([A-Za-z]+)', text or '')
        return float(m.group(1)) * cls.UNITS.get(m.group(2).upper(), 0.0) if m else 0.0

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            out = subprocess.run(['docker', 'stats', '--no-stream', '--format', '{{.MemUsage}}', self.name],
                                 capture_output=True, text=True).stdout
            self.peak_gb = max(self.peak_gb, self.parse_gb(out))

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=30)
        self.peak_gb = round(self.peak_gb, 2)


def _route_unit(unit: str, url: str, grid, s_lat, s_lon, k: int, cache_dir, **route_kw) -> float:
    """Route a state's grid on one served extract and cache the stations' snap distances next to the routes."""
    source = f'osrm-{_slug(unit)}'
    osrm = route_kw.pop('osrm', None) or OsrmTable(url, client=route_kw.pop('client', None), min_interval=0.0)
    t = time.time()
    routes = route_grid(grid, s_lat, s_lon, url, k, cache_dir, osrm=osrm, source=source, **route_kw)
    folder = _cache_folder(cache_dir, float(grid['spacing_km'].iloc[0]), k, _station_key(s_lat, s_lon), source)
    ids = np.concatenate([routes[f'st{q}_id'].to_numpy(np.int64) for q in range(1, k + 1)])
    snap_file = folder / 'station_snap.parquet'
    known = pd.read_parquet(snap_file)['snap_km'] if snap_file.exists() else pd.Series(dtype=float)
    missing = np.setdiff1d(np.unique(ids), known.index.to_numpy())
    if len(missing):
        new = station_snaps(osrm, missing, s_lat, s_lon, float(grid['lat'].iloc[0]), float(grid['lon'].iloc[0]))
        known = pd.concat([known, new]) if len(known) else new
        known.to_frame('snap_km').to_parquet(snap_file)
    return round(time.time() - t, 1)


def _unit_rings(unit: str, backend, folder: Path) -> list | None:
    """The unit's boundary rings, cached as extract.poly in its route folder; None when the backend has none."""
    poly_file = folder / 'extract.poly'
    if not poly_file.exists():
        if not hasattr(backend, 'poly'):
            return None
        folder.mkdir(parents=True, exist_ok=True)
        poly_file.write_text(backend.poly(unit), encoding='utf-8')
    return parse_poly(poly_file.read_text(encoding='utf-8')) or None


def _unit_routes_cached(unit: str, grid, s_lat, s_lon, k: int, cache_dir) -> tuple[pd.DataFrame, pd.Series]:
    """A done unit's routes and station snaps, read from the cache (no server needed)."""
    source = f'osrm-{_slug(unit)}'
    routes = route_grid(grid, s_lat, s_lon, 'http://cache.only', k, cache_dir, source=source, max_requests=0)
    if (routes['status'].isna() | (routes['status'] == 'skipped')).any():
        raise OsrmBuildError(f'{unit}: routes missing from the cache; rerun that state')
    folder = _cache_folder(cache_dir, float(grid['spacing_km'].iloc[0]), k, _station_key(s_lat, s_lon), source)
    return routes, pd.read_parquet(folder / 'station_snap.parquet')['snap_km']


def state_path(cache_dir, set_name: str, spacing_km: float, k: int, code: str) -> Path:
    return Path(cache_dir) / STATES_DIR / f'fire_travel_{set_name}_s{spacing_km:g}_k{k}_{code}.parquet'


def build_states(fires: pd.DataFrame, s_lat, s_lon, states: list[str], backend, cache_dir=DEFAULT_CACHE,
                 set_name: str = 'hifld', spacing_km: float = 3.0, k: int = 3, retry_failed: bool = True,
                 **route_kw) -> dict:
    """Route every listed state's fires on its own extract(s); resumable via the progress file in cache_dir.

    `fires` needs LATITUDE, LONGITUDE, STATE; its index is written as `row`. `backend` has prepare(unit),
    serve(unit) (a context manager yielding the url) and cleanup(unit) (DockerOsrm). A state whose extract fails is
    recorded as failed and the run moves on. Returns the progress dict.
    """
    s_lat, s_lon = _check_coords(s_lat, s_lon)
    progress_path = Path(cache_dir) / PROGRESS_FILE
    progress = load_progress(progress_path)
    for code in states:
        prior = progress['states'].get(code, {}).get('status')
        if prior == 'done' or (prior == 'failed' and not retry_failed):
            log.info('%s: %s already, skipping', code, prior)
            continue
        t0 = time.time()
        try:
            info = _build_state(code, fires, s_lat, s_lon, backend, cache_dir, set_name, spacing_km, k, progress,
                                progress_path, **route_kw)
            progress['states'][code] = {'status': 'done', **info, 'seconds': round(time.time() - t0, 1)}
            log.info('%s done: %s', code, progress['states'][code])
        except (OsrmBuildError, OsrmUnavailable, OsrmError, httpx.HTTPError, OSError, ValueError,
                subprocess.SubprocessError) as err:
            progress['states'][code] = {'status': 'failed', 'error': str(err)[:500],
                                        'seconds': round(time.time() - t0, 1)}
            log.error('%s failed: %s', code, err)
        save_progress(progress_path, progress)
    return progress


def _build_state(code, fires, s_lat, s_lon, backend, cache_dir, set_name, spacing_km, k, progress, progress_path,
                 **route_kw) -> dict:
    sub = fires[fires['STATE'].astype(str) == code]
    if sub.empty:
        raise OsrmBuildError(f'{code}: no fires')
    if code not in STATE_EXTRACTS:
        raise OsrmBuildError(f'{code}: no Geofabrik extract known')
    lat, lon = sub['LATITUDE'].to_numpy(float), sub['LONGITUDE'].to_numpy(float)
    grid = build_grid(lat, lon, spacing_km)
    log.info('%s: %d fires, %d grid points, extracts %s', code, len(sub), len(grid), STATE_EXTRACTS[code])
    for unit in STATE_EXTRACTS[code]:
        if progress['units'].get(unit, {}).get('status') == 'done':
            continue
        try:
            stats = backend.prepare(unit)
            log.info('%s prepared: %s', unit, stats)
            with backend.serve(unit) as url:
                stats['route_s'] = _route_unit(unit, url, grid, s_lat, s_lon, k, cache_dir, **dict(route_kw))
            progress['units'][unit] = {'status': 'done', **stats}
        except Exception as err:
            progress['units'][unit] = {'status': 'failed', 'error': str(err)[:500]}
            raise
        finally:
            save_progress(progress_path, progress)
            backend.cleanup(unit)
    units = STATE_EXTRACTS[code]
    cached = [_unit_routes_cached(u, grid, s_lat, s_lon, k, cache_dir) for u in units]
    key = _station_key(s_lat, s_lon)
    rings = [_unit_rings(u, backend, _cache_folder(cache_dir, spacing_km, k, key, f'osrm-{_slug(u)}')) for u in units]
    feats = state_features(lat, lon, s_lat, s_lon, [r for r, _ in cached], [s for _, s in cached], spacing_km, k,
                           unit_rings=rings)
    feats.insert(0, 'row', sub.index.to_numpy())
    out = state_path(cache_dir, set_name, spacing_km, k, code)
    out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out, index=False)
    return {'fires': len(sub), 'grid_points': len(grid),
            'routed_share': round(float((feats['tt_border_est'] == 0).mean()), 4),
            'border_est_share': round(float((feats['tt_border_est'] > 0).mean()), 4),
            'estimated_share': round(float(feats['tt_estimated'].mean()), 4),
            'offroad_share': round(float(feats['tt_offroad'].mean()), 4)}


def assemble_states(fires: pd.DataFrame, s_lat, s_lon, cache_dir=DEFAULT_CACHE, set_name: str = 'hifld',
                    spacing_km: float = 3.0, k: int = 3, fill_estimated: bool = False) -> tuple[Path, pd.DataFrame]:
    """Join the per-state parquets into one per-fire table sorted by `row` (row of the feature table).

    Fires of states not built are left out, or with `fill_estimated` get straight-line x the national median detour
    and speed of the routed fires (tt_estimated = 1, tt_border_est = k). Written to
    fire_travel_{set}_s{spacing}_k{k}.parquet when every fire is covered, else to ..._partial.parquet.
    """
    parts = [pd.read_parquet(p) for p in sorted((Path(cache_dir) / STATES_DIR).glob(
        f'fire_travel_{set_name}_s{spacing_km:g}_k{k}_*.parquet'))]
    have = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=['row', *feature_names(k), 'tt_border_est'])
    missing = fires.index.difference(pd.Index(have['row']))
    if fill_estimated and len(missing):
        rest = fires.loc[missing]
        d_km, _ = _nearest(rest['LATITUDE'].to_numpy(float), rest['LONGITUDE'].to_numpy(float), s_lat, s_lon, k)
        routed = have[(have['tt_estimated'] == 0) & (have['tt_border_est'] == 0)]
        enough = len(routed) >= MIN_PAIRS
        detour = float(routed['detour_1'].median()) if enough else DEFAULT_DETOUR
        kmh = float((routed['road_km_1'] / (routed['tt_min_1'] / 60)).median()) if enough else DEFAULT_KMH
        nan = np.full(d_km.shape, np.nan)
        est = _assemble(d_km, nan, nan, np.full(len(rest), np.nan), detour, kmh, k)
        est.insert(0, 'row', missing.to_numpy())
        have = pd.concat([have, est.assign(tt_border_est=np.int8(k))], ignore_index=True)
    have = have.sort_values('row').reset_index(drop=True)
    complete = len(have) == len(fires)
    out = Path(cache_dir) / f'fire_travel_{set_name}_s{spacing_km:g}_k{k}{"" if complete else "_partial"}.parquet'
    have.to_parquet(out, index=False)
    log.info('wrote %s: %d of %d fires (%d filled as estimated)', out, len(have), len(fires),
             len(missing) if fill_estimated else 0)
    return out, have


# --------------------------------------------------------------------------------------------------------------- CLI

def _load_inputs(state: str | None):
    from src.station_set import feature_cache_path, load_station_set, station_set
    table = pd.read_parquet(feature_cache_path(ROOT), columns=['LATITUDE', 'LONGITUDE', 'STATE', 'STACKED',
                                                               'D1_KM', 'D2_KM', 'D3_KM'])
    if state:
        table = table[table['STATE'].astype(str) == state.upper()]
    stations = load_station_set(ROOT)
    return table, stations, station_set()


def _summary(fires: pd.DataFrame, feats: pd.DataFrame, k: int) -> str:
    tt, det = feats['tt_min_1'], feats['detour_1']
    routed = feats['tt_estimated'] == 0
    q = det[routed].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).to_dict()
    d1 = fires['D1_KM'].to_numpy()
    lines = [
        f'fires: {len(feats)}   routed: {int(routed.sum())}   estimated: {int((~routed).sum())}',
        f'tt_min_1 minutes: median {tt.median():.1f}, p10 {tt.quantile(.1):.1f}, p90 {tt.quantile(.9):.1f}, '
        f'max {tt.max():.1f}',
        f'road_km_1: median {feats["road_km_1"].median():.1f}   straight D1_KM: median {np.median(d1):.1f}',
        f'detour_1 (routed) quantiles p10/p25/p50/p75/p90: {list(q.values())}',
        f'detour_1 > 2: {int((det[routed] > 2).sum())}   > 3: {int((det[routed] > 3).sum())}',
        f'off-road starts (snap > {MAX_SNAP_KM} km): {int(feats["tt_offroad"].sum())}   '
        f'snap_km median {feats["snap_km"].median():.2f}, max {feats["snap_km"].max():.2f}',
        f'stations reachable of {k}: {feats["tt_reachable"].value_counts().sort_index().to_dict()}',
        f'corr(tt_min_1, D1_KM): pearson {np.corrcoef(tt, d1)[0, 1]:.3f}, '
        f'spearman {pd.Series(tt.to_numpy()).corr(pd.Series(d1), method="spearman"):.3f}',
        f'corr(log tt_min_1, log2(D1+1)): pearson {np.corrcoef(np.log(tt), np.log2(d1 + 1))[0, 1]:.3f}',
    ]
    return '\n'.join(lines)


def _add_state_commands(sub) -> None:
    for name in ('build-states', 'assemble-states'):
        p = sub.add_parser(name)
        p.add_argument('--spacing', type=float, default=3.0, help='grid spacing in km')
        p.add_argument('--k', type=int, default=3, help='stations routed per grid point')
        p.add_argument('--cache-dir', default=str(DEFAULT_CACHE))
        p.add_argument('--fill-estimated', action='store_true',
                       help='give fires of unbuilt/failed states the straight-line estimate (tt_estimated = 1)')
    b = sub.choices['build-states']
    b.add_argument('--states', nargs='*', help='two-letter codes (default: every state with fires, ordered by '
                                               'fires per extract byte)')
    b.add_argument('--workdir', default=str(DEFAULT_WORKDIR), help='OSRM files (outside OneDrive)')
    b.add_argument('--port', type=int, default=BUILD_PORT)
    b.add_argument('--threads', type=int, default=8, help='threads for osrm-extract/partition/customize')
    b.add_argument('--keep-files', action='store_true', help='keep each extract after routing')
    b.add_argument('--no-retry-failed', action='store_true', help='skip states that failed in an earlier run')
    b.add_argument('--order-only', action='store_true', help='print the state order and exit')
    b.add_argument('--no-assemble', action='store_true', help='do not write the joined parquet at the end')


def _run_state_command(args) -> None:
    from src.station_set import feature_cache_path, load_station_set, station_set
    fires = pd.read_parquet(feature_cache_path(ROOT), columns=['LATITUDE', 'LONGITUDE', 'STATE'])
    stations = load_station_set(ROOT)
    s_lat, s_lon, set_name = stations['lat'].to_numpy(), stations['lon'].to_numpy(), station_set()
    kw = dict(cache_dir=args.cache_dir, set_name=set_name, spacing_km=args.spacing, k=args.k)
    if args.cmd == 'build-states':
        backend = DockerOsrm(args.workdir, port=args.port, threads=args.threads, keep_files=args.keep_files)
        states = [s.upper() for s in args.states] if args.states else _ordered_states(fires, backend, args.cache_dir)
        log.info('state order: %s', ' '.join(states))
        if args.order_only:
            return
        os.environ.pop(ENV_MIN_INTERVAL, None)
        build_states(fires, s_lat, s_lon, states, backend, retry_failed=not args.no_retry_failed, **kw)
        if args.no_assemble:
            return
    assemble_states(fires, s_lat, s_lon, fill_estimated=args.fill_estimated, **kw)
    progress = load_progress(Path(args.cache_dir) / PROGRESS_FILE)
    done = sorted(c for c, v in progress['states'].items() if v.get('status') == 'done')
    failed = {c: v.get('error', '') for c, v in progress['states'].items() if v.get('status') == 'failed'}
    log.info('states done (%d): %s\nfailed: %s', len(done), ' '.join(done), failed or 'none')


def _ordered_states(fires: pd.DataFrame, backend: DockerOsrm, cache_dir) -> list[str]:
    """Every state with fires, ordered by fires per extract byte (extract sizes cached in the progress file)."""
    counts = fires['STATE'].astype(str).value_counts().to_dict()
    path = Path(cache_dir) / PROGRESS_FILE
    progress = load_progress(path)
    for code in counts:
        for unit in STATE_EXTRACTS.get(code, []):
            if unit not in progress['sizes']:
                progress['sizes'][unit] = backend.size(unit)
    save_progress(path, progress)
    return order_states(counts, progress['sizes'])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='python -m src.travel_time', description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    for name in ('sample', 'build'):
        p = sub.add_parser(name)
        p.add_argument('--state', help='two-letter state filter')
        p.add_argument('--spacing', type=float, default=3.0, help='grid spacing in km')
        p.add_argument('--k', type=int, default=3, help='stations routed per grid point')
        p.add_argument('--osrm-url', default=None, help=f'default ${ENV_URL} or {PUBLIC_OSRM}')
        p.add_argument('--cache-dir', default=str(DEFAULT_CACHE))
        p.add_argument('--max-requests', type=int, default=300 if name == 'sample' else None)
    sub.choices['sample'].add_argument('--limit', type=int, default=200, help='fires sampled')
    sub.choices['sample'].add_argument('--seed', type=int, default=281)
    sub.choices['build'].add_argument('--out', default=None, help='output parquet (default under --cache-dir)')
    _add_state_commands(sub)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    logging.getLogger('httpx').setLevel(logging.WARNING)
    if args.cmd in ('build-states', 'assemble-states'):
        _run_state_command(args)
        return

    table, stations, set_name = _load_inputs(args.state)
    if args.cmd == 'sample':
        table = table[~table['STACKED']]
        table = table.sample(n=min(args.limit, len(table)), random_state=args.seed)
    if table.empty:
        raise SystemExit('no fires match')
    osrm = OsrmTable(args.osrm_url)
    feats = travel_features(table['LATITUDE'].to_numpy(), table['LONGITUDE'].to_numpy(), stations['lat'].to_numpy(),
                            stations['lon'].to_numpy(), args.osrm_url, args.cache_dir, args.spacing, args.k,
                            osrm=osrm, max_requests=args.max_requests)
    log.info('%d OSRM requests this run', osrm.requests)
    if args.cmd == 'sample':
        print(_summary(table, feats, args.k))
        return
    out = Path(args.out or Path(args.cache_dir) / f'fire_travel_{set_name}_s{args.spacing:g}_k{args.k}'
               f'{"_" + args.state.upper() if args.state else ""}.parquet')
    feats.insert(0, 'row', table.index.to_numpy())        # row of the feature table this fire came from
    feats.to_parquet(out, index=False)
    log.info('wrote %s (%d fires)\n%s', out, len(feats), _summary(table, feats.drop(columns='row'), args.k))


if __name__ == '__main__':
    main()
