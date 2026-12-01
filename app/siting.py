"""Refine every recommended station cell to an exact point and check it against the road network.

Run as part of `python -m app.prepare` (or alone: `python -m app.siting`). Writes app/data/sites.json.

For each site in the model-guided plans, the 2010-2018 fires (the planning years, as in Part 7) within RADIUS_KM are
re-scored by the frozen RQ1 model with a station at each candidate point, using each fire's real straight-line
distance to that point. The point that avoids the most large fires is checked with OSRM (public demo server, at most
one request a second, results cached in app/data/road_cache.json); if it is far from a road or the fires it serves
need long detours, the next-best point is tried. No model is retrained.
"""
import json
import logging
import ssl
import time
from collections.abc import Sequence
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.engineering import add_engineered_features
from src.serving import load_bundle, predict_bundle
from src.siting import RoadResult, choose_point, haversine_km, refine, road_check
from src.station_set import feature_cache_path, read_marker, resolve_model_dir, resolve_results, station_set

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'app' / 'data'
CACHE = feature_cache_path(ROOT)
PLAN_YEARS = (2010, 2018)
RADIUS_KM = 35.0            # a station this far away no longer changes a fire's three nearest stations much
MAX_FIRES = 400             # fires re-scored per site (random sample, weighted back up)
ROAD_FIRES = 25             # fires used for the road check: those the point helps most
OSRM = 'https://router.project-osrm.org/table/v1/driving/'
SEED = 281
log = logging.getLogger('siting')


def insert_station_vec(d1, d2, d3, st25, d):
    """src.placement.insert_station for an array of new-station distances (one per fire)."""
    n1 = np.minimum(d1, d)
    n2 = np.where(d < d1, d1, np.minimum(d2, d))
    n3 = np.where(d < d2, d2, np.minimum(d3, d))
    return n1, n2, n3, st25 + (d < 25.0)


class OsrmRouter:
    """OSRM table lookups with a disk cache and a polite rate limit (the demo server allows light use only)."""

    def __init__(self, cache_path: Path, min_interval: float = 1.1) -> None:
        self.cache_path = cache_path
        self.cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
        self.min_interval = min_interval
        self._last = 0.0
        self.client = httpx.Client(timeout=30, headers={'User-Agent': 'far-from-help/1.0 (capstone research)'},
                                   verify=ssl.create_default_context())

    def __call__(self, lat, lon, lats, lons) -> dict:
        coords = [(lon, lat)] + list(zip(np.asarray(lons).tolist(), np.asarray(lats).tolist()))
        key = ';'.join(f'{x:.5f},{y:.5f}' for x, y in coords)
        if key not in self.cache:
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            resp = self.client.get(OSRM + key, params={'sources': 0, 'annotations': 'duration,distance'})
            self._last = time.time()
            resp.raise_for_status()
            body = resp.json()
            if body.get('code') != 'Ok':
                raise RuntimeError(f"OSRM: {body.get('code')}")
            self.cache[key] = {'snap': body['sources'][0]['location'], 'snap_m': body['sources'][0]['distance'],
                               'road_m': body['distances'][0][1:], 'seconds': body['durations'][0][1:]}
            self.cache_path.write_text(json.dumps(self.cache))
        c = self.cache[key]
        return {'snap_lat': c['snap'][1], 'snap_lon': c['snap'][0], 'snap_m': c['snap_m'], 'road_m': c['road_m'],
                'minutes': [None if s is None else s / 60 for s in c['seconds']]}


def planning_fires(features: list[str]) -> pd.DataFrame:
    table = add_engineered_features(pd.read_parquet(CACHE))
    keep = table['FIRE_YEAR'].between(*PLAN_YEARS) & ~table['STACKED']
    cols = list(dict.fromkeys(features + ['LATITUDE', 'LONGITUDE', 'D1_KM', 'D2_KM', 'D3_KM', 'STATIONS_25KM']))
    return table.loc[keep, cols].reset_index(drop=True)


def site_scorer(bundle: dict, fires: pd.DataFrame, weight: np.ndarray):
    """score(lats, lons) -> expected large fires avoided per year among `fires` with a new station at each point."""
    p0 = predict_bundle(bundle, fires)[0]
    d = tuple(fires[c].to_numpy() for c in ('D1_KM', 'D2_KM', 'D3_KM', 'STATIONS_25KM'))
    lat, lon = fires['LATITUDE'].to_numpy(), fires['LONGITUDE'].to_numpy()

    def with_station(dist: np.ndarray, k: int) -> np.ndarray:
        n1, n2, n3, n25 = insert_station_vec(*(np.tile(x, k) for x in d), dist)
        frame = pd.concat([fires] * k, ignore_index=True).assign(
            LOG2_D1=np.log2(n1 + 1), LOG2_D2=np.log2(n2 + 1), LOG2_D3=np.log2(n3 + 1),
            LOG1P_STATIONS_25KM=np.log1p(n25))
        return predict_bundle(bundle, frame)[0].reshape(k, len(fires))

    def score(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        dist = haversine_km(np.asarray(lats)[:, None], np.asarray(lons)[:, None], lat[None, :], lon[None, :])
        p = with_station(dist.ravel(), dist.shape[0])
        return (weight[None, :] * (p0[None, :] - np.minimum(p0[None, :], p))).sum(axis=1)

    def drop_at(lat_: float, lon_: float) -> np.ndarray:
        p = with_station(haversine_km(lat_, lon_, lat, lon), 1)[0]
        return weight * (p0 - np.minimum(p0, p))

    return score, drop_at


def refine_site(site: int, cand: dict, bundle: dict, fires: pd.DataFrame, tree: BallTree, router,
                rng: np.random.Generator, taken: Sequence[tuple[float, float]] = ()) -> dict:
    """The exact point for one site; `taken` = final points of the sites refined before it, which it must avoid."""
    idx = tree.query_radius(np.radians([[cand['la'], cand['lo']]]), r=RADIUS_KM / 6371.0)[0]
    n_years = PLAN_YEARS[1] - PLAN_YEARS[0] + 1
    if len(idx) == 0:
        return {'site': site, 'lat': cand['la'], 'lon': cand['lo'], 'refined': False, 'note': 'no planning-year fires'}
    sample = rng.choice(idx, size=min(MAX_FIRES, len(idx)), replace=False)
    local = fires.iloc[np.sort(sample)].reset_index(drop=True)
    weight = np.full(len(local), len(idx) / len(local) / n_years)
    score, drop_at = site_scorer(bundle, local, weight)
    out = refine(cand['la'], cand['lo'], score)

    def check(lat: float, lon: float) -> RoadResult:
        helped = np.argsort(-drop_at(lat, lon))[:ROAD_FIRES]
        return road_check(lat, lon, local['LATITUDE'].to_numpy()[helped], local['LONGITUDE'].to_numpy()[helped],
                          router)

    chosen, road, tried = choose_point(out['ranked'], check, taken)
    use_snap = bool(road.ok) and road.snap_lat is not None
    return {'site': site, 'refined': True,
            'lat': road.snap_lat if use_snap else chosen['lat'], 'lon': road.snap_lon if use_snap else chosen['lon'],
            'model_lat': chosen['lat'], 'model_lon': chosen['lon'],
            'avoided_plan_years': round(chosen['score'], 4), 'centre_avoided_plan_years': round(out['centre_score'], 4),
            'best_avoided_plan_years': round(out['score'], 4),
            'road_ok': road.ok, 'snap_m': road.snap_m, 'detour': road.detour, 'minutes': road.minutes,
            'reachable': road.reachable, 'note': road.note, 'tries': len(tried),
            'fires_used': int(len(local)), 'fires_in_radius': int(len(idx))}


def main(limit: int | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    logging.getLogger('httpx').setLevel(logging.WARNING)
    if read_marker(DATA) != station_set():
        raise SystemExit(f'app/data was prepared for {read_marker(DATA)!r} but {station_set()!r} is set: '
                         'run python -m app.prepare first with the same CAPSTONE_STATIONS')
    bundle = load_bundle(resolve_model_dir(ROOT) / 'rq1_final.joblib')
    placement = json.loads(resolve_results(ROOT, 'placement', 'json').read_text())
    sites = list(dict.fromkeys(placement['plans']['model-guided'] + placement['acres_plan'] + placement['restricted']))
    sites = sites[:limit] if limit else sites
    fires = planning_fires(bundle['features'])
    tree = BallTree(np.radians(fires[['LATITUDE', 'LONGITUDE']].to_numpy()), metric='haversine')
    router = OsrmRouter(DATA / 'road_cache.json')
    rng = np.random.default_rng(SEED)
    out, taken, t0 = {}, [], time.time()
    for k, s in enumerate(sites, 1):      # plan order: a later site may not land on an earlier one
        out[str(s)] = refine_site(s, placement['candidates'][s], bundle, fires, tree, router, rng, taken)
        taken.append((out[str(s)]['lat'], out[str(s)]['lon']))
        if k % 20 == 0 or k == len(sites):
            log.info('%d/%d sites refined (%.0f s)', k, len(sites), time.time() - t0)
            (DATA / 'sites.json').write_text(json.dumps(out))
    ok = sum(1 for v in out.values() if v.get('road_ok'))
    log.info('road check passed for %d of %d sites', ok, len(out))


if __name__ == '__main__':
    main()
