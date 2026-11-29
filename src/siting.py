"""From a recommended 25 km cell to an exact station point.

The placement plan (src/placement.py) picks *cells*. Here each picked cell is searched for the single point where a
new station would avoid the most large fires, using real straight-line distances from that point to every nearby fire
(the caller supplies the scoring function, which runs the frozen model). The best points are then checked against the
road network: a point is only kept if it sits near a road and the fires it serves are reachable without long detours
(canyons, lakes, missing bridges). The model itself still measures straight-line distance; the road check only filters.
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

EARTH_KM = 6371.0
KM_PER_DEG_LAT = np.pi * EARTH_KM / 180          # 111.19 km per degree of latitude
MAX_DETOUR = 2.5                                  # road distance / straight distance, median over the fires served
MAX_SNAP_M = 2000                                 # the point must be within 2 km of a road
MIN_REACHABLE = 0.5                               # at least half of the fires it serves must be reachable by road
MIN_STRAIGHT_KM = 0.3                             # ignore fires closer than this when measuring detours
ROAD_TRIES = 4                                    # best points road-checked per site before giving up
MIN_SEPARATION_KM = 1.0                           # alternatives must differ from points already tried
MIN_SITE_GAP_KM = 2.0                             # a site may not land this close to another site


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km; inputs broadcast like numpy arrays."""
    la1, lo1, la2, lo2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def candidate_grid(lat: float, lon: float, half_km: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """n x n points evenly spread over the square of side 2*half_km centred on (lat, lon); odd n keeps the centre."""
    if half_km <= 0 or n < 2:
        raise ValueError('half_km must be positive and n at least 2')
    offsets = np.linspace(-half_km, half_km, n)
    dy, dx = np.meshgrid(offsets, offsets, indexing='ij')
    lats = lat + dy / KM_PER_DEG_LAT
    lons = lon + dx / (KM_PER_DEG_LAT * np.cos(np.radians(lat)))
    return lats.ravel(), lons.ravel()


def refine(lat: float, lon: float, score: Callable[[np.ndarray, np.ndarray], np.ndarray], half_km: float = 12.5,
           coarse: int = 5, fine: int = 7) -> dict:
    """Coarse-to-fine search for the point with the highest `score` in the cell centred on (lat, lon).

    `score(lats, lons)` returns one value per point (for a station: expected large fires avoided per year). A coarse
    grid covers the cell; a finer grid spanning one coarse step either side (about 1 km apart for the defaults) is
    laid around the best coarse point. Returns the best point, its score, the score at the cell's own point, and
    every point tried, best first.
    """
    tried: list[dict] = []

    def run(lats: np.ndarray, lons: np.ndarray) -> None:
        values = np.asarray(score(lats, lons), dtype=float)
        tried.extend({'lat': float(a), 'lon': float(b), 'score': float(v)} for a, b, v in zip(lats, lons, values))

    run(*candidate_grid(lat, lon, half_km, coarse))
    best = max(tried, key=lambda t: t['score'])
    run(*candidate_grid(best['lat'], best['lon'], half_km / (coarse - 1), fine))
    centre = float(np.asarray(score(np.array([lat]), np.array([lon])), dtype=float)[0])
    ranked = sorted(tried, key=lambda t: -t['score'])
    return {'lat': ranked[0]['lat'], 'lon': ranked[0]['lon'], 'score': ranked[0]['score'], 'centre_score': centre,
            'ranked': ranked}


@dataclass(frozen=True)
class RoadResult:
    ok: bool | None               # None when the road check could not run
    snap_lat: float | None = None
    snap_lon: float | None = None
    snap_m: float | None = None
    detour: float | None = None
    minutes: float | None = None
    reachable: float | None = None
    note: str = ''


Router = Callable[[float, float, np.ndarray, np.ndarray], dict]


def road_check(lat: float, lon: float, fire_lats: np.ndarray, fire_lons: np.ndarray, route: Router,
               max_detour: float = MAX_DETOUR, max_snap_m: float = MAX_SNAP_M,
               min_reachable: float = MIN_REACHABLE) -> RoadResult:
    """Is the point near a road, and can the fires it serves be reached without long detours?

    `route(lat, lon, fire_lats, fire_lons)` returns {'snap_lat', 'snap_lon', 'snap_m', 'road_m': [...], 'minutes':
    [...]}, with None for unreachable fires. Router errors give ok=None (unchecked) rather than an exception.
    """
    try:
        r = route(lat, lon, fire_lats, fire_lons)
    except Exception as err:  # network or service errors: report the point as unchecked
        return RoadResult(ok=None, note=f'road check unavailable: {err}')
    straight_m = haversine_km(lat, lon, np.asarray(fire_lats), np.asarray(fire_lons)) * 1000
    road = r.get('road_m') or []
    minutes = r.get('minutes') or []
    pairs = [(rd, s, mn) for rd, s, mn in zip(road, straight_m, minutes) if rd is not None]
    reachable = len(pairs) / max(len(straight_m), 1)
    ratios = [rd / s for rd, s, _ in pairs if s >= MIN_STRAIGHT_KM * 1000]
    detour = float(np.median(ratios)) if ratios else None
    mins = float(np.median([mn for _, _, mn in pairs])) if pairs else None
    snap_m = r.get('snap_m')
    problems = []
    if snap_m is None or snap_m > max_snap_m:
        problems.append('no road within 2 km')
    if reachable < min_reachable:
        problems.append('most nearby fires are not reachable by road')
    if detour is None or detour > max_detour:
        problems.append('roads to nearby fires take long detours')
    return RoadResult(ok=not problems, snap_lat=r.get('snap_lat'), snap_lon=r.get('snap_lon'), snap_m=snap_m,
                      detour=detour, minutes=mins, reachable=reachable, note='; '.join(problems))


def _near(lat: float, lon: float, points: Sequence[tuple[float, float]], km: float) -> bool:
    return any(haversine_km(lat, lon, a, b) < km for a, b in points)


def choose_point(ranked: list[dict], check: Callable[[float, float], RoadResult],
                 taken: Sequence[tuple[float, float]], max_tries: int = ROAD_TRIES,
                 min_separation_km: float = MIN_SEPARATION_KM,
                 min_gap_km: float = MIN_SITE_GAP_KM) -> tuple[dict, RoadResult, list[dict]]:
    """The best-scoring point that passes `check` and does not land on a site already placed.

    `ranked` = candidate points best first ({'lat', 'lon', 'score'}); `check(lat, lon)` = the road check; `taken` =
    final (lat, lon) of the sites placed before this one. A point is judged where it would really stand: at its road
    snap when the check passed. Neighbouring cells often snap to the same nearest road, so without `taken` two
    stations of one plan can land on the same spot. Returns (chosen candidate, its road result, the points tried).
    When nothing passes, the best point clear of `taken` is returned with a failed road result.
    """
    tried: list[dict] = []
    for c in ranked:
        if len(tried) >= max_tries:
            break
        if _near(c['lat'], c['lon'], [(t['lat'], t['lon']) for t in tried], min_separation_km):
            continue
        if _near(c['lat'], c['lon'], taken, min_gap_km):
            continue
        road = check(c['lat'], c['lon'])
        lands = (road.snap_lat, road.snap_lon) if road.ok and road.snap_lat is not None else (c['lat'], c['lon'])
        if _near(*lands, taken, min_gap_km):
            road = replace(road, ok=False, note='lands on a site already taken')
        tried.append({**c, 'road_ok': road.ok, 'note': road.note, 'road': road})
        if road.ok or road.ok is None:          # accepted, or the router is down (keep the model's best point)
            return c, road, tried
    free = [c for c in ranked if not _near(c['lat'], c['lon'], taken, min_gap_km)]
    fallback = (free or ranked)[0]
    checked = next((t['road'] for t in tried if (t['lat'], t['lon']) == (fallback['lat'], fallback['lon'])), None)
    return fallback, checked or RoadResult(ok=False, note='no checked point was usable'), tried
