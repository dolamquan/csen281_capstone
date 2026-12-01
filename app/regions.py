"""Planning regions: a state, a county (Census cartographic boundaries from app/build_regions.py) or a user-drawn
GeoJSON polygon. Geometry is plain numpy plus matplotlib.path (no GIS packages): validation, point-in-polygon,
distance to the boundary (for the station buffer), area and display simplification.

Coordinates are GeoJSON order, [lon, lat] in degrees. Distances use a local equirectangular projection centred on
each query point, accurate to well under 1% at the 50 km scale used here.
"""
import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath

KM_PER_DEG_LAT = 110.57
KM_PER_DEG_LON = 111.32                 # at the equator; times cos(latitude)
MAX_VERTICES = 5000
MAX_AREA_KM2 = 1_000_000
MIN_AREA_KM2 = 0.01
DISPLAY_TOL_DEG = 0.01                  # ~1 km: vertices closer than this to the last kept one are dropped for display
CHUNK = 2_000_000                       # max (point, segment) pairs held in memory at once

Ring = np.ndarray                       # (n, 2) closed ring of [lon, lat]
Polygons = list[list[Ring]]             # polygons -> [outer, *holes]


# ---------------------------------------------------------------- parsing and validation
def _ring(raw: object) -> Ring:
    arr = np.asarray(raw, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError('each ring must be a list of [lon, lat] positions')
    arr = arr[:, :2]
    if not np.isfinite(arr).all():
        raise ValueError('coordinates must be finite numbers')
    if (np.abs(arr[:, 0]) > 180).any() or (np.abs(arr[:, 1]) > 90).any():
        raise ValueError('coordinates must be [lon, lat] within [-180, 180] x [-90, 90]')
    if not np.array_equal(arr[0], arr[-1]):
        arr = np.vstack([arr, arr[:1]])                  # close an open ring
    if len(arr) < 4:
        raise ValueError('each ring needs at least 3 distinct positions')
    return arr


def polygons_of(geometry: dict) -> Polygons:
    """Rings of a GeoJSON Polygon or MultiPolygon as numpy arrays (raises ValueError on anything else)."""
    if not isinstance(geometry, dict):
        raise ValueError('geometry must be a GeoJSON object')
    kind, coords = geometry.get('type'), geometry.get('coordinates')
    if kind not in ('Polygon', 'MultiPolygon') or not isinstance(coords, list) or not coords:
        raise ValueError('geometry must be a non-empty GeoJSON Polygon or MultiPolygon')
    try:
        raw = [coords] if kind == 'Polygon' else coords
        polygons = [[_ring(r) for r in poly] for poly in raw]
    except (TypeError, ValueError) as err:
        raise ValueError(f'invalid {kind} coordinates: {err}') from None
    if any(not poly for poly in polygons):
        raise ValueError('every polygon needs an outer ring')
    return polygons


def _proper_crossings(ring: Ring) -> bool:
    """True if two non-adjacent edges of the ring cross (a self-intersecting, invalid ring)."""
    a, b = ring[:-1], ring[1:]
    n = len(a)
    if n < 4:
        return False

    def orient(p, q, r):
        return np.sign((q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) -
                       (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0]))

    rows = max(1, CHUNK // n)
    for start in range(0, n, rows):
        i = np.arange(start, min(n, start + rows))[:, None]
        j = np.arange(n)[None, :]
        keep = (j > i + 1) & ~((i == 0) & (j == n - 1))     # skip the edge itself and its neighbours
        if not keep.any():
            continue
        ii, jj = np.broadcast_to(i, keep.shape)[keep], np.broadcast_to(j, keep.shape)[keep]
        p1, p2, q1, q2 = a[ii], b[ii], a[jj], b[jj]
        o1, o2, o3, o4 = orient(p1, p2, q1), orient(p1, p2, q2), orient(q1, q2, p1), orient(q1, q2, p2)
        if ((o1 * o2 < 0) & (o3 * o4 < 0)).any():
            return True
    return False


def _ring_area_km2(ring: Ring) -> float:
    lat0 = np.radians(ring[:, 1].mean())
    x, y = ring[:, 0] * KM_PER_DEG_LON * np.cos(lat0), ring[:, 1] * KM_PER_DEG_LAT
    return float(abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])) / 2)


def area_km2(polygons: Polygons) -> float:
    return sum(_ring_area_km2(p[0]) - sum(_ring_area_km2(h) for h in p[1:]) for p in polygons)


def validate_geometry(geometry: dict) -> dict:
    """A clean copy of a user-drawn Polygon/MultiPolygon, or ValueError: at most MAX_VERTICES positions, no
    self-crossing rings, area between MIN_AREA_KM2 and MAX_AREA_KM2."""
    polygons = polygons_of(geometry)
    n = sum(len(r) for p in polygons for r in p)
    if n > MAX_VERTICES:
        raise ValueError(f'polygon has {n:,} positions; the limit is {MAX_VERTICES:,}')
    if any(_proper_crossings(r) for p in polygons for r in p):
        raise ValueError('polygon edges cross each other; draw a simple shape')
    area = area_km2(polygons)
    if not MIN_AREA_KM2 <= area <= MAX_AREA_KM2:
        raise ValueError(f'polygon area {area:,.0f} km2 is outside {MIN_AREA_KM2}-{MAX_AREA_KM2:,} km2')
    return to_geometry(polygons)


def to_geometry(polygons: Polygons) -> dict:
    coords = [[[[round(float(x), 6), round(float(y), 6)] for x, y in r] for r in p] for p in polygons]
    return {'type': 'Polygon', 'coordinates': coords[0]} if len(coords) == 1 else \
        {'type': 'MultiPolygon', 'coordinates': coords}


def bbox(polygons: Polygons) -> list[float]:
    """[west, south, east, north]."""
    allpts = np.vstack([p[0] for p in polygons])
    return [float(allpts[:, 0].min()), float(allpts[:, 1].min()), float(allpts[:, 0].max()),
            float(allpts[:, 1].max())]


# ---------------------------------------------------------------- spatial queries
def contains(polygons: Polygons, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Mask of points inside any polygon (inside its outer ring and outside its holes)."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    out = np.zeros(len(lat), dtype=bool)
    for poly in polygons:
        w, s = poly[0].min(axis=0)
        e, n = poly[0].max(axis=0)
        cand = np.flatnonzero(~out & (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n))
        if not len(cand):
            continue
        pts = np.column_stack([lon[cand], lat[cand]])
        inside = MplPath(poly[0]).contains_points(pts)
        for hole in poly[1:]:
            inside &= ~MplPath(hole).contains_points(pts)
        out[cand[inside]] = True
    return out


def boundary_km(polygons: Polygons, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Distance (km) from each point to the nearest polygon edge."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    a = np.vstack([r[:-1] for p in polygons for r in p])
    b = np.vstack([r[1:] for p in polygons for r in p])
    out = np.full(len(lat), np.inf)
    rows = max(1, CHUNK // len(a))
    for start in range(0, len(lat), rows):
        sl = slice(start, start + rows)
        kx = (KM_PER_DEG_LON * np.cos(np.radians(lat[sl])))[:, None]
        ax, ay = (a[:, 0] - lon[sl, None]) * kx, (a[:, 1] - lat[sl, None]) * KM_PER_DEG_LAT
        bx, by = (b[:, 0] - lon[sl, None]) * kx, (b[:, 1] - lat[sl, None]) * KM_PER_DEG_LAT
        dx, dy = bx - ax, by - ay
        t = np.clip(-(ax * dx + ay * dy) / np.maximum(dx * dx + dy * dy, 1e-12), 0, 1)
        out[sl] = np.hypot(ax + t * dx, ay + t * dy).min(axis=1)
    return out


def within_buffer(polygons: Polygons, lat: np.ndarray, lon: np.ndarray, km: float) -> np.ndarray:
    """Mask of points inside the region or at most `km` from its boundary."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    w, s, e, n = bbox(polygons)
    pad_lat = km / KM_PER_DEG_LAT
    pad_lon = km / (KM_PER_DEG_LON * max(np.cos(np.radians(max(abs(s), abs(n)) + pad_lat)), 0.05))
    near = np.flatnonzero((lat >= s - pad_lat) & (lat <= n + pad_lat) & (lon >= w - pad_lon) & (lon <= e + pad_lon))
    out = np.zeros(len(lat), dtype=bool)
    if not len(near):
        return out
    inside = contains(polygons, lat[near], lon[near])
    rest = near[~inside]
    out[near[inside]] = True
    if len(rest):
        out[rest] = boundary_km(polygons, lat[rest], lon[rest]) <= km
    return out


def simplify(geometry: dict, tol_deg: float = DISPLAY_TOL_DEG) -> dict:
    """Display copy: drop vertices within `tol_deg` of the last kept one; rings keep at least 4 positions."""
    def thin(ring: Ring) -> Ring:
        keep, last = [0], ring[0]
        for k in range(1, len(ring) - 1):
            if np.abs(ring[k] - last).max() >= tol_deg:
                keep.append(k)
                last = ring[k]
        keep.append(len(ring) - 1)
        return ring[keep] if len(keep) >= 4 else ring

    return to_geometry([[thin(r) for r in p] for p in polygons_of(geometry)])


# ---------------------------------------------------------------- catalog of states and counties
@dataclass(frozen=True)
class Region:
    key: str                    # 'state:CA', 'county:06037' or 'polygon:<hash>'
    kind: str
    id: str | None
    name: str
    geometry: dict
    polygons: Polygons
    state: str | None           # postal code of a state or a county's state

    @property
    def bbox(self) -> list[float]:
        return bbox(self.polygons)


class RegionCatalog:
    """State and county boundaries from app/data/regions/ (written by `python -m app.build_regions`)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._features: dict[str, dict[str, dict]] = {}
        self._lock = threading.Lock()

    def available(self) -> bool:
        return all((self.folder / f'{k}.geojson').is_file() for k in ('states', 'counties'))

    def _load(self, kind: str) -> dict[str, dict]:
        with self._lock:
            if kind not in self._features:
                path = self.folder / f'{kind}.geojson'
                if not path.is_file():
                    raise FileNotFoundError(f'{path} is missing: run `python -m app.build_regions`')
                feats = json.loads(path.read_text())['features']
                self._features[kind] = {str(f['id']): f for f in feats}
            return self._features[kind]

    def states(self) -> list[dict]:
        return sorted((f['properties'] for f in self._load('states').values()), key=lambda p: p['name'])

    def counties(self, state: str) -> list[dict]:
        rows = [f['properties'] for f in self._load('counties').values() if f['properties']['state'] == state]
        return sorted(({'fips': p['fips'], 'name': p['name'], 'state': p['state']} for p in rows),
                      key=lambda p: p['name'])

    def feature(self, kind: str, region_id: str) -> dict:
        """The stored GeoJSON Feature; KeyError when unknown."""
        table = self._load({'state': 'states', 'county': 'counties'}[kind])
        key = region_id.upper() if kind == 'state' else region_id
        if key not in table:
            raise KeyError(f'no {kind} {region_id!r}')
        return table[key]

    def region(self, kind: str, region_id: str) -> Region:
        f = self.feature(kind, region_id)
        props = f['properties']
        state = props['code'] if kind == 'state' else props['state']
        name = props['name'] if kind == 'state' else f"{props['name']}, {props['state']}"
        return Region(key=f'{kind}:{f["id"]}', kind=kind, id=str(f['id']), name=name, geometry=f['geometry'],
                      polygons=polygons_of(f['geometry']), state=state)


def polygon_region(geometry: dict, name: str = 'Drawn area', validated: bool = False) -> Region:
    """A Region for a user-drawn geometry (validated here unless the caller already did)."""
    clean = geometry if validated else validate_geometry(geometry)
    digest = hashlib.sha1(json.dumps(clean, sort_keys=True).encode()).hexdigest()[:16]
    return Region(key=f'polygon:{digest}', kind='polygon', id=None, name=name, geometry=clean,
                  polygons=polygons_of(clean), state=None)
