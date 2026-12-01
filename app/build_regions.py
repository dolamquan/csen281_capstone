"""Download the US Census cartographic state and county boundaries and write compact GeoJSON for the region picker.

Run once:  python -m app.build_regions      (writes app/data/regions/states.geojson and counties.geojson, ~6 MB)

Uses the 1:5,000,000 cartographic boundary files (cb_2023_us_{state,county}_5m.zip, about 3 MB together): accurate
to a few hundred metres, which is enough to decide which fires and stations fall in a county, and small enough to
send to the map. The shapefiles are read with a minimal reader below (polygon shapes and dBASE attributes only),
so no GIS packages are needed.
"""
import io
import json
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'app' / 'data' / 'regions'
BASE_URL = 'https://www2.census.gov/geo/tiger/GENZ2023/shp/'
FILES = {'states': 'cb_2023_us_state_5m.zip', 'counties': 'cb_2023_us_county_5m.zip'}
MAX_DOWNLOAD_BYTES = 50_000_000
DECIMALS = 4                                      # ~11 m, far below the 5m file's own accuracy
POLYGON_TYPES = {5, 15, 25}                       # Polygon, PolygonZ, PolygonM


# ---------------------------------------------------------------- minimal shapefile reader
def read_dbf(data: bytes) -> list[dict]:
    """Records of a dBASE III table as dicts of stripped strings."""
    n_records, header_len, record_len = struct.unpack('<IHH', data[4:12])
    fields, pos = [], 32
    while data[pos] != 0x0D:
        name = data[pos:pos + 11].split(b'\0')[0].decode('ascii')
        fields.append((name, data[pos + 16]))
        pos += 32
    rows = []
    for i in range(n_records):
        start = header_len + i * record_len + 1           # skip the deletion flag
        row, offset = {}, start
        for name, length in fields:
            row[name] = data[offset:offset + length].decode('latin-1').strip()
            offset += length
        rows.append(row)
    return rows


def _signed_area(ring: list[list[float]]) -> float:
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:])) / 2


def _contains(ring: list[list[float]], x: float, y: float) -> bool:
    inside = False
    for (x0, y0), (x1, y1) in zip(ring, ring[1:]):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def rings_to_geometry(rings: list[list[list[float]]]) -> dict:
    """Shapefile rings (outer clockwise, holes counter-clockwise) as a GeoJSON Polygon or MultiPolygon."""
    outers = [[r] for r in rings if _signed_area(r) <= 0]
    for hole in (r for r in rings if _signed_area(r) > 0):
        owner = next((p for p in outers if _contains(p[0], *hole[0])), None)
        if owner is not None:
            owner.append(hole)
    polygons = [[r[::-1] for r in p] for p in outers]     # GeoJSON (RFC 7946): outer CCW, holes CW
    if len(polygons) == 1:
        return {'type': 'Polygon', 'coordinates': polygons[0]}
    return {'type': 'MultiPolygon', 'coordinates': polygons}


def read_shp(data: bytes) -> list[dict | None]:
    """Geometries of a polygon shapefile, in record order (None for null shapes)."""
    out, pos = [], 100
    while pos < len(data):
        _, words = struct.unpack('>II', data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + 2 * words]
        pos += 8 + 2 * words
        shape_type = struct.unpack('<i', body[:4])[0]
        if shape_type not in POLYGON_TYPES:
            out.append(None)
            continue
        n_parts, n_points = struct.unpack('<ii', body[36:44])
        parts = list(struct.unpack(f'<{n_parts}i', body[44:44 + 4 * n_parts])) + [n_points]
        start = 44 + 4 * n_parts
        xy = struct.unpack(f'<{2 * n_points}d', body[start:start + 16 * n_points])
        points = [[round(xy[2 * i], DECIMALS), round(xy[2 * i + 1], DECIMALS)] for i in range(n_points)]
        out.append(rings_to_geometry([points[a:b] for a, b in zip(parts, parts[1:])]))
    return out


def read_zip(blob: bytes) -> list[tuple[dict, dict]]:
    """(attributes, geometry) pairs of the one shapefile inside a Census zip."""
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        names = zf.namelist()
        shp = next(n for n in names if n.lower().endswith('.shp'))
        dbf = next(n for n in names if n.lower().endswith('.dbf'))
        geoms, rows = read_shp(zf.read(shp)), read_dbf(zf.read(dbf))
    if len(geoms) != len(rows):
        raise ValueError(f'{shp}: {len(geoms)} shapes but {len(rows)} attribute rows')
    return [(r, g) for r, g in zip(rows, geoms) if g is not None]


# ---------------------------------------------------------------- outputs
def state_features(records: list[tuple[dict, dict]]) -> list[dict]:
    return [{'type': 'Feature', 'id': r['STUSPS'], 'geometry': g,
             'properties': {'code': r['STUSPS'], 'name': r['NAME'], 'fips': r['STATEFP']}} for r, g in records]


def county_features(records: list[tuple[dict, dict]]) -> list[dict]:
    return [{'type': 'Feature', 'id': r['GEOID'], 'geometry': g,
             'properties': {'fips': r['GEOID'], 'name': r.get('NAMELSAD') or r['NAME'],
                            'state': r.get('STUSPS', ''), 'state_fips': r['STATEFP']}} for r, g in records]


def download(name: str) -> bytes:
    with urllib.request.urlopen(BASE_URL + name, timeout=120) as resp:
        blob = resp.read(MAX_DOWNLOAD_BYTES + 1)
    if len(blob) > MAX_DOWNLOAD_BYTES:
        raise ValueError(f'{name} is larger than expected')
    return blob


def fill_county_states(counties: list[dict], states: list[dict]) -> list[dict]:
    """Older files lack STUSPS on counties: map state FIPS to the postal code."""
    code = {s['properties']['fips']: s['properties']['code'] for s in states}
    return [{**c, 'properties': {**c['properties'], 'state': c['properties']['state'] or
                                 code.get(c['properties']['state_fips'], '')}} for c in counties]


def main(out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    states = state_features(read_zip(download(FILES['states'])))
    counties = fill_county_states(county_features(read_zip(download(FILES['counties']))), states)
    for name, feats in (('states', states), ('counties', counties)):
        path = out_dir / f'{name}.geojson'
        path.write_text(json.dumps({'type': 'FeatureCollection', 'features': feats}, separators=(',', ':')))
        print(f'{path}: {len(feats):,} features, {path.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DIR)
