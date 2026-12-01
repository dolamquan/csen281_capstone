"""Federal and state wildland fire stations, added to the HIFLD local fire/EMS stations.

HIFLD's 52,057 "Fire and EMS stations" come from the USGS National Map and are almost all local (city, county,
district and volunteer) departments. Most federal wildland stations are missing. No public national layer of federal
wildland stations exists (checked Nov 2026), so two authoritative public sources are combined:

* USFS Office Locations (EDW_FSOfficeLocations_01): every Forest Service office, filtered here to the places that
  house firefighters (fire stations, work centers, guard stations, helibases, airtanker bases, hotshot crews,
  smokejumper bases). National, Forest Service only.
* Nevada Federal and State Fire Stations (NVFireInfo, hosted by NIFC): BLM, USFS, NPS, FWS and Nevada Division of
  Forestry engine and crew stations in Nevada.

BLM, NPS, FWS and BIA stations outside Nevada are still missing. Points within `dedupe_km` of a HIFLD station (the
same building) or of an earlier added point are dropped. Run `python -m src.federal_stations` to rebuild
fire_station_data/federal_stations.csv from the raw downloads (`--fetch` downloads them again first).
"""
import argparse
import json
import re
import ssl
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'fire_station_data' / 'federal_raw'
OUT = ROOT / 'fire_station_data' / 'federal_stations.csv'
USFS_URL = 'https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FSOfficeLocations_01/MapServer/0/query'
NEVADA_URL = ('https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/Fed_State_FireStations/'
              'FeatureServer/0/query')
COLUMNS = ['name', 'agency', 'kind', 'state', 'lat', 'lon']
EARTH_KM = 6371.0
DEDUPE_KM = 0.3

# first match wins; offices that order or manage resources but house none are left out
USFS_KINDS = [
    (re.compile(r'\bfire department\b|dispatch|training|lookout', re.I), None),
    (re.compile(r'smoke ?jumper', re.I), 'smokejumper base'),
    (re.compile(r'hot ?shot|\bIHC\b', re.I), 'hotshot crew'),
    (re.compile(r'(air ?)?tanker base|air ?center|air attack base', re.I), 'airtanker base'),
    (re.compile(r'heli ?base|helitack', re.I), 'helibase'),
    (re.compile(r'fire station|engine station|\bstation\s+\d+\b', re.I), 'fire station'),
    (re.compile(r'guard station', re.I), 'guard station'),
    (re.compile(r'work center', re.I), 'work center'),
]
NEVADA_AGENCY = {'BLM': 'BLM', 'FS': 'USFS', 'NPS': 'NPS', 'NWR': 'FWS', 'NDF': 'Nevada Division of Forestry'}
NEVADA_KIND = {'engine': 'engine station', 'engine/dozer': 'engine station', 'hotshots': 'hotshot crew',
               'handcrew': 'hand crew'}


def classify_usfs(name: str) -> str | None:
    """Kind of Forest Service office from its name, or None when it houses no firefighters."""
    for pattern, kind in USFS_KINDS:
        if pattern.search(name or ''):
            return kind
    return None


def _frame(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(records, columns=COLUMNS)


def usfs_records(rows: list[dict]) -> pd.DataFrame:
    """Forest Service offices that house firefighters, with coordinates."""
    out = []
    for r in rows:
        kind = classify_usfs(r.get('name') or '')
        lat, lon = r.get('latitude'), r.get('longitude')
        if kind is None or lat is None or lon is None:
            continue
        out.append({'name': r['name'], 'agency': 'USFS', 'kind': kind, 'state': r.get('state'),
                    'lat': float(lat), 'lon': float(lon)})
    return _frame(out)


def nevada_records(features: list[dict]) -> pd.DataFrame:
    """Nevada's interagency engine and crew stations (ArcGIS features in WGS84)."""
    out = []
    for f in features:
        a, g = f.get('attributes') or {}, f.get('geometry')
        if not g or g.get('x') is None or g.get('y') is None:
            continue
        code = str(a.get('Agency') or '').strip()
        resource = str(a.get('Resource') or '').strip().lower()
        out.append({'name': a.get('Facility_Name'), 'agency': NEVADA_AGENCY.get(code, code),
                    'kind': NEVADA_KIND.get(resource, resource or 'station'), 'state': a.get('Facility_State'),
                    'lat': float(g['y']), 'lon': float(g['x'])})
    return _frame(out)


def _xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def _chord(km: float) -> float:
    return 2 * np.sin(km / EARTH_KM / 2)


def merge_stations(hifld: pd.DataFrame, extra: pd.DataFrame,
                   dedupe_km: float = DEDUPE_KM) -> tuple[pd.DataFrame, pd.DataFrame]:
    """HIFLD stations plus the extra ones that are not the same building as one already kept.

    Returns (merged lat/lon/source table, the extra rows actually added).
    """
    kept = _xyz(hifld['lat'], hifld['lon'])
    tree = cKDTree(kept) if len(kept) else None
    added_xyz: list[np.ndarray] = []
    keep_rows = []
    for i, p in enumerate(_xyz(extra['lat'], extra['lon'])):
        if tree is not None and tree.query(p)[0] <= _chord(dedupe_km):
            continue
        if any(np.linalg.norm(p - q) <= _chord(dedupe_km) for q in added_xyz):
            continue
        added_xyz.append(p)
        keep_rows.append(i)
    added = extra.iloc[keep_rows].reset_index(drop=True)
    merged = pd.concat([hifld[['lat', 'lon']].assign(source='HIFLD'),
                        added[['lat', 'lon']].assign(source=added['agency'].to_numpy())], ignore_index=True)
    return merged, added


def _get(url: str, params: dict) -> dict:
    import httpx
    with httpx.Client(timeout=60, verify=ssl.create_default_context()) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        return resp.json()


def fetch() -> None:
    """Download both raw layers again into fire_station_data/federal_raw/."""
    RAW.mkdir(parents=True, exist_ok=True)
    usfs = _get(USFS_URL, {'where': '1=1', 'outFields': 'objectid,name,city,state,forest_name,district_name,'
                           'latitude,longitude,seasonal,equipment_only', 'returnGeometry': 'false', 'f': 'json',
                           'resultRecordCount': 2000})
    nevada = _get(NEVADA_URL, {'where': '1=1', 'outFields': 'Agency,District,Facility_Name,Facility_Type,'
                               'Facility_State,Resource', 'outSR': 4326, 'f': 'json'})
    (RAW / 'usfs_offices.json').write_text(json.dumps(usfs))
    (RAW / 'nv_fed_state.json').write_text(json.dumps(nevada))


def federal_table() -> pd.DataFrame:
    """Both sources from the raw downloads, Nevada's interagency list first (it is the more specific one)."""
    usfs = json.loads((RAW / 'usfs_offices.json').read_text())
    nevada = json.loads((RAW / 'nv_fed_state.json').read_text())
    return pd.concat([nevada_records(nevada['features']),
                      usfs_records([f['attributes'] for f in usfs['features']])], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--fetch', action='store_true', help='download the raw layers again first')
    args = parser.parse_args()
    if args.fetch:
        fetch()
    from src.features import data_paths, load_stations
    hifld = load_stations(data_paths(ROOT)[1])
    merged, added = merge_stations(hifld, federal_table())
    added.to_csv(OUT, index=False)
    by = added.groupby(['agency', 'kind']).size().rename('stations').reset_index()
    print(f'{len(added)} stations added to {len(hifld):,} HIFLD stations -> {OUT.relative_to(ROOT)}')
    print(by.to_string(index=False))
    fires = ROOT / 'app' / 'data' / 'fires.parquet'
    if fires.is_file():
        report = distance_shift(pd.read_parquet(fires), merged)
        (ROOT / 'results' / 'federal_sensitivity.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))


def distance_shift(fires: pd.DataFrame, merged: pd.DataFrame, far_km: float = 20.0) -> dict:
    """How the nearest-station distance of the 2019-2024 fires changes once the added stations count."""
    from src.features import station_features
    new = station_features(fires['LATITUDE'].to_numpy(), fires['LONGITUDE'].to_numpy(), merged)['D1_KM'].to_numpy()
    old = fires['D1_KM'].to_numpy()
    large = fires['LARGE'].astype(bool).to_numpy()
    federal = fires['OWNER'].astype(str).str.upper().isin(['USFS', 'BLM', 'NPS', 'FWS', 'BIA', 'OTHER FEDERAL']).to_numpy()
    acres = fires['FIRE_SIZE'].to_numpy(float)

    def share(mask: np.ndarray, d: np.ndarray, w: np.ndarray | None = None) -> float:
        w = np.ones(len(d)) if w is None else w
        return round(float(w[mask & (d >= far_km)].sum() / max(w[mask].sum(), 1e-9)), 4)

    every = np.ones(len(fires), bool)
    return {'fires': int(len(fires)), 'far_km': far_km,
            'fires_closer': int((new < old - 0.05).sum()), 'large_fires_closer': int((large & (new < old - 0.05)).sum()),
            'median_drop_km_where_closer': round(float(np.median((old - new)[new < old - 0.05])), 2),
            'far_share_before': share(every, old), 'far_share_after': share(every, new),
            'far_share_federal_before': share(federal, old), 'far_share_federal_after': share(federal, new),
            'large_far_share_of_acres_before': share(large, old, acres),
            'large_far_share_of_acres_after': share(large, new, acres)}


if __name__ == '__main__':
    main()
