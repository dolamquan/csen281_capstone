"""Build the web app's data folder (app/data/) from the cached feature table, the frozen models and the Part 7 results.

Run once (and again after the models change):  python -m app.prepare
Everything the API serves comes from these files or from the frozen model at request time; nothing is invented.
"""
import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from src.clustering import grid_index
from src.engineering import add_engineered_features, day_of_year
from src.features import data_paths
from src.serving import load_bundle, predict_bundle
from src.station_set import (feature_cache_path, load_station_set, resolve_model_dir, resolve_results,
                              station_set, write_marker)
from src.webdata import reliability_bins

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'app' / 'data'
CACHE = feature_cache_path(ROOT)          # $CAPSTONE_STATIONS picks hifld (default) or federal
TEST_FROM, CELL_KM = 2019, 25
CAL_EDGES = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
KEEP = ['FIRE_YEAR', 'DOY', 'LATITUDE', 'LONGITUDE', 'STATE', 'OWNER', 'CAUSE', 'FIRE_SIZE', 'LARGE', 'D1_KM',
        'D2_KM', 'D3_KM', 'STATIONS_25KM', 'CY', 'CX']
PLACE = ['FOD_ID', 'FIRE_NAME', 'FIPS_NAME', 'COUNTY', 'NWCG_REPORTING_UNIT_NAME']
log = logging.getLogger('prepare')


def place_columns() -> pd.DataFrame:
    """Name, county, reporting unit and record id of every FPA-FOD fire, row-aligned with the cached feature table.

    The cache was built from `SELECT ... FROM Fires` in table order (src.features.load_fires), so the same query
    order lines up row by row; the alignment is checked on year, size and coordinates before it is trusted."""
    with closing(sqlite3.connect(data_paths(ROOT)[0])) as con:
        place = pd.read_sql_query('SELECT FIRE_YEAR, FIRE_SIZE, LATITUDE, LONGITUDE, ' + ', '.join(PLACE) +
                                  ' FROM Fires', con)
    check = pd.read_parquet(CACHE, columns=['FIRE_YEAR', 'FIRE_SIZE', 'LATITUDE', 'LONGITUDE'])
    aligned = (len(place) == len(check) and (place['FIRE_YEAR'].to_numpy() == check['FIRE_YEAR'].to_numpy()).all()
               and np.allclose(place['FIRE_SIZE'], check['FIRE_SIZE'])
               and np.allclose(place['LATITUDE'], check['LATITUDE']) and np.allclose(place['LONGITUDE'], check['LONGITUDE']))
    if not aligned:
        raise RuntimeError('FPA-FOD rows do not line up with the cached feature table; rebuild the cache')
    county = place['FIPS_NAME'].fillna(place['COUNTY'])
    return pd.DataFrame({'FOD_ID': place['FOD_ID'], 'FIRE_NAME': place['FIRE_NAME'], 'COUNTY_NAME': county,
                         'UNIT_NAME': place['NWCG_REPORTING_UNIT_NAME'],
                         'LAT_EXACT': place['LATITUDE'], 'LON_EXACT': place['LONGITUDE']})


def model_dir() -> Path:
    return resolve_model_dir(ROOT)


def placement_path() -> Path:
    return resolve_results(ROOT, 'placement', 'json')


def build_fires(bundle: dict) -> pd.DataFrame:
    table = add_engineered_features(pd.read_parquet(CACHE))
    keep = (table['FIRE_YEAR'] >= TEST_FROM) & ~table['STACKED']
    place = place_columns()[keep.to_numpy()].reset_index(drop=True)
    test = table[keep].reset_index(drop=True)
    test['DOY'] = day_of_year(test)
    test['CY'], test['CX'] = grid_index(test['LATITUDE'].to_numpy(), test['LONGITUDE'].to_numpy(), CELL_KM)
    test['P'] = predict_bundle(bundle, test)[0].astype('float32')
    cols = list(dict.fromkeys(KEEP + bundle['features'] + ['P']))
    out = test[cols].copy()
    for c in out.select_dtypes('float64').columns:
        out[c] = out[c].astype('float32')
    return pd.concat([out, place], axis=1)


def day_index(fires: pd.DataFrame) -> list[dict]:
    rows = []
    for (year, doy), day in fires.groupby(['FIRE_YEAR', 'DOY'], sort=True):
        top = day.nlargest(min(10, len(day)), 'P')
        rows.append({'year': int(year), 'doy': int(doy), 'n': len(day), 'large': int(day['LARGE'].sum()),
                     'expected': round(float(day['P'].sum()), 2), 'top10_large': int(top['LARGE'].sum()),
                     'biggest': round(float(day['FIRE_SIZE'].max()), 1)})
    return rows


def cell_layer(fires: pd.DataFrame, placement: dict) -> list[list]:
    """[cy, cx, type index, mean model risk 2019-24, fires per year 2019-24] for every RQ2 grid cell."""
    years = fires['FIRE_YEAR'].nunique()
    g = fires.groupby(['CY', 'CX'])
    risk, rate = g['P'].mean(), g.size() / years
    out = []
    for cy, cx, t in placement['cells']:
        key = (cy, cx)
        out.append([cy, cx, t, round(float(risk.get(key, np.nan)), 4) if key in risk.index else None,
                    round(float(rate.get(key, 0.0)), 2)])
    return out


def write_history() -> None:
    """Fires and large fires per 25 km cell over every FPA-FOD year, for scoring live fires (src.live_features)."""
    table = pd.read_parquet(CACHE, columns=['FIRE_YEAR', 'LATITUDE', 'LONGITUDE', 'LARGE'])
    cy, cx = grid_index(table['LATITUDE'].to_numpy(), table['LONGITUDE'].to_numpy(), CELL_KM)
    hist = (pd.DataFrame({'cy': cy, 'cx': cx, 'n': 1, 'k': table['LARGE'].to_numpy(dtype=int)})
            .groupby(['cy', 'cx'], as_index=False).sum())
    hist.to_parquet(DATA / 'history.parquet', index=False)
    years = {'first': int(table['FIRE_YEAR'].min()), 'last': int(table['FIRE_YEAR'].max())}
    (DATA / 'history.json').write_text(json.dumps(years))
    log.info('history: %s cells, years %s-%s', f'{len(hist):,}', years['first'], years['last'])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    DATA.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle(model_dir() / 'rq1_final.joblib')
    placement = json.loads(placement_path().read_text())

    fires = build_fires(bundle)
    fires.to_parquet(DATA / 'fires.parquet', index=False)
    log.info('fires: %s rows (2019-2024, stacked coordinates removed)', f'{len(fires):,}')

    (DATA / 'days.json').write_text(json.dumps(day_index(fires), separators=(',', ':')))
    (DATA / 'cells.json').write_text(json.dumps(cell_layer(fires, placement), separators=(',', ':')))
    calibration = reliability_bins(fires['LARGE'].to_numpy(), fires['P'].to_numpy(), CAL_EDGES)
    by_year = [{'year': int(y), 'n': len(d), 'large': int(d['LARGE'].sum()), 'expected': float(d['P'].sum())}
               for y, d in fires.groupby('FIRE_YEAR')]
    (DATA / 'calibration.json').write_text(json.dumps({'bins': calibration, 'by_year': by_year,
                                                       'base_rate': float(fires['LARGE'].mean())}))

    stations = load_station_set(ROOT).round(4)          # the set the model measured distance to (live uses it too)
    log.info('station set: %s', station_set())
    (DATA / 'stations.json').write_text(json.dumps(stations[['lon', 'lat']].to_numpy().tolist(),
                                                   separators=(',', ':')))
    write_history()
    write_federal()
    write_marker(DATA)          # the server loads the models and placement of this set, whatever its environment
    log.info('stations: %s; cells: %s; days: %s', f'{len(stations):,}', f"{len(placement['cells']):,}",
             f"{fires.groupby(['FIRE_YEAR', 'DOY']).ngroups:,}")
    write_context()


def write_context() -> None:
    """Per-fire weather / travel / terrain and pilot scores (app/context.py). Optional: the app serves without it."""
    from app.context import build
    try:
        log.info('fire context: %s', build(ROOT, DATA))
    except (OSError, RuntimeError, ValueError, KeyError) as err:
        log.warning('fire context not built (%s); run python -m app.context build once the caches exist', err)


def write_federal() -> None:
    """Federal and state wildland stations for the map (src/federal_stations.py builds the CSV)."""
    src = ROOT / 'fire_station_data' / 'federal_stations.csv'
    if station_set() == 'federal':              # already in stations.json, which the model measured distance to
        (DATA / 'federal.json').write_text('[]')
        return
    if not src.is_file():
        log.warning('no %s: run python -m src.federal_stations', src.relative_to(ROOT))
        return
    rows = pd.read_csv(src)
    (DATA / 'federal.json').write_text(json.dumps(
        [[round(r.lon, 4), round(r.lat, 4), str(r.name), str(r.agency), str(r.kind)] for r in rows.itertuples()],
        separators=(',', ':')))
    log.info('federal and state wildland stations: %d', len(rows))


if __name__ == '__main__':
    main()
