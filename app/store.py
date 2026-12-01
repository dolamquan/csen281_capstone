"""Everything the API answers with: the prepared data (app/data/), the Part 7 placement results and the frozen models.

The model is reached only through two callables (`predict`, `contribs`) so the store can be tested without it.
"""
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.clustering import grid_index
from src.placement import insert_station
from src.serving import align_categories, load_bundle, predict_bundle
from src.siting import haversine_km
from src.registry import load_active
from src.station_set import read_marker, resolve_model_dir, resolve_results
from src.webdata import Pairs, cell_bounds, evaluate_sites, first_reach, group_contributions, nearest_candidate

CELL_KM = 25
REACH_KM = 8                       # a station "reaches" fires within this distance (~70% of its effect, Part 7.1)
SNAP_KM = 30                       # a what-if click snaps to the nearest candidate site within this distance
CURVE_KM = [0.5, 1, 2, 3, 5, 8, 12, 18, 25, 35, 50]
GROUPS = {'Station access': ['LOG2_D1', 'LOG2_D2', 'LOG2_D3', 'LOG1P_STATIONS_25KM'],
          'Fire history here': ['LOG1P_PRIOR_FIRE_RATE', 'PRIOR_LARGE_RATE'],
          'Recent fires nearby': ['LOG1P_RECENT_7D_25KM', 'LOG1P_RECENT_7D_100KM'],
          'Season and time of day': ['DOY_SIN', 'DOY_COS', 'WEEKDAY', 'DISC_HOUR', 'HOUR_MISSING'],
          'Land owner': ['OWNER'],
          'Place': ['LATITUDE', 'LONGITUDE', 'STATE']}
TYPE_ORDER = ['Remote federal wildlands', 'Federal forests, partial coverage', 'Private-land spring fires',
              'Tribal lands', 'not under-served']
HELP_FITS = {'Remote federal wildlands': 'Detection, aviation and pre-positioned federal initial attack, not a '
                                         'structural station.',
             'Federal forests, partial coverage': 'Federal crews; stations only for the private in-holdings.',
             'Private-land spring fires': 'Rural and volunteer stations, burn restrictions and prevention.',
             'Tribal lands': 'Tribal and BIA fire programmes, planned with the tribes.',
             'not under-served': 'New stations, where the typical fire is 5-10 km from help.'}
FEATURED = {(2024, 57): 'Texas Panhandle outbreak; Smokehouse Creek starts',
            (2020, 229): 'California lightning siege begins',
            (2024, 206): 'Western summer day; Park Fire starts',
            (2022, 64): 'Busiest day of 2019-2024'}
MODEL_LOCK = threading.Lock()   # XGBoost Booster.predict is not guaranteed thread-safe; calls take milliseconds
STRATEGY_LABELS = {'model-guided': 'Model-guided', 'model-guided on acres': 'Model-guided on acres',
                   'covering rule (3.2)': 'Covering rule', 'remotest cells': 'Remotest cells',
                   'busiest cells': 'Busiest cells', 'random': 'Random sites'}


AGENCIES = {'USFS', 'BLM', 'BIA', 'NPS', 'FWS', 'BOR'}
# What-if and plan numbers rescore fires with a closer station. The model learned that distance and large fires go
# together, not that a station causes the drop: part of distance stands in for the place itself (the Part 6 ablation
# gain falls from +0.016 to +0.013 PR-AUC once fire history is known). Read them as best-case estimates.
ESTIMATE_NOTE = ('Best case, not a promise: the model links distance with large fires, but part of that link is the '
                 'place itself, so real savings are likely smaller. Distances are straight-line; drive time is '
                 'checked only for the refined site points.')
FEDERAL_NEAR_KM = 15.0             # a federal or state wildland station this close already gives initial attack


def fire_name(raw: object) -> str | None:
    """FPA-FOD fire names are upper case ('SMOKEHOUSE CREEK'); show them in title case, None when missing."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    text = str(raw).strip()
    return text.title() if text else None


def text_or_none(raw: object) -> str | None:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    text = str(raw).strip()
    return text or None


def owner_label(code: object) -> str:
    """Display label for an FPA-FOD owner code: agency acronyms stay upper case, the rest is sentence case."""
    text = str(code).strip()
    return text.upper() if text.upper() in AGENCIES else text[:1].upper() + text[1:].lower()


@dataclass
class Store:
    fires: pd.DataFrame
    days: list[dict]
    cells: list[list]
    stations: list[list[float]]
    calibration: dict
    placement: dict
    rq2: dict
    meta_model: dict
    predict: Callable[[pd.DataFrame], np.ndarray]
    contribs: Callable[[pd.DataFrame], np.ndarray]
    features: list[str]
    threshold: float
    points: dict = field(default_factory=dict)     # refined station points by site (app/siting.py)
    federal: list = field(default_factory=list)    # [lon, lat, name, agency, kind] wildland stations (map only)
    context_data: object = None                    # app.context.FireContext: weather/travel/terrain + pilot scores
    _cand: pd.DataFrame = field(init=False, repr=False)
    _pairs: Pairs = field(init=False, repr=False)
    _cell_pos: dict = field(init=False, repr=False)
    _by_day: dict = field(init=False, repr=False)
    _geojson: dict | None = field(init=False, repr=False, default=None)
    _far: pd.DataFrame = field(init=False, repr=False)

    def __post_init__(self) -> None:
        cand = pd.DataFrame(self.placement['candidates'])
        cand['cy'], cand['cx'] = grid_index(cand['la'].to_numpy(), cand['lo'].to_numpy(), CELL_KM)
        cand['acres'] = self.placement.get('acres', [0.0] * len(cand))
        cand['name'] = self.placement.get('site_names', ['county not recorded'] * len(cand))
        self._cand = cand
        self._pairs = Pairs.from_lists([[(int(j), float(r)) for j, r in row] for row in self.placement['pairs']])
        self._cell_pos = {(c[0], c[1]): i for i, c in enumerate(self.cells)}
        self._by_day = {(int(y), int(d)): idx.to_numpy()
                        for (y, d), idx in self.fires.groupby(['FIRE_YEAR', 'DOY']).groups.items()}
        # large 2019-2024 fires that started beyond a station's reach: what a new station could newly cover
        far = self.fires[self.fires['LARGE'].astype(bool) & (self.fires['D1_KM'] > REACH_KM)]
        self._far = pd.DataFrame({'lat': far['LATITUDE'].to_numpy(float), 'lon': far['LONGITUDE'].to_numpy(float),
                                  'acres': far['FIRE_SIZE'].to_numpy(float)})
        fed = np.array([[r[1], r[0]] for r in self.federal], dtype=float).reshape(-1, 2)
        self._fed_lat, self._fed_lon = fed[:, 0], fed[:, 1]

    def nearest_federal(self, lat: float, lon: float) -> dict | None:
        """Nearest federal or state wildland station (not in the model's station layer), or None if none loaded."""
        if not len(self._fed_lat):
            return None
        km = haversine_km(lat, lon, self._fed_lat, self._fed_lon)
        i = int(np.argmin(km))
        name, agency = self.federal[i][2], self.federal[i][3]
        return {'km': round(float(km[i]), 1), 'name': str(name), 'agency': str(agency),
                'nearby': bool(km[i] <= FEDERAL_NEAR_KM)}

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, root: Path) -> 'Store':
        data = root / 'app' / 'data'
        stations_set = read_marker(data)                     # the set app/data was prepared with, not $CAPSTONE_STATIONS
        model_dir = resolve_model_dir(root, stations_set)
        if stations_set == 'hifld':                          # the active registry model (rq1-1.0.0 by default)
            bundle, _ = load_active(root)
        else:
            bundle = load_bundle(model_dir / 'rq1_final.joblib')
        placement_file = resolve_results(root, 'placement', 'json', stations_set)
        booster = bundle['model'].get_booster()

        def contribs(frame: pd.DataFrame) -> np.ndarray:
            import xgboost as xgb
            X = align_categories(frame, bundle['categories'])[bundle['features']]
            with MODEL_LOCK:
                return booster.predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)

        def predict(frame: pd.DataFrame) -> np.ndarray:
            with MODEL_LOCK:
                return predict_bundle(bundle, frame)[0]

        def read(name: str):
            return json.loads((data / name).read_text())

        meta = dict(bundle.get('metadata', {}))
        meta['source'] = model_dir.name
        meta['stations'] = stations_set
        fires = pd.read_parquet(data / 'fires.parquet')
        from app.context import FireContext
        return cls(fires=fires, days=read('days.json'), cells=read('cells.json'),
                   stations=read('stations.json'), calibration=read('calibration.json'),
                   placement=json.loads(placement_file.read_text()),
                   rq2=joblib.load(model_dir / 'rq2_cell_types.joblib'), meta_model=meta,
                   predict=predict, contribs=contribs,
                   features=list(bundle['features']), threshold=float(bundle['threshold']),
                   points=read('sites.json') if (data / 'sites.json').is_file() else {},
                   federal=read('federal.json') if (data / 'federal.json').is_file() else [],
                   context_data=FireContext.load(data, fires))

    # ---------------------------------------------------------------- overview
    def meta(self) -> dict:
        p = self.placement
        featured = [{'year': y, 'doy': d, 'label': label} for (y, d), label in FEATURED.items()
                    if any(r['year'] == y and r['doy'] == d for r in self.days)]
        return {'model': {'family': self.meta_model.get('family'), 'version': self.meta_model.get('version'),
                          'source': self.meta_model.get('source'),
                          'stations': self.meta_model.get('stations', 'hifld'),
                          'train_years': self.meta_model.get('train_years'),
                          'calibration_years': self.meta_model.get('calibration_years')},
                'threshold': self.threshold, 'n_stations': int(p.get('n_stations', len(self.stations))),
                'n_federal': len(self.federal),
                'large_per_year': p['large_per_year'], 'knees': p['knees'], 'standard': p['standard'],
                'featured': featured, 'first_day': self.days[0], 'last_day': self.days[-1]}

    def day_list(self, year: int) -> list[dict]:
        return [d for d in self.days if d['year'] == year]

    def cell_geojson(self) -> dict:
        if self._geojson is None:
            self._geojson = self._build_geojson()
        return self._geojson

    def _build_geojson(self) -> dict:
        if not self.cells:
            return {'type': 'FeatureCollection', 'features': []}
        arr = np.array([[c[0], c[1]] for c in self.cells])
        s, w, n, e = cell_bounds(arr[:, 0], arr[:, 1], CELL_KM)
        feats = []
        for i, c in enumerate(self.cells):
            ring = [[w[i], s[i]], [e[i], s[i]], [e[i], n[i]], [w[i], n[i]], [w[i], s[i]]]
            ring = [[round(float(x), 4), round(float(y), 4)] for x, y in ring]
            feats.append({'type': 'Feature', 'id': i, 'geometry': {'type': 'Polygon', 'coordinates': [ring]},
                          'properties': {'type': c[2], 'risk': c[3], 'rate': c[4]}})
        return {'type': 'FeatureCollection', 'features': feats}

    # ---------------------------------------------------------------- fires
    def _fire_summary(self, i: int, r) -> dict:
        lat = float(getattr(r, 'LAT_EXACT', r.LATITUDE))
        lon = float(getattr(r, 'LON_EXACT', r.LONGITUDE))
        fod = getattr(r, 'FOD_ID', None)
        return {'id': int(i), 'lat': round(lat, 5), 'lon': round(lon, 5),
                'name': fire_name(getattr(r, 'FIRE_NAME', None)), 'county': text_or_none(getattr(r, 'COUNTY_NAME', None)),
                'unit': text_or_none(getattr(r, 'UNIT_NAME', None)), 'city': None, 'plss': None,
                'record': f'FPA-FOD {int(fod)}' if fod is not None and not pd.isna(fod) else None,
                'state': str(r.STATE), 'owner': owner_label(r.OWNER), 'cause': str(r.CAUSE),
                'hour': None if pd.isna(r.DISC_HOUR) else int(r.DISC_HOUR), 'd1': round(float(r.D1_KM), 1),
                'p': round(float(r.P), 4), 'flag': bool(r.P >= self.threshold),
                'large': bool(r.LARGE), 'acres': round(float(r.FIRE_SIZE), 1)}

    def day_fires(self, year: int, doy: int) -> list[dict]:
        rows = self._by_day.get((year, doy))
        if rows is None:
            return []
        day = self.fires.loc[rows].sort_values('P', ascending=False)
        return [self._fire_summary(i, r) for i, r in zip(day.index, day.itertuples())]

    def explain(self, row: pd.DataFrame) -> dict:
        """Grouped model contributions, the new-station risk curve and the RQ2 cell type for one fire (one row with
        the model features plus D1_KM, D2_KM, D3_KM, STATIONS_25KM). Shared by replayed and live fires."""
        contrib = np.asarray(self.contribs(row))
        groups = group_contributions(contrib[:, :-1], self.features, GROUPS)
        d = tuple(row[c].to_numpy() for c in ('D1_KM', 'D2_KM', 'D3_KM', 'STATIONS_25KM'))
        frames = []
        for km in CURVE_KM:
            n1, n2, n3, n25 = insert_station(*d, km)
            frames.append(row.assign(LOG2_D1=np.log2(n1 + 1), LOG2_D2=np.log2(n2 + 1), LOG2_D3=np.log2(n3 + 1),
                                     LOG1P_STATIONS_25KM=np.log1p(n25)))
        curve = self.predict(pd.concat(frames, ignore_index=True))
        cy, cx = grid_index(row['LATITUDE'].to_numpy(), row['LONGITUDE'].to_numpy(), CELL_KM)
        pos = self._cell_pos.get((int(cy[0]), int(cx[0])))
        return {'d2': round(float(row['D2_KM'].iloc[0]), 1), 'd3': round(float(row['D3_KM'].iloc[0]), 1),
                'stations_25km': int(row['STATIONS_25KM'].iloc[0]),
                'cell_type': TYPE_ORDER[self.cells[pos][2]] if pos is not None else None,
                'base_logit': float(contrib[0, -1]), 'groups': groups,
                'federal': self.nearest_federal(float(row['LATITUDE'].iloc[0]), float(row['LONGITUDE'].iloc[0])),
                'estimate_note': ESTIMATE_NOTE,
                'curve': [{'km': km, 'p': round(float(p), 4)} for km, p in zip(CURVE_KM, curve)]}

    def fire_detail(self, fire_id: int) -> dict | None:
        if not 0 <= fire_id < len(self.fires):
            return None
        row = self.fires.iloc[[fire_id]]
        r = next(row.itertuples())
        return {**self._fire_summary(fire_id, r), 'year': int(r.FIRE_YEAR), 'doy': int(r.DOY), **self.explain(row),
                **self.fire_extras(fire_id, r)}

    def active_model_spec(self) -> dict:
        from app.context import active_spec
        return active_spec(self.meta_model.get('registry_version') or self.meta_model.get('version'), self.threshold)

    def fire_extras(self, fire_id: int, r) -> dict:
        """`context` (weather, travel, terrain) and `models` (active first, then pilots) for one replay fire."""
        from app.context import no_context
        active = self.active_model_spec()
        if self.context_data is None:
            return no_context(active, float(r.P))
        return self.context_data.extras(fire_id, state=str(r.STATE), year=int(r.FIRE_YEAR), doy=int(r.DOY),
                                        active=active, p=float(r.P))

    # ---------------------------------------------------------------- sites and plans
    def _point(self, s: int) -> dict | None:
        """Exact station point for a site, if app/siting.py has refined it: the model's best spot in the cell,
        moved onto the nearest road when the road check passed."""
        p = self.points.get(str(s))
        if not p or not p.get('refined'):
            return None
        keys = ('lat', 'lon', 'model_lat', 'model_lon', 'road_ok', 'snap_m', 'detour', 'minutes', 'note',
                'avoided_plan_years', 'centre_avoided_plan_years')
        return {k: p.get(k) for k in keys}

    def _site_rows(self, sites: list[int], marginal: list[float],
                   marginal_acres: list[float] | None = None) -> list[dict]:
        c = self._cand
        rows = []
        for k, (s, m) in enumerate(zip(sites, marginal)):
            point = self._point(int(s))
            rows.append({'site': int(s), 'rank': k + 1, 'name': str(c.at[s, 'name']),
                         'lat': point['lat'] if point else float(c.at[s, 'la']),
                         'lon': point['lon'] if point else float(c.at[s, 'lo']),
                         'cell_lat': float(c.at[s, 'la']), 'cell_lon': float(c.at[s, 'lo']), 'point': point,
                         'type': TYPE_ORDER[int(c.at[s, 't'])], 'km_today': float(c.at[s, 'km']),
                         'fires_per_year': float(c.at[s, 'f']), 'avoided': round(m, 3),
                         'avoided_acres': round(marginal_acres[k], 1) if marginal_acres else None,
                         'acres_each': float(c.at[s, 'acres'])})
            rows[-1]['federal'] = self.nearest_federal(rows[-1]['lat'], rows[-1]['lon'])
        return rows

    def _evaluate(self, sites: list[int]) -> dict:
        c = self._cand
        out = evaluate_sites(sites, self._pairs, c['p0'].to_numpy(), c['f'].to_numpy(), c['acres'].to_numpy())
        history: dict[int, list] = {}
        for k, changes in enumerate(out['steps']):
            for j, risk in changes:
                history.setdefault(j, []).append([k, round(risk, 4)])
        helped = []
        for j, risk in out['cells'].items():
            pos = self._cell_pos.get((int(c.at[j, 'cy']), int(c.at[j, 'cx'])))
            if pos is not None:
                helped.append({'cell': pos, 'risk': round(risk, 4), 'before': float(c.at[j, 'p0']),
                               'steps': history.get(j, [])})
        return {**out, 'helped': helped}

    def _coverage(self, rows: list[dict]) -> dict:
        """Which real 2019-2024 large fires that started more than REACH_KM from any station would have had one
        of the plan's stations within REACH_KM, and at which build step each was first reached."""
        far = self._far
        step = first_reach(np.array([r['lat'] for r in rows]), np.array([r['lon'] for r in rows]),
                           far['lat'].to_numpy(), far['lon'].to_numpy(), REACH_KM)
        reached = step >= 0
        fires = [[round(lo, 4), round(la, 4), int(k), round(a, 1)]
                 for lo, la, k, a in zip(far['lon'], far['lat'], step, far['acres'])]
        return {'radius_km': REACH_KM, 'years': '2019-2024', 'total': len(fires), 'reached': int(reached.sum()),
                'acres_reached': float(far['acres'].to_numpy()[reached].sum()),
                'acres_total': float(far['acres'].sum()), 'fires': fires}

    def n_sites(self) -> int:
        return self._pairs.n_sites

    def snap(self, lat: float, lon: float) -> dict | None:
        hit = nearest_candidate(lat, lon, self._cand['la'].to_numpy(), self._cand['lo'].to_numpy(), SNAP_KM)
        if hit is None:
            return None
        s, km = hit
        return {**self._site_rows([s], [0.0])[0], 'snap_km': round(km, 1)}

    def whatif(self, sites: list[int]) -> dict:
        out = self._evaluate(sites)
        n = len(out['sites'])
        best = self.placement['scored']['model-guided']
        return {'sites': self._site_rows(out['sites'], out['marginal']), 'fires': out['fires'],
                'acres': out['acres'], 'helped': out['helped'], 'best_same_budget': best[min(n, len(best) - 1)],
                'growth': n / self.meta()['n_stations'], 'estimate': 'best case', 'estimate_note': ESTIMATE_NOTE}

    def plan(self, unit: str, budget: int, fit_only: bool) -> dict:
        p = self.placement
        if fit_only:
            order, label = p['restricted'], 'Model-guided, only where a station fits'
        elif unit == 'acres':
            order, label = p['acres_plan'], 'Model-guided on acres'
        else:
            order, label = p['plans']['model-guided'], 'Model-guided'
        out = self._evaluate(order[:budget])
        rows = self._site_rows(out['sites'], out['marginal'], out['marginal_acres'])
        series = p['acres_scored'] if unit == 'acres' else p['scored']
        strategies = [{'key': k, 'label': STRATEGY_LABELS.get(k, k), 'curve': v} for k, v in series.items()]
        covering, model = series['covering rule (3.2)'], series['model-guided']
        b = min(budget, len(covering) - 1)
        return {'label': label, 'unit': unit, 'budget': len(out['sites']), 'fit_only': fit_only,
                'sites': rows, 'fires': out['fires'], 'coverage': self._coverage(rows),
                'acres': out['acres'], 'helped': out['helped'], 'strategies': strategies,
                'hindsight': p['hindsight'], 'vs_covering': model[b] / covering[b] if covering[b] else None,
                'growth': len(out['sites']) / self.meta()['n_stations'], 'large_per_year': p['large_per_year'],
                'max_budget': len(order), 'estimate': 'best case', 'estimate_note': ESTIMATE_NOTE}

    def _station_sources(self) -> list[dict]:
        if self.meta_model.get('stations') == 'federal':
            return [{'name': 'HIFLD fire and EMS stations, plus USFS and Nevada interagency wildland stations',
                     'use': 'Distances to help', 'detail': f'{len(self.stations):,} stations'}]
        return [{'name': 'HIFLD fire and EMS stations', 'use': 'Distances to help',
                 'detail': f'{len(self.stations):,} stations'},
                {'name': 'USFS offices and Nevada interagency stations', 'use': 'Map only (not in the model yet)',
                 'detail': f'{len(self.federal):,} federal and state wildland stations'}]

    # ---------------------------------------------------------------- RQ2 types
    def areas(self) -> dict:
        rq2, c = self.rq2, self._cand
        km = rq2['kmeans']
        centres = rq2['scaler'].inverse_transform(km.cluster_centers_)
        counts = np.bincount(km.labels_, minlength=km.n_clusters)
        names = {int(k): v for k, v in rq2['type_names'].items()}
        best50 = self.placement['plans']['model-guided'][:50]
        drop = self._evaluate(best50)
        avoided = pd.Series(0.0, index=TYPE_ORDER)
        for j, risk in drop['cells'].items():
            avoided[TYPE_ORDER[int(c.at[j, 't'])]] += float(c.at[j, 'f'] * (c.at[j, 'p0'] - risk))
        type_name = c['t'].map(lambda t: TYPE_ORDER[int(t)])
        expected = (c['f'] * c['p0']).groupby(type_name).sum()
        site_types = pd.Series([TYPE_ORDER[int(c.at[s, 't'])] for s in best50]).value_counts()
        types = []
        for k in range(km.n_clusters):
            prof = dict(zip(rq2['features'], centres[k]))
            name = names[k]
            types.append({'name': name, 'cells': int(counts[k]),
                          'median_km': round(float(np.exp(prof['log_median_dist'])), 1),
                          'stations_25km': round(float(np.expm1(prof['log1p_stations_25km'])), 1),
                          'shares': {g: round(float(prof[f'{g}_share']), 3)
                                     for g in ('federal', 'private', 'state_local', 'tribal')},
                          'help': HELP_FITS.get(name, ''), 'sites_in_50': int(site_types.get(name, 0)),
                          'expected_large': round(float(expected.get(name, 0.0)), 1),
                          'avoided_by_50': round(float(avoided[name]), 2)})
        types.sort(key=lambda t: TYPE_ORDER.index(t['name']))
        return {'types': types, 'type_order': TYPE_ORDER, 'config': rq2['config'],
                'not_under_served': {'help': HELP_FITS['not under-served'],
                                     'sites_in_50': int(site_types.get('not under-served', 0)),
                                     'avoided_by_50': round(float(avoided['not under-served']), 2)}}

    # ---------------------------------------------------------------- model health
    def health(self) -> dict:
        tm = self.meta_model.get('test_metrics', {})
        return {'model': self.meta()['model'], 'threshold': self.threshold,
                'metrics': {k: tm.get(k) for k in ('ROC-AUC', 'PR-AUC', 'Brier raw', 'Brier calibrated',
                                                    'precision', 'recall', 'F1')},
                'calibration': self.calibration,
                'sources': [{'name': 'FPA-FOD wildfires (7th edition)', 'use': 'Fires replayed, history features',
                             'detail': f'{len(self.fires):,} fires, 2019-2024'},
                            *self._station_sources(),
                            {'name': 'Placement results (Part 7)', 'use': 'Plans, what-if, acres',
                             'detail': f'{len(self._cand):,} candidate sites'}]}
