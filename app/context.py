"""Per-fire context (weather, road travel time, terrain) and the scores of the registered pilot models.

The active model (rq1-1.0.0 by default) stays the only score used anywhere else in the app; pilots are shown beside it.

Replay fires are precomputed once (`python -m app.context build`, also run at the end of `python -m app.prepare`):

* each replay fire's row in the cached feature table (ROW_ID, the key of every join cache) is rebuilt from the
  selection app.prepare makes (2019+, stacked coordinates dropped, table order) and checked against fires.parquet;
* weather comes from the retrain join cache (supervised_learning/cache/retrain_weather_*.parquet), travel time from
  the state-by-state OSRM build, terrain / fuel / WUI from the terrain build;
* each pilot scores the fire from the same inputs it was trained on (src.retrain.base_data, so history features
  match training), with its bootstrap band (src.serving.predict_interval).

The result is app/data/fire_context.parquet (row i = replay fire id i) and app/data/fire_context_models.json (the
pilots, their thresholds and scope). Live fires are computed at detail time for one fire and cached per key.
"""
import argparse
import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONTEXT_FILE = 'fire_context.parquet'
MODELS_FILE = 'fire_context_models.json'
WEATHER_VARS = ('erc', 'fm100', 'vpd', 'vs')
WEATHER_COLS = ['wx_erc', 'wx_erc_3d', 'wx_fm100', 'wx_vpd', 'wx_vpd_3d', 'wx_vs']
TRAVEL_COLS = ['tt_min_1', 'road_km_1', 'detour_1', 'tt_min_3_mean', 'snap_km', 'tt_offroad', 'tt_estimated',
               'tt_border_est']
TERRAIN_COLS = ['terr_elev_m', 'terr_slope_deg', 'terr_rugged_m', 'fuel_burnable_1km', 'fuel_canopy_pct', 'wui_huden']
FUELS = ['nonburnable', 'grass', 'grass_shrub', 'shrub', 'timber_understory', 'timber_litter', 'slash']
WUI = ['none', 'interface', 'intermix']
NO_GRIDMET = {'AK', 'HI', 'PR', 'VI', 'GU'}     # gridMET is CONUS only: these fires trained with weather missing
# why a pilot does not score a fire (0 = it does)
COVERED, OUTSIDE_STATES, NO_WEATHER, NO_TRAVEL, NO_TERRAIN = 0, 1, 2, 3, 4
IMPORTANCE_ROWS = 20_000
LIVE_CACHE_SIZE = 2_000
OSRM_PROBE_S = 2.0
OSRM_PROBE_TTL_S = 300.0
LIVE_TRAVEL_TIMEOUT_S = 5.0
LIVE_TERRAIN_TIMEOUT_S = 5.0
ACTIVE_NOTE = 'The model behind every score elsewhere in the app.'
log = logging.getLogger('far_from_help.context')


# ------------------------------------------------------------------------------------------------ small helpers
def _num(v, digits: int):
    """Rounded float, or None for missing / non-finite values."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return round(f, digits) if digits else int(round(f))


def _present(row: Mapping, cols: list[str]) -> bool:
    return any(_num(row.get(c), 6) is not None for c in cols)


def label_for(feature_set: str, active: bool) -> str:
    if active:
        return 'Current model'
    groups = set(feature_set.split(','))
    if 'travel' in groups:
        return 'All-inputs pilot (8 states)'
    if groups == {'base', 'weather'}:
        return 'Weather pilot'
    return 'Pilot (' + ', '.join(sorted(groups - {'base'})) + ')'


def replay_weather_date(year: int, doy: int) -> str:
    """gridMET day used for a replay fire: the day before discovery."""
    return (date(int(year), 1, 1) + timedelta(days=int(doy) - 2)).isoformat()


# ------------------------------------------------------------------------------------------------ context blocks
def weather_block(row: Mapping, date_used: str | None) -> dict | None:
    if not _present(row, WEATHER_COLS):
        return None
    return {'date_used': date_used, 'erc': _num(row.get('wx_erc'), 1), 'erc_3d': _num(row.get('wx_erc_3d'), 1),
            'fm100': _num(row.get('wx_fm100'), 1), 'vpd': _num(row.get('wx_vpd'), 2),
            'vpd_3d': _num(row.get('wx_vpd_3d'), 2), 'vs': _num(row.get('wx_vs'), 1)}


def travel_block(row: Mapping) -> dict | None:
    if _num(row.get('tt_min_1'), 6) is None:
        return None
    flag = lambda c: bool((_num(row.get(c), 6) or 0) > 0)  # noqa: E731
    return {'tt_min_1': _num(row.get('tt_min_1'), 1), 'road_km_1': _num(row.get('road_km_1'), 1),
            'detour_1': _num(row.get('detour_1'), 2), 'tt_min_3_mean': _num(row.get('tt_min_3_mean'), 1),
            'snap_km': _num(row.get('snap_km'), 2), 'offroad': flag('tt_offroad'),
            'estimated': flag('tt_estimated'), 'border_estimated': flag('tt_border_est')}


def fuel_name(row: Mapping) -> str | None:
    """Fuel family from the one-hot fuel_<family> columns, or from a precomputed fuel_code (index into FUELS)."""
    code = _num(row.get('fuel_code'), 0)
    if code is not None:
        return FUELS[code] if 0 <= code < len(FUELS) else None
    hot = [f for f in FUELS if (_num(row.get(f'fuel_{f}'), 6) or 0) >= 0.5]
    return hot[0] if hot else None


def wui_name(row: Mapping) -> str | None:
    code = _num(row.get('wui_code'), 0)
    if code is not None:
        return WUI[code] if 0 <= code < len(WUI) else None
    interface, intermix = _num(row.get('wui_interface'), 6), _num(row.get('wui_intermix'), 6)
    if interface is None and intermix is None:
        return None
    return 'interface' if (interface or 0) >= 0.5 else 'intermix' if (intermix or 0) >= 0.5 else 'none'


def terrain_block(row: Mapping) -> dict | None:
    if not _present(row, TERRAIN_COLS) and fuel_name(row) is None and wui_name(row) is None:
        return None
    return {'elev_m': _num(row.get('terr_elev_m'), 0), 'slope_deg': _num(row.get('terr_slope_deg'), 1),
            'rugged_m': _num(row.get('terr_rugged_m'), 1), 'fuel': fuel_name(row),
            'burnable_1km': _num(row.get('fuel_burnable_1km'), 2), 'canopy_pct': _num(row.get('fuel_canopy_pct'), 0),
            'wui': wui_name(row), 'housing_density': _num(row.get('wui_huden'), 1)}


def context_block(row: Mapping, weather_date: str | None) -> dict:
    return {'weather': weather_block(row, weather_date), 'travel': travel_block(row), 'terrain': terrain_block(row)}


# ------------------------------------------------------------------------------------------------ models
def coverage(spec: Mapping, state: str, row: Mapping) -> int:
    """Why code for one pilot and one fire: COVERED, or the first missing requirement."""
    states = spec.get('states')
    if states and state not in states:
        return OUTSIDE_STATES
    groups = set(spec['feature_set'].split(','))
    if 'weather' in groups and state not in NO_GRIDMET and not _present(row, WEATHER_COLS):
        return NO_WEATHER
    if 'travel' in groups and _num(row.get('tt_min_1'), 6) is None:
        return NO_TRAVEL
    if 'terrain' in groups and not _present(row, ['terr_elev_m', 'fuel_burnable_1km']):
        return NO_TERRAIN
    return COVERED


def why_note(spec: Mapping, why: int, state: str) -> str:
    if why == OUTSIDE_STATES:
        return f"Trained only on {', '.join(spec['states'])}; this fire is in {state}."
    if why == NO_WEATHER:
        return 'No gridMET weather for this fire, so the pilot cannot score it.'
    if why == NO_TRAVEL:
        return 'No road travel time for this fire, so the pilot cannot score it.'
    if why == NO_TERRAIN:
        return 'No terrain or fuel data for this fire, so the pilot cannot score it.'
    note = f"Trained on {spec.get('train_years', '2012-2016')} fires; shown for comparison only."
    if 'weather' in spec['feature_set'] and state in NO_GRIDMET:
        note += f' gridMET does not cover {state}: scored without weather, as in training.'
    return note


def model_entry(spec: Mapping, *, active: bool, p, p_low=None, p_high=None, covers: bool = True,
                note: str = '') -> dict:
    p = _num(p, 4) if covers else None
    return {'version': spec['version'], 'label': spec.get('label') or label_for(spec['feature_set'], active),
            'feature_set': spec['feature_set'], 'active': active, 'covers': bool(covers and p is not None),
            'p': p, 'p_low': _num(p_low, 4) if p is not None else None,
            'p_high': _num(p_high, 4) if p is not None else None,
            'flagged': bool(p >= spec['threshold']) if p is not None else None, 'note': note}


def active_spec(version: str | None, threshold: float) -> dict:
    return {'version': version or 'rq1-1.0.0', 'feature_set': 'base', 'threshold': float(threshold),
            'label': 'Current model'}


# ------------------------------------------------------------------------------------------------ replay lookup
class FireContext:
    """Precomputed context and pilot scores of every replay fire, as numpy columns indexed by fire id."""

    def __init__(self, columns: dict[str, np.ndarray], meta: dict) -> None:
        self.columns = columns
        self.meta = meta
        self.pilots = meta.get('pilots', [])
        self.n = len(next(iter(columns.values()))) if columns else 0

    @classmethod
    def load(cls, data_dir: Path, fires: pd.DataFrame | None = None) -> 'FireContext | None':
        """None (with a warning) when the files are missing or were built for a different fires.parquet."""
        path, meta_path = Path(data_dir) / CONTEXT_FILE, Path(data_dir) / MODELS_FILE
        if not path.is_file() or not meta_path.is_file():
            return None
        try:
            meta = json.loads(meta_path.read_text())
            frame = pd.read_parquet(path)
        except (OSError, ValueError) as err:
            log.warning('fire context unreadable (%s); serving without it', err)
            return None
        if fires is not None and (len(frame) != len(fires) or meta.get('fires_hash') != fires_hash(fires)):
            log.warning('%s was built for another fires.parquet; run python -m app.context build', CONTEXT_FILE)
            return None
        return cls({c: frame[c].to_numpy() for c in frame.columns}, meta)

    def row(self, fire_id: int) -> dict:
        return {c: v[fire_id] for c, v in self.columns.items()}

    def extras(self, fire_id: int, *, state: str, year: int, doy: int, active: dict, p: float) -> dict:
        row = self.row(fire_id) if 0 <= fire_id < self.n else {}
        models = [model_entry(active, active=True, p=p, note=ACTIVE_NOTE)]
        for spec in self.pilots:
            v = spec['version']
            why = int(_num(row.get(f'{v}:why'), 0) if row else OUTSIDE_STATES)
            models.append(model_entry(spec, active=False, p=row.get(f'{v}:p'), p_low=row.get(f'{v}:lo'),
                                      p_high=row.get(f'{v}:hi'), covers=why == COVERED,
                                      note=why_note(spec, why, state)))
        ctx = context_block(row, replay_weather_date(year, doy)) if row else None
        return {'context': ctx, 'models': models}


def fires_hash(fires: pd.DataFrame) -> str:
    """Fingerprint of the replay fires (record ids, else year and coordinates) to catch a stale context file."""
    cols = [c for c in ('FOD_ID',) if c in fires] or ['FIRE_YEAR', 'LATITUDE', 'LONGITUDE']
    h = hashlib.sha256(str(len(fires)).encode())
    for c in cols:
        h.update(np.ascontiguousarray(fires[c].to_numpy()).tobytes())
    return h.hexdigest()[:16]


def no_context(active: dict, p: float) -> dict:
    return {'context': None, 'models': [model_entry(active, active=True, p=p, note=ACTIVE_NOTE)]}


# ------------------------------------------------------------------------------------------------ live fires
def _load_specs(data_dir: Path) -> list[dict]:
    path = Path(data_dir) / MODELS_FILE
    if not path.is_file():
        return []
    try:
        return json.loads(path.read_text()).get('pilots', [])
    except (OSError, ValueError):
        return []


class LiveContext:
    """Context and pilot scores for one live fire at a time, cached per key (inputs never change once scored)."""

    def __init__(self, stations: pd.DataFrame, specs: list[dict], *, root: Path = ROOT,
                 weather: Callable | None = None, terrain: Callable | None = None, travel: Callable | None = None,
                 loader: Callable | None = None) -> None:
        self.stations, self.specs, self.root = stations, specs, Path(root)
        self.weather = weather or live_weather
        self.terrain = terrain or live_terrain
        self.travel = travel or self._travel
        self.loader = loader or self._load_bundle
        self._bundles: dict[str, dict | None] = {}
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()
        self._osrm: tuple[float, bool] | None = None
        self.routed = sorted({s for spec in specs for s in (spec.get('states') or [])})

    def _load_bundle(self, spec: dict) -> dict | None:
        from src.serving import load_bundle
        path = Path(spec['path'])
        return load_bundle(path if path.is_absolute() else self.root / path)

    def bundle(self, spec: dict) -> dict | None:
        v = spec['version']
        if v not in self._bundles:
            try:
                self._bundles[v] = self.loader(spec)
            except Exception as err:          # a missing pilot never breaks a live detail
                log.warning('pilot %s could not load: %s', v, err)
                self._bundles[v] = None
        return self._bundles[v]

    def _osrm_ok(self) -> bool:
        now = time.monotonic()
        if self._osrm and now - self._osrm[0] < OSRM_PROBE_TTL_S:
            return self._osrm[1]
        ok = osrm_reachable()
        self._osrm = (now, ok)
        return ok

    def _travel(self, lat: float, lon: float, state: str) -> dict | None:
        if state not in self.routed or not self._osrm_ok():
            return None
        from src.travel_time import travel_for_point
        out = travel_for_point(lat, lon, self.stations['lat'].to_numpy(), self.stations['lon'].to_numpy(),
                               timeout=LIVE_TRAVEL_TIMEOUT_S)
        return None if out.get('estimated') else out      # unreachable OSRM: no straight-line guess as an input

    def extras(self, key: str, *, inputs: dict, state: str, year: int, active: dict, p: float) -> dict:
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        out = self._compute(inputs, state, year, active, p)
        with self._lock:
            self._cache[key] = out
            while len(self._cache) > LIVE_CACHE_SIZE:
                self._cache.popitem(last=False)
        return out

    def _safe(self, name: str, call: Callable[[], dict | None]) -> dict:
        try:
            return call() or {}
        except Exception as err:              # missing data is null, never an error
            log.warning('live %s context failed: %s', name, err)
            return {}

    def _compute(self, inputs: dict, state: str, year: int, active: dict, p: float) -> dict:
        lat, lon = float(inputs['LATITUDE']), float(inputs['LONGITUDE'])
        wx = self._safe('weather', lambda: self.weather(lat, lon))
        tt = self._safe('travel', lambda: self.travel(lat, lon, state))
        terr = self._safe('terrain', lambda: self.terrain(lat, lon, year))
        row = {**{c: v for c, v in wx.items() if c != 'date_used'}, **tt, **terr}
        if tt:
            row['tt_border_est'] = 0
        models = [model_entry(active, active=True, p=p, note=ACTIVE_NOTE)]
        for spec in self.specs:
            models.append(self._score(spec, {**inputs, **row}, state))
        return {'context': context_block(row, wx.get('date_used')), 'models': models}

    def _score(self, spec: dict, row: dict, state: str) -> dict:
        why = coverage(spec, state, row)
        bundle = self.bundle(spec) if why == COVERED else None
        if why != COVERED or bundle is None:
            note = why_note(spec, why, state) if why != COVERED else 'Pilot model file is not available.'
            return model_entry(spec, active=False, p=None, covers=False, note=note)
        try:
            from src.serving import predict_interval
            frame = pd.DataFrame([{f: row.get(f, np.nan) for f in bundle['features']}])
            for f in bundle['features']:
                if f not in bundle['categories']:
                    frame[f] = pd.to_numeric(frame[f], errors='coerce')
            p, lo, hi = predict_interval(bundle, frame)
        except Exception as err:
            log.warning('pilot %s could not score a live fire: %s', spec['version'], err)
            return model_entry(spec, active=False, p=None, covers=False, note='The pilot could not score this fire.')
        note = why_note(spec, COVERED, state)
        if 'weather' in spec['feature_set'] and _present(row, WEATHER_COLS):
            note += ' Weather is the newest cached gridMET day, not necessarily the day before discovery.'
        return model_entry(spec, active=False, p=p[0], p_low=lo[0], p_high=hi[0], note=note)


def live_weather(lat: float, lon: float, cache_dir: Path | None = None) -> dict | None:
    """Pilot weather variables from the newest cached gridMET day; never downloads (None when nothing is cached)."""
    from src import weather
    cache = Path(cache_dir) if cache_dir else weather.default_cache_dir()
    files = weather._latest_files(cache, list(WEATHER_VARS))
    shared = set.intersection(*(set(f) for f in files.values())) if files else set()
    if not shared:
        return None
    newest = max(shared)
    wx, day = weather.latest_for_points(np.array([lat]), np.array([lon]), list(WEATHER_VARS), cache, today=newest)
    out = {c: float(wx[c].iloc[0]) for c in WEATHER_COLS if c in wx}
    return {**out, 'date_used': day.isoformat() if day else None}


def live_terrain(lat: float, lon: float, year: int) -> dict | None:
    from src.terrain import terrain_for_point
    return terrain_for_point(lat, lon, year, timeout=LIVE_TERRAIN_TIMEOUT_S)


def osrm_reachable(timeout: float = OSRM_PROBE_S) -> bool:
    try:
        import httpx

        from src.travel_time import USER_AGENT, resolve_url
        url = resolve_url().rstrip('/') + '/nearest/v1/driving/-98.5,39.8'
        resp = httpx.get(url, timeout=timeout, headers={'User-Agent': USER_AGENT})
        return resp.status_code == 200
    except Exception:
        return False


def live_context_for(stations: pd.DataFrame, data_dir: Path | None = None) -> LiveContext:
    data_dir = Path(data_dir) if data_dir else ROOT / 'app' / 'data'
    return LiveContext(stations, _load_specs(data_dir))


# ------------------------------------------------------------------------------------------------ build
def replay_row_ids(table: pd.DataFrame, fires: pd.DataFrame, test_from: int = 2019) -> np.ndarray:
    """Row of each replay fire in the cached feature table, as app.prepare selects them (2019+, not stacked, table
    order); verified 1:1 on year, day of year, coordinates and size."""
    from src.engineering import day_of_year
    keep = ((table['FIRE_YEAR'] >= test_from) & ~table['STACKED']).to_numpy()
    rows = np.flatnonzero(keep)
    if len(rows) != len(fires):
        raise RuntimeError(f'{len(rows)} table rows selected but fires.parquet has {len(fires)}; re-run app.prepare')
    sel = table.iloc[rows]
    f32 = lambda frame, c: frame[c].to_numpy('float32')  # noqa: E731  (fires.parquet stores float32)
    left = pd.DataFrame({'FIRE_YEAR': sel['FIRE_YEAR'].to_numpy(int), 'DOY': day_of_year(sel),
                         'LAT': f32(sel, 'LATITUDE'), 'LON': f32(sel, 'LONGITUDE'), 'SIZE': f32(sel, 'FIRE_SIZE'),
                         'ROW_ID': rows, 'pos': np.arange(len(rows))})
    right = pd.DataFrame({'FIRE_YEAR': fires['FIRE_YEAR'].to_numpy(int), 'DOY': fires['DOY'].to_numpy(int),
                          'LAT': f32(fires, 'LATITUDE'), 'LON': f32(fires, 'LONGITUDE'), 'SIZE': f32(fires, 'FIRE_SIZE'),
                          'fire_id': np.arange(len(fires))})
    keys = ['FIRE_YEAR', 'DOY', 'LAT', 'LON', 'SIZE']
    if not (left[keys].to_numpy() == right[keys].to_numpy()).all():
        raise RuntimeError('replay fires do not line up with the feature table row by row')
    # identical (year, day, place, size) records can exist: compare as multisets with an occurrence counter
    left['k'], right['k'] = left.groupby(keys).cumcount(), right.groupby(keys).cumcount()
    joined = left.merge(right, on=[*keys, 'k'], how='inner', validate='one_to_one')
    if len(joined) != len(fires) or not (joined['pos'] == joined['fire_id']).all():
        raise RuntimeError('replay fires do not join 1:1 to the feature table')
    return rows


def _codes(frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Index of the one-hot column set to 1 (-1 when none is, or values are missing)."""
    vals = frame[cols].to_numpy(float)
    hot = np.nan_to_num(vals) >= 0.5
    code = np.where(hot.any(axis=1), hot.argmax(axis=1), -1)
    return np.where(np.isnan(vals).all(axis=1), -1, code).astype('int8')


def _wui_codes(frame: pd.DataFrame) -> np.ndarray:
    interface, intermix = frame['wui_interface'].to_numpy(float), frame['wui_intermix'].to_numpy(float)
    code = np.where(interface >= 0.5, 1, np.where(intermix >= 0.5, 2, 0))
    return np.where(np.isnan(interface) & np.isnan(intermix), -1, code).astype('int8')


def _pilot_specs(root: Path, routed: list[str]) -> list[dict]:
    from src.registry import active, default_path, list_models
    reg = default_path(root)
    current = (active(reg) or {}).get('version')
    specs = []
    for m in list_models(reg):
        if m['version'] == current:
            continue
        groups = m['feature_set'].split(',')
        specs.append({'version': m['version'], 'path': m['path'], 'feature_set': m['feature_set'],
                      'label': label_for(m['feature_set'], False), 'train_years': m.get('train_years'),
                      'threshold': float(m.get('metrics', {}).get('threshold', np.nan)),
                      'states': routed if 'travel' in groups else None})
    return specs


def _join(rows: np.ndarray, path: Path, key: str, cols: list[str]) -> pd.DataFrame:
    if not path.is_file():
        log.warning('%s missing: those columns are empty', path)
        return pd.DataFrame(np.nan, index=range(len(rows)), columns=cols)
    src = pd.read_parquet(path, columns=[key, *[c for c in cols]]).drop_duplicates(key).set_index(key)
    return src.reindex(rows)[cols].reset_index(drop=True)


def build_inputs(root: Path, table: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    """Every input any pilot needs, for the replay rows: base (as retrain builds it), weather, travel, terrain."""
    from src import terrain, travel_time, weather
    from src.registry import file_hash
    from src.retrain import ROW_ID, base_data
    from src.station_set import feature_cache_path
    base = base_data(table, None)
    pos = np.searchsorted(base[ROW_ID].to_numpy(), rows)
    if not (base[ROW_ID].to_numpy()[pos] == rows).all():
        raise RuntimeError('a replay fire is missing from the retrain base rows')
    base = base.iloc[pos].reset_index(drop=True)
    cache = root / 'supervised_learning' / 'cache'
    table_hash = file_hash([feature_cache_path(root)])[:12]
    wx = _join(rows, cache / f'retrain_weather_{table_hash}.parquet', ROW_ID, weather.feature_names(list(WEATHER_VARS)))
    travel_path = cache / 'travel' / 'fire_travel_hifld_s3_k3.parquet'
    if not travel_path.is_file():
        travel_path = cache / 'travel' / 'fire_travel_hifld_s3_k3_partial.parquet'
    tt = _join(rows, travel_path, 'row', [*travel_time.feature_names(), 'tt_border_est'])
    terr = _join(rows, cache / 'terrain' / 'fire_terrain.parquet', 'row', terrain.feature_names())
    return pd.concat([base, wx, tt, terr], axis=1)


def _active_importance(root: Path, frame: pd.DataFrame) -> dict:
    """Share of mean |SHAP| per feature group for the active model, on a sample of replay fires."""
    from src.registry import load_active
    from src.retrain import CONTROLS, HISTORY, STATION, group_importance
    from src.serving import align_categories
    bundle, _ = load_active(root)
    feats = bundle['features']
    sample = align_categories(frame[feats].sample(min(IMPORTANCE_ROWS, len(frame)), random_state=281),
                              bundle['categories'])
    return group_importance(bundle['model'], sample, feats,
                            {'base controls': CONTROLS, 'history': HISTORY, 'stations': STATION})


def build(root: Path = ROOT, data_dir: Path | None = None) -> dict:
    """Write fire_context.parquet and fire_context_models.json for the replay fires; returns a summary."""
    from src.features import load_feature_table
    from src.serving import load_bundle, predict_interval
    from src.station_set import feature_cache_path
    t0 = time.perf_counter()
    root = Path(root)
    data_dir = Path(data_dir) if data_dir else root / 'app' / 'data'
    fires = pd.read_parquet(data_dir / 'fires.parquet')
    table = load_feature_table(feature_cache_path(root), root=root)
    rows = replay_row_ids(table, fires)
    log.info('replay fires: %d rows matched 1:1 to the feature table (%.0fs)', len(rows), time.perf_counter() - t0)
    inputs = build_inputs(root, table, rows)
    del table
    state = inputs['STATE'].astype(str).to_numpy()
    routed = sorted(set(state[inputs['tt_min_1'].notna().to_numpy()]))
    out = pd.DataFrame({'row_id': rows.astype('int64')})
    for c in WEATHER_COLS + TRAVEL_COLS + TERRAIN_COLS:
        out[c] = inputs[c].to_numpy('float32')
    out['fuel_code'] = _codes(inputs, [f'fuel_{f}' for f in FUELS])
    out['wui_code'] = _wui_codes(inputs)
    specs = _pilot_specs(root, routed)
    for spec in specs:
        bundle = load_bundle(root / spec['path'])
        p, lo, hi = predict_interval(bundle, inputs)
        why = np.array([coverage(spec, s, r) for s, r in
                        zip(state, inputs[['tt_min_1', 'terr_elev_m', 'fuel_burnable_1km', *WEATHER_COLS]]
                            .to_dict('records'))], dtype='int8')
        ok = why == COVERED
        v = spec['version']
        out[f'{v}:p'] = np.where(ok, p, np.nan).astype('float32')
        out[f'{v}:lo'] = np.where(ok, lo, np.nan).astype('float32')
        out[f'{v}:hi'] = np.where(ok, hi, np.nan).astype('float32')
        out[f'{v}:why'] = why
        log.info('%s: scores %d of %d replay fires', v, int(ok.sum()), len(ok))
    out.to_parquet(data_dir / CONTEXT_FILE, index=False)
    importance = _active_importance(root, fires)
    meta = {'built': time.strftime('%Y-%m-%dT%H:%M:%S'), 'n_fires': len(fires), 'fires_hash': fires_hash(fires),
            'routed_states': routed, 'pilots': specs, 'active_importance': importance}
    (data_dir / MODELS_FILE).write_text(json.dumps(meta, indent=1, default=float))
    seconds = round(time.perf_counter() - t0, 1)
    log.info('fire context: %d fires, %d columns, %.0fs', len(out), out.shape[1], seconds)
    return {'fires': len(out), 'columns': out.shape[1], 'seconds': seconds, 'routed_states': routed,
            'covered': {s['version']: int((out[f"{s['version']}:why"] == COVERED).sum()) for s in specs}}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Precompute per-fire context and pilot scores for the replay fires.')
    ap.add_argument('command', choices=['build'])
    ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    print(json.dumps(build(), indent=1))


if __name__ == '__main__':
    main()
