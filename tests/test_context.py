"""Per-fire context and pilot scores (app/context.py) and the model-versions route (app/routes_models.py).

Synthetic data only: no network, no real caches or bundles."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import context as ctx

PILOT8 = {'version': 'rq1-2.1.0+weather.travel.terrain.live', 'feature_set': 'base,weather,travel,terrain,live',
          'threshold': 0.16, 'states': ['GA', 'NV'], 'path': 'x.joblib', 'train_years': '2012-2016 + live',
          'label': 'All-inputs pilot (8 states)'}
WX = {'version': 'rq1-2.0.0+weather', 'feature_set': 'base,weather', 'threshold': 0.17, 'states': None,
      'path': 'w.joblib', 'train_years': '2012-2016', 'label': 'Weather pilot'}
ACTIVE = ctx.active_spec('rq1-1.0.0', 0.16)
FULL = {'wx_erc': 61.26, 'wx_erc_3d': 60.0, 'wx_fm100': 8.04, 'wx_vpd': 2.123, 'wx_vpd_3d': 2.0, 'wx_vs': 4.44,
        'tt_min_1': 12.345, 'road_km_1': 9.87, 'detour_1': 1.234, 'tt_min_3_mean': 20.0, 'snap_km': 0.123,
        'tt_offroad': 0, 'tt_estimated': 0, 'tt_border_est': 1,
        'terr_elev_m': 812.6, 'terr_slope_deg': 7.25, 'terr_rugged_m': 30.04, 'fuel_shrub': 1.0, 'fuel_grass': 0.0,
        'fuel_burnable_1km': 0.912, 'fuel_canopy_pct': 15.4, 'wui_interface': 0.0, 'wui_intermix': 1.0,
        'wui_huden': 12.34}


# ------------------------------------------------------------------------------------------------ blocks
def test_context_blocks_round_and_name_categories():
    out = ctx.context_block(FULL, '2024-02-25')
    assert out['weather'] == {'date_used': '2024-02-25', 'erc': 61.3, 'erc_3d': 60.0, 'fm100': 8.0, 'vpd': 2.12,
                              'vpd_3d': 2.0, 'vs': 4.4}
    assert out['travel'] == {'tt_min_1': 12.3, 'road_km_1': 9.9, 'detour_1': 1.23, 'tt_min_3_mean': 20.0,
                             'snap_km': 0.12, 'offroad': False, 'estimated': False, 'border_estimated': True}
    assert out['terrain'] == {'elev_m': 813, 'slope_deg': 7.2, 'rugged_m': 30.0, 'fuel': 'shrub', 'burnable_1km': 0.91,
                              'canopy_pct': 15, 'wui': 'intermix', 'housing_density': 12.3}


def test_missing_groups_are_null_not_errors():
    out = ctx.context_block({'wx_erc': np.nan, 'tt_min_1': None, 'terr_elev_m': float('nan')}, None)
    assert out == {'weather': None, 'travel': None, 'terrain': None}
    partial = ctx.terrain_block({'terr_elev_m': 100.0, 'fuel_code': -1, 'wui_code': 0})
    assert partial['fuel'] is None and partial['wui'] == 'none' and partial['slope_deg'] is None


def test_replay_weather_date_is_the_day_before_discovery():
    assert ctx.replay_weather_date(2024, 57) == '2024-02-25'
    assert ctx.replay_weather_date(2021, 1) == '2020-12-31'


def test_coverage_explains_why_a_pilot_does_not_score():
    assert ctx.coverage(PILOT8, 'GA', FULL) == ctx.COVERED
    assert ctx.coverage(PILOT8, 'CA', FULL) == ctx.OUTSIDE_STATES
    assert ctx.coverage(PILOT8, 'GA', {**FULL, 'tt_min_1': np.nan}) == ctx.NO_TRAVEL
    assert ctx.coverage(PILOT8, 'GA', {**FULL, 'terr_elev_m': None, 'fuel_burnable_1km': None}) == ctx.NO_TERRAIN
    no_wx = {k: v for k, v in FULL.items() if not k.startswith('wx_')}
    assert ctx.coverage(WX, 'CA', no_wx) == ctx.NO_WEATHER
    assert ctx.coverage(WX, 'HI', no_wx) == ctx.COVERED          # gridMET never covered Hawaii, nor did training
    assert 'CA' in ctx.why_note(PILOT8, ctx.OUTSIDE_STATES, 'CA')


def test_model_entry_flags_at_its_own_threshold_and_hides_uncovered_scores():
    e = ctx.model_entry(WX, active=False, p=0.2, p_low=0.18, p_high=0.25, note='n')
    assert e['covers'] and e['flagged'] and e['p'] == 0.2 and e['label'] == 'Weather pilot'
    off = ctx.model_entry(PILOT8, active=False, p=0.9, covers=False, note='outside')
    assert off['p'] is None and off['p_low'] is None and off['flagged'] is None and not off['covers']
    assert ctx.label_for('base', True) == 'Current model'
    assert ctx.label_for('base,weather,travel,terrain,live', False) == 'All-inputs pilot (8 states)'


# ------------------------------------------------------------------------------------------------ replay
def _table() -> pd.DataFrame:
    years = [2018, 2019, 2019, 2020, 2021, 2019]
    return pd.DataFrame({'FIRE_YEAR': years, 'STACKED': [False, False, True, False, False, False],
                         'DOY_SIN': np.sin(2 * np.pi * np.array([10, 20, 30, 40, 50, 20]) / 365.25),
                         'DOY_COS': np.cos(2 * np.pi * np.array([10, 20, 30, 40, 50, 20]) / 365.25),
                         'LATITUDE': [30.1, 31.123456789, 32.0, 33.0, 34.0, 31.123456789],
                         'LONGITUDE': [-90.0, -91.0, -92.0, -93.0, -94.0, -91.0],
                         'FIRE_SIZE': [1.0, 2.0, 3.0, 4.0, 5.0, 2.0]})


def _fires(table: pd.DataFrame) -> pd.DataFrame:
    from src.engineering import day_of_year
    keep = table[(table['FIRE_YEAR'] >= 2019) & ~table['STACKED']]
    return pd.DataFrame({'FIRE_YEAR': keep['FIRE_YEAR'].to_numpy(), 'DOY': day_of_year(keep),
                         'LATITUDE': keep['LATITUDE'].astype('float32').to_numpy(),
                         'LONGITUDE': keep['LONGITUDE'].astype('float32').to_numpy(),
                         'FIRE_SIZE': keep['FIRE_SIZE'].astype('float32').to_numpy(),
                         'FOD_ID': np.arange(len(keep)) + 100})


def test_replay_row_ids_follow_the_prepare_selection_and_survive_duplicate_records():
    table = _table()
    rows = ctx.replay_row_ids(table, _fires(table))
    assert rows.tolist() == [1, 3, 4, 5]          # 2018 and the stacked row are skipped; table order kept


def test_replay_row_ids_refuse_a_misaligned_fires_file():
    table = _table()
    fires = _fires(table)
    fires.loc[1, 'FIRE_SIZE'] = 99.0
    with pytest.raises(RuntimeError):
        ctx.replay_row_ids(table, fires)
    with pytest.raises(RuntimeError):
        ctx.replay_row_ids(table, fires.iloc[:2])


def test_one_hot_codes():
    frame = pd.DataFrame({'fuel_grass': [1.0, 0.0, np.nan], 'fuel_shrub': [0.0, 0.0, np.nan],
                          'wui_interface': [1.0, 0.0, np.nan], 'wui_intermix': [0.0, 1.0, np.nan]})
    assert ctx._codes(frame, ['fuel_grass', 'fuel_shrub']).tolist() == [0, -1, -1]
    assert ctx._wui_codes(frame).tolist() == [1, 2, -1]


def _write_context(tmp_path: Path, fires: pd.DataFrame) -> None:
    v = PILOT8['version']
    frame = pd.DataFrame({'row_id': [1, 3], 'wx_erc': [50.0, np.nan], 'tt_min_1': [12.0, np.nan],
                          'terr_elev_m': [100.0, 200.0], 'fuel_code': np.array([3, -1], 'int8'),
                          'wui_code': np.array([0, -1], 'int8'),
                          f'{v}:p': [0.3, np.nan], f'{v}:lo': [0.25, np.nan], f'{v}:hi': [0.35, np.nan],
                          f'{v}:why': np.array([0, 1], 'int8')})
    frame.to_parquet(tmp_path / ctx.CONTEXT_FILE, index=False)
    (tmp_path / ctx.MODELS_FILE).write_text(json.dumps({'pilots': [PILOT8], 'fires_hash': ctx.fires_hash(fires)}))


def test_fire_context_serves_precomputed_rows(tmp_path):
    fires = pd.DataFrame({'FOD_ID': [7, 8]})
    _write_context(tmp_path, fires)
    fc = ctx.FireContext.load(tmp_path, fires)
    ga = fc.extras(0, state='GA', year=2024, doy=57, active=ACTIVE, p=0.1)
    assert [m['active'] for m in ga['models']] == [True, False]
    assert ga['models'][0]['p'] == 0.1 and ga['models'][0]['flagged'] is False
    pilot = ga['models'][1]
    assert pilot['covers'] and pilot['p'] == 0.3 and pilot['p_low'] == 0.25 and pilot['flagged'] is True
    assert ga['context']['weather']['date_used'] == '2024-02-25' and ga['context']['travel']['tt_min_1'] == 12.0
    assert ga['context']['terrain']['fuel'] == 'shrub'
    ca = fc.extras(1, state='CA', year=2024, doy=57, active=ACTIVE, p=0.2)
    assert ca['models'][1]['covers'] is False and ca['models'][1]['p'] is None and 'CA' in ca['models'][1]['note']
    assert ca['context']['travel'] is None and ca['context']['weather'] is None


def test_stale_or_missing_context_file_is_ignored(tmp_path):
    assert ctx.FireContext.load(tmp_path) is None
    _write_context(tmp_path, pd.DataFrame({'FOD_ID': [7, 8]}))
    assert ctx.FireContext.load(tmp_path, pd.DataFrame({'FOD_ID': [7, 9]})) is None
    assert ctx.no_context(ACTIVE, 0.5)['models'][0]['flagged'] is True


# ------------------------------------------------------------------------------------------------ live
class FakeModel:
    def __init__(self, p: float) -> None:
        self.p = p

    def predict_proba(self, X):
        return np.column_stack([1 - np.full(len(X), self.p), np.full(len(X), self.p)])


def fake_bundle(p: float) -> dict:
    return {'model': FakeModel(p), 'calibrator': None, 'threshold': 0.16, 'categories': {'STATE': ['CA', 'GA']},
            'features': ['LATITUDE', 'STATE', 'wx_erc', 'tt_min_1', 'terr_elev_m'],
            'ensemble': [{'model': FakeModel(p - 0.05)}, {'model': FakeModel(p + 0.05)}]}


def _live(calls: list, travel=None):
    stations = pd.DataFrame({'lat': [33.0], 'lon': [-84.0]})

    def weather(lat, lon):
        calls.append('weather')
        return {'wx_erc': 70.0, 'wx_fm100': 6.0, 'date_used': '2026-11-29'}

    def terrain(lat, lon, year):
        calls.append('terrain')
        return {'terr_elev_m': 300.0, 'fuel_grass': 1.0, 'wui_interface': 0.0, 'wui_intermix': 0.0}

    return ctx.LiveContext(stations, [WX, PILOT8], weather=weather, terrain=terrain,
                           travel=travel or (lambda lat, lon, state: None),
                           loader=lambda spec: fake_bundle(0.3 if spec is WX else 0.4))


def test_live_context_scores_pilots_and_caches_per_key():
    calls: list = []
    live = _live(calls)
    out = live.extras('k1', inputs={'LATITUDE': 33.5, 'LONGITUDE': -84.2, 'STATE': 'GA'}, state='GA', year=2026,
                      active=ACTIVE, p=0.05)
    active, wx, all8 = out['models']
    assert active['active'] and active['p'] == 0.05
    assert wx['covers'] and wx['p'] == 0.3 and wx['p_low'] == 0.26 and wx['p_high'] == 0.34 and wx['flagged']
    assert not all8['covers'] and 'road travel' in all8['note']          # no OSRM: travel null, pilot not scored
    assert out['context']['weather']['date_used'] == '2026-11-29' and out['context']['travel'] is None
    assert out['context']['terrain']['fuel'] == 'grass' and out['context']['terrain']['wui'] == 'none'
    again = live.extras('k1', inputs={}, state='GA', year=2026, active=ACTIVE, p=0.05)
    assert again is out and calls == ['weather', 'terrain']


def test_live_context_uses_travel_when_routed():
    def travel(lat, lon, state):
        return {'tt_min_1': 15.0, 'road_km_1': 11.0, 'detour_1': 1.3, 'tt_min_3_mean': 22.0, 'snap_km': 0.2,
                'tt_offroad': 0, 'tt_estimated': 0}

    out = _live([], travel).extras('k2', inputs={'LATITUDE': 33.5, 'LONGITUDE': -84.2, 'STATE': 'GA'}, state='GA',
                                   year=2026, active=ACTIVE, p=0.05)
    assert out['models'][2]['covers'] and out['models'][2]['p'] == 0.4
    assert out['context']['travel']['tt_min_1'] == 15.0 and out['context']['travel']['border_estimated'] is False


def test_live_context_survives_failing_sources():
    def boom(*args):
        raise OSError('offline')

    live = ctx.LiveContext(pd.DataFrame({'lat': [], 'lon': []}), [WX], weather=boom, terrain=boom, travel=boom,
                           loader=boom)
    out = live.extras('k', inputs={'LATITUDE': 40.0, 'LONGITUDE': -120.0}, state='CA', year=2026, active=ACTIVE,
                      p=0.1)
    assert out['context'] == {'weather': None, 'travel': None, 'terrain': None}
    assert out['models'][1]['covers'] is False and out['models'][1]['p'] is None


def test_live_travel_is_skipped_outside_routed_states():
    live = ctx.LiveContext(pd.DataFrame({'lat': [33.0], 'lon': [-84.0]}), [PILOT8])
    live._osrm = (float('inf'), True)          # never probed: CA is not routed anyway
    assert live._travel(37.0, -120.0, 'CA') is None


# ------------------------------------------------------------------------------------------------ /api/models
def _model_root(tmp_path: Path) -> Path:
    (tmp_path / 'models').mkdir()
    (tmp_path / 'results').mkdir()
    (tmp_path / 'app' / 'data').mkdir(parents=True)
    reg = {'active': 'rq1-1.0.0', 'models': [
        {'version': 'rq1-1.0.0', 'path': 'm.joblib', 'feature_set': 'base', 'train_years': '1992-2016',
         'metrics': {'PR-AUC': 0.19, 'threshold': 0.16}},
        {'version': WX['version'], 'path': 'w.joblib', 'feature_set': 'base,weather', 'train_years': '2012-2016',
         'metrics': {'PR-AUC': 0.2, 'threshold': 0.17}},
        {'version': PILOT8['version'], 'path': 'x.joblib', 'feature_set': PILOT8['feature_set'],
         'train_years': '2012-2016 + live', 'metrics': {'PR-AUC': 0.15}}]}
    (tmp_path / 'models' / 'registry.json').write_text(json.dumps(reg))
    metrics = {'PR-AUC': 0.2, 'ROC-AUC': 0.87, 'F1': 0.27, 'precision': 0.24, 'recall': 0.33, 'Brier calibrated': 0.022}
    (tmp_path / 'results' / 'retrain_base+weather_pilot.json').write_text(json.dumps({
        'registered_version': WX['version'], 'rows': {'test': 1000, 'live': 0}, 'trials': 10,
        'features': ['LATITUDE', 'wx_erc', 'wx_erc_3d', 'wx_vs'],
        'test_metrics': {'retrained': metrics, 'current model, same test rows': {**metrics, 'PR-AUC': 0.19}},
        'group_importance': {'share': {'weather': 0.14, 'history': 0.86},
                             'per_feature': {'wx_erc': 0.13, 'PRIOR_LARGE_RATE': 0.74, 'LATITUDE': 0.01}},
        'uncertainty': {'median_band_width_test': 0.0037, 'mean_band_width_test': 0.0119}}))
    (tmp_path / 'results' / 'retrain_base_smoke.json').write_text(json.dumps({'feature_set': 'base'}))
    (tmp_path / 'results' / 'rq1_metrics.json').write_text(json.dumps(
        {'test_metrics': {'XGBoost | tuned | base + history + stations': {**metrics, 'PR-AUC': 0.198}}}))
    (tmp_path / 'app' / 'data' / ctx.MODELS_FILE).write_text(json.dumps({
        'pilots': [{**PILOT8, 'states': ['DE', 'GA']}],
        'active_importance': {'share': {'stations': 0.2, 'history': 0.8}, 'per_feature': {'LOG2_D1': 0.3}}}))
    return tmp_path


def test_models_route_lists_active_first_with_same_row_baselines(tmp_path):
    from app.routes_models import build_router
    root = _model_root(tmp_path)
    store = SimpleNamespace(meta_model={'registry_version': 'rq1-1.0.0'}, fires=pd.DataFrame({'a': range(5)}))
    app = FastAPI()
    app.include_router(build_router(lambda: store, lambda: None, root=root))
    body = TestClient(app).get('/api/models').json()
    assert body['active'] == 'rq1-1.0.0'
    current, wx, all8 = body['models']
    assert current['active'] and current['label'] == 'Current model' and current['test_rows'] == 5
    assert current['metrics']['pr_auc'] == 0.198 and current['baseline_same_rows'] is None and current['band'] is None
    assert current['top_features'] == [['LOG2_D1', 1.0]] and current['group_share']['history'] == 0.8
    assert wx['label'] == 'Weather pilot' and wx['test_rows'] == 1000 and wx['metrics']['roc_auc'] == 0.87
    assert wx['baseline_same_rows']['pr_auc'] == 0.19 and wx['band'] == {'median': 0.0037, 'mean': 0.0119}
    assert wx['top_features'][0] == ['PRIOR_LARGE_RATE', 0.8409]
    assert any('2 gridMET variables' in n for n in wx['notes']) and any('10 tuning trials' in n for n in wx['notes'])
    assert all8['scope'] == '2 states: DE, GA' and all8['metrics']['pr_auc'] == 0.15 and all8['test_rows'] is None
    assert any('burn scar' in n for n in all8['notes'])
