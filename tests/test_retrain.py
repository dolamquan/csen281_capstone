"""Tests for src/retrain.py and the ensemble interval in src/serving.py (synthetic data, no network, seconds)."""
import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import registry
from src.retrain import (BASE_FEATURES, Provider, ProviderUnavailable, RetrainConfig, base_data, fire_dates,
                         join_provider, load_live, parse_feature_set, run)
from src.serving import load_bundle, predict_bundle, predict_interval, save_bundle

optuna.logging.set_verbosity(optuna.logging.WARNING)
STATES = ['CA', 'NV', 'OR', 'AZ']
OWNERS = ['USFS', 'BLM', 'PRIVATE']


def synthetic_table(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """A small stand-in for supervised_learning/cache/fire_features.parquet with a learnable signal."""
    rng = np.random.default_rng(seed)
    lat, lon = rng.uniform(32, 42, n), rng.uniform(-122, -110, n)
    d1 = rng.gamma(2.0, 6.0, n)
    doy = rng.integers(1, 366, n)
    angle = 2 * np.pi * doy / 365.25
    hour = rng.integers(0, 24, n).astype(float)
    hour[rng.random(n) < 0.1] = np.nan
    logit = -3.5 + 0.08 * d1 + 0.8 * np.sin(angle)
    large = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype('int8')
    table = pd.DataFrame({
        'FIRE_YEAR': rng.integers(2005, 2025, n).astype('int16'), 'LARGE': large,
        'LATITUDE': lat, 'LONGITUDE': lon,
        'STATE': pd.Categorical(rng.choice(STATES, n), categories=STATES),
        'OWNER': pd.Categorical(rng.choice(OWNERS, n), categories=OWNERS),
        'DOY_SIN': np.sin(angle), 'DOY_COS': np.cos(angle), 'WEEKDAY': rng.integers(0, 7, n).astype('int8'),
        'DISC_HOUR': hour, 'HOUR_MISSING': np.isnan(hour).astype('int8'), 'STACKED': rng.random(n) < 0.02,
        'D1_KM': d1, 'D2_KM': d1 * 1.5, 'D3_KM': d1 * 2, 'STATIONS_25KM': rng.poisson(3, n)})
    for k in (1, 2, 3):
        table[f'LOG2_D{k}'] = np.log2(table[f'D{k}_KM'] + 1)
    table['LOG1P_STATIONS_25KM'] = np.log1p(table['STATIONS_25KM'])
    return table


class CountingProvider:
    """Fake weather group: a deterministic function of position and date, counting the rows it computes."""

    def __init__(self) -> None:
        self.rows = 0

    def provider(self) -> Provider:
        def compute(frame: pd.DataFrame) -> pd.DataFrame:
            self.rows += len(frame)
            days = fire_dates(frame).astype('datetime64[D]').astype(np.int64)
            return pd.DataFrame({'FAKE_ERC': frame['LATITUDE'].to_numpy() + days % 7,
                                 'FAKE_WIND': np.cos(frame['LONGITUDE'].to_numpy())})
        return Provider('weather', lambda: ['FAKE_ERC', 'FAKE_WIND'], compute)


def test_parse_feature_set_requires_base_and_known_groups():
    assert parse_feature_set('base,weather,live') == ['base', 'weather', 'live']
    with pytest.raises(ValueError):
        parse_feature_set('weather')
    with pytest.raises(ValueError):
        parse_feature_set('base,rainfall')


def test_base_data_drops_stacked_rows_and_keeps_row_ids():
    table = synthetic_table(500)
    data = base_data(table, sample=None)
    assert len(data) == (~table['STACKED']).sum()
    assert set(BASE_FEATURES) <= set(data.columns)
    assert not table.loc[data['ROW_ID'], 'STACKED'].any()
    sampled = base_data(table, sample=100)
    assert len(sampled) == 100 and sampled['ROW_ID'].is_monotonic_increasing


def test_fire_dates_recover_the_day_of_year():
    frame = pd.DataFrame({'FIRE_YEAR': [2020, 2021], 'DOY_SIN': np.sin(2 * np.pi * np.array([60, 365]) / 365.25),
                          'DOY_COS': np.cos(2 * np.pi * np.array([60, 365]) / 365.25)})
    assert [str(d) for d in fire_dates(frame)] == ['2020-02-29', '2021-12-31']


def test_join_provider_caches_and_only_computes_missing_rows(tmp_path):
    data = base_data(synthetic_table(600), sample=None)
    fake = CountingProvider()
    cache = tmp_path / 'weather.parquet'
    first = join_provider(data.iloc[:300], fake.provider(), cache, chunk=100)
    assert fake.rows == 300 and first['FAKE_ERC'].notna().all()
    full = join_provider(data, fake.provider(), cache, chunk=100)
    assert fake.rows == len(data)                     # only the 300+ new rows were computed
    np.testing.assert_allclose(full['FAKE_ERC'].iloc[:300], first['FAKE_ERC'])
    join_provider(data, fake.provider(), cache)
    assert fake.rows == len(data)                     # fully cached rerun


def test_join_provider_rejects_wrong_shape():
    bad = Provider('weather', lambda: ['X'], lambda f: pd.DataFrame({'X': [1.0]}))
    with pytest.raises(ValueError):
        join_provider(base_data(synthetic_table(200), None), bad, None)


def test_missing_module_gives_a_clear_error(tmp_path, monkeypatch):
    def compute(frame):
        raise ProviderUnavailable("feature group 'weather' needs src.weather")
    prov = Provider('weather', lambda: ['W'], compute)
    with pytest.raises(ProviderUnavailable, match='src.weather'):
        join_provider(base_data(synthetic_table(200), None), prov, tmp_path / 'c.parquet')


def test_load_live_aligns_categories_and_missing_columns(tmp_path):
    path = tmp_path / 'live.parquet'
    pd.DataFrame({'LATITUDE': [37.0], 'LONGITUDE': [-120.0], 'STATE': ['ZZ'], 'OWNER': ['BLM'],
                  'large': [1], 'model_version': ['rq1-1.0.0']}).to_parquet(path)
    live = load_live(path, ['LATITUDE', 'LONGITUDE', 'STATE', 'OWNER', 'FAKE_ERC'],
                     {'STATE': STATES, 'OWNER': OWNERS})
    assert live['LARGE'].tolist() == [1]
    assert live['STATE'].isna().all() and live['OWNER'].tolist() == ['BLM']
    assert live['FAKE_ERC'].isna().all()
    assert len(load_live(tmp_path / 'none.parquet', ['LATITUDE'], {})) == 0


def test_predict_interval_without_ensemble_is_degenerate_and_old_bundles_unchanged(tmp_path):
    rng = np.random.default_rng(1)
    X = pd.DataFrame({'a': rng.normal(size=400)})
    y = (X['a'] + rng.normal(size=400) > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    cal = IsotonicRegression(out_of_bounds='clip').fit(model.predict_proba(X)[:, 1], y)
    plain = load_bundle(save_bundle(tmp_path / 'a.joblib', model=model, features=['a'], categories={},
                                    threshold=0.5, calibrator=cal))
    assert 'ensemble' not in plain
    p, lo, hi = predict_interval(plain, X)
    np.testing.assert_array_equal(p, predict_bundle(plain, X)[0])
    np.testing.assert_array_equal(lo, p)
    np.testing.assert_array_equal(hi, p)

    members = []
    for s in range(4):
        idx = np.random.default_rng(s).integers(0, 400, 400)
        m = LogisticRegression().fit(X.iloc[idx], y.iloc[idx])
        members.append({'model': m, 'calibrator': None})
    with_ens = load_bundle(save_bundle(tmp_path / 'b.joblib', model=model, features=['a'], categories={},
                                       threshold=0.5, calibrator=cal, ensemble=members))
    np.testing.assert_array_equal(predict_bundle(with_ens, X)[0], p)   # the ensemble never changes p
    p2, lo2, hi2 = predict_interval(with_ens, X)
    assert (lo2 <= p2).all() and (p2 <= hi2).all() and (hi2 - lo2).max() > 0


def test_current_frozen_model_still_loads_and_predicts():
    root = Path(__file__).resolve().parents[1]
    path = root / 'models' / 'rq1_final.joblib'
    if not path.is_file():
        pytest.skip('models/rq1_final.joblib not present')
    bundle = load_bundle(path)
    frame = pd.DataFrame({'LATITUDE': [37.0], 'LONGITUDE': [-120.0], 'STATE': ['CA'], 'OWNER': ['USFS'],
                          'DOY_SIN': [0.5], 'DOY_COS': [-0.8], 'WEEKDAY': [3], 'DISC_HOUR': [14.0],
                          'HOUR_MISSING': [0], 'LOG1P_PRIOR_FIRE_RATE': [1.0], 'PRIOR_LARGE_RATE': [0.05],
                          'LOG1P_RECENT_7D_25KM': [0.0], 'LOG1P_RECENT_7D_100KM': [1.0], 'LOG2_D1': [3.0],
                          'LOG2_D2': [3.5], 'LOG2_D3': [4.0], 'LOG1P_STATIONS_25KM': [0.7]})
    p, _ = predict_bundle(bundle, frame)
    p2, lo, hi = predict_interval(bundle, frame)
    assert 0 <= p[0] <= 1 and p2[0] == p[0] == lo[0] == hi[0]


def test_run_end_to_end_with_fake_weather_and_live_rows(tmp_path, monkeypatch):
    monkeypatch.setattr('src.tuning.MAX_TREES', 80)       # keep the search fast on toy data
    monkeypatch.setattr('src.tuning.EARLY_STOP', 10)
    fake = CountingProvider()
    live_path = tmp_path / 'live.parquet'
    pd.DataFrame({'LATITUDE': [37.0, 38.0], 'LONGITUDE': [-120.0, -119.0], 'STATE': ['CA', 'NV'],
                  'OWNER': ['USFS', 'BLM'], 'DOY_SIN': [0.5, 0.4], 'DOY_COS': [-0.8, -0.9], 'large': [1, 0],
                  'model_version': ['rq1-1.0.0'] * 2}).to_parquet(live_path)
    reg = tmp_path / 'registry.json'
    cfg = RetrainConfig(features='base,weather,live', trials=2, out=tmp_path / 'models', ensemble=2, register=True,
                        storage=tmp_path / 'optuna.db', results_dir=tmp_path / 'results')
    report = run(cfg, root=tmp_path, table=synthetic_table(), providers={'weather': fake.provider()},
                 cache_dir=tmp_path / 'cache', live_path=live_path, registry_path=reg)

    assert report['rows']['live'] == 2 and report['trials'] == 2
    assert report['features'][-2:] == ['FAKE_ERC', 'FAKE_WIND']
    assert set(report['group_importance']['share']) >= {'base controls', 'history', 'stations', 'weather'}
    assert abs(sum(report['group_importance']['share'].values()) - 1) < 1e-6
    saved = json.loads(Path(report['report_path']).read_text())
    assert saved['test_metrics']['retrained']['PR-AUC'] > 0
    bundle = load_bundle(tmp_path / 'models' / 'rq1_base+weather+live.joblib')
    assert len(bundle['ensemble']) == 2 and bundle['metadata']['n_live_rows'] == 2
    assert report['registered_version'] == 'rq1-2.0.0+weather.live'
    assert registry.list_models(reg)[0]['data_hash'] == report['data_hash']

    computed = fake.rows                               # rerun: join cache hit, study resumed (no new trials)
    again = run(cfg.__class__(**{**cfg.__dict__, 'register': False}), root=tmp_path, table=synthetic_table(),
                providers={'weather': fake.provider()}, cache_dir=tmp_path / 'cache', live_path=live_path)
    assert fake.rows == computed and again['trials'] == 2
