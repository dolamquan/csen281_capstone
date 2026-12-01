"""Reproducible RQ1 retrain: optional extra feature groups, Optuna tuning, calibration, bootstrap ensemble, registry.

    python -m src.retrain --features base[,weather][,travel][,terrain][,live] --trials N --out models_v2
                          [--sample N] [--reuse-study] [--ensemble 5] [--register]

It repeats the final-model path of capstone_final.ipynb (Part 5) for XGBoost:

* base: the cached feature table, stacked placeholder coordinates dropped, `add_engineered_features`, the 17 inputs
  CONTROLS + HISTORY + STATION (the notebook's 'base + history + stations').
* weather / travel / terrain: extra columns from src.weather / src.travel_time / src.terrain, joined per fire and cached in
  supervised_learning/cache/retrain_<group>_<table hash>.parquet (keyed by row id, so reruns and resumed runs only
  compute missing rows). Any provider can be injected (`providers=`) for tests or new groups.
* live: labelled live fires (app/data/live_labelled.parquet) appended to the final training rows only; tuning folds
  stay purely historical.
* Split: train <= 2016, calibrate / pick the threshold on 2017-2018, test 2019-2024 (scored once).
* Tuning: expanding time folds inside the training years, one study per feature set ('XGBoost | retrain | <tag>').
  --reuse-study takes the notebook's tuned study for base, and seeds other studies with its best trial.
* Final fit: undersample at the tuned ratio, mean best-iteration x 1.1 trees, isotonic calibration and the best-F1
  threshold on the calibration years.
* Uncertainty: `--ensemble K` members fitted on bootstrap resamples (own undersample seed each), each calibrated on
  the calibration years; stored in the bundle and read by src.serving.predict_interval.
"""
import argparse
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from src.engineering import ENGINEERED, add_engineered_features, day_of_year
from src.features import load_feature_table, repo_root
from src.modeling import best_f1_threshold, score, undersample
from src.registry import feature_tag, file_hash, register
from src.serving import align_categories, load_bundle, predict_bundle, predict_interval, save_bundle
from src.station_set import feature_cache_path, load_station_set
from src.tuning import EXPANDING_FOLDS, build_model, make_objective, run_study, time_folds

log = logging.getLogger('far_from_help.retrain')

SEED = 281
FAMILY = 'XGBoost'
TARGET = 'LARGE'
TRAIN_END, VAL_END = 2016, 2018
CONTROLS = ['LATITUDE', 'LONGITUDE', 'STATE', 'OWNER', 'DOY_SIN', 'DOY_COS', 'WEEKDAY', 'DISC_HOUR', 'HOUR_MISSING']
HISTORY = list(ENGINEERED)
STATION = ['LOG2_D1', 'LOG2_D2', 'LOG2_D3', 'LOG1P_STATIONS_25KM']
CATEGORICAL = ['STATE', 'OWNER']
BASE_FEATURES = CONTROLS + HISTORY + STATION
NOTEBOOK_STUDY = 'XGBoost | base + history + stations'
NOTEBOOK_METRICS_KEY = 'XGBoost | tuned | base + history + stations'
NEG_PER_POS = (5, 10, 20, 40)
TREE_MARGIN = 1.1                   # final refit trees = mean fold best iteration x 1.1 (larger training set)
PROVIDER_CHUNK = 250_000            # rows per provider call; the join cache is saved after each chunk
IMPORTANCE_ROWS = 20_000
DEFAULT_ENSEMBLE = 5
ROW_ID = 'ROW_ID'
LIVE_FILE = Path('app') / 'data' / 'live_labelled.parquet'
KNOWN_GROUPS = ('base', 'weather', 'travel', 'terrain', 'live')


class ProviderUnavailable(RuntimeError):
    """A feature group's module or its data cache is missing."""


@dataclass(frozen=True)
class Provider:
    """A feature group: `columns()` names its outputs, `compute(frame)` returns them for the rows of `frame`."""
    name: str
    columns: Callable[[], list[str]]
    compute: Callable[[pd.DataFrame], pd.DataFrame]


def _import(module: str, group: str):
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ProviderUnavailable(f'feature group {group!r} needs {module} ({exc}); build it first or drop '
                                  f'{group!r} from --features') from exc


def fire_dates(frame: pd.DataFrame) -> np.ndarray:
    """Discovery date (datetime64[D]) of every row, from FIRE_YEAR and the DOY_SIN / DOY_COS pair."""
    start = pd.to_datetime(frame['FIRE_YEAR'].astype(int).astype(str), format='%Y').to_numpy().astype('datetime64[D]')
    return start + (day_of_year(frame) - 1).astype('timedelta64[D]')


def _guard(group: str, call: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    try:
        return call()
    except FileNotFoundError as exc:
        raise ProviderUnavailable(f'feature group {group!r}: its data cache is missing ({exc})') from exc


def weather_provider(variables: tuple[str, ...] | None = None) -> Provider:
    def names() -> list[str]:
        weather = _import('src.weather', 'weather')
        return list(weather.feature_names(list(variables)) if variables else weather.feature_names())

    def compute(frame: pd.DataFrame) -> pd.DataFrame:
        weather = _import('src.weather', 'weather')
        kw = {'variables': list(variables)} if variables else {}
        return _guard('weather', lambda: weather.sample_gridmet(frame['LATITUDE'].to_numpy(),
                                                                frame['LONGITUDE'].to_numpy(), fire_dates(frame),
                                                                **kw))

    return Provider('weather', names, compute)


def travel_provider(root: Path) -> Provider:
    stations: list[pd.DataFrame] = []

    def compute(frame: pd.DataFrame) -> pd.DataFrame:
        travel = _import('src.travel_time', 'travel')
        built = built_travel(root)
        if built is not None:               # state-by-state OSRM build: look fires up by row, unrouted rows stay NaN
            cols = list(travel.feature_names())
            looked = built.reindex(frame[ROW_ID].to_numpy())[cols].reset_index(drop=True)
            return looked
        if not stations:
            stations.append(load_station_set(root))
        st = stations[0]
        return _guard('travel', lambda: travel.travel_features(frame['LATITUDE'].to_numpy(),
                                                               frame['LONGITUDE'].to_numpy(),
                                                               st['lat'].to_numpy(), st['lon'].to_numpy()))

    return Provider('travel', lambda: list(_import('src.travel_time', 'travel').feature_names()), compute)


def built_travel(root: Path) -> pd.DataFrame | None:
    """Per-fire travel features from `python -m src.travel_time build-states` (full file, else the partial one),
    indexed by the fire's row in the feature table; None when no build has been assembled."""
    folder = Path(root) / 'supervised_learning' / 'cache' / 'travel'
    for name in ('fire_travel_hifld_s3_k3.parquet', 'fire_travel_hifld_s3_k3_partial.parquet'):
        if (folder / name).is_file():
            return pd.read_parquet(folder / name).set_index('row')
    return None


def terrain_provider() -> Provider:
    def compute(frame: pd.DataFrame) -> pd.DataFrame:
        terrain = _import('src.terrain', 'terrain')
        return _guard('terrain', lambda: terrain.terrain_features(frame['LATITUDE'].to_numpy(),
                                                                  frame['LONGITUDE'].to_numpy(),
                                                                  frame['FIRE_YEAR'].to_numpy()))

    return Provider('terrain', lambda: list(_import('src.terrain', 'terrain').feature_names()), compute)


def default_providers(root: Path, weather_vars: tuple[str, ...] | None = None) -> dict[str, Provider]:
    return {'weather': weather_provider(weather_vars), 'travel': travel_provider(root), 'terrain': terrain_provider()}


def parse_feature_set(spec: str) -> list[str]:
    groups = [g.strip() for g in spec.split(',') if g.strip()]
    if not groups or groups[0] != 'base':
        raise ValueError(f'--features must start with base (got {spec!r})')
    unknown = [g for g in groups if g not in KNOWN_GROUPS]
    if unknown:
        raise ValueError(f'unknown feature groups {unknown}; known: {", ".join(KNOWN_GROUPS)}')
    return list(dict.fromkeys(groups))


# ---------------------------------------------------------------------------------------------- data
def base_data(table: pd.DataFrame, sample: int | None, seed: int = SEED) -> pd.DataFrame:
    """Engineered rows as in the notebook (stacked coordinates dropped) with a stable ROW_ID into `table`."""
    table = table.assign(**{ROW_ID: np.arange(len(table), dtype=np.int64)})
    data = add_engineered_features(table[~table['STACKED']].reset_index(drop=True))
    if sample and sample < len(data):           # after engineering: history features need every earlier fire
        data = data.sample(sample, random_state=seed).sort_values(ROW_ID).reset_index(drop=True)
    return data


def join_provider(data: pd.DataFrame, provider: Provider, cache_path: Path | None,
                  chunk: int = PROVIDER_CHUNK) -> pd.DataFrame:
    """`data` with the provider's columns; rows already in `cache_path` are read, the rest computed and saved."""
    cols = provider.columns()
    cached = pd.DataFrame(columns=[ROW_ID, *cols])
    if cache_path is not None and Path(cache_path).is_file():
        cached = pd.read_parquet(cache_path)
        if set(cols) - set(cached.columns):
            log.warning('%s lacks %s; recomputing', cache_path, sorted(set(cols) - set(cached.columns)))
            cached = pd.DataFrame(columns=[ROW_ID, *cols])
    todo = data.loc[~data[ROW_ID].isin(cached[ROW_ID]), :]
    # chunk in date order: a date-keyed source (gridMET's yearly files) then reads each year about once, instead of
    # once per chunk when rows are in table order and every chunk spans most years
    order = [c for c in ('FIRE_YEAR', 'DISCOVERY_DOY', 'DOY') if c in todo.columns]
    if order:
        todo = todo.sort_values([*order, ROW_ID], kind='stable')
    for start in range(0, len(todo), chunk):
        part = todo.iloc[start:start + chunk]
        t0 = time.perf_counter()
        out = provider.compute(part)
        if len(out) != len(part) or set(cols) - set(out.columns):
            raise ValueError(f'provider {provider.name!r} returned {len(out)} rows / columns {list(out.columns)}; '
                             f'expected {len(part)} rows with {cols}')
        new = pd.DataFrame({ROW_ID: part[ROW_ID].to_numpy(),
                            **{c: np.asarray(out[c]) for c in cols}})
        cached = new if cached.empty else pd.concat([cached, new], ignore_index=True)
        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            cached.to_parquet(cache_path, index=False)
        log.info('%s: %d / %d rows (%.0fs)', provider.name, start + len(part), len(todo), time.perf_counter() - t0)
    joined = data.drop(columns=[c for c in cols if c in data]).merge(cached[[ROW_ID, *cols]], on=ROW_ID, how='left')
    if len(joined) != len(data):
        raise ValueError(f'{provider.name}: duplicate row ids in {cache_path}')
    return joined


def load_live(path: Path, features: list[str], categories: dict[str, list]) -> pd.DataFrame:
    """Labelled live fires as training rows (feature columns missing from the file become NaN)."""
    if not Path(path).is_file():
        return pd.DataFrame(columns=[*features, TARGET])
    live = pd.read_parquet(path).rename(columns={'large': TARGET})
    if TARGET not in live:
        raise ValueError(f'{path} has no `large` column')
    live = live[live[TARGET].notna()].reset_index(drop=True)
    live = live.reindex(columns=list(dict.fromkeys([*features, TARGET, 'model_version'])))
    live[TARGET] = live[TARGET].astype(int)
    for c in features:
        if c not in categories:
            live[c] = pd.to_numeric(live[c], errors='coerce')
    return align_categories(live, categories)


def split_years(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    years = data['FIRE_YEAR'].to_numpy()
    train = data[years <= TRAIN_END].reset_index(drop=True)
    val = data[(years > TRAIN_END) & (years <= VAL_END)].reset_index(drop=True)
    test = data[years > VAL_END].reset_index(drop=True)
    if min(len(train), len(val), len(test)) == 0 or train[TARGET].sum() == 0 or val[TARGET].sum() == 0:
        raise ValueError(f'empty split or no positives: train {len(train)}, val {len(val)}, test {len(test)}')
    return train, val, test


# ---------------------------------------------------------------------------------------------- model
def n_trees(study: optuna.Study) -> int:
    return int(np.mean(study.best_trial.user_attrs['best_iterations']) * TREE_MARGIN)


def tune(train: pd.DataFrame, feats: list[str], study_name: str, trials: int, storage: Path,
         reuse: bool, notebook_storage: Path, base_only: bool, seed: int = SEED) -> optuna.Study:
    """Tuned study for this feature set (see the module docstring for --reuse-study)."""
    nb_url = f'sqlite:///{Path(notebook_storage).as_posix()}'
    if reuse and base_only:
        return optuna.load_study(study_name=NOTEBOOK_STUDY, storage=nb_url)
    folds = [(tr, va) for tr, va in time_folds(train['FIRE_YEAR'].to_numpy(), EXPANDING_FOLDS)
             if len(tr) and len(va)]     # a pilot that starts after a fold's training years drops that fold
    if not folds:
        raise ValueError('no tuning fold has both training and validation years in the data')
    objective = make_objective(FAMILY, train, feats, TARGET, CATEGORICAL, folds, seed, NEG_PER_POS)
    if reuse:
        url = f'sqlite:///{Path(storage).as_posix()}'
        Path(storage).parent.mkdir(parents=True, exist_ok=True)
        study = optuna.create_study(study_name=study_name, storage=url, load_if_exists=True, direction='maximize')
        if not study.trials:
            study.enqueue_trial(optuna.load_study(study_name=NOTEBOOK_STUDY, storage=nb_url).best_params)
    return run_study(study_name, objective, trials, storage, seed)


def fit_member(train: pd.DataFrame, feats: list[str], params: dict, trees: int, seed: int, bootstrap: bool):
    tr = undersample(train, TARGET, params['neg_per_pos'], seed)
    if bootstrap:
        tr = tr.sample(frac=1.0, replace=True, random_state=seed)
    return build_model(FAMILY, params, SEED, n_estimators=trees).fit(tr[feats], tr[TARGET])


def calibrate(model, val: pd.DataFrame, feats: list[str]) -> tuple[IsotonicRegression, np.ndarray]:
    raw = model.predict_proba(val[feats])[:, 1]
    return IsotonicRegression(out_of_bounds='clip').fit(raw, val[TARGET]), raw


def group_of(feature: str, groups: dict[str, list[str]]) -> str:
    return next((g for g, cols in groups.items() if feature in cols), 'other')


def group_importance(model, frame: pd.DataFrame, feats: list[str], groups: dict[str, list[str]],
                     n: int = IMPORTANCE_ROWS, seed: int = SEED) -> dict:
    """Summed mean |SHAP| (log-odds) per feature group on up to `n` rows, and its share of the total."""
    import xgboost as xgb
    rows = frame.sample(min(n, len(frame)), random_state=seed)
    contrib = model.get_booster().predict(xgb.DMatrix(rows[feats], enable_categorical=True), pred_contribs=True)
    per_feature = pd.Series(np.abs(contrib[:, :-1].astype(np.float64)).mean(axis=0), index=feats)
    per_group = per_feature.groupby(lambda f: group_of(f, groups)).sum()
    total = float(per_group.sum()) or 1.0
    return {'mean_abs_shap': {g: float(v) for g, v in per_group.items()},
            'share': {g: float(v) / total for g, v in per_group.items()},
            'per_feature': {f: float(v) for f, v in per_feature.items()}}


def metrics_for(y_val, raw_val, y_test, raw_test, p_test, threshold) -> dict:
    return {'val PR-AUC': float(average_precision_score(y_val, raw_val)),
            **{k: float(v) for k, v in score(y_test, p_test, threshold).items()},
            'Brier raw': float(brier_score_loss(y_test, raw_test)),
            'Brier calibrated': float(brier_score_loss(y_test, p_test))}


def current_model_scores(bundle_path: Path, val: pd.DataFrame, test: pd.DataFrame) -> dict | None:
    """The frozen model scored on exactly these test rows (its own threshold and calibrator)."""
    if not Path(bundle_path).is_file():
        return None
    bundle = load_bundle(bundle_path)
    if set(bundle['features']) - set(test.columns):
        return None
    p_test = predict_bundle(bundle, test)[0]
    p_val = predict_bundle(bundle, val)[0]
    return {'val PR-AUC (calibrated)': float(average_precision_score(val[TARGET], p_val)),
            **{k: float(v) for k, v in score(test[TARGET].to_numpy(), p_test, bundle['threshold']).items()},
            'Brier calibrated': float(brier_score_loss(test[TARGET], p_test))}


# ---------------------------------------------------------------------------------------------- driver
@dataclass(frozen=True)
class RetrainConfig:
    features: str = 'base'
    trials: int = 25
    out: Path = Path('models_v2')
    sample: int | None = None
    reuse_study: bool = False
    ensemble: int = DEFAULT_ENSEMBLE
    register: bool = False
    storage: Path | None = None
    results_dir: Path | None = None
    seed: int = SEED
    states: tuple[str, ...] | None = None        # keep only fires in these states (pilot runs)
    first_year: int | None = None                 # keep only fires from this year on (training starts here)
    weather_vars: tuple[str, ...] | None = None   # gridMET variable subset; None = src.weather.VARIABLES
    label: str = ''                               # appended to the tag, study name and file names


def narrow(data: pd.DataFrame, states: tuple[str, ...] | None, first_year: int | None) -> pd.DataFrame:
    """Pilot subset: fires in `states` from `first_year` on. Engineered history features were already computed on
    every earlier fire, so they are unchanged by the cut."""
    keep = np.ones(len(data), dtype=bool)
    if states:
        keep &= data['STATE'].astype(str).isin(states).to_numpy()
    if first_year:
        keep &= (data['FIRE_YEAR'] >= first_year).to_numpy()
    return data[keep].reset_index(drop=True)


def run(config: RetrainConfig, *, root: Path | None = None, table: pd.DataFrame | None = None,
        providers: dict[str, Provider] | None = None, cache_dir: Path | None = None,
        live_path: Path | None = None, current_bundle: Path | None = None,
        registry_path: Path | None = None) -> dict:
    """Run the whole pipeline and return the report written to results/retrain_<tag>.json."""
    t_start = time.perf_counter()
    root = Path(root) if root is not None else repo_root()
    groups_req = parse_feature_set(config.features)
    tag = '+'.join(groups_req) + (f'_{config.label}' if config.label else '')
    feature_groups = [g for g in groups_req if g != 'live']
    smoke = config.sample is not None
    storage = Path(config.storage or root / 'results' / ('optuna_smoke.db' if smoke else 'optuna_rq1.db'))
    results_dir = Path(config.results_dir or root / 'results')
    cache_dir = Path(cache_dir or root / 'supervised_learning' / 'cache')
    live_path = Path(live_path or root / LIVE_FILE)
    current_bundle = Path(current_bundle or root / 'models' / 'rq1_final.joblib')

    table_path = feature_cache_path(root)
    if table is None:
        table = load_feature_table(table_path, root=root)
        hashed = [table_path]
        table_hash = file_hash([table_path])[:12]
    else:                                       # injected table (tests): hash its content instead of the file
        hashed = []
        table_hash = f'{int(pd.util.hash_pandas_object(table, index=False).sum()) & 0xFFFFFFFFFFFF:012x}'
    data = narrow(base_data(table, config.sample, config.seed), config.states, config.first_year)
    del table
    log.info('%s: %d fires after narrowing (states %s, from %s)', tag, len(data), config.states or 'all',
             config.first_year or 'first year')
    providers = {**default_providers(root, config.weather_vars), **(providers or {})}
    groups = {'base controls': CONTROLS, 'history': HISTORY, 'stations': STATION}
    feats = list(BASE_FEATURES)
    for g in feature_groups[1:]:
        provider = providers[g]
        cache = cache_dir / f'retrain_{g}_{table_hash}.parquet'
        data = join_provider(data, provider, cache)
        groups[g] = provider.columns()
        feats += [c for c in groups[g] if c not in feats]
        hashed.append(cache)
    keep = list(dict.fromkeys(feats + [TARGET, 'FIRE_YEAR', ROW_ID]))
    train, val, test = split_years(data[keep])
    del data
    categories = {c: list(train[c].cat.categories) for c in CATEGORICAL}
    log.info('%s: train %d, calibration %d, test %d rows, %d features', tag, len(train), len(val), len(test),
             len(feats))

    live = load_live(live_path, feats, categories) if 'live' in groups_req else pd.DataFrame()
    if 'live' in groups_req:
        hashed.append(live_path)
        log.info('live rows appended to training: %d', len(live))
    feature_key = feature_tag(feature_groups)
    study_name = (f'{FAMILY} | retrain | {feature_key}' + (f' | sample {config.sample}' if smoke else '')
                  + (f' | {config.label}' if config.label else ''))
    study = tune(train, feats, study_name, config.trials, storage, config.reuse_study,
                 root / 'results' / 'optuna_rq1.db', feature_groups == ['base'], config.seed)
    params, trees = dict(study.best_params), n_trees(study)
    fit_rows = train[feats + [TARGET]]
    if len(live):
        fit_rows = pd.concat([fit_rows, live[feats + [TARGET]]], ignore_index=True)

    model = fit_member(fit_rows, feats, params, trees, config.seed, bootstrap=False)
    calibrator, raw_val = calibrate(model, val, feats)
    p_val = calibrator.predict(raw_val)
    threshold = best_f1_threshold(val[TARGET].to_numpy(), p_val)
    raw_test = model.predict_proba(test[feats])[:, 1]
    p_test = calibrator.predict(raw_test)
    metrics = metrics_for(val[TARGET], raw_val, test[TARGET].to_numpy(), raw_test, p_test, threshold)

    members = []
    for b in range(config.ensemble):
        m = fit_member(fit_rows, feats, params, trees, config.seed + 1 + b, bootstrap=True)
        members.append({'model': m, 'calibrator': calibrate(m, val, feats)[0]})

    data_hash = file_hash(hashed)
    train_years = f"{int(train['FIRE_YEAR'].min())}-{TRAIN_END}" + (' + live' if len(live) else '')
    metadata = {'family': FAMILY, 'version': f'retrain | {tag}', 'feature_set': tag,
                'feature_groups': groups, 'train_years': train_years,
                'calibration_years': f'{TRAIN_END + 1}-{VAL_END}', 'test_years': f'{VAL_END + 1}-'
                f"{int(test['FIRE_YEAR'].max())}", 'seed': config.seed, 'study': study_name, 'best_params': params,
                'n_trees': trees, 'sample': config.sample, 'n_live_rows': int(len(live)), 'data_hash': data_hash,
                'ensemble_size': len(members), 'test_metrics': metrics}
    out_dir = Path(config.out) if Path(config.out).is_absolute() else root / config.out
    bundle_path = save_bundle(out_dir / f'rq1_{tag}.joblib', model=model, features=feats, categories=categories,
                              threshold=threshold, calibrator=calibrator, metadata=metadata, ensemble=members)

    bundle = load_bundle(bundle_path)                          # verify the saved file, not the in-memory model
    p_check, _ = predict_bundle(bundle, test)
    if not np.allclose(p_check, p_test):
        raise RuntimeError(f'{bundle_path} does not reproduce the in-memory predictions')
    _, lo, hi = predict_interval(bundle, test)

    reported = json.loads((root / 'results' / 'rq1_metrics.json').read_text())['test_metrics'].get(
        NOTEBOOK_METRICS_KEY) if (root / 'results' / 'rq1_metrics.json').is_file() else None
    same_rows = current_model_scores(current_bundle, val, test)
    report = {'feature_set': tag, 'features': feats, 'bundle': bundle_path.relative_to(root).as_posix()
              if bundle_path.is_relative_to(root) else str(bundle_path),
              'rows': {'train': len(train), 'calibration': len(val), 'test': len(test), 'live': int(len(live))},
              'sample': config.sample, 'study': study_name, 'storage': storage.name,
              'trials': len(study.trials), 'best_cv_pr_auc': float(study.best_value), 'best_params': params,
              'n_trees': trees, 'data_hash': data_hash,
              'test_metrics': {'retrained': metrics, 'current model, same test rows': same_rows,
                               'current model, reported (rq1_metrics.json)': reported},
              'delta_pr_auc_vs_current_same_rows': None if same_rows is None
              else metrics['PR-AUC'] - same_rows['PR-AUC'],
              'group_importance': group_importance(model, test, feats, groups, seed=config.seed),
              'uncertainty': {'members': len(members), 'percentiles': [10, 90],
                              'mean_band_width_test': float(np.mean(hi - lo)),
                              'median_band_width_test': float(np.median(hi - lo))},
              'seconds': round(time.perf_counter() - t_start, 1)}
    if config.register:
        report['registered_version'] = register(bundle_path, ','.join(groups_req), metrics, train_years, data_hash,
                                                registry_path=registry_path, root=root)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / f"retrain_{tag}{'_smoke' if smoke else ''}.json"
    out_json.write_text(json.dumps(report, indent=2, default=float))
    report['report_path'] = str(out_json)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Retrain the RQ1 model with optional extra feature groups.')
    ap.add_argument('--features', default='base', help='base[,weather][,travel][,terrain][,live]')
    ap.add_argument('--trials', type=int, default=25, help='Optuna trials per feature set (resumes a stored study)')
    ap.add_argument('--out', type=Path, default=Path('models_v2'))
    ap.add_argument('--sample', type=int, default=None, help='rows after engineering (smoke runs)')
    ap.add_argument('--reuse-study', action='store_true',
                    help="base: use the notebook's tuned study as is; others: seed the new study with its best trial")
    ap.add_argument('--ensemble', type=int, default=DEFAULT_ENSEMBLE, help='bootstrap members for intervals (0 = none)')
    ap.add_argument('--register', action='store_true', help='add the bundle to models/registry.json (not activated)')
    ap.add_argument('--storage', type=Path, default=None, help='Optuna SQLite file (default results/optuna_rq1.db, '
                                                               'or results/optuna_smoke.db with --sample)')
    ap.add_argument('--states', default=None, help='comma-separated state codes to keep (pilot runs)')
    ap.add_argument('--first-year', type=int, default=None, help='keep fires from this year on (pilot runs)')
    ap.add_argument('--weather-vars', default=None, help='comma-separated gridMET variables (default: all)')
    ap.add_argument('--label', default='', help='suffix for the tag, study and output names')
    args = ap.parse_args(argv)
    split = lambda v: tuple(x.strip() for x in v.split(',') if x.strip()) if v else None  # noqa: E731
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', force=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    try:
        report = run(RetrainConfig(features=args.features, trials=args.trials, out=args.out, sample=args.sample,
                                   reuse_study=args.reuse_study, ensemble=args.ensemble, register=args.register,
                                   storage=args.storage, states=split(args.states), first_year=args.first_year,
                                   weather_vars=split(args.weather_vars), label=args.label))
    except ProviderUnavailable as exc:
        raise SystemExit(f'error: {exc}') from exc
    tm = report['test_metrics']
    cur = tm['current model, same test rows'] or {}
    log.info('bundle %s | test PR-AUC %.4f (current model on the same rows %s) | report %s', report['bundle'],
             tm['retrained']['PR-AUC'], f"{cur['PR-AUC']:.4f}" if cur else 'n/a', report['report_path'])


if __name__ == '__main__':
    main()
