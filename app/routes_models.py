"""Model versions: the active model and the registered pilots side by side.

    GET /api/models   {active, models: [{version, label, feature_set, active, scope, train_years, test_rows, metrics,
                                         baseline_same_rows, group_share, top_features, band, notes}]}

Built from models/registry.json, results/retrain_*.json (matched by `registered_version`), results/rq1_metrics.json
(the current model's test scores) and app/data/fire_context_models.json (the current model's feature-group shares).
"""
import json
import logging
import threading
from collections.abc import Callable
from pathlib import Path

from fastapi import APIRouter

from app.context import MODELS_FILE, label_for

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_KEY = 'XGBoost | tuned | base + history + stations'
METRIC_KEYS = {'pr_auc': 'PR-AUC', 'roc_auc': 'ROC-AUC', 'f1': 'F1', 'precision': 'precision', 'recall': 'recall',
               'brier': 'Brier calibrated'}
TOP_FEATURES = 8
WEATHER_NAMES = {'erc': 'energy release component', 'fm100': '100-hour fuel moisture', 'vpd': 'vapour pressure deficit',
                 'vs': 'wind speed', 'bi': 'burning index', 'fm1000': '1000-hour fuel moisture', 'pr': 'precipitation'}
log = logging.getLogger('far_from_help.models')


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def metrics_block(raw: dict | None) -> dict | None:
    if not raw:
        return None
    out = {k: raw.get(src) for k, src in METRIC_KEYS.items()}
    return {k: round(float(v), 4) if v is not None else None for k, v in out.items()}


def importance_block(gi: dict | None) -> tuple[dict, list]:
    if not gi:
        return {}, []
    share = {g: round(float(v), 3) for g, v in (gi.get('share') or {}).items()}
    per = gi.get('per_feature') or {}
    total = float(sum(per.values())) or 1.0          # each feature's share of the summed mean |SHAP| (0-1)
    top = sorted(per.items(), key=lambda kv: -kv[1])[:TOP_FEATURES]
    return share, [[name, round(float(v) / total, 4)] for name, v in top]


def retrain_reports(results_dir: Path) -> dict[str, dict]:
    """results/retrain_*.json by the registry version they registered (smoke runs and unregistered runs skipped)."""
    out = {}
    for path in sorted(Path(results_dir).glob('retrain_*.json')):
        report = _read_json(path)
        if report and report.get('registered_version'):
            out[report['registered_version']] = report
    return out


def pilot_notes(entry: dict, report: dict | None, states: list[str] | None) -> list[str]:
    groups = entry['feature_set'].split(',')
    trials = (report or {}).get('trials')
    notes = [f"Trained on {entry.get('train_years', '?')} fires only (the current model uses 1992-2016)"
             + (f', with {trials} tuning trials.' if trials else '.')]
    wx = sorted({f[3:].removesuffix('_3d') for f in (report or {}).get('features', []) if f.startswith('wx_')})
    if wx:
        notes.append(f'Weather: {len(wx)} gridMET variables (' + ', '.join(WEATHER_NAMES.get(v, v) for v in wx)
                     + ') on the day before discovery; Alaska, Hawaii and Puerto Rico have none.')
    if 'travel' in groups:
        notes.append('Only ' + (', '.join(states) if states else 'the 8 routed states')
                     + ': road travel time has been routed there only. Other fires are not scored.')
    if 'terrain' in groups:
        notes.append('Fuel maps for pre-2017 training fires are LANDFIRE 2016 and can show the fire\'s own burn scar '
                     '(training-only leakage); 2019-2024 fires use a pre-fire map.')
    live = ((report or {}).get('rows') or {}).get('live')
    if live:
        notes.append(f'Also trained on {live:,} labelled live fires.')
    notes.append('Scores are compared with the current model on the same test rows, not with its all-fires numbers.')
    notes.append('A pilot: shown beside the current model, never used for plans, maps or live flags.')
    return notes


def build_models(root: Path, active_version: str | None, n_fires: int | None) -> dict:
    from src.registry import active, default_path, list_models
    reg = default_path(root)
    current = active_version or (active(reg) or {}).get('version')
    reports = retrain_reports(root / 'results')
    ctx = _read_json(root / 'app' / 'data' / MODELS_FILE) or {}
    states = {p['version']: p.get('states') for p in ctx.get('pilots', [])}
    rq1 = _read_json(root / 'results' / 'rq1_metrics.json') or {}
    entries = sorted(list_models(reg), key=lambda m: m['version'] != current)
    models = []
    for m in entries:
        is_active = m['version'] == current
        report = reports.get(m['version'])
        if is_active:
            share, top = importance_block(ctx.get('active_importance'))
            metrics = metrics_block((rq1.get('test_metrics') or {}).get(NOTEBOOK_KEY)) or metrics_block(m.get('metrics'))
            models.append({'version': m['version'], 'label': label_for(m['feature_set'], True),
                           'feature_set': m['feature_set'], 'active': True, 'scope': 'Every fire, all states',
                           'train_years': m.get('train_years', ''), 'test_rows': n_fires, 'metrics': metrics,
                           'baseline_same_rows': None, 'group_share': share, 'top_features': top, 'band': None,
                           'notes': ['Serves every score in the app: replay, live, plans and the what-if map.',
                                     'Inputs: place, season, time of day, land owner, fire history and straight-line '
                                     'distance to the nearest stations.']})
            continue
        share, top = importance_block((report or {}).get('group_importance'))
        unc = (report or {}).get('uncertainty') or {}
        st = states.get(m['version'])
        tm = (report or {}).get('test_metrics') or {}
        models.append({'version': m['version'], 'label': label_for(m['feature_set'], False),
                       'feature_set': m['feature_set'], 'active': False,
                       'scope': (f"{len(st)} states: {', '.join(st)}" if st else
                                 '8 routed states' if 'travel' in m['feature_set'] else 'Every fire, all states'),
                       'train_years': m.get('train_years', ''),
                       'test_rows': ((report or {}).get('rows') or {}).get('test'),
                       'metrics': metrics_block(tm.get('retrained')) or metrics_block(m.get('metrics')),
                       'baseline_same_rows': metrics_block(tm.get('current model, same test rows')),
                       'group_share': share, 'top_features': top,
                       'band': ({'median': round(float(unc['median_band_width_test']), 4),
                                 'mean': round(float(unc['mean_band_width_test']), 4)}
                                if 'median_band_width_test' in unc else None),
                       'notes': pilot_notes(m, report, st)})
    return {'active': current, 'models': models}


def build_router(get_store: Callable, get_live: Callable | None = None, root: Path = ROOT) -> APIRouter:
    """`get_live` is accepted for symmetry with the other routers; the model list does not depend on live mode."""
    router = APIRouter()
    cache: dict = {}
    lock = threading.Lock()

    @router.get('/api/models')
    def models() -> dict:
        with lock:
            if 'body' not in cache:
                store = get_store()
                meta = getattr(store, 'meta_model', {}) or {}
                fires = getattr(store, 'fires', None)
                cache['body'] = build_models(root, meta.get('registry_version'),
                                             len(fires) if fires is not None else None)
            return cache['body']

    return router
