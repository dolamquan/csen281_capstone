"""Track record: how the frozen model did on live fires whose outcome is now known, and the labelled export.

A live fire is scored once at first sight (app/live.py) and resolved later, when it is declared out, has been
contained for a month, or has left the feed window. Only resolved fires are scored here, so every number compares
a prediction made at discovery with a final size the model never saw.

    python -m app.outcomes export --out app/data/live_labelled.parquet [--db app/data/live.sqlite]

writes the resolved fires with their exact stored model inputs, the label (`large`, final acres >= 100), the final
acres and the model version: the file `python -m src.retrain --features base,live` appends to its training rows.
"""
import argparse
import json
import logging
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'app' / 'data'
DEFAULT_DB = DATA / 'live.sqlite'
DEFAULT_EXPORT = DATA / 'live_labelled.parquet'
CAL_EDGES = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]     # as app/prepare.py, so the two charts compare
DRIFT_QUANTILES = (0.005, 0.995)          # an input outside the middle 99% of the reference fires counts as out
CATEGORICAL = ('STATE', 'OWNER')
UNRECORDED = 'unrecorded'                 # fires scored before the model version was stored
AT_DISCOVERY_MS = 86_400_000              # scored within a day of discovery counts as scored at discovery
EXPORT_EXTRA = ['large', 'final_acres', 'model_version', 'key', 'discovered_ms', 'resolved_ms', 'resolved_reason', 'p']
LIMITS = [
    'No weather, drought or fuel-moisture inputs: a fire on a red-flag day scores like one on a calm day.',
    'Distance to help is straight-line to the nearest HIFLD station, not road travel time.',
    'Stations are mostly municipal and county; federal wildland crews are under-counted.',
    'The live feed lists mostly federally and state-reported incidents, a different mix from the FPA-FOD training '
    'data, so absolute risks can run high; the ranking is the stronger signal.',
    'A planning tool for where to look harder, not a dispatch or evacuation system.',
]
log = logging.getLogger('far_from_help.outcomes')


# ---------------------------------------------------------------- metrics
def _brier(p: np.ndarray, y: np.ndarray) -> float | None:
    return float(np.mean((p - y) ** 2)) if len(p) else None


def calibration_bins(p: np.ndarray, y: np.ndarray, edges: Iterable[float] = CAL_EDGES) -> list[dict]:
    """Mean predicted chance against the observed share of large fires, per probability band (empty bands left out)."""
    edges = list(edges)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        mask = idx == b
        if mask.any():
            out.append({'lo': edges[b], 'hi': edges[b + 1], 'n': int(mask.sum()),
                        'p_mean': round(float(p[mask].mean()), 4), 'observed': round(float(y[mask].mean()), 4)})
    return out


def score_block(p: Iterable[float], y: Iterable[int], threshold: float) -> dict:
    """Counts, Brier, ROC/PR AUC (only when both classes occur) and flagged-at-threshold precision / recall."""
    p = np.asarray(list(p), dtype=float)
    y = np.asarray(list(y), dtype=int)
    n, n_large = len(y), int(y.sum())
    both = 0 < n_large < n
    flagged = p >= threshold
    tp = int((flagged & (y == 1)).sum())
    return {'n': n, 'n_large': n_large, 'expected_large': round(float(p.sum()), 2),
            'brier': None if not n else round(_brier(p, y), 5),
            'roc_auc': round(float(roc_auc_score(y, p)), 4) if both else None,
            'pr_auc': round(float(average_precision_score(y, p)), 4) if both else None,
            'base_rate': round(n_large / n, 4) if n else None,
            'flagged': int(flagged.sum()),
            'precision': round(tp / int(flagged.sum()), 4) if flagged.any() else None,
            'recall': round(tp / n_large, 4) if n_large else None}


def is_late(scored_ms, discovered_ms) -> bool:
    """True when a fire was first scored more than AT_DISCOVERY_MS after discovery (server down, asleep or just
    started), so its score is not an at-discovery prediction. Unknown times count as not late."""
    if scored_ms is None or discovered_ms is None or pd.isna(scored_ms) or pd.isna(discovered_ms):
        return False
    return int(scored_ms) - int(discovered_ms) > AT_DISCOVERY_MS


def _month(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime('%Y-%m')


def resolved_frame(rows: list[dict]) -> pd.DataFrame:
    """Resolved fires only, with numeric p / label and a version label for fires scored before versions were kept."""
    if not rows:
        return pd.DataFrame(columns=['key', 'discovered_ms', 'p', 'inputs', 'model_version', 'final_acres', 'large',
                                     'resolved_ms', 'resolved_reason'])
    frame = pd.DataFrame(rows)
    frame = frame[frame['resolved_ms'].notna() & frame['large'].notna()].copy()
    frame['model_version'] = frame['model_version'].fillna(UNRECORDED)
    frame['large'] = frame['large'].astype(int)
    frame['p'] = frame['p'].astype(float)
    return frame.reset_index(drop=True)


def resolved_metrics(rows: list[dict], threshold: float) -> dict:
    """Overall scores on resolved fires plus calibration bins, a by-month roll and a block per model version.

    Only fires scored at discovery count: a fire first scored days later (see `is_late`) is not the prediction
    the live check is about, so it is left out and counted in `late_excluded`. Rows without `scored_ms` count."""
    frame = resolved_frame(rows)
    late = (frame.apply(lambda r: is_late(r.get('scored_ms'), r.get('discovered_ms')), axis=1)
            if not frame.empty and 'scored_ms' in frame else pd.Series(False, index=frame.index, dtype=bool))
    n_late = int(late.sum())
    frame = frame[~late.astype(bool)].reset_index(drop=True)
    if frame.empty:
        return {**score_block([], [], threshold), 'calibration': [], 'by_month': [], 'by_version': [],
                'late_excluded': n_late}
    p, y = frame['p'].to_numpy(), frame['large'].to_numpy()
    months = frame['discovered_ms'].map(_month)
    by_month = [{'month': m, **score_block(g['p'], g['large'], threshold)}
                for m, g in frame.groupby(months, sort=True)]
    by_version = [{'version': v, **score_block(g['p'], g['large'], threshold)}
                  for v, g in frame.groupby('model_version', sort=True)]
    reasons = frame['resolved_reason'].fillna('unknown').value_counts().to_dict()
    return {**score_block(p, y, threshold), 'calibration': calibration_bins(p, y), 'by_month': by_month,
            'by_version': by_version, 'reasons': {str(k): int(v) for k, v in reasons.items()},
            'late_excluded': n_late}


# ---------------------------------------------------------------- drift
@lru_cache(maxsize=4)
def reference_ranges(path: str) -> dict:
    """Per-input reference ranges from the prepared FPA-FOD fires (same feature pipeline as training).

    Numeric inputs: the 0.5th-99.5th percentile. Categorical inputs: the levels that occur."""
    fires = pd.read_parquet(path)
    out: dict = {'numeric': {}, 'categorical': {}}
    for col in fires.columns:
        if col in CATEGORICAL:
            out['categorical'][col] = set(fires[col].dropna().astype(str))
        elif col.startswith(('LOG', 'PRIOR', 'DOY_', 'DISC_', 'LATITUDE', 'LONGITUDE', 'WEEKDAY')):
            values = pd.to_numeric(fires[col], errors='coerce').dropna()
            if len(values):
                lo, hi = values.quantile(list(DRIFT_QUANTILES))
                out['numeric'][col] = (float(lo), float(hi))
    return out


def drift(rows: list[dict], features: list[str], ranges: dict | None) -> dict:
    """Share of scored live fires with at least one model input outside the reference ranges, and per input."""
    if ranges is None:
        return {'available': False, 'reason': 'reference fires (app/data/fires.parquet) not found'}
    parsed = []
    for r in rows:
        try:
            parsed.append(json.loads(r['inputs']) if r.get('inputs') else None)
        except (TypeError, ValueError):
            parsed.append(None)
    inputs = [x for x in parsed if isinstance(x, dict)]
    if not inputs:
        return {'available': True, 'n': 0, 'share_outside': None, 'by_input': [],
                'reference': 'FPA-FOD 2019-2024 fires, middle 99% of each input'}
    frame = pd.DataFrame(inputs)
    outside = pd.DataFrame(index=frame.index)
    for col in features:
        if col not in frame:
            continue
        if col in ranges['categorical']:
            outside[col] = ~frame[col].astype(str).isin(ranges['categorical'][col])
        elif col in ranges['numeric']:
            lo, hi = ranges['numeric'][col]
            v = pd.to_numeric(frame[col], errors='coerce')
            outside[col] = v.notna() & ((v < lo) | (v > hi))
    any_out = outside.any(axis=1) if outside.shape[1] else pd.Series(False, index=frame.index)
    by_input = sorted(({'input': c, 'share': round(float(outside[c].mean()), 4), 'n': int(outside[c].sum())}
                       for c in outside.columns if outside[c].any()), key=lambda d: -d['share'])
    return {'available': True, 'n': len(frame), 'share_outside': round(float(any_out.mean()), 4),
            'by_input': by_input, 'reference': 'FPA-FOD 2019-2024 fires, middle 99% of each input'}


def _drift_ranges(store) -> dict | None:
    path = getattr(store, 'reference_path', None) or DATA / 'fires.parquet'
    return reference_ranges(str(path)) if Path(path).is_file() else None


# ---------------------------------------------------------------- summary
def test_metrics(store) -> dict:
    tm = (store.meta_model or {}).get('test_metrics') or {}
    if not tm:
        path = ROOT / 'results' / 'rq1_metrics.json'
        if path.is_file():
            allm = json.loads(path.read_text()).get('test_metrics', {})
            key = f"{store.meta_model.get('family')} | {store.meta_model.get('version')}"
            tm = allm.get(key, {})
    return {k: tm.get(k) for k in ('ROC-AUC', 'PR-AUC', 'Brier raw', 'Brier calibrated', 'precision', 'recall', 'F1')}


def summary(store, live) -> dict:
    """The /api/outcomes/summary payload. `live` is a LiveService or None when live mode is off."""
    from app.live import LARGE_ACRES, model_version_of
    meta = store.meta_model or {}
    model = {'version': model_version_of(store), 'family': meta.get('family'), 'source': meta.get('source'),
             'train_years': meta.get('train_years'), 'calibration_years': meta.get('calibration_years'),
             'threshold': store.threshold, 'features': list(store.features), 'target': f'{LARGE_ACRES}+ acres',
             'test_metrics': test_metrics(store)}
    if live is None:
        return {'model': model, 'live': False, 'resolved': resolved_metrics([], store.threshold), 'pending': 0,
                'tracked': 0, 'drift': {'available': False, 'reason': 'live mode is off'}, 'limits': LIMITS}
    rows = live.outcome_rows()
    pending = sum(r['resolved_ms'] is None for r in rows)
    return {'model': model, 'live': True, 'resolved': resolved_metrics(rows, store.threshold), 'pending': pending,
            'tracked': len(rows), 'drift': drift(rows, list(store.features), _drift_ranges(store)),
            'limits': LIMITS}


# ---------------------------------------------------------------- export
def labelled_frame(rows: list[dict], features: list[str]) -> pd.DataFrame:
    """Resolved fires as training rows: the model's exact stored inputs (training column names), then the label."""
    frame = resolved_frame(rows)
    if frame.empty:
        return pd.DataFrame(columns=[*features, *EXPORT_EXTRA])
    inputs = pd.DataFrame([json.loads(s) for s in frame['inputs']]).reindex(columns=features)
    out = pd.concat([inputs, frame[EXPORT_EXTRA].reset_index(drop=True)], axis=1)
    for col in CATEGORICAL:
        if col in out:
            out[col] = out[col].astype('string')
    return out[[*features, *EXPORT_EXTRA]]


def read_rows(db_path: Path) -> list[dict]:
    """Rows from a live.sqlite file, read-only (works while the server is writing to it)."""
    uri = Path(db_path).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db:
        db.row_factory = sqlite3.Row
        cols = {r[1] for r in db.execute('PRAGMA table_info(live_fires)')}
        if 'resolved_ms' not in cols:      # never opened by a version that resolves outcomes
            return []
        return [dict(r) for r in db.execute(
            'SELECT key, discovered_ms, p, inputs, model_version, final_acres, large, resolved_ms, resolved_reason '
            'FROM live_fires ORDER BY discovered_ms')]


def bundle_features(root: Path = ROOT) -> list[str]:
    from src.serving import load_bundle
    from src.station_set import read_marker, resolve_model_dir
    model_dir = resolve_model_dir(root, read_marker(root / 'app' / 'data'))
    return list(load_bundle(model_dir / 'rq1_final.joblib')['features'])


def export(db_path: Path, out: Path, features: list[str]) -> int:
    frame = labelled_frame(read_rows(db_path), features)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    return len(frame)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog='python -m app.outcomes', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    ex = sub.add_parser('export', help='write resolved live fires as labelled training rows')
    ex.add_argument('--out', type=Path, default=DEFAULT_EXPORT)
    ex.add_argument('--db', type=Path, default=DEFAULT_DB)
    args = ap.parse_args(argv)
    if not args.db.is_file():
        ap.error(f'{args.db} does not exist (run the server with live mode on first)')
    n = export(args.db, args.out, bundle_features())
    print(f'wrote {n} labelled live fires to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
