"""Save and load frozen model bundles (model + calibrator + threshold + feature schema) for the final demo.

A bundle may also carry an optional ``ensemble``: a list of ``{'model', 'calibrator'}`` members trained on bootstrap
resamples of the training data. It only feeds `predict_interval`; `predict_bundle` ignores it, so bundles with and
without it predict identically.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def align_categories(frame: pd.DataFrame, categories: dict[str, list]) -> pd.DataFrame:
    """Copy of `frame` whose categorical columns use exactly the training levels (unseen levels become NaN)."""
    out = frame.copy()
    for col, levels in categories.items():
        out[col] = pd.Categorical(out[col].astype(object), categories=levels)
    return out


def save_bundle(path: Path, *, model, features: list[str], categories: dict[str, list], threshold: float,
                calibrator=None, metadata: dict | None = None, ensemble: list[dict] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {'model': model, 'features': list(features), 'categories': categories, 'threshold': float(threshold),
              'calibrator': calibrator, 'metadata': metadata or {}}
    if ensemble:
        bundle['ensemble'] = [{'model': m['model'], 'calibrator': m.get('calibrator')} for m in ensemble]
    joblib.dump(bundle, path)
    return path


def load_bundle(path: Path) -> dict:
    return joblib.load(Path(path))


def _calibrated(model, calibrator, X: pd.DataFrame) -> np.ndarray:
    prob = model.predict_proba(X)[:, 1]
    return calibrator.predict(prob) if calibrator is not None else prob


def predict_bundle(bundle: dict, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated probability of a large fire and the 0/1 decision at the frozen threshold."""
    X = align_categories(frame, bundle['categories'])[bundle['features']]
    prob = _calibrated(bundle['model'], bundle['calibrator'], X)
    return prob, (prob >= bundle['threshold']).astype(int)


INTERVAL_PERCENTILES = (10, 90)


def predict_interval(bundle: dict, frame: pd.DataFrame,
                     percentiles: tuple[float, float] = INTERVAL_PERCENTILES) -> tuple[np.ndarray, np.ndarray,
                                                                                         np.ndarray]:
    """(p, p_low, p_high): the bundle's calibrated probability and the ensemble's 10th / 90th percentile around it.

    The band is widened to always contain p. A bundle without an ensemble returns (p, p, p).
    """
    X = align_categories(frame, bundle['categories'])[bundle['features']]
    prob = _calibrated(bundle['model'], bundle['calibrator'], X)
    members = bundle.get('ensemble') or []
    if not members:
        return prob, prob.copy(), prob.copy()
    stack = np.vstack([_calibrated(m['model'], m.get('calibrator'), X) for m in members])
    low, high = np.percentile(stack, percentiles, axis=0)
    return prob, np.minimum(low, prob), np.maximum(high, prob)
