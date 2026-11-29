"""Save and load frozen model bundles (model + calibrator + threshold + feature schema) for the final demo."""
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
                calibrator=None, metadata: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'model': model, 'features': list(features), 'categories': categories, 'threshold': float(threshold),
                 'calibrator': calibrator, 'metadata': metadata or {}}, path)
    return path


def load_bundle(path: Path) -> dict:
    return joblib.load(Path(path))


def predict_bundle(bundle: dict, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated probability of a large fire and the 0/1 decision at the frozen threshold."""
    X = align_categories(frame, bundle['categories'])[bundle['features']]
    prob = bundle['model'].predict_proba(X)[:, 1]
    if bundle['calibrator'] is not None:
        prob = bundle['calibrator'].predict(prob)
    return prob, (prob >= bundle['threshold']).astype(int)
