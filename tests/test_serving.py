"""Unit tests for src/serving.py: a saved model bundle must predict exactly as the in-memory model."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.serving import align_categories, load_bundle, predict_bundle, save_bundle


def test_align_categories_uses_training_levels_and_unknowns_become_nan():
    frame = pd.DataFrame({'STATE': ['CA', 'ZZ', 'NV'], 'X': [1, 2, 3]})
    out = align_categories(frame, {'STATE': ['CA', 'NV', 'OR']})
    assert list(out['STATE'].cat.categories) == ['CA', 'NV', 'OR']
    assert out['STATE'].isna().tolist() == [False, True, False]
    assert frame['STATE'].dtype == object                  # input not mutated


def test_bundle_round_trip_reproduces_probabilities_and_labels(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({'a': rng.normal(size=300), 'b': rng.normal(size=300)})
    y = (X['a'] + 0.5 * rng.normal(size=300) > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    raw = model.predict_proba(X)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds='clip').fit(raw, y)
    path = tmp_path / 'm.joblib'
    save_bundle(path, model=model, features=['a', 'b'], categories={}, threshold=0.4, calibrator=calibrator,
                metadata={'note': 'toy'})
    bundle = load_bundle(path)
    prob, label = predict_bundle(bundle, X)
    np.testing.assert_allclose(prob, calibrator.predict(raw))
    assert (label == (prob >= 0.4)).all()
    assert bundle['metadata']['note'] == 'toy'
