"""Tests for src/registry.py (temporary registry files only)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import registry
from src.serving import save_bundle


def toy_bundle(path: Path) -> Path:
    X = pd.DataFrame({'a': np.arange(20.0)})
    model = LogisticRegression().fit(X, (X['a'] > 9).astype(int))
    return save_bundle(path, model=model, features=['a'], categories={}, threshold=0.5, metadata={'note': 'toy'})


def test_feature_tag_and_version_parsing():
    assert registry.feature_tag('base') == 'base'
    assert registry.feature_tag('base,weather,travel') == 'weather.travel'
    assert registry.parse_version('rq1-2.1.0+weather') == (2, 1, 0, 'weather')
    assert registry.parse_version('rq1-1.0.0') == (1, 0, 0, None)
    with pytest.raises(ValueError):
        registry.parse_version('v2')


def test_next_version_bumps_minor_within_retrain_major():
    assert registry.next_version(['rq1-1.0.0'], 'base,weather') == 'rq1-2.0.0+weather'
    assert registry.next_version(['rq1-1.0.0', 'rq1-2.0.0+weather'], 'base') == 'rq1-2.1.0+base'


def test_register_list_activate_and_load(tmp_path):
    reg = tmp_path / 'models' / 'registry.json'
    b1 = toy_bundle(tmp_path / 'models' / 'a.joblib')
    b2 = toy_bundle(tmp_path / 'models_v2' / 'b.joblib')
    v1 = registry.register(b1, 'base', {'PR-AUC': 0.2, 'note': 'x'}, '1992-2016', 'h1', registry_path=reg,
                           root=tmp_path, version='rq1-1.0.0')
    v2 = registry.register(b2, 'base,weather', {'PR-AUC': 0.21}, '1992-2016', 'h2', registry_path=reg, root=tmp_path)
    assert (v1, v2) == ('rq1-1.0.0', 'rq1-2.0.0+weather')
    models = registry.list_models(reg)
    assert [m['path'] for m in models] == ['models/a.joblib', 'models_v2/b.joblib']   # relative, portable
    assert models[0]['metrics'] == {'PR-AUC': 0.2}                                     # non-numeric dropped
    assert registry.active(reg) is None                                                # registering never activates
    registry.set_active(v2, reg)
    bundle, entry = registry.load_active(tmp_path, reg)
    assert entry['version'] == v2 and bundle['metadata']['registry_version'] == v2
    assert bundle['metadata']['note'] == 'toy'
    with pytest.raises(KeyError):
        registry.set_active('rq1-9.9.9', reg)
    with pytest.raises(ValueError):
        registry.register(b1, 'base', {}, '', '', registry_path=reg, root=tmp_path, version=v1)


def test_register_requires_an_existing_bundle(tmp_path):
    with pytest.raises(FileNotFoundError):
        registry.register(tmp_path / 'missing.joblib', 'base', {}, '', '', registry_path=tmp_path / 'r.json',
                          root=tmp_path)


def test_load_active_falls_back_to_the_legacy_model(tmp_path):
    toy_bundle(tmp_path / 'models' / 'rq1_final.joblib')
    bundle, entry = registry.load_active(tmp_path, tmp_path / 'models' / 'registry.json')
    assert entry['version'] == 'rq1-1.0.0' and bundle['metadata']['feature_set'] == 'base'


def test_repository_registry_has_the_notebook_model_active():
    root = Path(__file__).resolve().parents[1]
    path = root / 'models' / 'registry.json'
    if not path.is_file():
        pytest.skip('models/registry.json not created yet (python -m src.registry bootstrap)')
    entry = registry.active(path)
    assert entry is not None
    assert any(m['version'] == 'rq1-1.0.0' and m['path'] == 'models/rq1_final.joblib'
               for m in registry.list_models(path))
