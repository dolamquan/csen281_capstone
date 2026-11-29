"""Unit tests for src/tuning.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tuning import numeric_matrix, run_study, time_folds


def test_time_folds_train_strictly_before_validation_and_expanding():
    years = np.repeat(np.arange(2005, 2017), 10)
    spec = ((2010, 2012), (2012, 2014), (2014, 2016))
    folds = time_folds(years, spec)
    assert len(folds) == 3
    prev_train = 0
    for (train_end, val_end), (tr, va) in zip(spec, folds):
        assert years[tr].max() == train_end
        assert years[va].min() == train_end + 1 and years[va].max() == val_end
        assert not set(tr) & set(va)
        assert len(tr) > prev_train
        prev_train = len(tr)


def test_numeric_matrix_codes_categories_and_fills_missing_hour():
    frame = pd.DataFrame({'STATE': pd.Categorical(['CA', 'NV', 'CA'], categories=['CA', 'NV', 'OR']),
                          'DISC_HOUR': [3.0, np.nan, 12.0], 'X': [1.0, 2.0, 3.0]})
    out = numeric_matrix(frame, ['STATE', 'DISC_HOUR', 'X'], categorical=['STATE'])
    assert out['STATE'].tolist() == [0, 1, 0]
    assert out['DISC_HOUR'].tolist() == [3.0, -1.0, 12.0]
    assert frame['DISC_HOUR'].isna().sum() == 1          # input not mutated


def test_run_study_resumes_to_the_requested_number_of_trials(tmp_path):
    storage = tmp_path / 'studies.db'
    calls = []

    def objective(trial):
        x = trial.suggest_float('x', -1, 1)
        calls.append(x)
        return -x * x

    first = run_study('toy', objective, n_trials=4, storage_path=storage, seed=0)
    assert len(first.trials) == 4
    second = run_study('toy', objective, n_trials=6, storage_path=storage, seed=0)
    assert len(second.trials) == 6
    assert len(calls) == 6                                # only the 2 missing trials ran
