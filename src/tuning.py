"""Hyperparameter search for RQ1 (optimisation phase).

Search runs on expanding, time-ordered folds inside the training years only (validation and test years are never
touched), so the tuning itself cannot leak temporal trends. Studies are stored in SQLite so a re-run resumes and a
finished study is simply reloaded.
"""
from collections.abc import Callable, Sequence
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from src.modeling import undersample

EXPANDING_FOLDS = ((2010, 2012), (2012, 2014), (2014, 2016))   # (last train year, last validation year)
NEG_PER_POS_CHOICES = (5, 10, 20, 40)
MAX_TREES = 4000
EARLY_STOP = 100


def time_folds(years: np.ndarray, folds: Sequence[tuple[int, int]]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Row indices of (train, validation) for each fold: train <= train_end < validation <= val_end."""
    years = np.asarray(years)
    return [(np.flatnonzero(years <= train_end), np.flatnonzero((years > train_end) & (years <= val_end)))
            for train_end, val_end in folds]


def numeric_matrix(frame: pd.DataFrame, feats: list[str], categorical: Sequence[str]) -> pd.DataFrame:
    """Copy of `frame[feats]` with categories as integer codes and a missing discovery hour as -1 (for sklearn)."""
    out = frame[feats].copy()
    for c in set(feats) & set(categorical):
        out[c] = out[c].cat.codes
    if 'DISC_HOUR' in out:
        out['DISC_HOUR'] = out['DISC_HOUR'].fillna(-1)
    return out.fillna(-1)


def lgbm_space(trial: optuna.Trial) -> dict:
    return {'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.2, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 15, 255, log=True),
            'min_child_samples': trial.suggest_int('min_child_samples', 20, 1000, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 30.0, log=True),
            'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 1.0),
            'cat_smooth': trial.suggest_float('cat_smooth', 1.0, 100.0, log=True)}


def xgb_space(trial: optuna.Trial) -> dict:
    return {'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.2, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'min_child_weight': trial.suggest_float('min_child_weight', 1.0, 100.0, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 30.0, log=True),
            'gamma': trial.suggest_float('gamma', 0.0, 5.0)}


def rf_space(trial: optuna.Trial) -> dict:
    return {'max_features': trial.suggest_float('max_features', 0.1, 0.7),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 5, 200, log=True),
            'max_depth': trial.suggest_categorical('max_depth', [12, 20, 30, None])}


SPACES = {'LightGBM': lgbm_space, 'XGBoost': xgb_space, 'random forest': rf_space}


def build_model(family: str, params: dict, seed: int, n_estimators: int | None = None):
    """Unfitted model of `family` with tuned `params`. Boosters use early stopping unless n_estimators is given."""
    p = {k: v for k, v in params.items() if k != 'neg_per_pos'}
    if family == 'LightGBM':
        return lgb.LGBMClassifier(n_estimators=n_estimators or MAX_TREES, subsample_freq=1, verbose=-1,
                                  random_state=seed, n_jobs=-1, **p)
    if family == 'XGBoost':
        return xgb.XGBClassifier(n_estimators=n_estimators or MAX_TREES, tree_method='hist', enable_categorical=True,
                                 eval_metric='aucpr', early_stopping_rounds=None if n_estimators else EARLY_STOP,
                                 n_jobs=-1, random_state=seed, **p)
    if family == 'random forest':
        return RandomForestClassifier(n_estimators=n_estimators or 200, n_jobs=-1, random_state=seed, **p)
    raise ValueError(f'unknown family {family!r}')


def fit_with_early_stopping(model, family: str, X_tr: pd.DataFrame, y_tr: pd.Series, X_va: pd.DataFrame,
                            y_va: pd.Series):
    """Fit a boosted model with early stopping on (X_va, y_va); random forests are fitted directly."""
    if family == 'LightGBM':
        return model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric='average_precision',
                         callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    if family == 'XGBoost':
        return model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model.fit(X_tr, y_tr)


def best_iteration(model, family: str) -> int | None:
    if family == 'LightGBM':
        return int(model.best_iteration_)
    if family == 'XGBoost':
        return int(model.best_iteration) + 1
    return None


def make_objective(family: str, frame: pd.DataFrame, feats: list[str], target: str, categorical: Sequence[str],
                   folds: Sequence[tuple[np.ndarray, np.ndarray]], seed: int,
                   neg_per_pos_choices: Sequence[int] = NEG_PER_POS_CHOICES) -> Callable[[optuna.Trial], float]:
    """Mean validation PR-AUC over the time folds; the undersampling ratio is tuned together with the model."""
    space = SPACES[family]

    def as_matrix(d: pd.DataFrame) -> pd.DataFrame:
        return numeric_matrix(d, feats, categorical) if family == 'random forest' else d[feats]

    def objective(trial: optuna.Trial) -> float:
        params = space(trial)
        neg_per_pos = trial.suggest_categorical('neg_per_pos', list(neg_per_pos_choices))
        scores, iters = [], []
        for step, (tr_idx, va_idx) in enumerate(folds):
            tr = undersample(frame.iloc[tr_idx], target, neg_per_pos, seed)
            va = frame.iloc[va_idx]
            model = fit_with_early_stopping(build_model(family, params, seed), family, as_matrix(tr), tr[target],
                                            as_matrix(va), va[target])
            scores.append(average_precision_score(va[target], model.predict_proba(as_matrix(va))[:, 1]))
            iters.append(best_iteration(model, family))
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr('fold_pr_auc', scores)
        trial.set_user_attr('best_iterations', iters)
        return float(np.mean(scores))

    return objective


def run_study(name: str, objective: Callable[[optuna.Trial], float], n_trials: int, storage_path: Path,
              seed: int) -> optuna.Study:
    """Create or resume a maximising TPE study and run only the trials still missing to reach `n_trials`."""
    storage_path = Path(storage_path)
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(study_name=name, storage=f'sqlite:///{storage_path.as_posix()}', load_if_exists=True,
                                direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    done = sum(t.state in finished for t in study.trials)
    if done < n_trials:
        study.optimize(objective, n_trials=n_trials - done, gc_after_trial=True)
    return study
