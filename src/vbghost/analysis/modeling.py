"""Model helpers: ridge pipelines, out-of-fold predictions, held-out permutation importance."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from vbghost.analysis.stats import group_folds

ALPHAS = np.logspace(-2, 3, 12)


def ridge() -> Pipeline:
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=ALPHAS))


def gbm(monotone: list[int] | None = None, classifier: bool = False) -> object:
    """Small, heavily regularised LightGBM so it cannot memorise ~1000 rows."""
    import lightgbm as lgb  # lazy: slow import, only needed for the robustness checks

    kw = dict(n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=30,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
              verbose=-1, random_state=0)
    if monotone is not None:
        kw["monotone_constraints"] = monotone
    return lgb.LGBMClassifier(**kw) if classifier else lgb.LGBMRegressor(**kw)


Loss = Callable[[np.ndarray, np.ndarray], np.ndarray]


def sq_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (y - p) ** 2


def log_loss_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _predict(model: object, X: pd.DataFrame, classifier: bool) -> np.ndarray:
    return model.predict_proba(X)[:, 1] if classifier else model.predict(X)


def oof_with_permutation(make: Callable[[], object], X: pd.DataFrame, y: np.ndarray,
                         groups: np.ndarray, blocks: dict[str, list[str]],
                         loss: Loss = sq_loss, classifier: bool = False, n_rep: int = 5,
                         seed: int = 0) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Out-of-fold predictions plus per-row held-out loss increase when each block of
    columns is permuted (jointly, same row shuffle) inside the test fold.

    Returns (oof_pred, {block: per-row mean loss increase}).
    """
    rng = np.random.default_rng(seed)
    oof = np.full(len(y), np.nan)
    delta = {b: np.full(len(y), np.nan) for b in blocks}
    for tr, te in group_folds(groups):
        model = make()
        model.fit(X.iloc[tr], y[tr])
        base = _predict(model, X.iloc[te], classifier)
        oof[te] = base
        base_loss = loss(y[te], base)
        for b, cols in blocks.items():
            acc = np.zeros(len(te))
            for _ in range(n_rep):
                Xp = X.iloc[te].copy()
                perm = rng.permutation(len(te))
                Xp[cols] = Xp[cols].to_numpy()[perm]
                acc += loss(y[te], _predict(model, Xp, classifier)) - base_loss
            delta[b][te] = acc / n_rep
    return oof, delta


def oof_predict(make: Callable[[], object], X: pd.DataFrame, y: np.ndarray,
                groups: np.ndarray, classifier: bool = False) -> np.ndarray:
    oof, _ = oof_with_permutation(make, X, y, groups, {}, classifier=classifier)
    return oof


def tree_shap_mean_abs(X: pd.DataFrame, y: np.ndarray, monotone: list[int] | None = None,
                       classifier: bool = False) -> dict[str, float]:
    """Secondary view only: mean |TreeSHAP| (LightGBM pred_contrib) on the full data."""
    model = gbm(monotone, classifier)
    model.fit(X, y)
    contrib = model.booster_.predict(X.to_numpy(float), pred_contrib=True)[:, :-1]
    return {c: round(float(v), 5) for c, v in zip(X.columns, np.abs(contrib).mean(0))}


def standardized_ridge_coefs(X: pd.DataFrame, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Coefficients per 1 natural unit of each column from a lightly penalised ridge."""
    from sklearn.linear_model import Ridge

    Xi = X.fillna(X.median())
    sd = Xi.std(ddof=0).replace(0, np.nan).to_numpy()
    Z = (Xi - Xi.mean()).to_numpy() / sd
    coef = Ridge(alpha=alpha).fit(np.nan_to_num(Z), y).coef_
    return coef / sd
