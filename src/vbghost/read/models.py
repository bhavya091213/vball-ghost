"""Grouped cross-fitted classifiers / regressors for the read targets.

Hyper-parameters are fixed a priori (strong regularisation for ~300-500 rows), so no
inner tuning loop is needed: every number reported is from folds whose videos the
model never saw. Folds are assigned once per video and shared by every model, target,
offset and feature set.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_FOLDS = 5
EPS = 1e-6
LOGIT_C = 0.3
RIDGE_ALPHA = 10.0
LGBM_KW = dict(n_estimators=150, learning_rate=0.03, num_leaves=4, max_depth=3,
               min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
               reg_lambda=2.0, verbose=-1, n_jobs=1, random_state=0)
MODELS = ("logit", "lgbm")


def video_folds(vids: pd.Series, n_folds: int = N_FOLDS) -> pd.Series:
    """Fold id per row; all rows of one video share a fold (GroupKFold on vid)."""
    fold = pd.Series(-1, index=vids.index, dtype=int)
    for f, (_, te) in enumerate(GroupKFold(n_folds).split(vids, groups=vids)):
        fold.iloc[te] = f
    return fold


def _classifier(kind: str):
    if kind == "logit":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             StandardScaler(), LogisticRegression(C=LOGIT_C, max_iter=3000))
    if kind == "lgbm":
        return LGBMClassifier(**LGBM_KW)
    raise ValueError(f"unknown model {kind!r}")


def _regressor(kind: str):
    if kind == "logit":  # linear member of the pair for continuous targets
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    if kind == "lgbm":
        return LGBMRegressor(**LGBM_KW)
    raise ValueError(f"unknown model {kind!r}")


def _usable_cols(X: pd.DataFrame, cols: list[str], train: np.ndarray) -> list[str]:
    return [c for c in cols if X.loc[train, c].notna().sum() >= 10
            and X.loc[train, c].nunique(dropna=True) > 1]


def _proba(model, Xte: np.ndarray, classes: tuple, fitted_classes) -> np.ndarray:
    p = np.full((len(Xte), len(classes)), EPS)
    raw = model.predict_proba(Xte)
    for j, c in enumerate(fitted_classes):
        p[:, classes.index(c)] = raw[:, j]
    return p / p.sum(1, keepdims=True)


def cv_classify(X: pd.DataFrame, y: pd.Series, classes: tuple, folds: pd.Series,
                cols: list[str], kind: str, families: dict | None = None,
                n_perm: int = 5, seed: int = 0) -> tuple[np.ndarray, np.ndarray | None, list]:
    """Held-out class probabilities for EVERY row of ``X`` (labelled rows: from the
    model of the fold that excluded their video; unlabelled rows: the same model).

    Optionally permutation importance: per-row increase of held-out log-loss when a
    feature family's columns are permuted jointly among a fold's labelled test rows.
    Returns (proba [n, K], importance [n, F] or None, family names).
    """
    rng = np.random.default_rng(seed)
    lab = y.notna().to_numpy()
    P = np.full((len(X), len(classes)), np.nan)
    fams = [f for f, fc in (families or {}).items() if set(fc) & set(cols)]
    imp = np.full((len(X), len(fams)), np.nan) if families else None
    for f in sorted(folds.unique()):
        te = (folds == f).to_numpy()
        tr = lab & ~te
        ytr = y[tr].astype(str).to_numpy()
        use = _usable_cols(X, cols, tr)
        if not use or len(set(ytr)) < 2:
            prior = np.array([(ytr == c).mean() for c in classes]) + EPS
            P[te] = prior / prior.sum()
            continue
        model = _classifier(kind)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X.loc[tr, use].to_numpy(float), ytr)
            Xte = X.loc[te, use].to_numpy(float)
            P[te] = _proba(model, Xte, classes, list(model.classes_))
            if imp is None:
                continue
            rows = np.flatnonzero(te & lab)
            yi = np.array([classes.index(v) for v in y.iloc[rows].astype(str)])
            Xl = X.iloc[rows][use].to_numpy(float)
            base = -np.log(P[rows, yi])
            for j, fam in enumerate(fams):
                idx = [use.index(c) for c in families[fam] if c in use]
                if not idx:
                    continue
                acc = np.zeros(len(rows))
                for _ in range(n_perm):
                    Xp = Xl.copy()
                    Xp[:, idx] = Xp[rng.permutation(len(rows))][:, idx]
                    pp = _proba(model, Xp, classes, list(model.classes_))
                    acc += -np.log(pp[np.arange(len(rows)), yi]) - base
                imp[rows, j] = acc / n_perm
    return P, imp, fams


def cv_regress(X: pd.DataFrame, y: pd.Series, folds: pd.Series, cols: list[str],
               kind: str) -> np.ndarray:
    """Held-out predictions (NaN for unlabelled rows); empty ``cols`` = training mean."""
    lab = y.notna().to_numpy()
    out = np.full(len(X), np.nan)
    for f in sorted(folds.unique()):
        te = (folds == f).to_numpy() & lab
        tr = lab & ~(folds == f).to_numpy()
        use = _usable_cols(X, cols, tr) if cols else []
        if not use:
            out[te] = y[tr].mean()
            continue
        model = _regressor(kind)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X.loc[tr, use].to_numpy(float), y[tr].to_numpy(float))
            out[te] = model.predict(X.loc[te, use].to_numpy(float))
    return out
