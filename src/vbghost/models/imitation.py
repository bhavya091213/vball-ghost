"""Imitation ("league-average") ghost: predict the three digger positions from context.

Candidates (picked by grouped-CV mean error in metres): role means (baseline), ridge,
small LightGBM, small MLP. Features are the same pre-contact context as the arrival
model, so the imitation ghost is "where defenders usually stand against this attack".
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor

from vbghost.models.features import DIGGERS, digger_positions, fit_preprocessor

CANDIDATES = ("role_mean", "ridge", "lgbm", "mlp")


class _RoleMean:
    def fit(self, x: np.ndarray, y: np.ndarray) -> "_RoleMean":
        self.mu = y.mean(axis=0)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.tile(self.mu, (len(x), 1))


def _make(name: str, seed: int):  # noqa: ANN202
    if name == "role_mean":
        return _RoleMean()
    if name == "ridge":
        return RidgeCV(alphas=np.logspace(-1, 3, 13))
    if name == "lgbm":
        from lightgbm import LGBMRegressor

        return MultiOutputRegressor(LGBMRegressor(
            n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=25,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
            random_state=seed, n_jobs=1, verbose=-1))
    if name == "mlp":
        return MLPRegressor(hidden_layer_sizes=(16,), alpha=1.0, early_stopping=True,
                            validation_fraction=0.2, max_iter=2000, random_state=seed)
    raise ValueError(f"unknown imitation model {name!r}")


def targets(df: pd.DataFrame) -> np.ndarray:
    return digger_positions(df).reshape(len(df), 6)


class ImitationModel:
    def __init__(self, name: str, seed: int = 0) -> None:
        self.name, self.seed = name, seed

    def fit(self, df: pd.DataFrame) -> "ImitationModel":
        self.pre = fit_preprocessor(df)
        y = targets(df)
        self.y_mean = y.mean(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = _make(self.name, self.seed).fit(self.pre.transform(df), y - self.y_mean)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """[N,3,2] predicted (d, w) for digL/M/R, clipped to the defending half."""
        pred = self.model.predict(self.pre.transform(df)) + self.y_mean
        return np.clip(pred.reshape(len(df), 3, 2), 0.0, 9.0)


def role_errors(pred: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    err = np.hypot(*(pred - actual).swapaxes(0, -1)).T  # [N,3]
    return {f"dig{k}": float(np.nanmean(err[:, i])) for i, k in enumerate(DIGGERS)} | {
        "mean": float(np.nanmean(err))}


def cross_fit(df: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]], seed: int,
              candidates: tuple[str, ...] = CANDIDATES,
              log: Callable[[str], None] = lambda s: None) -> dict:
    """Out-of-fold predictions for every candidate; picks the best by mean error.

    Returns {"oof": {name: [N,3,2]}, "errors": {name: {...}}, "best": name}.
    Rows with any missing digger are never trained on and get NaN predictions.
    """
    actual = digger_positions(df)
    ok = ~np.isnan(actual).any(axis=(1, 2))
    oof = {c: np.full((len(df), 3, 2), np.nan) for c in candidates}
    for tr, te in folds:
        tr_ok = tr[ok[tr]]
        for c in candidates:
            m = ImitationModel(c, seed).fit(df.iloc[tr_ok])
            oof[c][te] = m.predict(df.iloc[te])
    errors = {c: role_errors(oof[c][ok], actual[ok]) for c in candidates}
    best = min(candidates, key=lambda c: errors[c]["mean"])
    log(f"imitation CV error (m): " + ", ".join(f"{c}={errors[c]['mean']:.2f}" for c in candidates))
    return {"oof": oof, "errors": errors, "best": best}
