"""End-to-end read-model run: labels -> causal features per offset -> grouped CV ->
scores / importance / controls -> positioning rule. Outputs are written by the script."""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from vbghost.read import evaluate as ev
from vbghost.read.features import FAMILIES, FEATURE_SETS, OFFSETS, feature_matrix, post_speed_label
from vbghost.read.labels import CLASSES
from vbghost.read.models import MODELS, cv_classify, cv_regress

TARGETS = ("depth", "role", "linecross", "miss")
SMALL_SETS = ("prior", "zone", "context", "all", "diggers")
IMPORTANCE_FAMS = {k: v for k, v in FAMILIES.items() if k != "context"}
SHUFFLE_OFFSETS = (0, 2)
N_SHUFFLE = 3


def sets_for(target: str, k: int) -> list[str]:
    names = SMALL_SETS if target == "miss" else tuple(FEATURE_SETS)
    return [s for s in names if not (s == "ctx+ball" and k < 1)]


def _encode(y: pd.Series, classes: tuple) -> np.ndarray:
    return np.array([classes.index(v) for v in y.astype(str)])


def run_target_offset(target: str, k: int, X: pd.DataFrame, y: pd.Series, vids: pd.Series,
                      folds: pd.Series) -> dict:
    """All feature sets x models for one target at one offset (one worker task)."""
    classes = CLASSES[target]
    lab = y.notna().to_numpy()
    yi = _encode(y[lab], classes)
    boots = ev.boot_samples(vids[lab].to_numpy(), seed=k + 100)
    probs, scores, imps = {}, [], []
    for model in MODELS:
        for s in sets_for(target, k):
            fams = IMPORTANCE_FAMS if (s == "all" and target != "miss") else None
            P, imp, fam_names = cv_classify(X, y, classes, folds, FEATURE_SETS[s], model, fams)
            probs[(s, model)] = P
            if imp is not None:
                for j, f in enumerate(fam_names):
                    sc = ev.score_importance(imp[lab][:, [j]], boots)[0]
                    if np.isfinite(sc["mean"]):
                        imps.append(dict(target=target, k=k, model=model, family=f, **sc))
    for (s, model), P in probs.items():
        base = probs[("context", model)] if s not in ("context", "prior", "zone") else probs[("prior", model)]
        sc = ev.score_classes(P[lab], yi, boots, base[lab])
        sc["baseline"] = "context" if s not in ("context", "prior", "zone") else "prior"
        scores.append(dict(target=target, k=k, set=s, model=model, **sc))
    if k in SHUFFLE_OFFSETS and target != "miss":
        rng = np.random.default_rng(7 + k)
        for model in MODELS:
            accs, lls = [], []
            for _ in range(N_SHUFFLE):
                ys = y.copy()
                ys[lab] = rng.permutation(y[lab].to_numpy())
                P, _, _ = cv_classify(X, ys, classes, folds, FEATURE_SETS["all"], model)
                st = ev.score_classes(P[lab], _encode(ys[lab], classes), boots[:50])
                accs.append(st["acc"]); lls.append(st["logloss"])
            scores.append(dict(target=target, k=k, set="all_shuffled", model=model,
                               n=int(lab.sum()), acc=float(np.mean(accs)), logloss=float(np.mean(lls))))
    return {"scores": scores, "importance": imps, "probs": probs}


def run_regression(X: pd.DataFrame, y: pd.Series, vids: pd.Series, folds: pd.Series,
                   name: str, k: int, sets: list[str]) -> list[dict]:
    lab = y.notna().to_numpy()
    boots = ev.boot_samples(vids[lab].to_numpy(), seed=k + 300)
    out = []
    for model in MODELS:
        for s in sets:
            pred = cv_regress(X, y, folds, FEATURE_SETS[s], model)
            out.append(dict(target=name, k=k, set=s, model=model,
                            **ev.score_regression(pred[lab], y[lab].to_numpy(float), boots)))
    return out


def with_bh(imps: list[dict]) -> list[dict]:
    """BH across families x offsets, per target x model (absent families dropped)."""
    imps = [dict(s) for s in imps if np.isfinite(s.get("mean", np.nan))]
    for t in TARGETS:
        for m in MODELS:
            idx = [i for i, s in enumerate(imps) if s["target"] == t and s["model"] == m]
            for i, q in zip(idx, ev.bh([imps[i]["p"] for i in idx])):
                imps[i]["q"] = q
    return imps


def build_features(series: dict, u: pd.DataFrame, n_jobs: int) -> dict[int, pd.DataFrame]:
    mats = Parallel(n_jobs=n_jobs)(delayed(feature_matrix)(series, u, k) for k in OFFSETS)
    return dict(zip(OFFSETS, mats))


def run_all(u: pd.DataFrame, labels: pd.DataFrame, series: dict, folds: pd.Series,
            n_jobs: int = 6) -> dict:
    X = build_features(series, u, n_jobs)
    labels = labels.reindex(u.index).copy()
    labels["post_speed"] = [post_speed_label(series[(int(r.vid), int(r["clip"]))])
                            for _, r in u.iterrows()]
    vids = u.vid.astype(int)
    tasks = [(t, k) for t in TARGETS for k in OFFSETS]
    res = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(run_target_offset)(t, k, X[k], labels[t], vids, folds) for t, k in tasks)
    reg_tasks = [(X[k], labels.depth_d, "depth_d", k, ["prior", "context", "all", "diggers"])
                 for k in OFFSETS]
    reg_tasks += [(X[k], labels.post_speed, "post_speed", k, ["prior", "context", "ctx+set",
                                                               "ctx+pose", "all"])
                  for k in OFFSETS if k <= 0]
    reg = Parallel(n_jobs=n_jobs)(delayed(run_regression)(x, y, vids, folds, n, k, s)
                                  for x, y, n, k, s in reg_tasks)
    scores = [s for r in res for s in r["scores"]]
    imps = [s for r in res for s in r["importance"]]
    imps = with_bh(imps)
    probs = {(t, k): r["probs"] for (t, k), r in zip(tasks, res)}
    return {"X": X, "labels": labels, "scores": scores, "importance": imps,
            "regression": [s for r in reg for s in r], "probs": probs}


def predictions_frame(u: pd.DataFrame, labels: pd.DataFrame, probs: dict) -> pd.DataFrame:
    parts = []
    for (t, k), d in probs.items():
        for (s, m), P in d.items():
            df = pd.DataFrame(P, columns=[f"p_{c}" for c in CLASSES[t]])
            df.insert(0, "vid", u.vid.to_numpy().astype(int))
            df.insert(1, "clip", u["clip"].to_numpy().astype(int))
            df["target"], df["k"], df["set"], df["model"] = t, k, s, m
            df["y"] = labels[t].to_numpy()
            parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    return out.astype({"target": "category", "set": "category", "model": "category"})
