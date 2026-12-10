"""Figures for the read model (style shared with :mod:`vbghost.viz.style`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from vbghost.viz.style import ACCENT, FULL_W, LINE, NEUTRAL, NEUTRAL_LIGHT, apply_style, save

import matplotlib.pyplot as plt  # noqa: E402  (style sets the backend)

SET_STYLE = {
    "context": dict(color=NEUTRAL, lw=1.2, label="context (zone, hitter spot, block)"),
    "ctx+set": dict(color="#E9A23B", lw=1.0, label="+ set"),
    "ctx+pose": dict(color="#7C8FA6", lw=1.0, label="+ hitter kinematics"),
    "ctx+ball": dict(color="#5B8E7D", lw=1.0, label="+ ball after contact"),
    "all": dict(color=ACCENT, lw=1.8, label="all cues"),
    "diggers": dict(color=NEUTRAL, lw=1.0, ls="--", label="what the diggers did"),
}
TITLES = {"depth": "Depth: short / medium / deep", "role": "Who plays it: L/M/R/front",
          "linecross": "Line vs cross", "miss": "Unreturned balls: landing depth"}
PRIMARY_MODEL = "logit"


def accuracy_vs_time(scores: pd.DataFrame, out_dir: Path) -> list[Path]:
    apply_style()
    targets = [t for t in TITLES if t in set(scores.target)]
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 4.6), sharex=True)
    for ax, t in zip(axes.ravel(), targets):
        d = scores[(scores.target == t) & (scores.model == PRIMARY_MODEL)]
        pr = d[d.set == "prior"].sort_values("k")
        lo = [c[0] for c in pr.acc_ci]
        hi = [c[1] for c in pr.acc_ci]
        ax.fill_between(pr.k, lo, hi, color=NEUTRAL_LIGHT, alpha=0.45, lw=0, label="guess the commonest (95% CI)")
        for s, st in SET_STYLE.items():
            q = d[d.set == s].sort_values("k")
            if len(q):
                ax.plot(q.k, q.acc, marker="o", ms=2, **st)
        ax.axvline(0, color=LINE, lw=0.6, ls=":")
        ax.set_title(f"{TITLES[t]} (n={int(pr.n.iloc[0])})")
    for ax in axes[1]:
        ax.set_xlabel("frames relative to contact (25 fps; 0 = hand on ball)")
    for ax in axes[:, 0]:
        ax.set_ylabel("held-out accuracy")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=4)
    return save(fig, out_dir, "read_accuracy_vs_time")


def feature_importance(imp: pd.DataFrame, out_dir: Path) -> list[Path]:
    apply_style()
    d = imp[imp.model == PRIMARY_MODEL]
    targets = [t for t in TITLES if t in set(d.target)]
    fams = sorted(d.family.unique())
    fig, axes = plt.subplots(1, len(targets), figsize=(FULL_W, 2.0), sharey=True)
    for ax, t in zip(np.atleast_1d(axes), targets):
        q = d[d.target == t]
        ks = sorted(q.k.unique())
        M = np.full((len(fams), len(ks)), np.nan)
        for _, r in q.iterrows():
            M[fams.index(r.family), ks.index(r.k)] = r["mean"]
        vmax = max(np.nanmax(np.abs(M)), 1e-3)
        ax.imshow(M, aspect="auto", cmap="RdGy_r", vmin=-vmax, vmax=vmax)
        for _, r in q[q.q < 0.05].iterrows():
            ax.text(ks.index(r.k), fams.index(r.family), "*", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(ks)), [str(k) for k in ks], fontsize=5.5)
        ax.set_yticks(range(len(fams)), fams)
        ax.set_title(TITLES[t], fontsize=7)
        ax.set_xlabel("frames vs contact")
    fig.suptitle("Held-out log-loss increase when a cue family is shuffled (red = useful; * BH q<0.05)",
                 fontsize=7.5)
    fig.tight_layout()
    return save(fig, out_dir, "read_feature_importance")


def confusion(pred: pd.DataFrame, out_dir: Path, offsets=(0, 2)) -> list[Path]:
    apply_style()
    targets = ["depth", "role", "linecross"]
    fig, axes = plt.subplots(len(offsets), len(targets), figsize=(FULL_W, 4.2))
    for i, k in enumerate(offsets):
        for j, t in enumerate(targets):
            ax = axes[i, j]
            d = pred[(pred.target == t) & (pred.k == k) & (pred.set == "all")
                     & (pred.model == PRIMARY_MODEL) & pred.y.notna()]
            cols = [c for c in d.columns if c.startswith("p_") and d[c].notna().all()]
            cls = [c[2:] for c in cols]
            yhat = np.array(cls)[d[cols].to_numpy().argmax(1)]
            M = pd.crosstab(pd.Categorical(d.y, cls), pd.Categorical(yhat, cls), dropna=False).to_numpy()
            R = M / np.maximum(M.sum(1, keepdims=True), 1)
            ax.imshow(R, cmap="Greys", vmin=0, vmax=1)
            for a in range(len(cls)):
                for b in range(len(cls)):
                    ax.text(b, a, str(M[a, b]), ha="center", va="center", fontsize=6,
                            color="white" if R[a, b] > 0.5 else NEUTRAL)
            ax.set_xticks(range(len(cls)), cls, fontsize=6)
            ax.set_yticks(range(len(cls)), cls, fontsize=6)
            ax.set_title(f"{TITLES[t]}, k={k:+d}", fontsize=7)
            if j == 0:
                ax.set_ylabel("actual")
            if i == len(offsets) - 1:
                ax.set_xlabel("predicted (all cues)")
    fig.tight_layout()
    return save(fig, out_dir, "read_confusion")
