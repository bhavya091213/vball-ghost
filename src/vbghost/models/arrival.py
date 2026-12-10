"""Conditional density of the arrival point p(arr_d, arr_w | pre-contact context).

Models share one interface: ``fit(df)`` -> self, ``log_density(df, pts)``, ``mean(df)``,
``sample(df, n, seed)``. Densities are in m^-2 on the canonical (d, w) plane, over balls
that got past the block (blocked rows are excluded upstream, see ``features.arrival_rows``).

* ``KDEArrival`` - unconditional (``by_zone=False``) or attack-zone-binned weighted
  Gaussian KDE: the honest baseline.
* ``MDNArrival`` - a small mixture density network (K full-covariance Gaussians,
  0 or 1 hidden layer), weight decay, early stopping on a grouped inner split and a
  variance floor. With ~1k noisy rows, few parameters matter more than depth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.mixture import GaussianMixture
import torch
from torch import nn

from vbghost.models.features import (
    Preprocessor, attack_zone, fit_preprocessor, quality_weights, split_groups_in_half,
)

MIN_ZONE_ROWS = 30


class _MDNNet(nn.Module):
    """Context body -> (gating logit, mean offset) per component; global covariances."""

    def __init__(self, body: nn.Module, means: np.ndarray, raw_sig: np.ndarray, raw_rho: np.ndarray) -> None:
        super().__init__()
        self.body = body
        self.mu0 = nn.Parameter(torch.tensor(means, dtype=torch.float32))
        self.raw_sig = nn.Parameter(torch.tensor(raw_sig, dtype=torch.float32))
        self.raw_rho = nn.Parameter(torch.tensor(raw_rho, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)

LOG2PI = np.log(2 * np.pi)


def _targets(df: pd.DataFrame) -> np.ndarray:
    return df[["arr_d", "arr_w"]].to_numpy(dtype=float)


class KDEArrival:
    """Weighted Gaussian KDE (Scott bandwidth), optionally one per attack zone."""

    def __init__(self, by_zone: bool = True) -> None:
        self.by_zone = by_zone
        self.kdes: dict[str, gaussian_kde] = {}

    def fit(self, df: pd.DataFrame) -> "KDEArrival":
        y, wts = _targets(df), quality_weights(df)
        self.kdes = {"all": gaussian_kde(y.T, weights=wts)}
        if self.by_zone:
            zones = attack_zone(df)
            for z in np.unique(zones):
                m = zones == z
                if m.sum() >= MIN_ZONE_ROWS:
                    self.kdes[str(z)] = gaussian_kde(y[m].T, weights=wts[m])
        return self

    def _kde_for(self, zones: np.ndarray) -> list[gaussian_kde]:
        return [self.kdes.get(str(z), self.kdes["all"]) if self.by_zone else self.kdes["all"] for z in zones]

    def log_density(self, df: pd.DataFrame, pts: np.ndarray) -> np.ndarray:
        kdes = self._kde_for(attack_zone(df))
        return np.array([k.logpdf(p[:, None])[0] for k, p in zip(kdes, pts)])

    def mean(self, df: pd.DataFrame) -> np.ndarray:
        def kmean(k: gaussian_kde) -> np.ndarray:
            return (k.dataset * k.weights).sum(axis=1)
        return np.array([kmean(k) for k in self._kde_for(attack_zone(df))])

    def sample(self, df: pd.DataFrame, n: int, seed: int) -> np.ndarray:
        kdes = self._kde_for(attack_zone(df))
        return np.stack([k.resample(n, seed=seed + i).T for i, k in enumerate(kdes)])


@dataclass(frozen=True)
class MDNConfig:
    n_comp: int = 6
    hidden: int = 16  # 0 = linear gating / linear means
    weight_decay: float = 0.1
    lr: float = 2e-3
    max_epochs: int = 600
    patience: int = 80
    min_sigma_m: float = 0.4
    seed: int = 0


class MDNArrival:
    """Mixture density network trained with full-batch Adam on CPU (torch)."""

    def __init__(self, cfg: MDNConfig = MDNConfig()) -> None:
        self.cfg = cfg
        self.pre: Preprocessor | None = None
        self.net = None
        self.y_mean = np.zeros(2)
        self.y_std = np.ones(2)
        self.best_epoch = 0

    # ---------------------------------------------------------------- network
    def _build(self, n_in: int):  # noqa: ANN202 - torch module

        torch.manual_seed(self.cfg.seed)
        k, h = self.cfg.n_comp, self.cfg.hidden
        n_out = k * 3  # gating logit + mean (2); covariances are input-independent
        body = nn.Sequential(nn.Linear(n_in, h), nn.Tanh(), nn.Linear(h, n_out)) if h > 0 else nn.Linear(n_in, n_out)
        logw, means, sds, rhos = self._init
        floor = self.cfg.min_sigma_m / self.y_std.min()
        last = body[-1] if h > 0 else body
        with torch.no_grad():  # start exactly at the marginal GMM; context terms start at 0
            last.weight.zero_()
            last.bias.copy_(torch.tensor(np.column_stack([logw, np.zeros((k, 2))]).ravel(), dtype=torch.float32))
        raw_sig = np.log(np.expm1(np.maximum(sds - floor, 1e-3))) - 0.5
        raw_rho = np.arctanh(np.clip(rhos / 0.9, -0.99, 0.99))

        return _MDNNet(body, means, raw_sig, raw_rho)

    def _params_t(self, net, x):  # noqa: ANN001, ANN202

        k = self.cfg.n_comp
        out = net(x).reshape(-1, k, 3)
        floor = float(self.cfg.min_sigma_m / self.y_std.min())
        logit = torch.log_softmax(out[..., 0], dim=-1)
        mu = out[..., 1:3] + net.mu0
        sig = (floor + torch.nn.functional.softplus(net.raw_sig + 0.5)).expand(out.shape[0], k, 2)
        rho = (0.9 * torch.tanh(net.raw_rho)).expand(out.shape[0], k)
        return logit, mu, sig, rho

    @staticmethod
    def _loglik_t(logpi, mu, sig, rho, y):  # noqa: ANN001, ANN205

        z = (y[:, None, :] - mu) / sig
        one_m = 1 - rho**2
        quad = (z[..., 0] ** 2 - 2 * rho * z[..., 0] * z[..., 1] + z[..., 1] ** 2) / one_m
        comp = -LOG2PI - torch.log(sig).sum(-1) - 0.5 * torch.log(one_m) - 0.5 * quad
        return torch.logsumexp(logpi + comp, dim=-1)

    def _train(self, x: np.ndarray, y: np.ndarray, w: np.ndarray, epochs: int,
               x_val: np.ndarray | None = None, y_val: np.ndarray | None = None,
               w_val: np.ndarray | None = None):  # noqa: ANN202

        net = self._build(x.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        xt, yt = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        wt = torch.tensor(w / w.sum(), dtype=torch.float32)
        best, best_ep, best_state = np.inf, epochs, None
        if x_val is not None:
            xv, yv = torch.tensor(x_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32)
            wv = torch.tensor(w_val / w_val.sum(), dtype=torch.float32)
        for ep in range(epochs):
            opt.zero_grad()
            loss = -(wt * self._loglik_t(*self._params_t(net, xt), yt)).sum()
            loss.backward()
            opt.step()
            if x_val is not None:
                with torch.no_grad():
                    vl = float(-(wv * self._loglik_t(*self._params_t(net, xv), yv)).sum())
                if vl < best - 1e-4:
                    best, best_ep = vl, ep + 1
                    best_state = {k_: v.clone() for k_, v in net.state_dict().items()}
                elif ep + 1 - best_ep >= self.cfg.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        return net, best_ep

    def fit(self, df: pd.DataFrame) -> "MDNArrival":

        torch.set_num_threads(1)  # tiny full-batch nets: threading only adds overhead
        self.pre = fit_preprocessor(df)
        y_raw = _targets(df)
        self.y_mean, self.y_std = y_raw.mean(axis=0), y_raw.std(axis=0) + 1e-9
        x, y, w = self.pre.transform(df), (y_raw - self.y_mean) / self.y_std, quality_weights(df)
        gmm = GaussianMixture(self.cfg.n_comp, covariance_type="full", n_init=3,
                              random_state=self.cfg.seed).fit(y)
        cov = gmm.covariances_
        sds = np.sqrt(np.stack([cov[:, 0, 0], cov[:, 1, 1]], axis=1))
        self._init = (np.log(gmm.weights_), gmm.means_, sds, cov[:, 0, 1] / (sds[:, 0] * sds[:, 1]))
        tr, va = split_groups_in_half(df["vid"].to_numpy(), self.cfg.seed)
        if va.sum() >= 0.15 * len(df) and tr.sum() >= 50:  # use a ~half/half grouped split
            _, self.best_epoch = self._train(x[tr], y[tr], w[tr], self.cfg.max_epochs, x[va], y[va], w[va])
        else:
            self.best_epoch = self.cfg.max_epochs // 4
        self.net, _ = self._train(x, y, w, max(self.best_epoch, 20))
        return self

    # -------------------------------------------------------------- numpy API
    def params(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(log pi [N,K], mu [N,K,2] metres, sigma [N,K,2] metres, rho [N,K])."""

        if self.net is None or self.pre is None:
            raise RuntimeError("MDNArrival is not fitted")
        with torch.no_grad():
            lp, mu, sig, rho = self._params_t(self.net, torch.tensor(self.pre.transform(df), dtype=torch.float32))
        mu_m = mu.numpy().astype(float) * self.y_std + self.y_mean
        return lp.numpy().astype(float), mu_m, sig.numpy().astype(float) * self.y_std, rho.numpy().astype(float)

    def log_density(self, df: pd.DataFrame, pts: np.ndarray) -> np.ndarray:
        lp, mu, sig, rho = self.params(df)
        z = (pts[:, None, :] - mu) / sig
        one_m = 1 - rho**2
        quad = (z[..., 0] ** 2 - 2 * rho * z[..., 0] * z[..., 1] + z[..., 1] ** 2) / one_m
        comp = -LOG2PI - np.log(sig).sum(-1) - 0.5 * np.log(one_m) - 0.5 * quad
        m = (lp + comp).max(axis=1, keepdims=True)
        return (m + np.log(np.exp(lp + comp - m).sum(axis=1, keepdims=True)))[:, 0]

    def mean(self, df: pd.DataFrame) -> np.ndarray:
        lp, mu, _, _ = self.params(df)
        return (np.exp(lp)[..., None] * mu).sum(axis=1)

    def sample(self, df: pd.DataFrame, n: int, seed: int) -> np.ndarray:
        lp, mu, sig, rho = self.params(df)
        rng = np.random.default_rng(seed)
        nr, k = lp.shape
        cum = np.cumsum(np.exp(lp), axis=1)
        comp = np.minimum((rng.random((nr, n, 1)) > cum[:, None, :]).sum(-1), k - 1)
        take = np.take_along_axis
        m = take(mu, comp[..., None], axis=1)
        s = take(sig, comp[..., None], axis=1)
        r = take(rho, comp, axis=1)
        e1, e2 = rng.standard_normal((nr, n)), rng.standard_normal((nr, n))
        dd = m[..., 0] + s[..., 0] * e1
        ww = m[..., 1] + s[..., 1] * (r * e1 + np.sqrt(1 - r**2) * e2)
        return np.stack([dd, ww], axis=-1)


class PooledArrival:
    """Linear opinion pool  lam * MDN + (1 - lam) * zone-KDE.

    ``lam`` maximises the held-out log score on a grouped half split of the training
    videos, then both members are refit on all training rows. With weak or noisy cues
    lam -> 0 and the model falls back to the zone baseline instead of overfitting.
    """

    GRID = np.linspace(0.0, 1.0, 11)

    def __init__(self, cfg: MDNConfig = MDNConfig()) -> None:
        self.cfg = cfg
        self.lam = 0.5

    def fit(self, df: pd.DataFrame) -> "PooledArrival":
        a, b = split_groups_in_half(df["vid"].to_numpy(), self.cfg.seed + 17)
        if min(a.sum(), b.sum()) >= 40:
            y, w = _targets(df[b]), quality_weights(df[b])
            l_m = MDNArrival(self.cfg).fit(df[a]).log_density(df[b], y)
            l_k = KDEArrival(by_zone=True).fit(df[a]).log_density(df[b], y)
            scores = [np.average(np.logaddexp(np.log(max(g, 1e-9)) + l_m, np.log(max(1 - g, 1e-9)) + l_k),
                                 weights=w) for g in self.GRID]
            self.lam = float(self.GRID[int(np.argmax(scores))])
        self.mdn = MDNArrival(self.cfg).fit(df)
        self.kde = KDEArrival(by_zone=True).fit(df)
        return self

    def log_density(self, df: pd.DataFrame, pts: np.ndarray) -> np.ndarray:
        lam = min(max(self.lam, 1e-9), 1 - 1e-9)
        return np.logaddexp(np.log(lam) + self.mdn.log_density(df, pts),
                            np.log(1 - lam) + self.kde.log_density(df, pts))

    def mean(self, df: pd.DataFrame) -> np.ndarray:
        return self.lam * self.mdn.mean(df) + (1 - self.lam) * self.kde.mean(df)

    def sample(self, df: pd.DataFrame, n: int, seed: int) -> np.ndarray:
        pick = np.random.default_rng(seed + 5).random((len(df), n, 1)) < self.lam
        return np.where(pick, self.mdn.sample(df, n, seed), self.kde.sample(df, n, seed + 1))


ARRIVAL_MODELS = ("kde_uncond", "kde_zone", "mdn", "pool")


def make_model(name: str, seed: int = 0, max_epochs: int = 600):  # noqa: ANN201 - an arrival model
    cfg = MDNConfig(seed=seed, max_epochs=max_epochs)
    if name == "kde_uncond":
        return KDEArrival(by_zone=False)
    if name == "kde_zone":
        return KDEArrival(by_zone=True)
    if name == "mdn":
        return MDNArrival(cfg)
    if name == "pool":
        return PooledArrival(cfg)
    raise ValueError(f"unknown arrival model {name!r}")


def heldout_scores(model, df_test: pd.DataFrame) -> dict[str, np.ndarray]:  # noqa: ANN001
    """Per-row held-out log-density (m^-2) and error of the predictive mean (metres)."""
    y = _targets(df_test)
    ll = model.log_density(df_test, y)
    err = np.hypot(*(model.mean(df_test) - y).T)
    return {"ll": ll, "err": err}
