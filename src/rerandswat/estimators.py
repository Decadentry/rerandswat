"""Estimators of the risk difference in a re-randomisation SWAT.

All estimators are for a binary outcome on the risk-difference scale (difference in response
rates), the scale used by Goulao et al. (2023).

* ``independence_z``: difference in proportions treating every opportunity as an independent
  unit, Wald (unpooled) standard error - the paper's planned primary analysis.
* ``independence_robust``: the same point estimate from a linear probability model, with
  participant cluster-robust (CR1) standard errors - the paper's planned sensitivity analysis.
* ``gee_exchangeable``: linear GEE with an exchangeable working correlation within participant
  and sandwich standard errors.
* ``gls_random_intercept``: the same exchangeable GLS point estimate with model-based standard
  errors (the form of a random-intercept linear mixed model, with variance components estimated
  by moments rather than REML).
* ``by_opportunity``: separate risk differences at each opportunity plus a Wald test of
  heterogeneity (the subgroup analysis by time point).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import chi2, norm


@dataclass
class Estimate:
    method: str
    estimate: float
    se: float
    n_units: int
    n_participants: int
    extra: dict | None = None

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        if not 0 < level < 1:
            raise ValueError("level must be in (0, 1)")
        z = norm.ppf(0.5 + level / 2)
        return self.estimate - z * self.se, self.estimate + z * self.se

    @property
    def p_value(self) -> float:
        if not np.isfinite(self.se) or self.se <= 0:
            return float("nan")
        return float(2 * norm.sf(abs(self.estimate / self.se)))

    def to_dict(self) -> dict:
        d = asdict(self)
        lo, hi = self.ci()
        d.update(ci_low=float(lo), ci_high=float(hi), p_value=self.p_value)
        return d


def _ids(participant) -> np.ndarray:
    participant = np.asarray(participant)
    if participant.dtype == object:
        participant = participant.astype(str)
    return participant


def _prep(y, arm, participant, opportunity=None):
    y = np.asarray(y, float)
    arm = np.asarray(arm, float)
    participant = _ids(participant)
    if not (y.shape == arm.shape == participant.shape) or y.ndim != 1:
        raise ValueError("y, arm and participant must be 1-D arrays of the same length")
    if y.size < 4:
        raise ValueError("need at least 4 observations")
    if not np.all(np.isin(y, (0, 1))):
        raise ValueError("y must be binary (0/1)")
    if not np.all(np.isin(arm, (0, 1))):
        raise ValueError("arm must be 0/1")
    if arm.min() == arm.max():
        raise ValueError("both arms must be present")
    if opportunity is not None and np.asarray(opportunity).shape != y.shape:
        raise ValueError("opportunity must have the same length as y")
    _, cl = np.unique(participant, return_inverse=True)
    return y, arm, cl


def _constant(y) -> bool:
    return bool(y.min() == y.max())


def _need_clusters(g: int) -> None:
    if g < 2:
        raise ValueError("cluster-robust and exchangeable estimators need at least 2 participants")


def independence_z(y, arm, participant=None) -> Estimate:
    """Difference in proportions with a Wald standard error (each opportunity treated as independent)."""
    if participant is None:
        participant = np.arange(len(y))
    y, arm, cl = _prep(y, arm, participant)
    y1, y0 = y[arm == 1], y[arm == 0]
    p1, p0 = y1.mean(), y0.mean()
    se = float(np.sqrt(p1 * (1 - p1) / y1.size + p0 * (1 - p0) / y0.size))
    return Estimate("independence_z", float(p1 - p0), se, int(y.size), int(cl.max() + 1))


def _design(arm, opportunity=None):
    cols = [np.ones_like(arm), arm]
    if opportunity is not None:
        opp = np.asarray(opportunity)
        levels = np.unique(opp)
        for lev in levels[1:]:
            cols.append((opp == lev).astype(float))
    return np.column_stack(cols)


def _cluster_scores(X, w, cl, g):
    s = np.zeros((g, X.shape[1]))
    np.add.at(s, cl, X * w[:, None])
    return s


def independence_robust(y, arm, participant, opportunity=None) -> Estimate:
    """OLS risk difference with participant cluster-robust (CR1) standard errors.

    Pass ``opportunity`` to adjust for opportunity (fixed effects); by default unadjusted.
    """
    y, arm, cl = _prep(y, arm, participant, opportunity)
    g = int(cl.max() + 1)
    _need_clusters(g)
    X = _design(arm, opportunity)
    extra = {"adjusted_for_opportunity": opportunity is not None}
    if _constant(y):  # no variation: estimate 0, SE 0 (p-value undefined)
        return Estimate("independence_robust", 0.0, 0.0, int(y.size), g, extra)
    xtx = X.T @ X
    beta = np.linalg.solve(xtx, X.T @ y)
    r = y - X @ beta
    s = _cluster_scores(X, r, cl, g)
    bread = np.linalg.inv(xtx)
    n, p = X.shape
    adj = (g / (g - 1)) * ((n - 1) / (n - p)) if g > 1 else 1.0
    v = adj * bread @ (s.T @ s) @ bread
    return Estimate("independence_robust", float(beta[1]), float(np.sqrt(v[1, 1])), n, g, extra)


def _exchangeable(y, arm, cl, opportunity=None, iters: int = 20, tol: float = 1e-10):
    X = _design(arm, opportunity)
    n, p = X.shape
    g = int(cl.max() + 1)
    m = np.bincount(cl, minlength=g).astype(float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    rho = 0.0
    phi = 1.0
    for _ in range(iters):
        r = y - X @ beta
        phi = float(r @ r / max(n - p, 1))
        rs = np.bincount(cl, weights=r, minlength=g)
        rss = np.bincount(cl, weights=r * r, minlength=g)
        pair_sum = 0.5 * (rs**2 - rss).sum()
        n_pairs = 0.5 * (m * (m - 1)).sum()
        rho_new = float(pair_sum / max(n_pairs - p, 1) / phi) if n_pairs > p and phi > 0 else 0.0
        lower = -1.0 / (m.max() - 1) + 1e-6 if m.max() > 1 else 0.0
        rho_new = min(max(rho_new, lower), 0.999)
        c = rho_new / (1 + (m - 1) * rho_new)  # per cluster
        xs = np.zeros((g, p))
        np.add.at(xs, cl, X)
        a = X.T @ X - (xs * c[:, None]).T @ xs
        ys = np.bincount(cl, weights=y, minlength=g)
        b = X.T @ y - (xs * (c * ys)[:, None]).sum(axis=0)
        beta_new = np.linalg.solve(a, b)
        done = np.max(np.abs(beta_new - beta)) < tol and abs(rho_new - rho) < tol
        beta, rho = beta_new, rho_new
        if done:
            break
    r = y - X @ beta
    phi = float(r @ r / max(n - p, 1))
    c = rho / (1 + (m - 1) * rho)
    cr = c[cl]
    xs = np.zeros((g, p))
    np.add.at(xs, cl, X)
    bread_inv = (X.T @ X - (xs * c[:, None]).T @ xs) / (phi * (1 - rho))
    rs = np.bincount(cl, weights=r, minlength=g)
    w = (r - cr * rs[cl]) / (phi * (1 - rho))
    s = _cluster_scores(X, w, cl, g)
    bread = np.linalg.inv(bread_inv)
    v_robust = bread @ (s.T @ s) @ bread
    return beta, rho, bread, v_robust, n, g


def gee_exchangeable(y, arm, participant, opportunity=None) -> Estimate:
    """Linear GEE, exchangeable working correlation within participant, sandwich SE."""
    y, arm, cl = _prep(y, arm, participant, opportunity)
    _need_clusters(int(cl.max() + 1))
    if _constant(y):
        return Estimate("gee_exchangeable", 0.0, 0.0, int(y.size), int(cl.max() + 1), {"rho": float("nan")})
    beta, rho, _, v, n, g = _exchangeable(y, arm, cl, opportunity)
    return Estimate("gee_exchangeable", float(beta[1]), float(np.sqrt(v[1, 1])), n, g, {"rho": rho})


def gls_random_intercept(y, arm, participant, opportunity=None) -> Estimate:
    """Exchangeable GLS (random-intercept form) with model-based SE."""
    y, arm, cl = _prep(y, arm, participant, opportunity)
    _need_clusters(int(cl.max() + 1))
    if _constant(y):
        return Estimate("gls_random_intercept", 0.0, 0.0, int(y.size), int(cl.max() + 1), {"rho": float("nan")})
    beta, rho, bread, _, n, g = _exchangeable(y, arm, cl, opportunity)
    return Estimate("gls_random_intercept", float(beta[1]), float(np.sqrt(bread[1, 1])), n, g, {"rho": rho})


@dataclass
class ByOpportunity:
    estimates: list[Estimate]
    heterogeneity_chi2: float
    heterogeneity_df: int
    heterogeneity_p: float

    def to_dict(self) -> dict:
        return {
            "estimates": [e.to_dict() for e in self.estimates],
            "heterogeneity_chi2": self.heterogeneity_chi2,
            "heterogeneity_df": self.heterogeneity_df,
            "heterogeneity_p": self.heterogeneity_p,
        }


def by_opportunity(y, arm, participant, opportunity) -> ByOpportunity:
    """Risk difference at each opportunity and a Wald test that they are equal.

    Different opportunities of the same participant are correlated, so the test uses a
    participant-clustered covariance of the opportunity-specific estimates (OLS with
    opportunity-by-arm interaction and CR1 errors).
    """
    y, arm, cl = _prep(y, arm, participant, opportunity)
    opp = np.asarray(opportunity)
    levels = np.unique(opp)
    cols = []
    for lev in levels:
        ind = (opp == lev).astype(float)
        cols += [ind, ind * arm]
    X = np.column_stack(cols)
    keep = X.any(axis=0)
    ests = []
    for lev in levels:
        m = opp == lev
        a = arm[m]
        if a.min() == a.max():
            ests.append(Estimate(f"opportunity_{lev}", float("nan"), float("nan"), int(m.sum()), int(np.unique(cl[m]).size)))
            continue
        e = independence_z(y[m], a, cl[m])
        e.method = f"opportunity_{lev}"
        ests.append(e)
    one_arm = any(arm[opp == lev].min() == arm[opp == lev].max() for lev in levels)
    if len(levels) < 2 or not keep.all() or one_arm or _constant(y) or int(cl.max() + 1) < 2:
        return ByOpportunity(ests, float("nan"), 0, float("nan"))
    xtx = X.T @ X
    beta = np.linalg.solve(xtx, X.T @ y)
    r = y - X @ beta
    g = int(cl.max() + 1)
    s = _cluster_scores(X, r, cl, g)
    bread = np.linalg.inv(xtx)
    n, p = X.shape
    adj = (g / (g - 1)) * ((n - 1) / (n - p)) if g > 1 else 1.0
    v = adj * bread @ (s.T @ s) @ bread
    idx = np.arange(1, 2 * len(levels), 2)
    b = beta[idx]
    vb = v[np.ix_(idx, idx)]
    contrast = np.zeros((len(levels) - 1, len(levels)))
    contrast[:, 0] = -1
    contrast[np.arange(len(levels) - 1), np.arange(1, len(levels))] = 1
    d = contrast @ b
    vd = contrast @ vb @ contrast.T
    stat = float(d @ np.linalg.solve(vd, d))
    df = len(levels) - 1
    return ByOpportunity(ests, stat, df, float(chi2.sf(stat, df)))


ESTIMATORS = {
    "independence_z": lambda d: independence_z(d.y, d.arm, d.participant),
    "independence_robust": lambda d: independence_robust(d.y, d.arm, d.participant),
    "gee_exchangeable": lambda d: gee_exchangeable(d.y, d.arm, d.participant),
    "gls_random_intercept": lambda d: gls_random_intercept(d.y, d.arm, d.participant),
}
