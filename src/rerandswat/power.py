"""Closed-form power and minimum detectable difference (MDD) for binary retention outcomes.

A re-randomisation trial is planned exactly like a parallel-group trial, except that the
sample size counts *retention opportunities* (episodes) rather than participants
(Kahan et al. 2014; Goulao et al. 2023). The functions here therefore work on a number of
analysed units per arm and leave the choice of unit to the caller; :func:`compare_designs`
puts the two designs side by side for a host trial.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import asin, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

METHODS = ("pooled", "unpooled", "arcsine")


def _check_p(p: float, name: str) -> None:
    if not np.isfinite(p) or not 0.0 < p < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1, got {p!r}")


def _check_n(n: float, name: str = "n_per_arm") -> None:
    if not np.isfinite(n) or n <= 1:
        raise ValueError(f"{name} must be a number greater than 1, got {n!r}")


def power_two_proportions(
    p0: float, p1: float, n_per_arm: float, alpha: float = 0.05, method: str = "pooled", ratio: float = 1.0
) -> float:
    """Power of a two-sided test comparing two proportions.

    Parameters
    ----------
    p0, p1:
        Response probability in the control and intervention arms.
    n_per_arm:
        Number of analysed units in the control arm (intervention arm = ``ratio * n_per_arm``).
    alpha:
        Two-sided significance level.
    method:
        ``"pooled"`` (normal approximation, pooled variance under H0, the usual textbook
        formula), ``"unpooled"`` (Wald test) or ``"arcsine"`` (Cohen's h; equal allocation only).
    """
    _check_p(p0, "p0")
    _check_p(p1, "p1")
    _check_n(n_per_arm)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    n0, n1 = n_per_arm, ratio * n_per_arm
    d = abs(p1 - p0)
    z = norm.ppf(1 - alpha / 2)
    if method == "arcsine":
        if ratio != 1.0:
            raise ValueError("arcsine method supports equal allocation only")
        h = abs(2 * asin(sqrt(p1)) - 2 * asin(sqrt(p0)))
        return float(norm.cdf(h * sqrt(n0 / 2) - z))
    se1 = sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
    if method == "unpooled":
        return float(norm.cdf(d / se1 - z))
    pbar = (n0 * p0 + n1 * p1) / (n0 + n1)
    se0 = sqrt(pbar * (1 - pbar) * (1 / n0 + 1 / n1))
    return float(norm.cdf((d - z * se0) / se1))


def mdd_two_proportions(
    p0: float, n_per_arm: float, power: float = 0.9, alpha: float = 0.05, method: str = "pooled", direction: str = "increase"
) -> float:
    """Minimum detectable absolute difference ``p1 - p0`` (returned as a positive number).

    ``direction="increase"`` searches ``p1 > p0`` (the usual case for retention SWATs);
    ``"decrease"`` searches ``p1 < p0``.
    """
    _check_p(p0, "p0")
    _check_n(n_per_arm)
    if not 0 < power < 1:
        raise ValueError("power must be in (0, 1)")
    if power <= alpha / 2:
        raise ValueError("power must exceed alpha / 2 (the power at a zero difference)")
    if direction not in ("increase", "decrease"):
        raise ValueError("direction must be 'increase' or 'decrease'")
    sign = 1 if direction == "increase" else -1
    upper = (1 - p0) if sign == 1 else p0
    eps = 1e-9

    def f(d: float) -> float:
        return power_two_proportions(p0, p0 + sign * d, n_per_arm, alpha, method) - power

    hi = upper - eps
    if f(hi) < 0:
        raise ValueError("no difference within (0, 1) reaches the requested power; increase n_per_arm")
    if f(eps) > 0:
        return 0.0
    return float(brentq(f, eps, hi, xtol=1e-10))


def n_per_arm_two_proportions(p0: float, p1: float, power: float = 0.9, alpha: float = 0.05, method: str = "pooled") -> int:
    """Smallest number of analysed units per arm that reaches ``power``."""
    _check_p(p0, "p0")
    _check_p(p1, "p1")
    if p0 == p1:
        raise ValueError("p0 and p1 must differ")
    if not 0 < power < 1:
        raise ValueError("power must be in (0, 1)")
    if power_two_proportions(p0, p1, 2, alpha, method) >= power:
        return 2
    lo, hi = 2, 4
    while power_two_proportions(p0, p1, hi, alpha, method) < power:
        hi *= 2
        if hi > 10**9:
            raise ValueError("required sample size is unreasonably large")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if power_two_proportions(p0, p1, mid, alpha, method) >= power:
            hi = mid
        else:
            lo = mid
    return int(hi)


def weighted_target_difference(effects: list[float] | np.ndarray, n_opportunities: list[float] | np.ndarray) -> float:
    """Average effect across opportunities, weighted by the number of opportunities of each kind.

    This is the target difference Goulao et al. (2023) recommend when the effect is expected to
    change between the first, second, ... retention opportunity.
    """
    e = np.asarray(effects, dtype=float)
    w = np.asarray(n_opportunities, dtype=float)
    if e.shape != w.shape or e.ndim != 1 or e.size == 0:
        raise ValueError("effects and n_opportunities must be 1-D arrays of the same non-zero length")
    if not (np.all(np.isfinite(e)) and np.all(np.isfinite(w))):
        raise ValueError("effects and n_opportunities must be finite")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("n_opportunities must be non-negative with a positive sum")
    return float(np.sum(e * w) / w.sum())


def expected_opportunities(n_participants: int, k: int, retention: float | list[float] = 1.0) -> np.ndarray:
    """Expected number of participants still enrolled at each of ``k`` opportunities.

    ``retention`` is the probability of remaining in the host trial from one opportunity to the
    next (a scalar, or a list of length ``k - 1``).
    """
    if n_participants < 1 or k < 1:
        raise ValueError("n_participants and k must be >= 1")
    r = np.full(k - 1, retention, dtype=float) if np.isscalar(retention) else np.asarray(retention, dtype=float)
    if r.shape != (k - 1,) or not np.all(np.isfinite(r)) or np.any((r < 0) | (r > 1)):
        raise ValueError("retention must be a probability (or k - 1 probabilities)")
    return n_participants * np.concatenate([[1.0], np.cumprod(r)])


@dataclass
class DesignComparison:
    n_participants: int
    k_opportunities: int
    p0: float
    power: float
    alpha: float
    method: str
    n_opportunities_rerand: float
    n_units_parallel: float
    mdd_rerand: float
    mdd_parallel: float
    relative_reduction: float

    def to_dict(self) -> dict:
        return asdict(self)


def compare_designs(
    n_participants: int,
    k_opportunities: int,
    p0: float,
    power: float = 0.9,
    alpha: float = 0.05,
    retention: float | list[float] = 1.0,
    method: str = "pooled",
) -> DesignComparison:
    """MDD of a re-randomisation SWAT (all opportunities) versus a parallel SWAT (one per participant).

    Assumes 1:1 allocation, a constant effect across opportunities and the planning approach of
    Goulao et al. (2023): the re-randomisation design is analysed with an independence estimator,
    so its sample size is the number of enrolled opportunities.
    """
    if int(n_participants) != n_participants or int(k_opportunities) != k_opportunities:
        raise ValueError("n_participants and k_opportunities must be whole numbers")
    n_rr = float(expected_opportunities(n_participants, k_opportunities, retention).sum())
    n_par = float(n_participants)
    mdd_rr = mdd_two_proportions(p0, n_rr / 2, power, alpha, method)
    mdd_par = mdd_two_proportions(p0, n_par / 2, power, alpha, method)
    return DesignComparison(
        n_participants=int(n_participants),
        k_opportunities=int(k_opportunities),
        p0=p0,
        power=power,
        alpha=alpha,
        method=method,
        n_opportunities_rerand=n_rr,
        n_units_parallel=n_par,
        mdd_rerand=mdd_rr,
        mdd_parallel=mdd_par,
        relative_reduction=1 - mdd_rr / mdd_par,
    )

