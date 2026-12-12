"""Simulate re-randomisation and parallel-group SWATs with a binary retention outcome.

Each participant ``i`` of the host trial can be enrolled at up to ``k`` retention opportunities
(e.g. the year-2 and year-3 postal questionnaires of REFLECT). At opportunity ``j`` the response
probability is

    logit P(Y_ij = 1) = alpha_j + u_i + (beta_j + delta * u_i) * A_ij + gamma * A_i,j-1

with ``u_i ~ N(0, sigma_u^2)`` (participants differ in how likely they are to respond, which makes
outcomes of the same participant correlated), ``beta_j`` the intervention effect at the j-th
opportunity (log-odds), ``delta`` effect modification by the participant's latent propensity and
``gamma`` a carry-over effect of having received the intervention at the previous opportunity.

After each opportunity a participant may leave the host trial (and stop receiving questionnaires)
with probability ``withdraw_if_responded`` or ``withdraw_if_not`` - unequal values make the number
of enrolments per participant informative.

Both potential outcomes are generated from the same uniform draw, so every simulated data set
carries its own true value of the estimand: the average, over all enrolled opportunities, of
``P(Y=1 | A=1, history) - P(Y=1 | A=0, history)`` (the "added-benefit" risk difference).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit, logit

ALLOCATIONS = ("independent", "independent_blocked", "alternate", "fixed")


@dataclass
class Scenario:
    """Data-generating mechanism for one simulated SWAT.

    ``p_control`` are the response probabilities at each opportunity for a participant with
    ``u = 0`` who receives the control (``alpha_j = logit(p_control[j])``).
    """

    n_participants: int = 1026
    p_control: list[float] = field(default_factory=lambda: [0.75, 0.75])
    log_or: list[float] = field(default_factory=lambda: [0.0, 0.0])
    sigma_u: float = 0.0
    effect_by_propensity: float = 0.0
    carryover_log_or: float = 0.0
    withdraw_if_responded: float = 0.0
    withdraw_if_not: float = 0.0
    allocation: str = "independent"
    block_size: int = 4
    design: str = "rerandomisation"

    def __post_init__(self) -> None:
        if self.n_participants < 2:
            raise ValueError("n_participants must be >= 2")
        if len(self.p_control) == 0 or len(self.p_control) != len(self.log_or):
            raise ValueError("p_control and log_or must have the same non-zero length")
        if any(not 0 < p < 1 for p in self.p_control):
            raise ValueError("p_control values must be in (0, 1)")
        nums = [*self.log_or, self.sigma_u, self.effect_by_propensity, self.carryover_log_or]
        if not all(np.isfinite(v) for v in nums):
            raise ValueError("log_or, sigma_u, effect_by_propensity and carryover_log_or must be finite")
        if self.sigma_u < 0:
            raise ValueError("sigma_u must be >= 0")
        for w in (self.withdraw_if_responded, self.withdraw_if_not):
            if not 0 <= w <= 1:
                raise ValueError("withdrawal probabilities must be in [0, 1]")
        if self.allocation not in ALLOCATIONS:
            raise ValueError(f"allocation must be one of {ALLOCATIONS}")
        if self.design not in ("rerandomisation", "parallel"):
            raise ValueError("design must be 'rerandomisation' or 'parallel'")
        if self.block_size < 2 or self.block_size % 2:
            raise ValueError("block_size must be an even number >= 2")

    @property
    def k(self) -> int:
        return len(self.p_control)


@dataclass
class SwatData:
    """One simulated data set (one row per enrolled retention opportunity)."""

    participant: np.ndarray
    opportunity: np.ndarray  # 0-based index of the opportunity
    arm: np.ndarray  # 1 = intervention
    prev_arm: np.ndarray  # -1 when there is no previous enrolment
    y: np.ndarray
    p1: np.ndarray  # P(Y=1 | A=1, history)
    p0: np.ndarray  # P(Y=1 | A=0, history)

    @property
    def n(self) -> int:
        return int(self.y.size)

    @property
    def true_rd(self) -> float:
        """Added-benefit estimand for this data set (mean of p1 - p0 over enrolled opportunities)."""
        return float(np.mean(self.p1 - self.p0))

    def true_rd_by_opportunity(self, k: int) -> np.ndarray:
        out = np.full(k, np.nan)
        for j in range(k):
            m = self.opportunity == j
            if m.any():
                out[j] = float(np.mean(self.p1[m] - self.p0[m]))
        return out


def _blocked(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    nb = -(-n // block)
    base = np.tile(np.r_[np.ones(block // 2, int), np.zeros(block // 2, int)], (nb, 1))
    perm = rng.permuted(base, axis=1).ravel()
    return perm[:n]


def simulate(sc: Scenario, rng: np.random.Generator | int | None = None) -> SwatData:
    """Simulate one SWAT under scenario ``sc``.

    ``design="parallel"`` enrols each participant once, at the first opportunity only.
    """
    rng = np.random.default_rng(rng)
    n = sc.n_participants
    u = rng.normal(0.0, sc.sigma_u, n) if sc.sigma_u > 0 else np.zeros(n)
    alpha = logit(np.asarray(sc.p_control, float))
    beta = np.asarray(sc.log_or, float)
    k = 1 if sc.design == "parallel" else sc.k

    active = np.ones(n, bool)
    prev = np.full(n, -1, int)
    first_arm = None
    rows: dict[str, list[np.ndarray]] = {key: [] for key in ("participant", "opportunity", "arm", "prev_arm", "y", "p1", "p0")}
    for j in range(k):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        m = idx.size
        if sc.allocation == "independent_blocked":
            a = _blocked(m, sc.block_size, rng)
        elif j == 0 or sc.allocation == "independent":
            a = rng.integers(0, 2, m)
        elif sc.allocation == "alternate":  # forced crossover (violates the design requirement)
            a = 1 - prev[idx]
        else:  # fixed: same arm as at the first enrolment (participant-level randomisation)
            a = first_arm[idx]
        if j == 0:
            first_arm = np.full(n, -1, int)
            first_arm[idx] = a
        carry = np.where(prev[idx] == 1, sc.carryover_log_or, 0.0)
        eff = beta[j] + sc.effect_by_propensity * u[idx]
        lin0 = alpha[j] + u[idx] + carry
        p0 = expit(lin0)
        p1 = expit(lin0 + eff)
        unif = rng.random(m)
        y = (unif < np.where(a == 1, p1, p0)).astype(int)
        rows["participant"].append(idx)
        rows["opportunity"].append(np.full(m, j))
        rows["arm"].append(a.astype(int))
        rows["prev_arm"].append(prev[idx].copy())
        rows["y"].append(y)
        rows["p1"].append(p1)
        rows["p0"].append(p0)
        prev[idx] = a
        wprob = np.where(y == 1, sc.withdraw_if_responded, sc.withdraw_if_not)
        leave = rng.random(m) < wprob
        active[idx[leave]] = False
    cat = {key: np.concatenate(v) for key, v in rows.items()}
    return SwatData(**cat)


def _marginal(alpha: float, beta: float, sigma_u: float, nodes: int = 64) -> float:
    if sigma_u == 0:
        return float(expit(alpha + beta))
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    return float(np.sum(w * expit(alpha + beta + sigma_u * x)) / np.sqrt(2 * np.pi))


def calibrate(p_control_marginal: float, risk_difference: float = 0.0, sigma_u: float = 0.0) -> tuple[float, float]:
    """Return ``(p_control, log_or)`` for :class:`Scenario` that give the requested *marginal* rates.

    With participant heterogeneity (``sigma_u > 0``) the ``p_control`` of a scenario is the rate of a
    participant with ``u = 0``; this finds the conditional parameters whose population-averaged
    control rate is ``p_control_marginal`` and whose population-averaged risk difference is
    ``risk_difference`` (no carry-over, no effect modification). Uses Gauss-Hermite quadrature.
    """
    from scipy.optimize import brentq

    if not 0 < p_control_marginal < 1 or not 0 < p_control_marginal + risk_difference < 1:
        raise ValueError("marginal rates must lie in (0, 1)")
    if sigma_u < 0:
        raise ValueError("sigma_u must be >= 0")
    if not np.isfinite(sigma_u):
        raise ValueError("sigma_u must be finite")
    lim = 30.0 + 10.0 * sigma_u
    a = brentq(lambda t: _marginal(t, 0.0, sigma_u) - p_control_marginal, -lim, lim, xtol=1e-12)
    b = 0.0
    if risk_difference != 0:
        b = brentq(lambda t: _marginal(a, t, sigma_u) - p_control_marginal - risk_difference, -2 * lim, 2 * lim, xtol=1e-12)
    return float(expit(a)), float(b)
