"""Monte Carlo evaluation of estimators under a scenario (bias, SE, coverage, power) with MCSE."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
from scipy.stats import norm

from .estimators import ESTIMATORS, by_opportunity
from .simulate import Scenario, simulate


def run_scenario(
    sc: Scenario,
    reps: int = 1000,
    seed: int = 20261212,
    estimators: list[str] | None = None,
    alpha: float = 0.05,
    heterogeneity: bool = False,
) -> dict:
    """Simulate ``reps`` SWATs under ``sc`` and summarise each estimator.

    The estimand is the added-benefit risk difference: the mean over enrolled opportunities of
    P(Y=1 | intervention, history) - P(Y=1 | control, history), averaged over replicates.
    Coverage is assessed against that average.
    """
    if reps < 2:
        raise ValueError("reps must be >= 2")
    names = list(ESTIMATORS) if estimators is None else estimators
    if not names:
        raise ValueError("estimators must not be empty")
    for nm in names:
        if nm not in ESTIMATORS:
            raise ValueError(f"unknown estimator {nm!r}; choose from {list(ESTIMATORS)}")
    if sc.design == "parallel":
        names = [nm for nm in names if nm in ("independence_z", "independence_robust")]
    rng = np.random.default_rng(seed)
    z = norm.ppf(1 - alpha / 2)
    est = {nm: np.empty(reps) for nm in names}
    se = {nm: np.empty(reps) for nm in names}
    truth = np.empty(reps)
    n_units = np.empty(reps)
    truth_opp = np.full((reps, sc.k), np.nan)
    het_p = np.full(reps, np.nan)
    for r in range(reps):
        d = simulate(sc, rng)
        truth[r] = d.true_rd
        truth_opp[r] = d.true_rd_by_opportunity(sc.k)
        n_units[r] = d.n
        for nm in names:
            e = ESTIMATORS[nm](d)
            est[nm][r] = e.estimate
            se[nm][r] = e.se
        if heterogeneity and sc.design != "parallel" and sc.k > 1:
            het_p[r] = by_opportunity(d.y, d.arm, d.participant, d.opportunity).heterogeneity_p
    t = float(truth.mean())
    out = {
        "scenario": asdict(sc),
        "reps": reps,
        "seed": seed,
        "alpha": alpha,
        "true_rd": t,
        "true_rd_mcse": float(truth.std(ddof=1) / np.sqrt(reps)),
        "true_rd_by_opportunity": [float(v) if np.isfinite(v) else None for v in np.nanmean(truth_opp, axis=0)]
        if np.isfinite(truth_opp).any(axis=0).all()
        else None,
        "mean_units": float(n_units.mean()),
        "estimators": {},
    }
    for nm in names:
        x, s = est[nm], se[nm]
        lo, hi = x - z * s, x + z * s
        cover = (lo <= t) & (t <= hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            reject = np.where(s > 0, np.abs(x) / np.where(s > 0, s, 1.0) > z, False)
        emp = float(x.std(ddof=1))
        out["estimators"][nm] = {
            "mean_estimate": float(x.mean()),
            "bias": float(x.mean() - t),
            "bias_mcse": float(emp / np.sqrt(reps)),
            "empirical_se": emp,
            "empirical_se_mcse": float(emp / np.sqrt(2 * (reps - 1))),
            "mean_model_se": float(s.mean()),
            "se_ratio": float(s.mean() / emp) if emp > 0 else float("nan"),
            "coverage": float(cover.mean()),
            "coverage_mcse": float(np.sqrt(cover.mean() * (1 - cover.mean()) / reps)),
            "rejection_rate": float(reject.mean()),
            "rejection_mcse": float(np.sqrt(reject.mean() * (1 - reject.mean()) / reps)),
        }
    if heterogeneity and np.isfinite(het_p).any():
        rej = np.nanmean(het_p < alpha)
        out["heterogeneity_rejection_rate"] = float(rej)
        out["heterogeneity_rejection_mcse"] = float(np.sqrt(rej * (1 - rej) / np.isfinite(het_p).sum()))
    return out
