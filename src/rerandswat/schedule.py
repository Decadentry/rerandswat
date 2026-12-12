"""Randomisation schedules for re-randomisation SWATs and checks of the two design requirements.

Goulao et al. (2023), Table 1: (a) a participant is re-enrolled only after the follow-up of the
previous enrolment is complete (no overlapping enrolments); (b) randomisations of the same
participant are independent (no forced crossover, participant not used as a stratification or
minimisation factor).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.stats import fisher_exact


def make_schedule(n: int, block_size: int = 4, seed: int | None = None) -> np.ndarray:
    """1:1 allocation list of length ``n`` in permuted blocks (1 = intervention).

    Generate one list per retention opportunity (with different seeds) and assign entries in
    order of enrolment; never stratify by participant.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if block_size < 2 or block_size % 2:
        raise ValueError("block_size must be an even number >= 2")
    rng = np.random.default_rng(seed)
    nb = -(-n // block_size)
    base = np.tile(np.r_[np.ones(block_size // 2, int), np.zeros(block_size // 2, int)], (nb, 1))
    return rng.permuted(base, axis=1).ravel()[:n]


@dataclass
class DesignCheck:
    n_enrolments: int
    n_participants: int
    n_reenrolments: int
    overlapping_enrolments: int
    switch_rate: float | None
    allocation_dependence_p: float | None
    same_arm_every_time: int
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ok"] = self.ok
        return d


def check_design(participant, arm, start=None, end=None, alpha: float = 0.01) -> DesignCheck:
    """Screen a SWAT enrolment log for breaches of the re-randomisation design requirements.

    This is a screen, not a proof: requirement (a) is checked exactly when times are given;
    requirement (b) is screened only for first-order dependence between consecutive allocations
    (e.g. forced alternation or the same arm every time).

    Parameters
    ----------
    participant, arm:
        One entry per enrolment (arm 0/1).
    start, end:
        Optional numeric times (e.g. days since host-trial start) when the enrolment began and
        when its SWAT follow-up closed. Used for requirement (a).
    alpha:
        Threshold for flagging dependence between consecutive allocations (Fisher's exact test).
    """
    participant = np.asarray(participant)
    arm = np.asarray(arm)
    if participant.shape != arm.shape or participant.ndim != 1 or participant.size == 0:
        raise ValueError("participant and arm must be non-empty 1-D arrays of the same length")
    if not np.all(np.isin(arm, (0, 1))):
        raise ValueError("arm must be 0/1")
    n = participant.size
    if participant.dtype == object:
        participant = participant.astype(str)
    if (start is None) != (end is None):
        raise ValueError("give both start and end, or neither")
    if start is not None:
        s = np.asarray(start, float)
        e = np.asarray(end, float)
        if s.shape != (n,) or e.shape != (n,):
            raise ValueError("start and end must match participant in length")
        if not (np.all(np.isfinite(s)) and np.all(np.isfinite(e))):
            raise ValueError("start and end must be finite numbers")
        if np.any(e < s):
            raise ValueError("end must not precede start")
        order = np.lexsort((s, participant))
    problems: list[str] = []
    overlaps = 0
    same_every = 0
    ids, inv = np.unique(participant, return_inverse=True)
    if start is not None:
        p_sorted = participant[order]
        s_sorted, e_sorted = s[order], e[order]
        same = p_sorted[1:] == p_sorted[:-1]
        overlaps = int(np.sum(same & (s_sorted[1:] < e_sorted[:-1])))
    else:
        order = np.argsort(inv, kind="stable")
    p_sorted = participant[order]
    a_sorted = arm[order]
    same = p_sorted[1:] == p_sorted[:-1]
    prev_arm = a_sorted[:-1][same]
    cur_arm = a_sorted[1:][same]
    counts = np.bincount(inv)
    for g in np.flatnonzero(counts > 1):
        a = arm[inv == g]
        if a.min() == a.max():
            same_every += 1
    n_re = int(same.sum())
    switch = None
    pval = None
    if n_re > 0:
        switch = float(np.mean(prev_arm != cur_arm))
        table = np.array([[np.sum((prev_arm == i) & (cur_arm == j)) for j in (0, 1)] for i in (0, 1)])
        if (table.sum(axis=0) > 0).all() and (table.sum(axis=1) > 0).all():
            pval = float(fisher_exact(table)[1])
        if pval is not None and pval < alpha:
            problems.append(
                f"allocations at consecutive enrolments look dependent (switch rate {switch:.2f}, Fisher p={pval:.2g}); "
                "re-randomise independently (no forced crossover, do not stratify by participant)"
            )
        elif pval is None and n_re >= 10:
            problems.append("all re-enrolments share one allocation pattern (an arm is never used); check the randomisation")
    if overlaps:
        problems.append(f"{overlaps} re-enrolment(s) start before the previous SWAT follow-up closed")
    return DesignCheck(n, int(ids.size), n_re, overlaps, switch, pval, same_every, problems)
