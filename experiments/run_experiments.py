"""Pre-specified experiments E1-E6 (docs/SPEC.md). Writes results/*.json.

Usage: python experiments/run_experiments.py [--reps 2000]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rerandswat import (
    Scenario,
    calibrate,
    compare_designs,
    mdd_two_proportions,
    n_per_arm_two_proportions,
    power_two_proportions,
    run_scenario,
)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED = 20261212
N = 1026
P0 = 0.75


def save(name: str, obj) -> None:
    RES.mkdir(exist_ok=True)
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=2))
    print(f"wrote results/{name}.json")


def e1() -> dict:
    out = {"paper": {"rerand_90": 5.9, "rerand_80": 5.2, "parallel_90": 8.2, "parallel_80": 7.2, "reduction_pct_approx": 28}}
    rows = []
    for method in ("pooled", "unpooled", "arcsine"):
        for power in (0.9, 0.8):
            c = compare_designs(N, 2, P0, power=power, method=method)
            rows.append({k: v for k, v in c.to_dict().items()})
    out["reproduction"] = rows
    ext = []
    for k, ret in ((3, 1.0), (2, 0.9), (2, 0.8), (3, 0.9), (3, 0.8)):
        c = compare_designs(N, k, P0, power=0.9, retention=ret)
        ext.append(c.to_dict() | {"retention": ret})
    out["extensions_power90"] = ext
    return out


def e2(reps: int) -> dict:
    out = []
    for s in (0.0, 1.0, 2.0, 3.0):
        pc, _ = calibrate(P0, 0.0, s)
        sc = Scenario(n_participants=N, p_control=[pc, pc], log_or=[0.0, 0.0], sigma_u=s)
        r = run_scenario(sc, reps=reps, seed=SEED + int(10 * s))
        r["within_participant_correlation_note"] = "sigma_u is the SD of the participant random intercept on the logit scale"
        out.append(r)
    return {"scenarios": out}


def e3(reps: int) -> dict:
    rd = mdd_two_proportions(P0, N, power=0.9)  # 90% MDD for 2052 opportunities
    pc, b = calibrate(P0, rd, 1.5)
    res = {"target_rd": rd, "closed_form_power_rerand": power_two_proportions(P0, P0 + rd, N)}
    res["closed_form_power_parallel"] = power_two_proportions(P0, P0 + rd, N / 2)
    res["rerandomisation"] = run_scenario(Scenario(n_participants=N, p_control=[pc, pc], log_or=[b, b], sigma_u=1.5), reps=reps, seed=SEED + 1)
    res["parallel"] = run_scenario(
        Scenario(n_participants=N, p_control=[pc, pc], log_or=[b, b], sigma_u=1.5, design="parallel"), reps=reps, seed=SEED + 2
    )
    return res


def e4(reps: int) -> dict:
    pc, b = calibrate(P0, 0.06, 1.5)
    base = dict(n_participants=N, p_control=[pc, pc], sigma_u=1.5)
    cases = {
        "first_only": dict(log_or=[b, 0.0]),
        "first_only_informative_withdrawal": dict(log_or=[b, 0.0], withdraw_if_not=0.5, withdraw_if_responded=0.02),
        "constant_informative_withdrawal": dict(log_or=[b, b], withdraw_if_not=0.5, withdraw_if_responded=0.02),
        "first_larger_withdrawal_effect_modification": dict(
            log_or=[b, 0.0], withdraw_if_not=0.5, withdraw_if_responded=0.02, effect_by_propensity=-0.4
        ),
    }
    out = {"calibrated_log_or": b, "calibrated_p_control_u0": pc}
    for i, (name, kw) in enumerate(cases.items()):
        out[name] = run_scenario(Scenario(**base, **kw), reps=reps, seed=SEED + 40 + i, heterogeneity=True)
    out["note_effect_modification"] = (
        "effect_by_propensity=-0.4 makes the individual effect at opportunity 2 equal to -0.4*u, so this scenario is not "
        "'first only'; see true_rd_by_opportunity"
    )
    out["null_no_withdrawal_heterogeneity_check"] = run_scenario(
        Scenario(**base, log_or=[0.0, 0.0]), reps=reps, seed=SEED + 48, heterogeneity=True, estimators=["independence_z"]
    )
    out["parallel_first_only"] = run_scenario(Scenario(**base, log_or=[b, 0.0], design="parallel"), reps=reps, seed=SEED + 49)
    return out


def e5(reps: int) -> dict:
    pc, _ = calibrate(P0, 0.0, 1.5)
    out = {}
    for g in (0.0, 0.4, 0.8):
        for alloc in ("independent", "alternate"):
            sc = Scenario(n_participants=N, p_control=[pc, pc], log_or=[0.0, 0.0], sigma_u=1.5, carryover_log_or=g, allocation=alloc)
            out[f"{alloc}_carry{g}"] = run_scenario(sc, reps=reps, seed=SEED + 50 + int(10 * g))
    # Post-hoc addition (not in docs/SPEC.md as first written): carry-over with independent allocation,
    # swept over participant heterogeneity to show the mechanism of the GEE/GLS bias.
    for s in (0.0, 3.0):
        pcs, _ = calibrate(P0, 0.0, s)
        sc = Scenario(n_participants=N, p_control=[pcs, pcs], log_or=[0.0, 0.0], sigma_u=s, carryover_log_or=0.8)
        out[f"posthoc_independent_carry0.8_sigma{s}"] = run_scenario(sc, reps=reps, seed=SEED + 80 + int(s))
    for s in (1.5, 3.0):
        pcs, _ = calibrate(P0, 0.0, s)
        sc = Scenario(n_participants=N, p_control=[pcs, pcs], log_or=[0.0, 0.0], sigma_u=s, allocation="fixed")
        out[f"fixed_sigma{s}"] = run_scenario(sc, reps=reps, seed=SEED + 70 + int(s))
    return out


def e6() -> dict:
    src = "Goulao et al. J Clin Epidemiol 2020;122:35-41, doi:10.1016/j.jclinepi.2020.01.018"
    effects = {"sticker (SWAT1)": 0.014, "theory-informed letter (SWAT2)": 0.070, "newsletter (SWAT3)": 0.008, "letter pooled": 0.034}
    rows = []
    for name, d in effects.items():
        rows.append(
            {
                "swat": name,
                "risk_difference": d,
                "power_parallel_1026": power_two_proportions(P0, P0 + d, N / 2),
                "power_rerand_2052": power_two_proportions(P0, P0 + d, N),
                "power_rerand_3078": power_two_proportions(P0, P0 + d, 1.5 * N),
                "units_needed_total_80": 2 * n_per_arm_two_proportions(P0, P0 + d, 0.8),
                "units_needed_total_90": 2 * n_per_arm_two_proportions(P0, P0 + d, 0.9),
            }
        )
    return {"source": src, "baseline": P0, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()
    t0 = time.time()
    save("e1_reproduction", e1())
    save("e6_published_effects", e6())
    save("e2_null", e2(a.reps))
    save("e3_power", e3(a.reps))
    save("e4_heterogeneity", e4(a.reps))
    save("e5_violations", e5(a.reps))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
