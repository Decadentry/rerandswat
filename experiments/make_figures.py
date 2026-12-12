"""Figures from results/*.json (and closed-form power) -> docs/figures/*.png."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rerandswat import compare_designs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
RES = ROOT / "results"


def fig_mdd() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    ks = [1, 2, 3, 4]
    for ret, style in ((1.0, "-o"), (0.9, "--s"), (0.8, ":^")):
        mdd = [compare_designs(1026, k, 0.75, power=0.9, retention=ret).mdd_rerand * 100 for k in ks]
        ax.plot(ks, mdd, style, label=f"re-randomisation, retention {ret:.0%}")
    par = compare_designs(1026, 2, 0.75, power=0.9).mdd_parallel * 100
    ax.axhline(par, color="grey", lw=1)
    ax.text(3.95, par - 0.12, "parallel SWAT (1 per participant)", ha="right", va="top", fontsize=8, color="grey")
    ax.set_xticks(ks)
    ax.set_xlabel("retention opportunities per participant")
    ax.set_ylabel("minimum detectable difference (%-points)")
    ax.set_title("1,026 participants, 75% response, 90% power, alpha 0.05", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "mdd_by_opportunities.png")
    plt.close(fig)


def fig_violations() -> None:
    e5 = json.loads((RES / "e5_violations.json").read_text())
    cases = [
        ("independent_carry0.0", "independent\nno carry-over"),
        ("independent_carry0.4", "independent\ncarry-over 0.4"),
        ("independent_carry0.8", "independent\ncarry-over 0.8"),
        ("alternate_carry0.4", "alternation\ncarry-over 0.4"),
        ("fixed_sigma3.0", "same arm every\ntime (sd 3)"),
    ]
    ests = [
        ("independence_z", "independence z-test"),
        ("independence_robust", "independence + robust SE"),
        ("gee_exchangeable", "GEE exchangeable"),
        ("gls_random_intercept", "random-intercept GLS"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)
    w = 0.2
    for i, (key, lab) in enumerate(ests):
        vals = [e5[c]["estimators"][key]["rejection_rate"] * 100 for c, _ in cases]
        ax.bar([j + (i - 1.5) * w for j in range(len(cases))], vals, width=w, label=lab)
    ax.axhline(5, color="k", lw=0.8, ls="--")
    ax.set_xticks(range(len(cases)), [c[1] for c in cases], fontsize=8)
    ax.set_ylabel("type I error (%), no true effect")
    ax.set_ylim(0, 40)
    ax.text(3, 39, "alternation + carry-over 0.4: 25-36%", ha="center", va="top", fontsize=7)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.set_title("2,000 simulated REFLECT-sized SWATs per scenario (1,026 x 2)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "type1_violations.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_mdd()
    fig_violations()
    print("figures written")
