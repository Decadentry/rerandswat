"""Command-line interface: ``rerandswat power | compare | simulate | schedule | check``."""

from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np

from . import __version__
from .power import compare_designs, mdd_two_proportions, n_per_arm_two_proportions, power_two_proportions
from .schedule import check_design, make_schedule
from .simulate import ALLOCATIONS, Scenario
from .study import run_scenario


def _floats(text: str) -> list[float]:
    try:
        vals = [float(v) for v in text.split(",") if v.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated numbers, got {text!r}") from exc
    if not vals:
        raise argparse.ArgumentTypeError("expected at least one number")
    return vals


def _print(obj, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2))
    else:
        for k, v in obj.items():
            print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rerandswat", description="Plan and analyse re-randomisation SWATs (research and education use only)."
    )
    p.add_argument("--version", action="version", version=f"rerandswat {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pw = sub.add_parser("power", help="power, MDD or sample size for two proportions")
    pw.add_argument("--p0", type=float, required=True, help="control response rate")
    pw.add_argument("--p1", type=float, help="intervention response rate (for power / sample size)")
    pw.add_argument("--n-per-arm", type=float, help="analysed units per arm (opportunities in a re-randomisation trial)")
    pw.add_argument("--power", type=float, default=0.9)
    pw.add_argument("--alpha", type=float, default=0.05)
    pw.add_argument("--method", choices=["pooled", "unpooled", "arcsine"], default="pooled")
    pw.add_argument("--json", action="store_true")

    cp = sub.add_parser("compare", help="parallel vs re-randomisation SWAT in a host trial")
    cp.add_argument("--participants", type=int, required=True)
    cp.add_argument("--opportunities", type=int, required=True, help="retention opportunities per participant")
    cp.add_argument("--p0", type=float, required=True)
    cp.add_argument("--power", type=float, default=0.9)
    cp.add_argument("--alpha", type=float, default=0.05)
    cp.add_argument("--retention", type=float, default=1.0, help="probability of staying in the host trial between opportunities")
    cp.add_argument("--method", choices=["pooled", "unpooled", "arcsine"], default="pooled")
    cp.add_argument("--json", action="store_true")

    sm = sub.add_parser("simulate", help="Monte Carlo bias / coverage / power of estimators")
    sm.add_argument("--participants", type=int, default=1026)
    sm.add_argument("--p-control", type=_floats, default=[0.75, 0.75], help="comma-separated, one per opportunity")
    sm.add_argument("--log-or", type=_floats, default=[0.0, 0.0], help="comma-separated intervention log-odds ratios")
    sm.add_argument("--sigma-u", type=float, default=1.0)
    sm.add_argument("--carryover", type=float, default=0.0)
    sm.add_argument("--effect-by-propensity", type=float, default=0.0)
    sm.add_argument("--withdraw-if-responded", type=float, default=0.0)
    sm.add_argument("--withdraw-if-not", type=float, default=0.0)
    sm.add_argument("--allocation", choices=ALLOCATIONS, default="independent")
    sm.add_argument("--design", choices=["rerandomisation", "parallel"], default="rerandomisation")
    sm.add_argument("--reps", type=int, default=500)
    sm.add_argument("--seed", type=int, default=20261212)
    sm.add_argument("--block-size", type=int, default=4)
    sm.add_argument("--heterogeneity", action="store_true", help="also test for different effects across opportunities")

    sc = sub.add_parser("schedule", help="print a permuted-block allocation list for one opportunity")
    sc.add_argument("--n", type=int, required=True)
    sc.add_argument("--block-size", type=int, default=4)
    sc.add_argument("--seed", type=int, required=True)

    ck = sub.add_parser("check", help="check an enrolment log (CSV: participant,arm[,start,end])")
    ck.add_argument("csv")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "power":
            if args.p1 is not None and args.n_per_arm is not None:
                out = {"power": power_two_proportions(args.p0, args.p1, args.n_per_arm, args.alpha, args.method)}
            elif args.p1 is not None:
                out = {"n_per_arm": n_per_arm_two_proportions(args.p0, args.p1, args.power, args.alpha, args.method)}
            elif args.n_per_arm is not None:
                out = {"mdd": mdd_two_proportions(args.p0, args.n_per_arm, args.power, args.alpha, args.method)}
            else:
                raise ValueError("give --p1, --n-per-arm, or both")
            _print(out, args.json)
        elif args.cmd == "compare":
            a = args
            res = compare_designs(a.participants, a.opportunities, a.p0, a.power, a.alpha, a.retention, a.method)
            _print(res.to_dict(), args.json)
        elif args.cmd == "simulate":
            scen = Scenario(
                n_participants=args.participants,
                p_control=args.p_control,
                log_or=args.log_or,
                sigma_u=args.sigma_u,
                carryover_log_or=args.carryover,
                effect_by_propensity=args.effect_by_propensity,
                withdraw_if_responded=args.withdraw_if_responded,
                withdraw_if_not=args.withdraw_if_not,
                allocation=args.allocation,
                design=args.design,
                block_size=args.block_size,
            )
            res = run_scenario(scen, reps=args.reps, seed=args.seed, heterogeneity=args.heterogeneity)
            print(json.dumps(res, indent=2))
        elif args.cmd == "schedule":
            print(",".join(str(int(a)) for a in make_schedule(args.n, args.block_size, args.seed)))
        elif args.cmd == "check":
            with open(args.csv, newline="", encoding="utf-8-sig") as fh:
                reader = csv.DictReader(fh)
                cols = {c.strip().lower(): c for c in (reader.fieldnames or [])}
                rows = list(reader)
            if not rows or "participant" not in cols or "arm" not in cols:
                raise ValueError("CSV needs a header with at least 'participant' and 'arm'")
            if ("start" in cols) != ("end" in cols):
                raise ValueError("CSV must have both 'start' and 'end' columns, or neither")
            has_t = "start" in cols

            def cell(row: dict, name: str, line: int) -> str:
                v = row.get(cols[name])
                if v is None or str(v).strip() == "":
                    raise ValueError(f"row {line}: missing value for '{name}'")
                return str(v).strip()

            part = np.array([cell(r, "participant", i + 2) for i, r in enumerate(rows)])
            arm = np.array([int(float(cell(r, "arm", i + 2))) for i, r in enumerate(rows)])
            start = np.array([float(cell(r, "start", i + 2)) for i, r in enumerate(rows)]) if has_t else None
            end = np.array([float(cell(r, "end", i + 2)) for i, r in enumerate(rows)]) if has_t else None
            res = check_design(part, arm, start, end)
            print(json.dumps(res.to_dict(), indent=2))
            return 0 if res.ok else 1
    except (ValueError, OSError, np.linalg.LinAlgError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
