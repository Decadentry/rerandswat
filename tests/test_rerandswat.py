import csv
import json

import numpy as np
import pytest

import rerandswat as rr
from rerandswat.cli import main
from rerandswat.estimators import ESTIMATORS


# ---------------------------------------------------------------- power
def test_reproduces_goulao_2023_sample_size_statements():
    # Goulao et al. Trials 2023: 1026 participants, 2 opportunities, 75% response.
    c90 = rr.compare_designs(1026, 2, 0.75, power=0.9)
    c80 = rr.compare_designs(1026, 2, 0.75, power=0.8)
    assert round(c90.mdd_rerand * 100, 1) == 5.9
    assert round(c90.mdd_parallel * 100, 1) == 8.2
    assert round(c80.mdd_rerand * 100, 1) == 5.2
    assert round(c80.mdd_parallel * 100, 1) == 7.2
    assert 0.27 < c90.relative_reduction < 0.29  # "around 28% smaller"


def test_power_mdd_and_n_are_consistent():
    for method in ("pooled", "unpooled", "arcsine"):
        d = rr.mdd_two_proportions(0.6, 300, power=0.8, method=method)
        assert rr.power_two_proportions(0.6, 0.6 + d, 300, method=method) == pytest.approx(0.8, abs=1e-6)
    n = rr.n_per_arm_two_proportions(0.75, 0.80, power=0.9)
    assert rr.power_two_proportions(0.75, 0.80, n) >= 0.9 > rr.power_two_proportions(0.75, 0.80, n - 1)


def asin_inverse(h, p0):
    return np.sin(np.arcsin(np.sqrt(p0)) + h / 2) ** 2


def test_arcsine_matches_cohen_h():
    h = (1.959963985 + 1.281551566) * np.sqrt(2 / 500)
    p1 = asin_inverse(h, 0.5)
    assert rr.power_two_proportions(0.5, p1, 500, method="arcsine") == pytest.approx(0.9, abs=1e-6)


def test_decrease_direction_and_errors():
    assert rr.mdd_two_proportions(0.75, 1026, direction="decrease") > 0
    with pytest.raises(ValueError):
        rr.power_two_proportions(0.0, 0.5, 100)
    with pytest.raises(ValueError):
        rr.mdd_two_proportions(0.5, 1)
    with pytest.raises(ValueError):
        rr.mdd_two_proportions(0.99, 5, power=0.99)
    with pytest.raises(ValueError):
        rr.n_per_arm_two_proportions(0.5, 0.5)


def test_weighted_target_and_expected_opportunities():
    assert rr.weighted_target_difference([0.10, 0.12], [1, 1]) == pytest.approx(0.11)
    assert rr.weighted_target_difference([0.10, 0.04], [3, 1]) == pytest.approx(0.085)
    e = rr.expected_opportunities(100, 3, 0.9)
    assert e.tolist() == pytest.approx([100, 90, 81])
    with pytest.raises(ValueError):
        rr.weighted_target_difference([0.1], [0])
    with pytest.raises(ValueError):
        rr.expected_opportunities(100, 3, [0.9])


def test_retention_lowers_rerandomisation_gain():
    full = rr.compare_designs(1000, 3, 0.7)
    lossy = rr.compare_designs(1000, 3, 0.7, retention=0.6)
    assert full.n_opportunities_rerand == 3000
    assert lossy.n_opportunities_rerand == pytest.approx(1000 + 600 + 360)
    assert full.mdd_rerand < lossy.mdd_rerand < lossy.mdd_parallel


# ---------------------------------------------------------------- simulation
def test_simulation_shapes_and_truth():
    sc = rr.Scenario(n_participants=200, p_control=[0.7, 0.7, 0.7], log_or=[0.5, 0.5, 0.5], sigma_u=1.0)
    d = rr.simulate(sc, 1)
    assert d.n == 600
    assert set(np.unique(d.opportunity)) == {0, 1, 2}
    assert np.all(d.p1 > d.p0)
    assert np.all((d.prev_arm == -1) == (d.opportunity == 0))
    by = d.true_rd_by_opportunity(3)
    assert np.all(np.isfinite(by))


def test_simulation_is_reproducible():
    sc = rr.Scenario(n_participants=50, sigma_u=1.0, withdraw_if_not=0.5)
    a, b = rr.simulate(sc, 7), rr.simulate(sc, 7)
    assert np.array_equal(a.y, b.y) and np.array_equal(a.arm, b.arm)


def test_allocation_rules():
    base = dict(n_participants=400, p_control=[0.7] * 3, log_or=[0.0] * 3)
    alt = rr.simulate(rr.Scenario(allocation="alternate", **base), 2)
    m = alt.prev_arm >= 0
    assert np.all(alt.arm[m] != alt.prev_arm[m])
    fixed = rr.simulate(rr.Scenario(allocation="fixed", **base), 2)
    m = fixed.prev_arm >= 0
    assert np.all(fixed.arm[m] == fixed.prev_arm[m])
    blk = rr.simulate(rr.Scenario(allocation="independent_blocked", **base), 2)
    for j in range(3):
        assert abs(blk.arm[blk.opportunity == j].mean() - 0.5) < 0.01


def test_withdrawal_and_parallel_design():
    sc = rr.Scenario(n_participants=1000, p_control=[0.5, 0.5], log_or=[0, 0], withdraw_if_not=1.0)
    d = rr.simulate(sc, 3)
    second = d.participant[d.opportunity == 1]
    first_y = dict(zip(d.participant[d.opportunity == 0], d.y[d.opportunity == 0], strict=True))
    assert all(first_y[i] == 1 for i in second)
    par = rr.simulate(rr.Scenario(design="parallel", p_control=[0.7, 0.7], log_or=[0, 0]), 3)
    assert par.n == 1026 and np.all(par.opportunity == 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(p_control=[]),
        dict(p_control=[0.5], log_or=[0.1, 0.2]),
        dict(p_control=[1.0], log_or=[0.0]),
        dict(sigma_u=-1),
        dict(withdraw_if_not=1.5),
        dict(allocation="crossover"),
        dict(design="cluster"),
        dict(block_size=3),
        dict(n_participants=1),
    ],
)
def test_scenario_validation(kwargs):
    with pytest.raises(ValueError):
        rr.Scenario(**kwargs)


# ---------------------------------------------------------------- estimators
def _data():
    sc = rr.Scenario(n_participants=600, p_control=[0.75, 0.7, 0.65], log_or=[0.3, 0.1, 0.0], sigma_u=1.5, withdraw_if_not=0.4)
    return rr.simulate(sc, 11)


def test_independence_estimators_agree_on_point_estimate():
    d = _data()
    a = rr.independence_z(d.y, d.arm, d.participant)
    b = rr.independence_robust(d.y, d.arm, d.participant)
    assert a.estimate == pytest.approx(b.estimate)
    assert a.estimate == pytest.approx(d.y[d.arm == 1].mean() - d.y[d.arm == 0].mean())
    lo, hi = a.ci()
    assert lo < a.estimate < hi and 0 <= a.p_value <= 1


def test_against_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    d = _data()
    X = sm.add_constant(d.arm.astype(float))
    ols = sm.OLS(d.y, X).fit(cov_type="cluster", cov_kwds={"groups": d.participant})
    rob = rr.independence_robust(d.y, d.arm, d.participant)
    assert rob.se == pytest.approx(ols.bse[1], rel=1e-8)
    gee = sm.GEE(d.y, X, groups=d.participant, cov_struct=sm.cov_struct.Exchangeable(), family=sm.families.Gaussian()).fit()
    ours = rr.gee_exchangeable(d.y, d.arm, d.participant)
    assert ours.estimate == pytest.approx(gee.params[1], abs=1e-7)
    assert ours.se == pytest.approx(gee.bse[1], rel=1e-5)
    assert ours.extra["rho"] == pytest.approx(gee.cov_struct.dep_params, abs=1e-6)


def test_gls_close_to_mixedlm():
    sm = pytest.importorskip("statsmodels.api")
    pd = pytest.importorskip("pandas")
    d = _data()
    df = pd.DataFrame({"y": d.y, "a": d.arm, "g": d.participant})
    fit = sm.MixedLM.from_formula("y ~ a", groups="g", data=df).fit()
    ours = rr.gls_random_intercept(d.y, d.arm, d.participant)
    assert ours.estimate == pytest.approx(fit.params["a"], abs=0.005)
    assert ours.se == pytest.approx(fit.bse["a"], rel=0.05)


def test_opportunity_adjustment_and_by_opportunity():
    d = _data()
    adj = rr.independence_robust(d.y, d.arm, d.participant, opportunity=d.opportunity)
    assert adj.extra["adjusted_for_opportunity"]
    res = rr.by_opportunity(d.y, d.arm, d.participant, d.opportunity)
    assert len(res.estimates) == 3 and res.heterogeneity_df == 2
    assert 0 <= res.heterogeneity_p <= 1
    json.dumps(res.to_dict())


def test_estimator_input_validation():
    with pytest.raises(ValueError):
        rr.independence_z([0, 1, 1, 0], [1, 1, 1, 1])
    with pytest.raises(ValueError):
        rr.independence_z([0, 2, 1, 0], [1, 0, 1, 0])
    with pytest.raises(ValueError):
        rr.independence_robust([0, 1, 1], [1, 0, 1], [1, 2, 3])
    with pytest.raises(ValueError):
        rr.gee_exchangeable([0, 1, 1, 0], [1, 0, 1, 0], [1, 2])


# ---------------------------------------------------------------- study
def test_run_scenario_null_and_effect():
    null = rr.run_scenario(rr.Scenario(n_participants=300, sigma_u=1.0), reps=200, seed=1)
    for v in null["estimators"].values():
        assert abs(v["bias"]) < 4 * v["bias_mcse"] + 1e-3
        assert 0.90 < v["coverage"] < 0.99
    eff = rr.run_scenario(rr.Scenario(n_participants=300, log_or=[0.6, 0.6]), reps=100, seed=2, estimators=["independence_z"])
    assert eff["estimators"]["independence_z"]["rejection_rate"] > 0.6
    par = rr.run_scenario(rr.Scenario(n_participants=300, design="parallel"), reps=20, seed=3)
    assert set(par["estimators"]) == {"independence_z", "independence_robust"}
    with pytest.raises(ValueError):
        rr.run_scenario(rr.Scenario(), reps=1)
    with pytest.raises(ValueError):
        rr.run_scenario(rr.Scenario(), reps=5, estimators=["bogus"])


def test_forced_crossover_biased_under_carryover():
    sc = rr.Scenario(n_participants=2000, p_control=[0.7, 0.7], log_or=[0.0, 0.0], carryover_log_or=0.8, allocation="alternate")
    res = rr.run_scenario(sc, reps=40, seed=4, estimators=["independence_z"])
    assert res["estimators"]["independence_z"]["bias"] < -0.03
    ind = rr.Scenario(**{**sc.__dict__, "allocation": "independent"})
    ok = rr.run_scenario(ind, reps=40, seed=4, estimators=["independence_z"])
    assert abs(ok["estimators"]["independence_z"]["bias"]) < 0.01


# ---------------------------------------------------------------- schedule
def test_schedule_balance_and_check():
    s = rr.make_schedule(10, 4, seed=1)
    assert len(s) == 10 and set(s) <= {0, 1}
    assert rr.make_schedule(8, 4, seed=1)[:4].sum() == 2
    part = np.repeat(np.arange(200), 2)
    rng = np.random.default_rng(0)
    good = rr.check_design(part, rng.integers(0, 2, 400))
    assert good.ok and good.n_reenrolments == 200
    alt = np.tile([0, 1], 200)
    bad = rr.check_design(part, alt)
    assert not bad.ok and bad.switch_rate == 1.0
    start = np.tile([0.0, 365.0], 200)
    end = np.tile([400.0, 700.0], 200)
    ov = rr.check_design(part, rng.integers(0, 2, 400), start, end)
    assert ov.overlapping_enrolments == 200 and not ov.ok
    with pytest.raises(ValueError):
        rr.make_schedule(5, 3)
    with pytest.raises(ValueError):
        rr.check_design(part, alt, start)


# ---------------------------------------------------------------- CLI
def test_cli(tmp_path, capsys):
    assert main(["compare", "--participants", "1026", "--opportunities", "2", "--p0", "0.75", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert round(out["mdd_rerand"], 3) == 0.059
    assert main(["power", "--p0", "0.75", "--n-per-arm", "1026"]) == 0
    assert "mdd" in capsys.readouterr().out
    assert main(["power", "--p0", "0.75", "--p1", "0.8"]) == 0
    assert main(["power", "--p0", "0.75"]) == 2
    assert main(["power", "--p0", "1.5", "--p1", "0.8"]) == 2
    assert main(["schedule", "--n", "6", "--seed", "1"]) == 0
    assert main(["simulate", "--participants", "60", "--reps", "5"]) == 0
    capsys.readouterr()
    f = tmp_path / "log.csv"
    with f.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["participant", "arm"])
        for i in range(50):
            w.writerow([i, 0])
            w.writerow([i, 1])
    assert main(["check", str(f)]) == 1
    assert main(["check", str(tmp_path / "missing.csv")]) == 2
    with pytest.raises(SystemExit):
        main(["simulate", "--log-or", "a,b"])


def test_registry_complete():
    assert set(ESTIMATORS) == {"independence_z", "independence_robust", "gee_exchangeable", "gls_random_intercept"}


def test_calibrate_marginal_rates():
    from scipy.special import logit

    from rerandswat.simulate import _marginal, calibrate

    pc, b = calibrate(0.75, 0.06, sigma_u=1.5)
    assert pc > 0.75  # conditional rate at u = 0 is higher than the marginal rate
    assert _marginal(logit(pc), 0.0, 1.5) == pytest.approx(0.75, abs=1e-9)
    assert _marginal(logit(pc), b, 1.5) == pytest.approx(0.81, abs=1e-9)
    d = rr.simulate(rr.Scenario(n_participants=40000, p_control=[pc], log_or=[b], sigma_u=1.5), 5)
    assert d.true_rd == pytest.approx(0.06, abs=0.003)
    assert calibrate(0.4) == (pytest.approx(0.4), 0.0)
    with pytest.raises(ValueError):
        calibrate(0.9, 0.2)


# ---------------------------------------------------------------- review regressions
def test_by_opportunity_one_arm_at_an_opportunity():
    rng = np.random.default_rng(0)
    part = np.repeat(np.arange(50), 2)
    opp = np.tile([0, 1], 50)
    y = rng.integers(0, 2, 100)
    arm = rng.integers(0, 2, 100)
    arm[opp == 1] = 1
    res = rr.by_opportunity(y, arm, part, opp)
    assert np.isnan(res.heterogeneity_p)
    small = rr.Scenario(n_participants=40)
    rr.run_scenario(small, reps=30, heterogeneity=True, estimators=["independence_z"])


def test_constant_outcome_gives_no_false_significance():
    part = np.repeat(np.arange(50), 2)
    arm = np.tile([0, 1], 50)
    y = np.ones(100)
    for f in (rr.independence_z, rr.independence_robust, rr.gee_exchangeable, rr.gls_random_intercept):
        e = f(y, arm, part)
        assert e.estimate == 0 and np.isnan(e.p_value)


def test_single_participant_and_bad_lengths_rejected():
    y = np.tile([0, 1, 1, 0], 25)
    arm = np.tile([0, 1], 50)
    with pytest.raises(ValueError):
        rr.independence_robust(y, arm, np.zeros(100))
    with pytest.raises(ValueError):
        rr.gee_exchangeable(y, arm, np.zeros(100))
    with pytest.raises(ValueError):
        rr.by_opportunity(y, arm, np.arange(100), np.zeros(99))
    mixed = np.array([1, "a"] * 50, dtype=object)
    assert rr.independence_robust(y, arm, mixed).n_participants == 2
    with pytest.raises(ValueError):
        rr.independence_z(y, arm).ci(1.5)


def test_nan_and_range_validation():
    with pytest.raises(ValueError):
        rr.Scenario(sigma_u=float("nan"))
    with pytest.raises(ValueError):
        rr.Scenario(log_or=[float("nan"), 0.0])
    with pytest.raises(ValueError):
        rr.expected_opportunities(10, 2, float("nan"))
    with pytest.raises(ValueError):
        rr.n_per_arm_two_proportions(0.75, 0.8, power=0)
    with pytest.raises(ValueError):
        rr.mdd_two_proportions(0.75, 1026, power=0.02)
    assert rr.n_per_arm_two_proportions(0.05, 0.95, 0.3) == 2
    with pytest.raises(ValueError):
        rr.compare_designs(1026.7, 2, 0.75)
    pc, b = rr.calibrate(0.75, 0.06, 50)
    assert 0 < pc < 1 and b > 0


def test_check_design_time_validation():
    with pytest.raises(ValueError):
        rr.check_design(["A", "B", "A", "B"], [1, 0, 0, 1], end=[0, 0, 1, 1])
    with pytest.raises(ValueError):
        rr.check_design(["A", "A"], [1, 0], start=[0, float("nan")], end=[10, 20])


def test_cli_check_malformed_csv(tmp_path):
    f = tmp_path / "short.csv"
    f.write_text("participant,arm\nA,1\nA\nB,0\n")
    assert main(["check", str(f)]) == 2
    g = tmp_path / "bom.csv"
    g.write_text("﻿Participant,Arm\nA,1.0\nA,0\nB,0\nB,1\n", encoding="utf-8")
    assert main(["check", str(g)]) == 0
    h = tmp_path / "half.csv"
    h.write_text("participant,arm,start\nA,1,0\n")
    assert main(["check", str(h)]) == 2
    assert main(["simulate", "--sigma-u", "nan", "--reps", "3"]) == 2
