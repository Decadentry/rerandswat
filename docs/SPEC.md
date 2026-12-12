# rerandswat - specification (written before the experiments, 12 Dec 2026)

## Problem
Retention interventions in studies within a trial (SWATs) can often be used at every follow-up point of the
host trial. Goulao et al. (Trials 2023;24:299, doi:10.1186/s13063-023-07323-y) propose re-randomising
participants at each retention opportunity and illustrate it with the Sticker SWAT in the REFLECT dental trial
(1,026 participants, annual postal questionnaires, 75% response in year 1). The paper gives the planning
arithmetic and the recommended analysis (independence estimators, optionally with cluster-robust errors;
mixed models and GEE "can lead to bias in certain settings"), but no software.

## Method of the paper (our words)
* Sample size: the usual two-proportion calculation, applied to retention opportunities instead of
  participants. REFLECT years 2-3: 2,052 opportunities vs 1,026 participants for a parallel SWAT.
  Stated minimum detectable differences: 5.9% (90% power) and 5.2% (80%) vs 8.2% and 7.2%; about 28% smaller.
* Design requirements: (a) no re-enrolment before the previous SWAT follow-up closes; (b) independent
  randomisations for the same participant.
* Analysis: z-test for a difference in proportions treating every letter as independent; sensitivity
  analysis with participant-robust standard errors; subgroup analysis by time point (treatment-by-period
  interaction).

## What rerandswat adds (the "edges")
1. Library + CLI for power / MDD / sample size (pooled, unpooled, arcsine), design comparison with drop-out
   between opportunities, and the weighted target difference when the effect changes over opportunities.
2. A simulator of re-randomised (and parallel) SWATs with participant heterogeneity (random intercept on the
   logit scale), effects that change by opportunity, effect modification by response propensity, carry-over,
   informative withdrawal, and four allocation rules (independent simple / blocked, forced alternation,
   fixed per participant). Every simulated data set carries its own true added-benefit risk difference
   (both potential outcomes from one uniform draw).
3. Estimators: independence z-test, independence OLS + CR1 cluster-robust SE, linear GEE exchangeable
   (sandwich SE), exchangeable GLS with model-based SE (random-intercept form), per-opportunity estimates and a
   cluster-robust heterogeneity test. Cross-checked against statsmodels in the tests.
4. Randomisation schedule generator (permuted blocks, one list per opportunity) and a checker for the two
   design requirements (overlapping enrolments; dependence of consecutive allocations).
5. Calibration helper: conditional simulation parameters that give requested marginal (population) rates.

## Pre-specified experiments (results/*.json; seed 20261212; 2,000 replicates unless stated)
* E1 Reproduce the paper's planning numbers (all three methods; 80/90% power); extensions: 3 opportunities
  (all REFLECT follow-ups), retention 0.9/0.8 between opportunities.
* E2 Null scenarios (no effect), REFLECT size (1,026 x 2, marginal 75%), participant SD sigma_u in
  {0, 1, 2, 3} on the logit scale: type I error, bias, SE ratio, coverage of all four estimators.
* E3 Power by simulation vs the closed form: constant marginal RD 5.93% (the 90% MDD), sigma_u = 1.5,
  re-randomisation vs parallel (parallel analysed at the first opportunity only).
* E4 Effect only at the first opportunity (re-exposure fades) + informative withdrawal + effect modification:
  bias of each estimator against the added-benefit estimand; power of the heterogeneity test.
* E5 Design violations: forced alternation with carry-over (logit 0, 0.4, 0.8); allocation fixed per
  participant (same arm every time): bias, SE validity, type I error.
* E6 Published SWAT effects as targets (Goulao et al. J Clin Epidemiol 2020;122:35-41,
  doi:10.1016/j.jclinepi.2020.01.018: sticker +1.4%, letter +7.0%, newsletter +0.8%, pooled letter +3.4%):
  closed-form power with 1,026 and 2,052 units and opportunities needed for 80/90% power.

## Acceptance criteria
* Tests pass on Python 3.10-3.12; ruff clean; E1 reproduces 5.9/5.2/8.2/7.2 after rounding.
* Every number in README / note comes from results/*.json; MCSE reported for simulation summaries.

## Data and licence
No data: simulation only. Code MIT. Not a medical device; research and education use only.

## Repo
`rerandswat` - "Plan and analyse re-randomisation studies within trials (SWATs): power, simulation and
estimators for retention interventions used at several follow-up points". Topics: randomised-trials,
trial-methodology, study-within-a-trial, re-randomisation, sample-size, simulation-study, retention,
dental-trials, oral-health, python.

## Amendments after the experiments were first run (12 Dec 2026, after the S4 review)
* E5: two carry-over scenarios with independent allocation and participant SD 0 and 3 were added post hoc to
  explain the GEE/GLS bias seen in the pre-specified carry-over rows (labelled "post hoc" in README and JSON keys).
  Note: the independent-allocation carry-over rows at SD 1.5 (logit 0, 0.4, 0.8) were run alongside the
  alternation rows from the first run, although only the alternation rows were named above.
* E4: the effect-modification scenario was renamed `first_larger_withdrawal_effect_modification` (its second
  opportunity effect is not zero); a null check of the heterogeneity test was added; all scenarios now report the
  true effect by opportunity.
* Monte Carlo SE added for the empirical SE.
