# rerandswat

[![tests](https://github.com/Decadentry/rerandswat/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/rerandswat/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25134318.svg)](https://doi.org/10.5281/zenodo.25134318)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)

**Plan and analyse re-randomisation studies within a trial (SWATs).** A retention intervention (a sticker on
the envelope, a reminder text, a newsletter) can often be used at every follow-up point of a host trial. In a
re-randomisation design each participant is randomised again at every *retention opportunity*, so the SWAT
enrols opportunities rather than participants. `rerandswat` gives you the planning arithmetic, a simulator for
checking an analysis plan before the SWAT starts, the recommended estimators, randomisation lists and a check
screen of the two design requirements.

It follows **Goulao B, Duncan A, Innes K, Ramsay CR, Kahan BC. Using re-randomisation designs to increase the
efficiency and applicability of retention studies within trials: a case study. *Trials* 2023;24:299.
[doi:10.1186/s13063-023-07323-y](https://doi.org/10.1186/s13063-023-07323-y)** (the Sticker SWAT in the
REFLECT dental trial). This is an independent implementation; the authors have not reviewed or endorsed it.

> Research and education use only. This is trial-methodology software, not a medical device, and it does not
> give advice about any individual trial participant.

## Install

```bash
pip install git+https://github.com/Decadentry/rerandswat
```

Python 3.10-3.12; depends on numpy and scipy only (`pip install -e ".[dev]"` adds pytest, ruff, statsmodels
and pandas for the cross-checks in the tests; `.[experiments]` adds matplotlib for the figures).

## Quickstart

```bash
# The REFLECT example: 1,026 participants, 2 questionnaires each, 75% response, 90% power
rerandswat compare --participants 1026 --opportunities 2 --p0 0.75
# -> mdd_rerand 0.0593, mdd_parallel 0.0821, relative_reduction 0.2783

# Power for a given difference, or the sample size (analysed units per arm)
rerandswat power --p0 0.75 --p1 0.80 --n-per-arm 1026
rerandswat power --p0 0.75 --p1 0.80

# Simulate 500 SWATs with correlated responses and 20% withdrawal after a missed questionnaire
rerandswat simulate --participants 1026 --p-control 0.8,0.8 --log-or 0.3,0.3 --sigma-u 1.5 --withdraw-if-not 0.2 --reps 500

# Randomisation list for one opportunity (make a new list, with a new seed, for every opportunity)
rerandswat schedule --n 20 --seed 2

# Screen an enrolment log (CSV with participant,arm[,start,end]); exit 1 if a problem is found, 2 on bad input
rerandswat check enrolments.csv
```

```python
import rerandswat as rr

d = rr.simulate(rr.Scenario(n_participants=1026, p_control=[0.8, 0.8], log_or=[0.3, 0.3], sigma_u=1.5), rng=1)
rr.independence_z(d.y, d.arm, d.participant)        # primary analysis in the paper
rr.independence_robust(d.y, d.arm, d.participant)   # sensitivity analysis: participant-robust SE
rr.by_opportunity(d.y, d.arm, d.participant, d.opportunity)  # effect at each time point + heterogeneity test
p_control_u0, log_or = rr.calibrate(0.75, 0.06, sigma_u=1.5)  # simulation inputs for 75% -> 81% population rates
```

## What it does

| Module | Contents |
|---|---|
| `power` | power, minimum detectable difference (MDD) and sample size for two proportions (pooled, unpooled, arcsine); parallel vs re-randomisation comparison with withdrawal between opportunities; weighted target difference when the effect changes over opportunities |
| `simulate` | re-randomised or parallel SWATs with participant heterogeneity (random intercept, logit scale), effects that change by opportunity, effect modification, carry-over, informative withdrawal and four allocation rules (independent, independent in blocks, forced alternation, same arm every time); each data set carries its true added-benefit risk difference; `calibrate` turns population rates into simulation inputs |
| `estimators` | independence z-test; independence linear model with participant cluster-robust (CR1) SE; linear GEE with exchangeable working correlation (sandwich SE); exchangeable GLS with model-based SE (random-intercept form); per-opportunity estimates with a cluster-robust heterogeneity test |
| `schedule` | permuted-block allocation lists; `check_design` screens for breaches of the two design requirements (overlapping enrolments, checked exactly when times are given; first-order dependence between consecutive allocations, e.g. forced alternation) |
| `study` | Monte Carlo bias, empirical and model SE, coverage, power / type I error, all with Monte Carlo standard errors |

The GEE and cluster-robust results are checked against `statsmodels` in the tests (point estimates, SEs and the
working correlation agree to at least 5 significant digits).

## Results

All numbers come from `results/*.json` (`python experiments/run_experiments.py`, seed 20261212, 2,000
replicates per simulated scenario, about 2 minutes on two CPU cores; the E5 mechanism numbers come from
`python experiments/e5_mechanism.py`). Risk differences are in percentage points.

**E1 - the paper's planning numbers are reproduced.** 1,026 participants, 2 opportunities, 75% response, 1:1,
two-sided alpha 0.05 (pooled-variance normal approximation):

| Power | Re-randomisation (2,052 opportunities) | Parallel (1,026) | Smaller by | Paper |
|---|---|---|---|---|
| 90% | 5.93 | 8.21 | 27.8% | 5.9 vs 8.2 |
| 80% | 5.16 | 7.17 | 28.1% | 5.2 vs 7.2 |

The paper summarises the gain as an effect size "around 28% smaller".

The unpooled and arcsine formulas give 5.92/8.19 (90%) and 5.15/7.15 (80%). Extensions at 90% power: using all
three REFLECT follow-ups would give 3,078 opportunities and an MDD of 4.88 (40.6% smaller than parallel); with
90% or 80% retention between opportunities the two-opportunity MDD becomes 6.07 or 6.23.

**E2 - with independent re-randomisation and no carry-over every estimator was valid** under correlated
responses (participant SD 0 to 3 on the logit scale, 75% population response): type I error 3.9% to 6.3% and
95% CI coverage 93.7% to 96.2% across 16 estimator-scenario cells (Monte Carlo SE about 0.5%; the
highest, 6.3% for the random-intercept GLS at participant SD 2, is 2.4 MCSE above 5%).

**E3 - simulated power matches the formula.** True difference 5.93 points (population rates 75% vs 80.9%,
participant SD 1.5): re-randomisation 89.2% (1,783 of 2,000; independence z-test, MCSE 0.7) vs 90.0% from the formula; parallel
SWAT 62.9% (MCSE 1.1) vs 63.0%.

**E4 - when the intervention only works the first time.** With a 6-point effect at the first opportunity and
none at the second, the re-randomisation estimand (average over opportunities) is 3.0 points; all four
estimators were unbiased for it (|bias| <= 0.03 points), but its power was 37.0%, lower than the 64.1% of a
parallel SWAT that estimates the first-time effect (6.0 points). The cluster-robust test of different effects
at the two opportunities had 36.8% power (its type I error with equal, zero effects was 4.5%). With informative
withdrawal (50% leave after a missed questionnaire, 2% after a returned one) the estimators stayed unbiased in
all four effect scenarios, including one where the effect varies with the participant's response propensity
(true effects 10.1 and 3.2 points at the two opportunities). This is the case the paper warns
about ("unless the intervention effect is drastically reduced in subsequent retention opportunities").

**E5 - what goes wrong when the design is not followed, or when there is carry-over** (1,026 x 2, participant
SD 1.5 on the logit scale unless stated). In every row the *added-benefit* estimand is zero: receiving the
intervention at an opportunity does not change the response at that opportunity. In the carry-over rows the
intervention does have a lagged effect (log-odds 0.8 on the *next* response, +9.6 points), which is not part of this
estimand.

| Scenario | Independence z-test | Independence + robust SE | GEE exchangeable | Random-intercept GLS |
|---|---|---|---|---|
| Independent allocation, carry-over 0.8 | bias 0.08, rejections 5.1% | 0.08, 5.0% | **-1.09, 9.6%** | **-1.09, 9.3%** |
| Independent allocation, carry-over 0.4 | 0.00, 4.2% | 0.00, 4.4% | **-0.66, 6.1%** | **-0.66, 6.2%** |
| carry-over 0.8, participant SD 0 (post hoc) | -0.03, 5.2% | -0.03, 5.3% | 0.01, 5.3% | 0.01, 5.3% |
| carry-over 0.8, participant SD 3 (post hoc) | 0.02, 4.5% | 0.02, 4.5% | **-1.67, 17.3%** | **-1.67, 17.5%** |
| Forced alternation, carry-over 0.4 | **-2.66, 25.4%** | **-2.66, 36.2%** | **-2.66, 36.2%** | **-2.66, 36.2%** |
| Same arm every time (participant SD 3) | 0.00, **12.0%** | 0.00, 4.8% | 0.00, 4.8% | 0.00, 4.8% |

(bias in percentage points against the added-benefit estimand, then the rate of rejecting "no effect"; all rows in
`results/e5_violations.json`). Why GEE and the random-intercept GLS move: with an exchangeable working correlation
they add a within-participant (crossover-like) comparison, weighted by the estimated correlation. For a participant
who had the intervention first and control second, the control response carries the lagged boost, so the
within-participant contrast is pulled down by about half the carry-over (-4.9 points among participants who
switched arms, `results/e5_mechanism.json`). The bias therefore vanishes with no
participant heterogeneity and grows with it. The independence estimators use only the between-arm comparison at
each opportunity and stay unbiased. This is one setting consistent with the paper's advice to avoid mixed models
and GEE, and it matches the mechanism described by Kahan et al. (*BMC Med Res Methodol* 2021;21:235,
[doi:10.1186/s12874-021-01433-4](https://doi.org/10.1186/s12874-021-01433-4); *Stat Methods Med Res*
2022;31:1342-1354, [doi:10.1177/09622802221094140](https://doi.org/10.1177/09622802221094140)), whose
"per-episode added-benefit" estimand is the one used here. Carry-over 0.8 is a stress value; the GLS and GEE share the same point estimate by construction, so their columns are not independent
evidence. The SD 0 and SD 3 carry-over rows were added after the experiment plan was written. Forced alternation
broke every estimator. When the allocation is in effect per participant, the naive z-test is too optimistic and
the cluster-robust SE is needed.

**E6 - published retention effects as targets** (Goulao et al. *J Clin Epidemiol* 2020;122:35-41,
[doi:10.1016/j.jclinepi.2020.01.018](https://doi.org/10.1016/j.jclinepi.2020.01.018)), 75% baseline:

| Intervention (effect) | Power, parallel 1,026 | Power, re-randomised 2,052 | Total units for 80% power |
|---|---|---|---|
| Theory-informed letter (+7.0) | 78.0% | 97.2% | 1,080 |
| Letter, pooled (+3.4) | 25.1% | 44.5% | 4,852 |
| Trial-logo sticker (+1.4) | 7.5% | 11.1% | 29,464 |
| Newsletter (+0.8) | 4.8% | 6.2% | 90,988 |

These are point estimates from single studies with wide intervals (sticker 95% CI -7.2 to 10.0; the letter's
replication found +1.0, CI -3.2 to 5.3), so treat the powers as illustrations, not forecasts.

![MDD by opportunities](docs/figures/mdd_by_opportunities.png)
![Type I error under design violations](docs/figures/type1_violations.png)

## Comparison with the paper

* **Reproduces** every planning number in the paper (E1).
* **Extends** it with simulation evidence for the analysis advice (E2-E5), a heterogeneity test, a design
  checker and published effect sizes (E6). The paper itself reports no simulation; the REFLECT Sticker SWAT
  results are not used here (we did not find published results).
* **Differs**: our GLS estimator is the random-intercept form with moment-based variance components, not a
  REML-fitted mixed model (the tests require agreement with `statsmodels` MixedLM within 0.5 percentage points on
  the point estimate and 5% on the SE); our models are linear in the risk difference, matching the paper's
  difference in response rates.

## Limitations

* Simulation results hold for the scenarios simulated (two to three opportunities, the stated withdrawal and
  heterogeneity models); they are not a general proof.
* Carry-over and effect modification are modelled on the logit scale only.
* Power formulas assume a constant effect unless you pass a weighted target difference.
* No real SWAT data are analysed.

## How to cite

Please cite the software and the paper it follows:

Boustani Hezarani H. rerandswat: plan and analyse re-randomisation studies within trials (v1.0.0). Zenodo; 2026.
doi:10.5281/zenodo.25134319 (all versions: doi:10.5281/zenodo.25134318). See `CITATION.cff`.

Technical note (4 pages, CC BY 4.0): [doi:10.5281/zenodo.25134366](https://doi.org/10.5281/zenodo.25134366)
(also `docs/technical_note.pdf`).


Goulao B, Duncan A, Innes K, Ramsay CR, Kahan BC. Using re-randomisation designs to increase the efficiency and
applicability of retention studies within trials: a case study. *Trials* 2023;24:299.
doi:10.1186/s13063-023-07323-y

## Acknowledgement

Built on the design, worked example and analysis recommendations of Goulao et al. (2023) and the
re-randomisation methodology papers they cite. All code is new and released under the MIT licence.

Copyright (c) 2026 Hossein Boustani Hezarani / Decadentry.
