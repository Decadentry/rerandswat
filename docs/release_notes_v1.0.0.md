rerandswat v1.0.0 - first public release.

Python library and CLI to plan and analyse re-randomisation studies within a trial (SWATs) for retention interventions, following Goulao et al. (Trials 2023; doi:10.1186/s13063-023-07323-y).

- Power, minimum detectable difference and sample size; parallel vs re-randomisation comparison (reproduces the paper's 5.9/5.2 vs 8.2/7.2 percentage points).
- Simulator with participant heterogeneity, changing effects, carry-over, informative withdrawal and four allocation rules; per-data-set true added-benefit estimand.
- Independence z-test, cluster-robust, GEE exchangeable and random-intercept GLS estimators; per-opportunity heterogeneity test.
- Randomisation lists and an enrolment-log screen for the two design requirements.
- Pre-specified simulation study (results/*.json) and a 4-page technical note (attached).

Research and education use only; not a medical device. Independent implementation, not endorsed by the paper's authors.
