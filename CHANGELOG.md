# Changelog

## 1.0.0 - 2026-12-12
First public release.
- Power, minimum detectable difference and sample size for two proportions; parallel vs re-randomisation SWAT comparison with withdrawal between opportunities; weighted target difference.
- Simulator for re-randomised and parallel SWATs (participant heterogeneity, changing effects, effect modification, carry-over, informative withdrawal, four allocation rules) with per-data-set true estimand; `calibrate` for population rates.
- Estimators: independence z-test, independence + cluster-robust SE, linear GEE exchangeable, random-intercept GLS, per-opportunity estimates with heterogeneity test.
- Randomisation lists and a design-requirement checker; CLI `rerandswat power | compare | simulate | schedule | check`.
- Pre-specified experiments E1-E6 (`experiments/run_experiments.py`, results in `results/`), figures and a technical note (docs/technical_note.pdf).
