"""Post-hoc: size of the lagged carry-over effect and of the within-participant contrast (E5 explanation).

Writes results/e5_mechanism.json. One large simulated SWAT (200,000 participants, seed 1).
"""

import json
from pathlib import Path

import numpy as np
from scipy.special import logit

import rerandswat as rr
from rerandswat.simulate import _marginal

pc, _ = rr.calibrate(0.75, 0.0, 1.5)
a = logit(pc)
lagged = _marginal(a, 0.8, 1.5) - _marginal(a, 0.0, 1.5)
d = rr.simulate(rr.Scenario(n_participants=200_000, p_control=[pc, pc], log_or=[0, 0], sigma_u=1.5, carryover_log_or=0.8), 1)
first = {p: (arm, y) for p, arm, y in zip(d.participant[d.opportunity == 0], d.arm[d.opportunity == 0], d.y[d.opportunity == 0], strict=True)}
diffs = []
for p, arm, y in zip(d.participant[d.opportunity == 1], d.arm[d.opportunity == 1], d.y[d.opportunity == 1], strict=True):
    a0, y0 = first[p]
    if a0 != arm:
        diffs.append((y0 - y) if a0 == 1 else (y - y0))
out = {
    "population_control_rate": 0.75,
    "sigma_u": 1.5,
    "carryover_log_or": 0.8,
    "lagged_effect_on_next_response_rd": float(lagged),
    "within_participant_contrast_switchers_rd": float(np.mean(diffs)),
    "n_switchers": len(diffs),
}
Path(__file__).resolve().parents[1].joinpath("results", "e5_mechanism.json").write_text(json.dumps(out, indent=2))
print(out)
