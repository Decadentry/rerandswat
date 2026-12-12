"""rerandswat: plan and analyse re-randomisation studies within trials (SWATs).

Research and education use only.
"""

__version__ = "1.0.0"

from .estimators import (  # noqa: E402
    by_opportunity,
    gee_exchangeable,
    gls_random_intercept,
    independence_robust,
    independence_z,
)
from .power import (  # noqa: E402
    compare_designs,
    expected_opportunities,
    mdd_two_proportions,
    n_per_arm_two_proportions,
    power_two_proportions,
    weighted_target_difference,
)
from .schedule import check_design, make_schedule  # noqa: E402
from .simulate import Scenario, calibrate, simulate  # noqa: E402
from .study import run_scenario  # noqa: E402

__all__ = [
    "Scenario",
    "by_opportunity",
    "calibrate",
    "check_design",
    "compare_designs",
    "expected_opportunities",
    "gee_exchangeable",
    "gls_random_intercept",
    "independence_robust",
    "independence_z",
    "make_schedule",
    "mdd_two_proportions",
    "n_per_arm_two_proportions",
    "power_two_proportions",
    "run_scenario",
    "simulate",
    "weighted_target_difference",
]
