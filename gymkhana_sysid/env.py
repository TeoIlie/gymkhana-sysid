"""Shared anchor for the STD parameter dict used across the sysid module.

Both `dataset.py` (needs `R_w` to convert VESC `rs_core_speed` [m/s] into
wheel angular speed [rad/s] for the 9-wide `init_state`) and `rollout.py`
(passes the dict to `GKEnv` as `config["params"]`) must reference the
**same** `R_w`. If they diverge, every reset spawns the sim at
`omega ≠ v/R_w` and tire params silently absorb the synthetic mismatch.

The starting parameters are this repo's own copy, not `GKEnv`'s defaults, so
upgrading gymkhana can't change a study's baseline.
"""

from importlib.metadata import version
from pathlib import Path

import yaml

PARAMS_DIR = Path(__file__).parent / "params"

with (PARAMS_DIR / "f1tenth_std.yaml").open() as _f:
    SYSID_PARAMS: dict = yaml.safe_load(_f)

# Recorded with every study: results depend on the simulator version.
GYMKHANA_VERSION: str = version("gymkhana")
