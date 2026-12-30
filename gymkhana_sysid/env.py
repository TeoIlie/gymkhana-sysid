"""Shared anchor for the STD parameter dict used across the sysid module.

The default `R_w` applies to the initial view of a recorded window. Replay,
loss and validation use the tested wheel radius to convert the original
VESC speed from m/s to rad/s, including when one study reuses the same bag.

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
