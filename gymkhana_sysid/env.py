"""Starting STD parameters and fixed constants shared across the sysid module.

`ERPM_WHEEL_RADIUS` and the `R_w` parameter are different things. The first is
a fixed constant for reading the recorded wheel speed. The second is an
effective value tuned to make the simulator match the data. They may differ.

The starting parameters are this repo's own copy, not `GKEnv`'s defaults, so
upgrading gymkhana can't change a study's baseline.
"""

from importlib.metadata import version
from pathlib import Path

import yaml

PARAMS_DIR = Path(__file__).parent / "params"

with (PARAMS_DIR / "f1tenth_std.yaml").open() as _f:
    SYSID_PARAMS: dict = yaml.safe_load(_f)

# [m] Converts the recorded wheel speed `rs_core_speed` (ERPM / speed_to_erpm_gain) to rad/s. The real wheel's rotation
# doesn't depend on the parameters being tested, so never replace this with a tuned `R_w`. 0.0434 is the value the
# existing fits were made with, not a measurement. Changing it changes every loss, so it needs a new baseline and fits.
ERPM_WHEEL_RADIUS = 0.0434

# Recorded with every study: results depend on the simulator version.
GYMKHANA_VERSION: str = version("gymkhana")
