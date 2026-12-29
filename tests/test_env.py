"""Tests for gymkhana_sysid.env (starting parameters and recorded simulator version)."""

import gymkhana
from gymkhana.envs.gymkhana_env import GKEnv

from gymkhana_sysid.env import GYMKHANA_VERSION, SYSID_PARAMS


def test_starting_params_have_every_key_the_simulator_expects():
    """Values may differ from the installed gymkhana, but a missing key would reach the dynamics as NaN."""
    missing = set(GKEnv.f1tenth_std_vehicle_params()) - set(SYSID_PARAMS)
    assert not missing


def test_recorded_version_is_the_imported_simulator():
    assert GYMKHANA_VERSION == gymkhana.__version__
