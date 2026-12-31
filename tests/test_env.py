"""Tests for gymkhana_sysid.env (recorded simulator version)."""

import gymkhana

from gymkhana_sysid.env import GYMKHANA_VERSION


def test_recorded_version_is_the_imported_simulator():
    assert GYMKHANA_VERSION == gymkhana.__version__
