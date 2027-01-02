"""FastRollout must reproduce the real Gym-Khana environment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gymkhana.envs.gymkhana_env import GKEnv

from gymkhana_sysid.dataset import CHANNELS, Window, load_dataset, mirror_window
from gymkhana_sysid.env import SYSID_PARAMS
from gymkhana_sysid.fast_rollout import FastRollout, to_loss_channels
from gymkhana_sysid.loss import CHANNEL_PRIORITIES, dataset_loss

from .gkenv_rollout import GKEnvRollout

N = 150
REAL_BAG = (
    Path(__file__).parents[1]
    / "bags"
    / "f1tenth_std_covers_v2_params"
    / "normal_driving_low_fric"
    / "1-normal_100Hz.npz"
)
YAW_KEYS = {"yaw", "pose_theta"}


def _window(t0_idx: int, steer, speed, v0: float, yaw0: float = 0.0) -> Window:
    omega0 = v0 / SYSID_PARAMS["R_w"]
    zeros = np.zeros(N + 1)
    return Window(
        t0_idx=t0_idx,
        init_state=np.array([1.0, -2.0, 0.05, v0, yaw0, 0.2, 0.02, omega0, omega0]),
        cmd_steer=np.broadcast_to(np.asarray(steer, dtype=float), (N,)).copy(),
        cmd_speed=np.broadcast_to(np.asarray(speed, dtype=float), (N,)).copy(),
        real_v_x=zeros,
        real_v_y=zeros,
        real_yaw_rate=zeros,
        real_a_x=zeros,
        real_omega=zeros,
        real_pose=np.zeros((N + 1, 2)),
        real_yaw=zeros,
        real_beta=zeros,
        is_mirrored=False,
    )


@pytest.fixture(scope="module")
def windows() -> list[Window]:
    s = np.linspace(0, 1, N)
    return [
        _window(0, 0.2, 3.0, v0=3.0, yaw0=3.1),  # left, yaw crosses pi
        _window(50, -0.2, 3.0, v0=3.0, yaw0=0.05),  # right, yaw crosses 0
        _window(100, 0.05, 5.0, v0=1.0),  # accelerating
        _window(150, 0.05, 0.5, v0=4.0),  # braking
        _window(200, 0.3 * np.sin(4 * np.pi * s), 2.0 + s, v0=2.0),  # changing commands
    ]


@pytest.fixture(scope="module")
def reference():
    with GKEnvRollout(SYSID_PARAMS) as r:
        yield r


PARAM_SETS = {
    "default": dict(SYSID_PARAMS),
    "covers_v2": GKEnv.f1tenth_std_covers_v2_params(),
    "bang_bang_steering": {**SYSID_PARAMS, "T_steer": 0.0},
}


def _assert_same(fast: dict, ref: dict) -> None:
    assert fast.keys() == ref.keys()
    for key in ref:
        assert fast[key].shape == ref[key].shape, key
        diff = fast[key] - ref[key]
        if key in YAW_KEYS:
            diff = np.arctan2(np.sin(diff), np.cos(diff))
        # GKEnv observations are float32, and a_x divides that rounding by dt.
        atol = 1e-2 if key == "a_x" else 1e-3
        assert np.max(np.abs(diff)) < atol, f"{key}: max diff {np.max(np.abs(diff)):.2e}"


@pytest.mark.parametrize("name", PARAM_SETS)
def test_matches_gkenv(windows, reference, name):
    reference.set_params(PARAM_SETS[name])
    fast = FastRollout(PARAM_SETS[name], dt=reference.dt)
    sims, traces = fast.run_all(windows), fast.run_debug_all(windows)
    assert set(sims[0]) == set(CHANNELS)
    for w, sim, trace in zip(windows, sims, traces, strict=True):
        expected = reference.run_debug(w)
        _assert_same(trace, expected)
        _assert_same(sim, to_loss_channels(expected))
        # Spell out the two channels that aren't a plain copy, since both sides above share the conversion.
        np.testing.assert_allclose(sim["omega"], (expected["omega_front"] + expected["omega_rear"]) / 2, atol=1e-3)
        np.testing.assert_allclose(sim["pose"].T, [expected["pose_x"], expected["pose_y"]], atol=1e-3)


@pytest.mark.parametrize("name", ["default", "covers_v2"])
def test_loss_matches_gkenv_on_real_bag(reference, name):
    """1-normal reaches about 50 degrees of slip. Don't use 2-drift: rounding changes its loss."""
    ds = load_dataset(str(REAL_BAG), stride_s=2.0)  # fewer windows, because GKEnv is slow
    reference.set_params(PARAM_SETS[name])
    expected, expected_channels = dataset_loss((to_loss_channels(reference.run_debug(w)) for w in ds.windows), ds)
    total, channels = dataset_loss(FastRollout(PARAM_SETS[name], ds.dt).run_all(ds.windows), ds)
    assert channels == pytest.approx(expected_channels, rel=1e-5)
    # The loss is a sum of logs: that relative tolerance on every MSE is this absolute one on the loss.
    assert total == pytest.approx(expected, abs=1e-5 * sum(CHANNEL_PRIORITIES.values()))


def test_mirrored_window_gives_mirrored_result():
    # Starts straight: the shift terms break exact left/right symmetry, so allow small differences.
    w = _window(0, 0.15, 3.0, v0=3.0)
    w.init_state[:] = [0, 0, 0, 3.0, 0, 0, 0, *w.init_state[7:]]
    sim, mirrored = FastRollout().run_all([w, mirror_window(w)])
    for ch in ("v_x", "a_x", "omega"):
        np.testing.assert_allclose(mirrored[ch], sim[ch], rtol=0.1, atol=2e-2, err_msg=ch)
    for ch in ("v_y", "yaw_rate", "yaw", "beta"):
        np.testing.assert_allclose(mirrored[ch], -sim[ch], rtol=0.05, atol=2e-2, err_msg=ch)
    np.testing.assert_allclose(mirrored["pose"], sim["pose"] * [1, -1], rtol=2e-2, atol=2e-2)


def test_is_deterministic(windows):
    fast = FastRollout()
    for a, b in zip(fast.run_all(windows), fast.run_all(windows), strict=True):
        for ch in CHANNELS:
            np.testing.assert_array_equal(a[ch], b[ch])


def test_set_params_changes_output(windows):
    fast = FastRollout()
    before = fast.run_all(windows)[0]["yaw_rate"]
    fast.set_params({**SYSID_PARAMS, "tire_p_dy1": 0.5 * SYSID_PARAMS["tire_p_dy1"]})
    assert np.max(np.abs(fast.run_all(windows)[0]["yaw_rate"] - before)) > 1e-3


def test_results_keep_window_order(windows):
    fast = FastRollout()
    forward, backward = fast.run_all(windows), fast.run_all(windows[::-1])
    for a, b in zip(forward, backward[::-1], strict=True):
        for ch in CHANNELS:
            np.testing.assert_array_equal(a[ch], b[ch])


def test_non_finite_window_raises(windows):
    bad = _window(777, np.nan, 3.0, v0=3.0)
    with pytest.raises(FloatingPointError, match="t0_idx=777"):
        FastRollout().run_all([*windows, bad])


def test_no_windows():
    assert FastRollout().run_all([]) == []
    assert FastRollout().run_debug_all([]) == []


@pytest.mark.parametrize("key", ["s_max", "a_max", "R_w", "T_steer"])
def test_missing_param_raises(key):
    params = {k: v for k, v in SYSID_PARAMS.items() if k != key}
    with pytest.raises(ValueError, match=f"'{key}'"):
        FastRollout(params)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None, "0.4"])
def test_non_numeric_or_non_finite_param_raises(value):
    with pytest.raises(ValueError, match="'s_max'"):
        FastRollout({**SYSID_PARAMS, "s_max": value})


def test_all_bad_params_are_named():
    params = {k: v for k, v in SYSID_PARAMS.items() if k not in ("a_max", "s_max")}
    with pytest.raises(ValueError, match=r"\['a_max', 's_max'\]"):
        FastRollout(params)


def test_rejected_params_leave_the_rollout_unchanged(windows):
    fast = FastRollout()
    before = fast.run_all(windows)
    with pytest.raises(ValueError):
        fast.set_params({k: v for k, v in SYSID_PARAMS.items() if k != "s_max"})
    for a, b in zip(before, fast.run_all(windows), strict=True):
        for ch in CHANNELS:
            np.testing.assert_array_equal(a[ch], b[ch])


def test_unknown_extra_param_is_accepted():
    FastRollout({**SYSID_PARAMS, "not_a_gymkhana_param": 1.0})
