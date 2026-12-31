"""Unit tests for gymkhana_sysid.loss.

Tests are pure: synthetic Window/Dataset objects and synthetic sim dicts —
no env, no rollout. Rollout integration is verified separately.

Coverage:
  - window_mse: identity, warmup slicing, per-channel values, pose, angle wrapping.
  - log_loss / relative_error: known values, floors, scale invariance.
  - dataset_loss: identity, warmup_s→steps conversion, mean across windows before the log,
    mirror invariance under sign-symmetric sim signals.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from gymkhana_sysid import loss as loss_module
from gymkhana_sysid.dataset import CHANNELS, Dataset, Window, mirror_window
from gymkhana_sysid.loss import (
    CHANNEL_FLOORS,
    CHANNEL_PRIORITIES,
    dataset_loss,
    log_loss,
    relative_error,
    window_mse,
)

DT = 0.01
N = 150  # cmd length; real signals are N+1 = 151
WARMUP_S = 0.2
WARMUP_STEPS = int(round(WARMUP_S / DT))  # 20


def _make_window(rng: np.random.Generator, t0_idx: int = 0) -> Window:
    return Window(
        t0_idx=t0_idx,
        init_state=np.array(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 20.0, 20.0]
        ),  # omega values arbitrary; loss tests don't read init_state
        cmd_steer=rng.normal(0, 0.1, N),
        cmd_speed=rng.normal(2.0, 0.2, N),
        real_v_x=rng.normal(2.0, 0.5, N + 1),
        real_v_y=rng.normal(0.0, 0.3, N + 1),
        real_yaw_rate=rng.normal(0.0, 0.5, N + 1),
        real_a_x=rng.normal(0.0, 1.0, N + 1),
        real_omega=rng.normal(20.0, 2.0, N + 1),
        real_pose=rng.normal(0.0, 1.0, (N + 1, 2)),
        real_yaw=rng.normal(0.0, 0.3, N + 1),
        real_beta=rng.normal(0.0, 0.1, N + 1),
        is_mirrored=False,
    )


def _sim_from_real(window: Window) -> dict[str, np.ndarray]:
    return {
        "yaw_rate": window.real_yaw_rate.copy(),
        "v_y": window.real_v_y.copy(),
        "a_x": window.real_a_x.copy(),
        "v_x": window.real_v_x.copy(),
        "omega": window.real_omega.copy(),
        "pose": window.real_pose.copy(),
        "yaw": window.real_yaw.copy(),
        "beta": window.real_beta.copy(),
    }


# ---------- window_mse ----------


def test_window_mse_identity():
    w = _make_window(np.random.default_rng(1))
    mse = window_mse(_sim_from_real(w), w, WARMUP_STEPS)
    assert set(mse) == set(CHANNELS)
    assert all(v == 0.0 for v in mse.values())


def test_window_mse_warmup_region_is_ignored():
    w = _make_window(np.random.default_rng(2))
    sim = _sim_from_real(w)
    for ch in CHANNELS:
        sim[ch][:WARMUP_STEPS] += 1e6
    assert all(v == 0.0 for v in window_mse(sim, w, WARMUP_STEPS).values())


def test_window_mse_per_channel_values():
    w = _make_window(np.random.default_rng(4))
    sim = _sim_from_real(w)
    # Angular offsets kept small so wrapped == raw.
    offsets = {
        "yaw_rate": 0.1,
        "v_y": 0.2,
        "a_x": 0.3,
        "v_x": 0.4,
        "omega": 1.0,
        "pose": 0.5,
        "yaw": 0.05,
        "beta": 0.05,
    }
    for ch, off in offsets.items():
        sim[ch][WARMUP_STEPS:] += off  # broadcasts onto both pose columns
    mse = window_mse(sim, w, WARMUP_STEPS)
    for ch, off in offsets.items():
        assert mse[ch] == pytest.approx(off**2, rel=1e-9)


def test_window_mse_pose_is_mean_over_both_axes():
    """pose is (N+1, 2): its MSE is ½ · mean(Δx² + Δy²). Unequal offsets show a different split."""
    w = _make_window(np.random.default_rng(10))
    sim = _sim_from_real(w)
    dx, dy = 0.3, 0.7
    sim["pose"][WARMUP_STEPS:, 0] += dx
    sim["pose"][WARMUP_STEPS:, 1] += dy
    mse = window_mse(sim, w, WARMUP_STEPS)
    assert mse["pose"] == pytest.approx(0.5 * (dx**2 + dy**2), rel=1e-9)
    assert all(mse[ch] == 0.0 for ch in CHANNELS if ch != "pose")


@pytest.mark.parametrize("ch", ["yaw", "beta"])
def test_window_mse_angular_wrap_near_pi(ch):
    """+π−ε vs −π+ε: plain MSE would be ~(2π)²; wrapped must be ~(2ε)²."""
    w = _make_window(np.random.default_rng(20))
    sim = _sim_from_real(w)
    eps = 0.05
    getattr(w, f"real_{ch}")[WARMUP_STEPS:] = np.pi - eps
    sim[ch][WARMUP_STEPS:] = -np.pi + eps
    assert window_mse(sim, w, WARMUP_STEPS)[ch] == pytest.approx((2 * eps) ** 2, rel=1e-6)


@pytest.mark.parametrize("ch", ["yaw", "beta"])
def test_window_mse_angular_wrap_matches_plain_mse_for_small_residual(ch):
    w = _make_window(np.random.default_rng(21))
    sim = _sim_from_real(w)
    off = 0.03
    sim[ch][WARMUP_STEPS:] += off
    assert window_mse(sim, w, WARMUP_STEPS)[ch] == pytest.approx(off**2, rel=1e-9)


def test_window_mse_rejects_wrong_shape():
    w = _make_window(np.random.default_rng(22))
    sim = _sim_from_real(w)
    sim["v_x"] = sim["v_x"][:-1]
    with pytest.raises(AssertionError, match="v_x"):
        window_mse(sim, w, WARMUP_STEPS)


# ---------- log_loss / relative_error ----------


def test_log_loss_known_value():
    mse = {ch: 0.5 * (i + 1) for i, ch in enumerate(CHANNELS)}
    expected = sum(CHANNEL_PRIORITIES[ch] * math.log(mse[ch] + CHANNEL_FLOORS[ch]) for ch in CHANNELS)
    assert log_loss(mse) == pytest.approx(expected, rel=1e-12)


def test_log_loss_is_finite_for_a_perfect_fit():
    assert math.isfinite(log_loss({ch: 0.0 for ch in CHANNELS}))


def test_log_loss_uses_priorities(monkeypatch):
    mse = {ch: 1.0 for ch in CHANNELS}
    halved = dict(mse, v_y=0.5)
    gain = log_loss(mse) - log_loss(halved)
    monkeypatch.setitem(loss_module.CHANNEL_PRIORITIES, "v_y", 2.0)
    assert log_loss(mse) - log_loss(halved) == pytest.approx(2 * gain, rel=1e-12)


def test_rescaling_a_channel_keeps_the_ranking(monkeypatch):
    """Changing a channel's units (and its floor with them) shifts every loss by the same constant."""
    a = {ch: 1.0 for ch in CHANNELS} | {"omega": 400.0, "v_y": 0.30}
    b = {ch: 1.0 for ch in CHANNELS} | {"omega": 300.0, "v_y": 0.45}
    before = log_loss(a) - log_loss(b)
    scale = 1e-4  # e.g. omega in another unit
    monkeypatch.setitem(loss_module.CHANNEL_FLOORS, "omega", CHANNEL_FLOORS["omega"] * scale)
    after = log_loss(dict(a, omega=a["omega"] * scale)) - log_loss(dict(b, omega=b["omega"] * scale))
    assert after == pytest.approx(before, rel=1e-9)


def test_relative_error_is_the_geometric_mean_ratio():
    ref = {ch: 1.0 for ch in CHANNELS}
    # Two channels at a quarter of their error, the rest unchanged: (1/4)^(2/8) of the typical MSE.
    better = dict(ref, v_x=(1.0 + CHANNEL_FLOORS["v_x"]) / 4 - CHANNEL_FLOORS["v_x"])
    better["yaw"] = (1.0 + CHANNEL_FLOORS["yaw"]) / 4 - CHANNEL_FLOORS["yaw"]
    assert relative_error(log_loss(better), log_loss(ref)) == pytest.approx(0.25 ** (2 / len(CHANNELS)), rel=1e-9)
    assert relative_error(log_loss(ref), log_loss(ref)) == 1.0


# ---------- dataset_loss ----------


def _make_dataset(windows: list[Window]) -> Dataset:
    return Dataset(
        windows=windows,
        dt=DT,
        n_candidates=len(windows),
        n_dropped_low_speed=0,
        n_dropped_nonfinite=0,
    )


PERFECT = log_loss({ch: 0.0 for ch in CHANNELS})


def test_dataset_loss_identity():
    rng = np.random.default_rng(6)
    ds = _make_dataset([_make_window(rng, t0_idx=i * 10) for i in range(3)])
    total, mse = dataset_loss(map(_sim_from_real, ds.windows), ds, warmup_s=WARMUP_S)
    assert total == pytest.approx(PERFECT)
    assert all(v == 0.0 for v in mse.values())


def test_dataset_loss_warmup_seconds_to_steps_conversion():
    # dt=0.01, N+1=151 → warmup_s=1.50 drops 150 samples, scoring 1.
    w = _make_window(np.random.default_rng(7))
    ds = _make_dataset([w])

    def rollout_perturb_early(window: Window) -> dict[str, np.ndarray]:
        sim = _sim_from_real(window)
        for ch in CHANNELS:
            sim[ch][:150] += 1e6  # only the last sample is scored
        return sim

    total, mse = dataset_loss(map(rollout_perturb_early, ds.windows), ds, warmup_s=1.50)
    assert total == pytest.approx(PERFECT)
    assert all(v == 0.0 for v in mse.values())


def test_dataset_loss_rejects_warmup_longer_than_window():
    ds = _make_dataset([_make_window(np.random.default_rng(11))])
    with pytest.raises(ValueError, match="leaves no samples"):
        dataset_loss(map(_sim_from_real, ds.windows), ds, warmup_s=1.51)


def test_dataset_loss_averages_windows_before_the_log():
    rng = np.random.default_rng(8)
    ds = _make_dataset([_make_window(rng, t0_idx=0), _make_window(rng, t0_idx=10)])

    def rollout(window: Window) -> dict[str, np.ndarray]:
        sim = _sim_from_real(window)
        sim["yaw_rate"][WARMUP_STEPS:] += 0.1 if window.t0_idx == 0 else 0.3
        return sim

    total, mse = dataset_loss(map(rollout, ds.windows), ds, warmup_s=WARMUP_S)

    mean_mse = 0.5 * (0.1**2 + 0.3**2)
    assert mse["yaw_rate"] == pytest.approx(mean_mse, rel=1e-9)
    assert all(mse[ch] == 0.0 for ch in CHANNELS if ch != "yaw_rate")
    floor = CHANNEL_FLOORS["yaw_rate"]
    assert total - PERFECT == pytest.approx(math.log(mean_mse + floor) - math.log(floor), rel=1e-9)
    # The mean of the two windows' own logs would be a different, smaller number.
    per_window_logs = 0.5 * (math.log(0.1**2 + floor) + math.log(0.3**2 + floor))
    assert total - PERFECT > per_window_logs - math.log(floor) + 0.1


def test_dataset_loss_mirror_invariance_under_symmetric_sim():
    """Mirroring the real signals and the sim consistently must produce identical loss."""
    w = _make_window(np.random.default_rng(9))
    results = []
    for window in (w, mirror_window(w)):
        ds = _make_dataset([window])
        sim = _sim_from_real(window)
        sim["v_y"][WARMUP_STEPS:] *= 1.5  # a non-zero error, so the comparison isn't trivial
        results.append(dataset_loss([sim], ds, warmup_s=WARMUP_S))
    (total, mse), (total_mirr, mse_mirr) = results
    assert total == pytest.approx(total_mirr, abs=1e-12)
    assert mse == pytest.approx(mse_mirr, abs=1e-12)
    assert mse["v_y"] > 0.0
