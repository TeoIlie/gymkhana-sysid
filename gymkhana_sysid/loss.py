"""STD system identification loss function.

Pure functions for scoring sim-vs-real trajectories. The Optuna objective
calls `dataset_loss(sims, dataset)` with one simulated window per real one, keeping
this module independent of Optuna and the simulator.

Sim signals are passed as `dict[str, np.ndarray]` keyed by CHANNELS (from
dataset.py). Each array has shape (N+1,) matching Window.real_*.

The loss is a sum of log errors:

    L = sum_c  CHANNEL_PRIORITIES[c] * log(MSE_c + CHANNEL_FLOORS[c])

`MSE_c` is the channel's squared error averaged over every window, and the log is
taken once, after averaging. Rescaling a channel only adds a constant, so no
per-dataset coefficients are needed, and halving the error counts the same in
every channel. Averaging per-window logs instead is a different loss, and it
predicted held-out bags slightly worse (see #5).

The value has no meaning on its own and can be negative. Use `relative_error`
to compare two of them.

Most channels are 1-D arrays of shape (N+1,). The `pose` channel is the
exception: sim["pose"] and Window.real_pose are both (N+1, 2) (column 0 = x,
column 1 = y). `np.mean((sim - real)**2)` then averages over all 2(N+1)
elements, i.e. yields ½ · mean(Δx² + Δy²) — half the textbook squared
Euclidean distance per timestep. In the log this factor is only a constant.

See "How the search works" in README.md for the design decisions.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from gymkhana_sysid.dataset import CHANNELS, Dataset, Window

# Names the formula. Change it whenever the formula changes, so that a study isn't
# resumed with a different loss. `loss_settings` covers the numbers below.
LOSS_ID = "log_mse_v1"

# [s] Start of each window that isn't scored, while the replay settles.
WARMUP_S = 0.2

# How much a channel matters: 2.0 counts a halved error twice as much as 1.0.
# This is a choice about the model's purpose, not something to tune per dataset.
CHANNEL_PRIORITIES: dict[str, float] = {
    "yaw_rate": 1.0,
    "v_y": 1.0,
    "a_x": 1.0,
    "v_x": 1.0,
    "omega": 1.0,
    "pose": 1.0,
    "yaw": 1.0,
    "beta": 1.0,
}

# Added to each MSE before the log, in squared units. Without it a channel that
# fits almost perfectly would dominate, and a perfect one would give log(0).
# These are rough sensor-noise estimates, not measurements. Fitted errors on the
# current bags are 100 times larger or more, so the floors don't affect them.
CHANNEL_FLOORS: dict[str, float] = {
    "yaw_rate": 0.05**2,  # rad/s
    "v_y": 0.05**2,  # m/s
    "a_x": 0.5**2,  # m/s², a derivative of the measured velocity
    "v_x": 0.05**2,  # m/s
    "omega": 2.0**2,  # rad/s
    "pose": 0.02**2,  # m per axis, see the module docstring for the ½
    "yaw": 0.02**2,  # rad
    "beta": 0.02**2,  # rad
}

# Channels whose residuals must be wrapped to (−π, π] before squaring,
# otherwise (s − r)² is wrong near the ±π wrap.
_ANGULAR_CHANNELS: frozenset[str] = frozenset({"yaw", "beta"})


def _validate_tables() -> None:
    for name, table in (("CHANNEL_PRIORITIES", CHANNEL_PRIORITIES), ("CHANNEL_FLOORS", CHANNEL_FLOORS)):
        if set(table) != set(CHANNELS):
            raise AssertionError(f"{name} must have exactly the keys in CHANNELS")
    if any(p < 0.0 for p in CHANNEL_PRIORITIES.values()) or sum(CHANNEL_PRIORITIES.values()) <= 0.0:
        raise AssertionError("CHANNEL_PRIORITIES must be non-negative and not all zero")
    if any(f <= 0.0 for f in CHANNEL_FLOORS.values()):
        raise AssertionError("CHANNEL_FLOORS must be positive, or a perfect fit gives log(0)")


_validate_tables()


def loss_settings() -> dict:
    """Everything that sets the loss value. Studies record it and refuse to resume if it changed."""
    return {
        "id": LOSS_ID,
        "warmup_s": WARMUP_S,
        "priorities": dict(CHANNEL_PRIORITIES),
        "floors": dict(CHANNEL_FLOORS),
    }


def window_mse(sim: dict[str, np.ndarray], window: Window, warmup_steps: int) -> dict[str, float]:
    """Mean squared error of each channel over one window, skipping the first `warmup_steps` samples."""
    mse: dict[str, float] = {}
    for ch in CHANNELS:
        real_full = getattr(window, f"real_{ch}")
        sim_full = sim[ch]
        assert sim_full.shape == real_full.shape, (
            f"sim[{ch!r}] shape {sim_full.shape} does not match real shape {real_full.shape}"
        )
        diff = sim_full[warmup_steps:] - real_full[warmup_steps:]
        if ch in _ANGULAR_CHANNELS:
            diff = np.arctan2(np.sin(diff), np.cos(diff))
        # `np.mean` with no axis is intentional: it also collapses the 2-D `pose` channel.
        mse[ch] = float(np.mean(diff**2))
    return mse


def log_loss(mse: dict[str, float]) -> float:
    """Combine per-channel MSEs, already averaged over the dataset, into the loss."""
    return sum(CHANNEL_PRIORITIES[ch] * math.log(mse[ch] + CHANNEL_FLOORS[ch]) for ch in CHANNELS)


def relative_error(loss: float, loss_ref: float) -> float:
    """Typical channel MSE at `loss` as a fraction of the one at `loss_ref`.

    It is the priority-weighted geometric mean of the per-channel ratios (floors included),
    so 0.20 means the typical channel's MSE is 80% lower. Both losses must come from the same windows.
    """
    return math.exp((loss - loss_ref) / sum(CHANNEL_PRIORITIES.values()))


def dataset_loss(
    sims: Iterable[dict[str, np.ndarray]],
    dataset: Dataset,
    warmup_s: float = WARMUP_S,
) -> tuple[float, dict[str, float]]:
    """Return the loss and each channel's MSE, averaged equally over windows.

    `sims` holds one channel dict per `dataset.windows` entry, in order.
    """
    warmup_steps = int(round(warmup_s / dataset.dt))
    signal_len = len(dataset.windows[0].real_v_x)
    if warmup_steps >= signal_len:
        raise ValueError(
            f"warmup_s={warmup_s} (warmup_steps={warmup_steps}) leaves no samples to score "
            f"in windows of length {signal_len}"
        )

    per_window = [window_mse(sim, window, warmup_steps) for sim, window in zip(sims, dataset.windows, strict=True)]
    mse = {ch: float(np.mean([m[ch] for m in per_window])) for ch in CHANNELS}
    return log_loss(mse), mse
