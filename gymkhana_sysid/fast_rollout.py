"""Compiled replay of many windows at once, used for studies, sweeps and validation.

`GKEnv.step()` spends most of its time on things sysid discards (Frenet projection,
observations, LiDAR, collisions). This module runs only what moves the car: the steering
delay and lag, the speed controller and RK4, on Gym-Khana's own `vehicle_dynamics_std`.
That is several hundred times faster.

tests/test_fast_rollout.py compares it with the real `GKEnv`.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from gymkhana.envs.dynamic_models.single_track_drift import vehicle_dynamics_std
from gymkhana.envs.dynamic_models.utils import bang_bang_steer, p_accl
from gymkhana.envs.integrator import _rk4_step_jit
from gymkhana.envs.params import to_named_tuple
from numba import njit, prange

from gymkhana_sysid.dataset import Window
from gymkhana_sysid.env import SYSID_PARAMS

# Same as `RaceCar.steer_buffer_size` in gymkhana. The buffer is empty after a reset, so
# every window steers toward zero for this many steps, as it does in GKEnv.
STEER_DELAY_STEPS = 2


# No `cache=True`: numba doesn't notice changes in imported functions, so after a gymkhana
# upgrade a cached build could keep running the old dynamics. Compiling takes a few seconds.
@njit(parallel=True)
def _replay(init_states, cmd_steer, cmd_speed, p, T_steer, dt):
    """Replay (W, N) commands from (W, 9) initial states; return (W, N+1, 9) states."""
    n_windows, n_steps = cmd_steer.shape
    out = np.empty((n_windows, n_steps + 1, 9))
    # Gain that reproduces the exact first-order lag over one step (gymkhana's SteeringAngleAction).
    lag_gain = (1.0 - np.exp(-dt / T_steer)) / dt if T_steer > 0.0 else 0.0
    for w in prange(n_windows):
        x = init_states[w].copy()
        x[2] = min(max(x[2], p.s_min), p.s_max)
        x[3] = min(max(x[3], p.v_min), p.v_max)
        out[w, 0] = x
        for i in range(n_steps):
            steer = cmd_steer[w, i - STEER_DELAY_STEPS] if i >= STEER_DELAY_STEPS else 0.0
            if T_steer > 0.0:
                steer_vel = lag_gain * (steer - x[2])
            else:
                steer_vel = bang_bang_steer(steer, x[2], p.sv_max)
            u = np.array([steer_vel, p_accl(cmd_speed[w, i], x[3], p.a_max, p.v_max, p.v_min)])
            x = _rk4_step_jit(vehicle_dynamics_std, x, u, dt, p)
            x[4] %= 2 * np.pi
            out[w, i + 1] = x
    return out


def to_loss_channels(traces: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Convert one window's `run_debug_all` traces to the channels that `loss.py` scores."""
    return {
        "yaw_rate": traces["ang_vel_z"],
        "v_y": traces["linear_vel_y"],
        "a_x": traces["a_x"],
        "v_x": traces["linear_vel_x"],
        "omega": 0.5 * (traces["omega_front"] + traces["omega_rear"]),
        "pose": np.stack([traces["pose_x"], traces["pose_y"]], axis=-1),
        "yaw": traces["pose_theta"],
        "beta": traces["beta"],
    }


def _is_finite_number(value) -> bool:
    try:
        return math.isfinite(value)
    except TypeError:  # None from an empty YAML value, or a string
        return False


class FastRollout:
    """Replays a list of equal-length windows in one call. Swap parameters with `set_params`."""

    def __init__(self, params: dict | None = None, dt: float = 0.01):
        self._dt = float(dt)
        self.set_params(params if params is not None else SYSID_PARAMS)

    def set_params(self, params: dict) -> None:
        """Use `params` for later runs. It must hold a finite number for every key in `SYSID_PARAMS`.

        gymkhana's `to_named_tuple` turns a missing key into NaN, which would replay without
        that limit or look like a diverged integrator, so an incomplete set is rejected here.
        """
        bad = sorted(key for key in SYSID_PARAMS if not _is_finite_number(params.get(key)))
        if bad:
            raise ValueError(f"Parameter set is missing or has non-finite values for: {bad}")
        self._params = to_named_tuple(params)
        self._T_steer = float(params["T_steer"])

    def _states(self, windows: Sequence[Window]) -> np.ndarray:
        # GKEnv receives float32 actions, so round the commands the same way.
        steer = np.stack([w.cmd_steer for w in windows]).astype(np.float32).astype(np.float64)
        speed = np.stack([w.cmd_speed for w in windows]).astype(np.float32).astype(np.float64)
        init_states = np.stack([w.init_state for w in windows]).astype(np.float64)
        assert init_states.shape[1:] == (9,), f"Expected 9-wide init_state; got {init_states.shape[1:]}"
        return _replay(init_states, steer, speed, self._params, self._T_steer, self._dt)

    def run_all(self, windows: Sequence[Window]) -> list[dict[str, np.ndarray]]:
        """One dict per window, with one array per loss channel in `CHANNELS`.

        Raises `FloatingPointError` if any window diverges, so that the Optuna
        objective can prune the trial.
        """
        if not windows:
            return []
        states = self._states(windows)
        finite = np.isfinite(states).all(axis=(1, 2))
        if not finite.all():
            bad = windows[int(np.argmin(finite))]
            raise FloatingPointError(
                f"Non-finite sim signal on window t0_idx={bad.t0_idx}; trial params likely caused integrator divergence."
            )
        return [to_loss_channels(traces) for traces in self._traces(states)]

    def run_debug_all(self, windows: Sequence[Window]) -> list[dict[str, np.ndarray]]:
        """One dict per window, with the traces that `validate.py` plots. Doesn't raise on divergence."""
        if not windows:
            return []
        return self._traces(self._states(windows))

    def _traces(self, states: np.ndarray) -> list[dict[str, np.ndarray]]:
        v, beta = states[..., 3], states[..., 6]
        v_x = v * np.cos(beta)
        traces = {
            "pose_x": states[..., 0],
            "pose_y": states[..., 1],
            "pose_theta": np.unwrap(states[..., 4], axis=1),
            "linear_vel_x": v_x,
            "linear_vel_y": v * np.sin(beta),
            "ang_vel_z": states[..., 5],
            "delta": states[..., 2],
            "beta": beta,
            "omega_front": states[..., 7],
            "omega_rear": states[..., 8],
            "a_x": np.gradient(v_x, self._dt, axis=1),
        }
        return [{key: arr[i] for key, arr in traces.items()} for i in range(len(states))]
