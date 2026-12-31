"""Slow reference replay through the real Gym-Khana environment.

`FastRollout` has its own copy of the code around Gym-Khana's dynamics (steering delay, steering lag, replay loop). Comparing
it with `GKEnv` shows whether that copy still matches the simulator.
"""

from __future__ import annotations

import numpy as np
from gymkhana import drift_config
from gymkhana.envs.gymkhana_env import GKEnv

from gymkhana_sysid.dataset import Window

# The public preset with domain randomization off, not Gym-Khana's training config, which changes between experiments.
_CONFIG: dict = {
    "num_agents": 1,
    "num_beams": 2,  # LiDAR is unused here; keep the scan cheap
    "model": "std",
    "control_input": ["speed", "steering_angle"],
    "observation_config": {"type": "dynamic_state"},
    "normalize_obs": False,
    "normalize_act": False,
    "prevent_instability": False,
    "track_direction": "normal",
    "map": "Spielberg_blank",
    "render_track_lines": False,
    "render_arc_length_annotations": False,
    "render_lookahead_curvatures": False,
    "debug_frenet_projection": False,
    "record_obs_min_max": False,
    "domain_randomization": None,
}
_OBS_KEYS = ("pose_x", "pose_y", "pose_theta", "linear_vel_x", "linear_vel_y", "ang_vel_z", "delta", "beta")


class GKEnvRollout:
    """Replays one window at a time. Building the env is slow, so reuse it with `set_params`."""

    def __init__(self, params: dict):
        self._env = GKEnv(config=drift_config(**_CONFIG, params=params))
        self._agent = self._env.agent_ids[0]
        self.dt = float(self._env.timestep)

    def __enter__(self) -> GKEnvRollout:
        return self

    def __exit__(self, *exc) -> None:
        self._env.close()

    def set_params(self, params: dict) -> None:
        self._env.update_params(params)

    def run_debug(self, window: Window) -> dict[str, np.ndarray]:
        """Same traces as one entry of `FastRollout.run_debug_all`."""
        obs, info = self._env.reset(options={"states": window.init_state.reshape(1, 9)})
        rows = [self._sample(obs, info)]
        for steer, speed in zip(window.cmd_steer, window.cmd_speed):
            obs, _, _, _, info = self._env.step(np.array([[steer, speed]], dtype=np.float32))
            rows.append(self._sample(obs, info))
        traces = {key: np.array([row[key] for row in rows]) for key in rows[0]}
        traces["a_x"] = np.gradient(traces["linear_vel_x"], self.dt)
        traces["pose_theta"] = np.unwrap(traces["pose_theta"])
        return traces

    def _sample(self, obs: dict, info: dict) -> dict[str, float]:
        state = info[self._agent]["vehicle_state"]
        sample = {key: float(obs[self._agent][key]) for key in _OBS_KEYS}
        return {**sample, "omega_front": float(state["omega_front"]), "omega_rear": float(state["omega_rear"])}
