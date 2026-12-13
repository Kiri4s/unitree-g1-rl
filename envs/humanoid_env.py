"""G1StandingEnv — Gymnasium environment for Unitree G1 locomotion via MuJoCo."""

import logging
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

logger = logging.getLogger(__name__)


class G1StandingEnv(gym.Env):
    """Unitree G1 standing (and walking) environment.

    Observation (float32):
        qpos without free-joint (n_joints)
        qvel without free-joint (n_joints)
        pelvis linear velocity in body frame (3)
        pelvis angular velocity in body frame (3)
        gravity direction in body frame (3)
        last action (n_joints)

    Action (float32, [-1, 1]):
        normalised target joint positions; scaled by action_scale before PD control.
        PD torques: tau = kp*(q_target - q) - kd*qdot, applied via data.ctrl.
    """

    metadata = {"render_modes": ["human", "rgb_array", "none"], "render_fps": 50}

    # Free-joint layout offsets
    _FREE_QPOS = 7  # pos(3) + quat(4)
    _FREE_QVEL = 6  # v(3) + omega(3)

    def __init__(
        self,
        model_path: str,
        config: Dict[str, Any],
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        self._cfg = config
        env_cfg = config["env"]
        self._rew_cfg = config["rewards"]
        self.render_mode = render_mode

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)

        self._n_joints: int = self.model.nq - self._FREE_QPOS
        self._n_actuators: int = self.model.nu
        assert self._n_joints == self._n_actuators, (
            f"Expected nq-7 == nu, got {self._n_joints} vs {self._n_actuators}. "
            "Adjust the MJCF model or the env logic."
        )

        obs_dim = self._n_joints * 2 + 3 + 3 + 3 + self._n_joints  # see docstring
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self._n_joints,), dtype=np.float32
        )

        # Cache pelvis body id (raises on unknown body name)
        self._pelvis_id: int = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"
        )

        self._action_scale: float = env_cfg["action_scale"]
        self._kp: float = env_cfg["kp"]
        self._kd: float = env_cfg["kd"]
        self._episode_length: int = env_cfg["episode_length"]
        self._frame_skip: int = env_cfg["control_decimation"]
        self.metadata = {**self.metadata, "render_fps": round(1 / self.dt)}
        self._height_thresh: float = env_cfg["termination"]["height_threshold"]
        self._tilt_thresh: float = float(
            np.deg2rad(env_cfg["termination"]["tilt_threshold_deg"])
        )
        self._reset_noise = env_cfg["reset_noise"]

        self._default_qpos: np.ndarray = self.model.qpos0.copy()
        self._last_action: np.ndarray = np.zeros(self._n_joints, dtype=np.float32)
        self._step_count: int = 0

        self._viewer = None
        self._renderer: Optional[mujoco.Renderer] = None

        logger.info(
            "G1StandingEnv | n_joints=%d | obs_dim=%d | frame_skip=%d",
            self._n_joints,
            obs_dim,
            self._frame_skip,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def dt(self) -> float:
        """Simulated seconds per policy action."""
        return self.model.opt.timestep * self._frame_skip

    def _pelvis_R(self) -> np.ndarray:
        """3×3 rotation matrix mapping body frame → world frame."""
        return self.data.xmat[self._pelvis_id].reshape(3, 3).copy()

    def _obs(self) -> np.ndarray:
        R = self._pelvis_R()

        qpos_j = self.data.qpos[self._FREE_QPOS :].astype(np.float32)
        qvel_j = self.data.qvel[self._FREE_QVEL :].astype(np.float32)

        # Root velocities in body frame
        lin_vel_body = (R.T @ self.data.qvel[:3]).astype(np.float32)
        ang_vel_body = (R.T @ self.data.qvel[3:6]).astype(np.float32)

        gravity_body = (R.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)

        return np.concatenate(
            [qpos_j, qvel_j, lin_vel_body, ang_vel_body, gravity_body, self._last_action]
        )

    def _reward(self, action: np.ndarray, tau: np.ndarray) -> float:
        c = self._rew_cfg
        R = self._pelvis_R()

        h = float(self.data.xpos[self._pelvis_id, 2])
        height_r = float(np.exp(-((c["h_target"] - h) ** 2) / c["sigma_h"]))

        upright = float(np.dot(R[:, 2], [0.0, 0.0, 1.0]))

        v_x = float(self.data.qvel[0])
        vel_r = float(np.exp(-((c["v_target"] - v_x) ** 2) / c["sigma_v"]))

        action_rate = float(np.sum((action - self._last_action) ** 2))
        torque_pen = float(np.sum(tau ** 2))

        self._reward_components = {
            'alive': c['w_alive'], 'height': c['w_height'] * height_r,
            'upright': c['w_upright'] * upright, 'velocity': c['w_vel'] * vel_r,
            'action_rate': -c['w_action_rate'] * action_rate,
            'torque': -c['w_torque'] * torque_pen,
        }
        return float(sum(self._reward_components.values()))

    def _terminated(self) -> bool:
        h = float(self.data.xpos[self._pelvis_id, 2])
        if h < self._height_thresh:
            return True
        R = self._pelvis_R()
        cos_tilt = float(np.clip(np.dot(R[:, 2], [0.0, 0.0, 1.0]), -1.0, 1.0))
        return float(np.arccos(cos_tilt)) > self._tilt_thresh

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        q = self.data.qpos[self._FREE_QPOS :]
        qdot = self.data.qvel[self._FREE_QVEL :]
        q_target = self._default_qpos[self._FREE_QPOS :] + action * self._action_scale
        tau = self._kp * (q_target - q) - self._kd * qdot
        # Penalize the command the motors can actually apply, rather than an
        # arbitrarily large PD request that MuJoCo would silently clip.
        limited = self.model.actuator_ctrllimited.astype(bool)
        tau[limited] = np.clip(
            tau[limited],
            self.model.actuator_ctrlrange[limited, 0],
            self.model.actuator_ctrlrange[limited, 1],
        )

        self.data.ctrl[:] = tau
        for _ in range(self._frame_skip):
            mujoco.mj_step(self.model, self.data)

        # The action-rate reward needs the previous action, but the observation
        # returned for the next decision must contain the action just applied.
        reward = self._reward(action, tau)
        terminated = self._terminated()
        self._reward_components['termination'] = -self._rew_cfg.get('w_termination', 0.0) if terminated else 0.0
        if terminated:
            reward -= self._rew_cfg.get("w_termination", 0.0)
        self._step_count += 1
        truncated = self._step_count >= self._episode_length
        self._last_action = action.copy()
        obs = self._obs()

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, {
            "step": self._step_count,
            "x_pos": float(self.data.qpos[0]),
            "is_success": bool(truncated and not terminated),
            "fell": bool(terminated),
            "reward_components": self._reward_components.copy(),
            "applied_action": action.copy(),
            "world_velocity": np.array([*self.data.qvel[:2], (self._pelvis_R() @ self.data.qvel[3:6])[2]]),
        }

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self._default_qpos.copy()
        self.data.qpos[self._FREE_QPOS :] += self.np_random.uniform(
            -self._reset_noise["qpos"], self._reset_noise["qpos"], size=self._n_joints
        )
        self.data.qvel[:] = self.np_random.uniform(
            -self._reset_noise["qvel"], self._reset_noise["qvel"], size=self.model.nv
        )
        mujoco.mj_forward(self.model, self.data)

        self._last_action = np.zeros(self._n_joints, dtype=np.float32)
        self._step_count = 0

        return self._obs(), {}

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode == "human":
            import mujoco.viewer
            if self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
            return None

        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()

        return None

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
