"""Regression checks using a small MJCF fixture, without downloaded G1 assets."""

import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from omegaconf import OmegaConf
from envs.humanoid_env import G1StandingEnv
from locomotion.ppo import save_checkpoint, make_model


MODEL = """<mujoco>
  <worldbody>
    <body name="pelvis" pos="0 0 0.8">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1"/>
      <body pos="0 0 -0.15">
        <joint name="hip" axis="0 1 0"/>
        <geom type="capsule" size="0.04" fromto="0 0 0 0 0 -0.2" mass="0.2"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="hip" ctrllimited="true" ctrlrange="-2 2"/></actuator>
</mujoco>"""


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        model_path = self.root / "model.xml"
        model_path.write_text(MODEL)
        os.environ.setdefault("PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
        cfg = OmegaConf.to_container(OmegaConf.load("configs/legacy_sb3_train.yaml").env)
        self.config = {"env": cfg["settings"], "rewards": cfg["rewards"]}
        self.config["env"]["model_path"] = str(model_path)
        self.config["env"]["episode_length"] = 4
        self.config["env"]["termination"] = {
            "height_threshold": 0.0, "tilt_threshold_deg": 180.0,
        }

    def env(self, config=None):
        cfg = config or self.config
        env = G1StandingEnv(cfg["env"]["model_path"], cfg)
        self.addCleanup(env.close)
        return env

    def test_next_observation_and_action_rate_use_correct_actions(self):
        cfg = copy.deepcopy(self.config)
        cfg["rewards"]["w_action_rate"] = 0.0
        penalized, unpenalized = self.env(), self.env(cfg)
        penalized.reset(seed=42)
        unpenalized.reset(seed=42)
        previous = np.zeros(1)
        for value in (0.1, -0.2):
            action = np.array([value], dtype=np.float32)
            obs, reward, *_ = penalized.step(action)
            _, reference, *_ = unpenalized.step(action)
            np.testing.assert_array_equal(obs[-1:], action)
            expected_cost = self.config["rewards"]["w_action_rate"] * np.sum((action - previous) ** 2)
            self.assertAlmostEqual(reference - reward, expected_cost, places=6)
            previous = action

    def test_torque_cost_uses_limited_motor_command(self):
        cfg = copy.deepcopy(self.config)
        cfg["rewards"]["w_torque"] = 0.0
        penalized, unpenalized = self.env(), self.env(cfg)
        penalized.reset(seed=42)
        unpenalized.reset(seed=42)
        _, reward, *_ = penalized.step(np.ones(1))
        _, reference, *_ = unpenalized.step(np.ones(1))
        self.assertEqual(penalized.data.ctrl[0], 2.0)
        self.assertAlmostEqual(reference - reward, 4 * self.config["rewards"]["w_torque"])

    def test_success_requires_time_limit_without_falling(self):
        for fall in (False, True):
            with self.subTest(fall=fall):
                cfg = copy.deepcopy(self.config)
                cfg["env"]["episode_length"] = 1
                cfg["env"]["termination"]["height_threshold"] = 2.0 if fall else 0.0
                reference_cfg = copy.deepcopy(cfg)
                reference_cfg["rewards"]["w_termination"] = 0.0
                env, reference = self.env(cfg), self.env(reference_cfg)
                env.reset(seed=42)
                reference.reset(seed=42)
                _, reward, terminated, truncated, info = env.step(np.zeros(1))
                _, reference_reward, *_ = reference.step(np.zeros(1))
                self.assertEqual(terminated, fall)
                self.assertTrue(truncated)
                self.assertEqual(info["is_success"], not fall)
                expected = cfg["rewards"]["w_termination"] if fall else 0
                self.assertAlmostEqual(reference_reward - reward, expected)
                self.assertEqual(env.metadata["render_fps"], round(1 / env.dt))

    def test_full_checkpoint_preserves_optimizer_rng_and_continues_counters(self):
        def vec():
            result = VecNormalize(DummyVecEnv([lambda: self.env()]))
            self.addCleanup(result.close)
            return result
        original = PPO("MlpPolicy", vec(), n_steps=4, batch_size=4, n_epochs=1,
                       policy_kwargs={"net_arch": [8]}, seed=42, device="cpu")
        original.learn(8)
        directory = self.root / "checkpoint"
        save_checkpoint(original, directory, [1, 2, 3])
        expected = torch.rand(5)
        with patch("mlflow.log_params"):
            restored = make_model(vec(), "resume", str(directory), "cpu")
        torch.testing.assert_close(torch.rand(5), expected, rtol=0, atol=0)
        self.assertEqual(restored.num_timesteps, 8)
        self.assertEqual(restored._n_updates, 2)
        self.assertEqual(restored.validation_best, [1, 2, 3])
        for key, state in original.policy.optimizer.state_dict()["state"].items():
            for name, value in state.items():
                torch.testing.assert_close(value, restored.policy.optimizer.state_dict()["state"][key][name])
        obs = np.zeros((1, original.observation_space.shape[0]), dtype=np.float32)
        np.testing.assert_array_equal(original.predict(obs, deterministic=True)[0],
                                      restored.predict(obs, deterministic=True)[0])
        count = restored.get_vec_normalize_env().obs_rms.count
        self.assertEqual(count, original.get_vec_normalize_env().obs_rms.count)
        restored.learn(4, reset_num_timesteps=False)
        self.assertEqual(restored.num_timesteps, 12)
        self.assertEqual(restored._n_updates, 3)

    def test_evaluation_keeps_normalizer_frozen_and_reports_valid_horizon(self):
        from locomotion.evaluation import evaluate
        env = VecNormalize(DummyVecEnv([lambda: self.env()]), training=False, norm_reward=False)
        self.addCleanup(env.close)
        model = PPO("MlpPolicy", env, n_steps=4, batch_size=4, n_epochs=1,
                    policy_kwargs={"net_arch": [8]}, seed=42, device="cpu")
        before = env.obs_rms.count
        metrics, rows, _, durations = evaluate(model, env, 2, 20000)
        self.assertEqual(env.obs_rms.count, before)
        self.assertEqual(metrics['survival_rate'], 1.0)
        self.assertEqual(len(rows), 8)
        self.assertEqual(durations, [4 * env.get_attr('dt')[0]] * 2)


if __name__ == "__main__":
    unittest.main()
