"""Regression checks using a small MJCF fixture, without downloaded G1 assets."""

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from configs.loader import load_config
from envs.humanoid_env import G1StandingEnv
from scripts.train import StandingEvalCallback, _make_env
from scripts.evaluate import main as evaluate_main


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
        self.config = load_config("configs/laptop_standing.yaml")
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

    def learner(self):
        train_env = VecNormalize(
            DummyVecEnv([_make_env(self.config, 42, 0)]), gamma=0.999,
        )
        eval_env = VecNormalize(
            DummyVecEnv([_make_env(self.config, 10000, 0)]),
            training=False, norm_reward=False, gamma=0.999,
        )
        self.addCleanup(train_env.close)
        self.addCleanup(eval_env.close)
        model = PPO(
            "MlpPolicy", train_env, n_steps=4, batch_size=4, n_epochs=1,
            policy_kwargs={"net_arch": [8]}, device="cpu", seed=42,
        )
        callback = StandingEvalCallback(
            eval_env, self.root, seed=10000, eval_freq=4, n_eval_episodes=2, verbose=0,
        )
        return model, callback, train_env, eval_env

    def test_evaluation_and_normalization_checkpoint_roundtrip(self):
        model, callback, train_env, eval_env = self.learner()
        model.learn(8, callback=callback)
        self.assertFalse(eval_env.training)
        self.assertFalse(eval_env.norm_reward)
        np.testing.assert_array_equal(train_env.obs_rms.mean, eval_env.obs_rms.mean)
        self.assertEqual(callback.evaluations_successes, [[True, True], [True, True]])
        self.assertGreater(len(model.ep_info_buffer), 0)
        self.assertTrue(all("l" in ep and "r" in ep for ep in model.ep_info_buffer))
        metrics = json.loads((self.root / "best_metrics.json").read_text())
        self.assertEqual(metrics["success_rate"], 1.0)
        self.assertEqual(metrics["mean_length"], 4)
        loaded = VecNormalize.load(
            str(self.root / "best_model_vecnorm.pkl"),
            DummyVecEnv([_make_env(self.config, 10000, 0)]),
        )
        self.addCleanup(loaded.close)
        self.assertEqual(loaded.gamma, 0.999)
        self.assertEqual(loaded.obs_rms.count, metrics["timesteps"] + 1 + 1e-4)
        restored = PPO.load(str(self.root / "best_model.zip"), env=loaded, device="cpu")
        action, _ = restored.predict(loaded.reset(), deterministic=True)
        self.assertTrue(np.isfinite(action).all())

    def test_checkpoint_ranks_survival_ahead_of_reward(self):
        model, callback, *_ = self.learner()
        results = iter([(100.0, 2), (200.0, 1), (50.0, 3)])

        def evaluate(*args, **kwargs):
            reward, length = next(results)
            for _ in range(2):
                kwargs["callback"]({"done": True, "info": {"is_success": False}}, {})
            return [reward, reward], [length, length]

        with patch("stable_baselines3.common.callbacks.evaluate_policy", side_effect=evaluate):
            model.learn(12, callback=callback)
        metrics = json.loads((self.root / "best_metrics.json").read_text())
        self.assertEqual(metrics["mean_length"], 3)
        self.assertEqual(metrics["mean_reward"], 50)
        self.assertEqual(metrics["timesteps"], 12)

    def test_checkpoint_prefers_completed_episodes(self):
        model, callback, *_ = self.learner()
        results = iter([
            ([1.0, 1.0], [4, 1], [True, False]),
            ([100.0, 100.0], [3, 3], [False, False]),
        ])

        def evaluate(*args, **kwargs):
            rewards, lengths, successes = next(results)
            for success in successes:
                kwargs["callback"]({"done": True, "info": {"is_success": success}}, {})
            return rewards, lengths

        with patch("stable_baselines3.common.callbacks.evaluate_policy", side_effect=evaluate):
            model.learn(8, callback=callback)
        metrics = json.loads((self.root / "best_metrics.json").read_text())
        self.assertEqual(metrics["success_rate"], 0.5)
        self.assertEqual(metrics["mean_length"], 2.5)
        self.assertEqual(metrics["timesteps"], 4)

    def test_evaluation_cli_seed_survives_loading_policy(self):
        model, _, train_env, _ = self.learner()
        model.save(str(self.root / "policy"))
        train_env.save(str(self.root / "policy_vecnorm.pkl"))
        config_path = self.root / "config.yaml"
        config_path.write_text(yaml.safe_dump(self.config))
        reset_seeds = []
        original_reset = G1StandingEnv.reset

        def reset(env, *, seed=None, options=None):
            reset_seeds.append(seed)
            return original_reset(env, seed=seed, options=options)

        argv = [
            "evaluate.py", "--model", str(self.root / "policy.zip"),
            "--config", str(config_path), "--n_episodes", "2", "--seed", "20000",
            "--no-video", "--output_dir", str(self.root / "output"),
        ]
        with patch("sys.argv", argv), patch.object(G1StandingEnv, "reset", reset):
            evaluate_main()
        self.assertEqual(reset_seeds[0], 20000)
        # One explicit initial reset, then one automatic reset per episode.
        self.assertEqual(len(reset_seeds), 3)
        metrics = json.loads((self.root / "output/metrics.json").read_text())
        self.assertEqual(metrics["seed"], 20000)
        self.assertEqual(metrics["success_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
