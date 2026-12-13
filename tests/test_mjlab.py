"""Contract and terminal accounting checks; GPU integration is skipped without CUDA."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
from hydra import initialize_config_dir, compose
from hydra.utils import instantiate
from locomotion.mjlab_contract import static_yaml
from locomotion.mjlab_evaluation import end_reason, metrics_from_rows


class AccountingTests(unittest.TestCase):
    def test_python_yaml_tags_are_inert_and_unapproved_objects_rejected(self):
        self.assertEqual(static_yaml('x: !!python/name:os.system ""'), {'x': 'os.system'})
        with self.assertRaises(ValueError):
            static_yaml('x: !!python/object/apply:os.system [echo unsafe]')

    def test_zero_tracking_error_does_not_hide_a_fall_or_change_timeout_to_fall(self):
        rows = [[0, .02, 0, 0, 0, 0, 0, 0, 1.]]
        episodes = [{'survived': False, 'return': 1., 'duration_s': .02}]
        metrics = metrics_from_rows(rows, episodes, [], [.1], .02)
        self.assertEqual(metrics['survival_rate'], 0.)
        self.assertEqual(metrics['rmse_vx_m_s'], 0.)
        self.assertEqual(metrics['mean_episode_return'], 1.)
        self.assertNotIn('mean_reward', metrics)
        self.assertEqual(metrics['cached_obs_actor_latency_p50_ms'], .1)
        self.assertNotIn('latency_p50_ms', metrics)
        self.assertNotIn('applied_target_delta_mse_rad2', metrics)
        self.assertTrue(end_reason(True, True, ['time_out', 'bad_orientation']).startswith('fall:'))
        self.assertEqual(end_reason(False, True, ['time_out']), 'time_limit')


@unittest.skipUnless(torch.cuda.is_available(), 'requires real CUDA MuJoCo-Warp physics')
class NativeG1Tests(unittest.TestCase):
    def test_command_reaches_actor_after_reset_and_segment_change_without_advancing_buffers(self):
        from locomotion.mjlab_g1 import set_command
        with initialize_config_dir(version_base=None, config_dir=str(Path('configs').resolve())):
            cfg = compose(config_name='mjlab_smoke')
        cfg.env.num_envs = 1
        cfg.env.play = True
        cfg.env.auto_reset = False
        cfg.env.domain_randomization = 'off'
        env = instantiate(cfg.env)
        self.addCleanup(env.close)
        model = instantiate(cfg.model, env=env)
        policy = model.get_inference_policy()
        raw = env.unwrapped
        seen = []

        def capture_actor_input(module, inputs):
            # Capture the real native actor input before its normalizer, not the command object.
            seen.append(inputs[0]['actor'].detach().clone())

        handle = policy.register_forward_pre_hook(capture_actor_input)
        self.addCleanup(handle.remove)

        def check_command(velocity):
            before = env.get_observations()['actor'].clone()
            qpos, qvel = raw.sim.data.qpos.clone(), raw.sim.data.qvel.clone()
            tick = raw._sim_step_counter
            # compute_group() advances delay buffers even with update_history=False.
            # Forbid it and physics entirely while changing the command and calling actor.
            with patch.object(raw.observation_manager, 'compute_group',
                              side_effect=AssertionError('observation buffers advanced twice')), \
                    patch.object(raw.sim, 'step', side_effect=AssertionError('extra physics step')):
                set_command(env, velocity)
                with torch.inference_mode():
                    for _ in range(2):
                        policy(env.get_observations())
            expected = torch.tensor([velocity], device=env.device)
            for actor_input in seen[-2:]:
                self.assertEqual(tuple(actor_input.shape), (1, 99))
                # Published actor layout: six non-command terms occupy the first 96 values.
                torch.testing.assert_close(actor_input[:, 96:99], expected, rtol=0, atol=0)
                torch.testing.assert_close(actor_input[:, :96], before[:, :96], rtol=0, atol=0)
            torch.testing.assert_close(env.get_observations()['critic'][:, 96:99], expected, rtol=0, atol=0)
            torch.testing.assert_close(raw.sim.data.qpos, qpos, rtol=0, atol=0)
            torch.testing.assert_close(raw.sim.data.qvel, qvel, rtol=0, atol=0)
            self.assertEqual(raw._sim_step_counter, tick)

        env.reset()
        check_command([.4, -.2, .1])
        # One legitimate control tick primes the cache with the preceding segment's command.
        env.step(torch.zeros((1, 29), device=env.device))
        check_command([0., 0., .3])
        env.reset()
        check_command([0., 0., 0.])

    def test_two_env_reset_target_transform_fall_timeout_and_checkpoint(self):
        from locomotion.mjlab_g1 import make_model, MLflowLogger
        with initialize_config_dir(version_base=None, config_dir=str(Path('configs').resolve())):
            cfg = compose(config_name='mjlab_smoke')
        cfg.env.num_envs = 2
        cfg.env.play = True
        cfg.env.auto_reset = False
        cfg.env.episode_length_s = .04
        cfg.env.domain_randomization = 'off'
        cfg.model.agent.num_steps_per_env = 4
        cfg.model.agent.algorithm.num_learning_epochs = 1
        env = instantiate(cfg.env)
        self.addCleanup(env.close)
        raw = env.unwrapped
        action = torch.full((2, 29), .2, device=env.device)
        env.step(action)
        term = raw.action_manager.get_term('joint_pos')
        expected = action * term.scale + term.offset
        # This task has zero builtin actuator lag, so ctrl must be the transformed target.
        applied = raw.sim.data.ctrl[:, raw.scene['robot'].indexing.ctrl_ids]
        robot = raw.scene['robot']
        policy_indices = [term.target_names.index(name) for name in robot.actuator_names]
        expected = expected - robot.data.encoder_bias[:, term.target_ids]
        torch.testing.assert_close(applied, expected[:, policy_indices])
        env.env.reset(env_ids=torch.tensor([0], device=env.device))
        torch.testing.assert_close(raw.action_manager.action[0], torch.zeros(29, device=env.device))
        torch.testing.assert_close(raw.action_manager.action[1], action[1])
        self.assertEqual(int(raw.episode_length_buf[1]), 1)
        # Flip only env 0's pelvis; env 1 must time out without being counted as a fall.
        pose = raw.scene['robot'].data.root_link_pose_w[:1].clone()
        pose[:, 3:] = torch.tensor([0., 1., 0., 0.], device=env.device)
        raw.scene['robot'].write_root_link_pose_to_sim(pose, env_ids=torch.tensor([0], device=env.device))
        raw.sim.forward()
        env.step(action)
        self.assertTrue(bool(raw.reset_terminated[0]))
        self.assertFalse(bool(raw.reset_terminated[1]))
        self.assertTrue(bool(raw.reset_time_outs[1]))
        # Resume check runs native PPO, not a fixture environment or fabricated loss.
        raw.cfg.auto_reset = True
        raw.reset()
        model = instantiate(cfg.model, env=env)
        model.agent_config['num_steps_per_env'] = 4
        with tempfile.TemporaryDirectory() as tmp, patch('mlflow.log_metrics'), patch('mlflow.log_params'):
            model.logger = MLflowLogger(model, Path(tmp), 0, 1)
            model.learn(1)
            self.assertGreater(len(model.alg.optimizer.state), 0)
            checkpoint = Path(tmp) / 'policy.pt'
            model.save(str(checkpoint))
            obs = env.get_observations()
            expected_policy = model.get_inference_policy()(obs).detach().clone()
            expected_rng = torch.rand(5, device=env.device)
            loaded = make_model(env, cfg.model.agent, 'resume', str(checkpoint), 'cuda:0')
            torch.testing.assert_close(torch.rand(5, device=env.device), expected_rng, rtol=0, atol=0)
            self.assertEqual(loaded.transitions, 8)
            self.assertEqual(loaded.current_learning_iteration, 1)
            torch.testing.assert_close(loaded.get_inference_policy()(obs), expected_policy, rtol=0, atol=0)
            for key, state in model.alg.optimizer.state_dict()['state'].items():
                for name, value in state.items():
                    torch.testing.assert_close(value, loaded.alg.optimizer.state_dict()['state'][key][name])
            loaded.logger = MLflowLogger(loaded, Path(tmp), 0, 1)
            loaded.learn(1)
            self.assertEqual(loaded.transitions, 16)
            self.assertEqual(loaded.current_learning_iteration, 2)


if __name__ == '__main__':
    unittest.main()
