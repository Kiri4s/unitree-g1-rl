"""Explicit SDK/CUDA integration checks, separate from CPU timing tests."""
from pathlib import Path
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import torch

from locomotion.delays import ConstantDelays
from locomotion.runtime import seed_all


@unittest.skipUnless(torch.cuda.is_available(), 'requires native mjlab SDK and CUDA')
class NativeDelayTests(unittest.TestCase):
    def rollout(self, use_delays, action_delay=0):
        # Imported after the rendering backend is chosen, as in runtime.bootstrap.
        import os
        os.environ.setdefault('MUJOCO_GL', 'egl')
        from locomotion.mjlab_g1 import set_command
        with initialize_config_dir(version_base=None, config_dir=str(Path('configs').resolve())):
            cfg = compose(config_name='delay_debug')
        seed_all(cfg.seed, cfg.threads)
        env = instantiate(cfg.env)
        try:
            with patch('mlflow.log_params'):
                model = instantiate(cfg.model, env=env)
            policy = model.get_inference_policy()
            frozen = {k: v.clone() for k, v in policy.state_dict().items()}
            env.seed(cfg.evaluator.reset_seeds[0])
            env.reset()
            raw, robot = env.unwrapped, env.unwrapped.scene['robot']
            pipeline = ConstantDelays(0, action_delay)
            pipeline.reset(env.get_observations()['actor'])
            records = []
            for tick in range(12):
                command = [.4, 0., 0.] if tick < 6 else [0., 0., 0.]
                before = env.get_observations()['actor'].clone()
                qpos, qvel = raw.sim.data.qpos.clone(), raw.sim.data.qvel.clone()
                counter = raw._sim_step_counter
                with patch.object(raw.observation_manager, 'compute_group', side_effect=AssertionError('extra obs formation')), \
                        patch.object(raw.sim, 'step', side_effect=AssertionError('extra physics')):
                    set_command(env, command)
                    current = env.get_observations()
                    actor_input = current.clone()
                    if use_delays:
                        actor_input['actor'] = pipeline.actor_input(current['actor'])
                    torch.testing.assert_close(current['actor'][:, :96], before[:, :96], rtol=0, atol=0)
                    torch.testing.assert_close(actor_input['actor'][:, 96:], torch.tensor([command], device=env.device))
                    with torch.inference_mode():
                        for _ in range(5):
                            action = policy(actor_input)
                    self.assertEqual(raw._sim_step_counter, counter)
                    torch.testing.assert_close(raw.sim.data.qpos, qpos, rtol=0, atol=0)
                    torch.testing.assert_close(raw.sim.data.qvel, qvel, rtol=0, atol=0)
                selected = pipeline.advance(current['actor'], action)[0] if use_delays else action
                records.append([actor_input['actor'].clone(), action.clone(), selected.clone()])
                env.step(selected)
                target = raw.sim.data.ctrl[:, robot.indexing.ctrl_ids].clone()
                term = raw.action_manager.get_term('joint_pos')
                order = [term.target_names.index(name) for name in robot.actuator_names]
                expected = selected * term.scale + term.offset - robot.data.encoder_bias[:, term.target_ids]
                torch.testing.assert_close(target, expected[:, order])
                records[-1].extend([target, raw.sim.data.qpos.clone(), raw.sim.data.qvel.clone()])
            for key, value in policy.state_dict().items():
                torch.testing.assert_close(value, frozen[key], rtol=0, atol=0)
            return records
        finally:
            env.close()

    def test_zero_delay_actor_input_action_target_and_physics_equal_native(self):
        native, delayed = self.rollout(False), self.rollout(True)
        for first, second in zip(native, delayed):
            for expected, actual in zip(first, second):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_delayed_normalized_actions_reach_native_transform_once(self):
        records = self.rollout(True, action_delay=3)
        for tick, record in enumerate(records):
            torch.testing.assert_close(record[2], torch.zeros_like(record[2]) if tick < 3 else records[tick - 3][1], rtol=0, atol=0)
            if tick:
                torch.testing.assert_close(record[0][:, 67:96], records[tick - 1][1], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
