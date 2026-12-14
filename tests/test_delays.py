"""CPU-only timing/aliasing/stop checks. These tests do not create a simulator."""
from types import SimpleNamespace
import logging
import unittest

import numpy as np
import torch

from locomotion.delays import ACTOR_TERMS, ConstantDelays, validate_actor_layout
from locomotion.delay_metrics import stopping_metrics


def observation(tick: int) -> torch.Tensor:
    result = torch.full((1, 99), float(tick))
    result[:, 96:] = torch.tensor([.4, -.2, .3])
    return result


class DelayTests(unittest.TestCase):
    def test_index_sequences_and_padding(self):
        for sensor_delay in (0, 1, 3):
            for action_delay in (0, 1, 3):
                with self.subTest(sensor=sensor_delay, action=action_delay):
                    pipeline = ConstantDelays(sensor_delay, action_delay)
                    pipeline.reset(observation(0))
                    for tick in range(12):
                        current = observation(tick)
                        actor = pipeline.actor_input(current)
                        self.assertEqual(actor[0, 0], max(0, tick - sensor_delay))
                        self.assertEqual(actor[0, 67], 0 if tick == 0 else tick + 9)
                        torch.testing.assert_close(actor[:, 96:], current[:, 96:])
                        selected, trace = pipeline.advance(current, torch.full((1, 29), float(tick + 10)))
                        source = tick - action_delay
                        self.assertEqual(selected[0, 0], 0 if source < 0 else source + 10)
                        self.assertEqual(trace['selected_action_issued_tick'], None if source < 0 else source)
                        self.assertEqual(trace['selected_action_sensor_tick'], None if source < sensor_delay else source - sensor_delay)
                        self.assertEqual(trace['actor_sensor_tick'], None if tick < sensor_delay else tick - sensor_delay)
                        self.assertEqual(trace['action_padding'], source < 0)
                        self.assertEqual(trace['sensor_padding'], source < sensor_delay)
                        self.assertEqual(trace['action_age_steps'], None if source < 0 else action_delay)
                        self.assertEqual(trace['measurement_age_steps'], None if source < sensor_delay else sensor_delay + action_delay)
                        self.assertEqual(trace['application_tick'], tick)

    def test_layout_uses_metadata_and_rejects_changed_order_or_dimensions(self):
        term = SimpleNamespace(history_length=0, delay_min_lag=0, delay_max_lag=0)
        manager = SimpleNamespace(active_terms={'actor': [n for n, _ in ACTOR_TERMS]},
            group_obs_term_dim={'actor': [(d,) for _, d in ACTOR_TERMS]},
            cfg={'actor': SimpleNamespace(concatenate_terms=True, concatenate_dim=-1)},
            get_term_cfg=lambda group, name: term)
        self.assertEqual(validate_actor_layout(manager)['command'], slice(96, 99))
        manager.active_terms['actor'][0:2] = reversed(manager.active_terms['actor'][0:2])
        with self.assertRaises(ValueError):
            validate_actor_layout(manager)
        manager.active_terms['actor'] = [n for n, _ in ACTOR_TERMS]
        manager.group_obs_term_dim['actor'][0] = (4,)
        with self.assertRaises(ValueError):
            validate_actor_layout(manager)

    def test_zero_path_preserves_input_action_and_single_native_transform(self):
        pipeline = ConstantDelays(0, 0)
        cache = observation(0)
        cache[:, 67:96] = 0
        pipeline.reset(cache)
        calls = []

        def normalized_actor(actor):
            calls.append(1)
            return ((actor - .1) / 2)[:, :29]

        scale, offset = torch.linspace(.1, .4, 29), torch.linspace(-.3, .3, 29)
        order = torch.arange(28, -1, -1)
        for tick in range(4):
            raw_action = normalized_actor(cache)
            assembled = pipeline.actor_input(cache)
            torch.testing.assert_close(assembled, cache, rtol=0, atol=0)
            issued = normalized_actor(assembled)
            selected, _ = pipeline.advance(cache, issued)
            torch.testing.assert_close(selected, raw_action, rtol=0, atol=0)
            torch.testing.assert_close((offset + scale * selected)[:, order],
                                       (offset + scale * raw_action)[:, order], rtol=0, atol=0)
            cache = observation(tick + 1)
            cache[:, 67:96] = raw_action
        self.assertEqual(len(calls), 8)

    def test_snapshots_local_command_and_previous_issued_survive_aliasing(self):
        cache, reused_action = observation(0), torch.ones(1, 29)
        pipeline = ConstantDelays(1, 1)
        pipeline.reset(cache)
        pipeline.advance(cache, reused_action)
        cache[:, :67] = 999
        cache[:, 96:] = torch.tensor([0., 0., .3])
        reused_action.fill_(7)
        old = pipeline.actor_input(cache)
        self.assertEqual(old[0, 0], 0)
        self.assertEqual(old[0, 67], 1)
        torch.testing.assert_close(old[:, 96:], cache[:, 96:])
        old.fill_(888)
        fresh = pipeline.actor_input(cache)
        self.assertEqual(fresh[0, 0], 0)
        selected, _ = pipeline.advance(cache, reused_action)
        self.assertEqual(selected[0, 0], 1)
        selected.fill_(123)
        cache[:, :67] = -100
        self.assertEqual(pipeline.actor_input(cache)[0, 0], 999)

    def test_reads_and_timing_warmup_leave_queues_and_tick_unchanged(self):
        pipeline = ConstantDelays(3, 3)
        current = observation(5)
        pipeline.reset(current)
        actor = pipeline.actor_input(current)
        for _ in range(50):
            torch.tanh(pipeline.actor_input(current))
            logging.getLogger(__name__).debug('cached actor input: %s', pipeline.actor_input(current).tolist())
        self.assertEqual(pipeline.tick, 0)
        self.assertEqual(len(pipeline.sensors), 3)
        self.assertEqual(len(pipeline.actions), 3)
        torch.testing.assert_close(actor, pipeline.actor_input(current))
        self.assertEqual(pipeline.sensor_source(), (None, True))

    def test_delay_is_before_scaling_and_permutation(self):
        pipeline = ConstantDelays(0, 1)
        current = observation(0)
        pipeline.reset(current)
        action = torch.arange(29).reshape(1, 29).float() / 29
        selected0, _ = pipeline.advance(current, action)
        selected1, _ = pipeline.advance(current, -action)
        scale, offset, bias = .3, .2, .01
        order = torch.arange(28, -1, -1)
        torch.testing.assert_close((offset + scale * selected0 - bias)[:, order], torch.full((1, 29), .19))
        torch.testing.assert_close((offset + scale * selected1 - bias)[:, order],
                                   (offset + scale * action - bias)[:, order])

    def test_reset_clears_every_state_and_rejects_vectorization(self):
        pipeline = ConstantDelays(1, 3)
        pipeline.reset(observation(0))
        for tick in range(6):
            pipeline.advance(observation(tick), torch.full((1, 29), 8.))
        pipeline.reset(observation(42))
        actor = pipeline.actor_input(observation(99))
        self.assertEqual(actor[0, 0], 42)
        self.assertEqual(actor[0, 67], 0)
        selected, trace = pipeline.advance(observation(99), torch.ones(1, 29))
        self.assertEqual(pipeline.tick, 1)
        self.assertEqual(trace['tick'], 0)
        self.assertIsNone(trace['selected_action_issued_tick'])
        torch.testing.assert_close(selected, torch.zeros_like(selected))
        with self.assertRaises(ValueError):
            pipeline.reset(torch.zeros(2, 99))
        for value in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                ConstantDelays(value, 0)


class StopTests(unittest.TestCase):
    def metrics(self, post, fell=False, completed=True):
        speeds = [.4] * 60 + list(post)
        return stopping_metrics(speeds, np.asarray(speeds) * .1, .1, 60, 120, fell, completed)

    def test_reached_first_sustained_interval_and_paths(self):
        metrics = self.metrics([.2] * 10 + [0.] * 50)
        self.assertEqual(metrics['stop_status'], 'reached')
        self.assertAlmostEqual(metrics['stop_time_s'], 1.)
        self.assertAlmostEqual(metrics['path_after_switch_until_stop_m'], .2)
        self.assertEqual(metrics['residual_speed_last_full_second_m_s'], 0.)
        self.assertEqual(metrics['path_after_switch_window_s'], 6.)

    def test_never_reached_and_brief_dip_are_censored(self):
        for post in ([.2] * 60, [0.] * 4 + [.2] * 56, [.05] * 60):
            metrics = self.metrics(post)
            self.assertEqual(metrics['stop_status'], 'censored')
            self.assertTrue(metrics['stop_censored'])
            self.assertIsNone(metrics['stop_time_s'])
            self.assertIsNone(metrics['path_after_switch_until_stop_m'])

    def test_fall_is_failure_even_after_low_speed_and_no_full_residual(self):
        for post in ([.1] * 8, [0.] * 8):
            metrics = self.metrics(post, fell=True, completed=False)
            self.assertEqual(metrics['stop_status'], 'failure')
            self.assertFalse(metrics['stop_censored'])
            self.assertIsNone(metrics['stop_time_s'])
            self.assertIsNone(metrics['residual_speed_last_full_second_m_s'])
        before_switch = stopping_metrics([.4] * 5, [.04] * 5, .1, 60, 120, True, False)
        self.assertEqual(before_switch['path_after_switch_window_s'], 0.)
        self.assertEqual(before_switch['stop_status'], 'failure')


if __name__ == '__main__':
    unittest.main()
