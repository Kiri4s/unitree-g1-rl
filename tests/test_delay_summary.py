"""Episode statistics preserve pairing, failure counts and conditional subsets."""
import unittest
import numpy as np

from scripts.summarize_delays import summarize, hierarchical_interval


class SummaryTests(unittest.TestCase):
    def episodes(self):
        rows = []
        for startup in (42, 43):
            for seed in (20000, 20001):
                for delay in (0, 1):
                    rows.append({'scenario': 'forward', 'startup_seed': startup, 'seed': seed,
                                 'observation_delay_steps': delay, 'action_delay_steps': 0,
                                 'observation_delay_ms': delay * 20., 'action_delay_ms': 0.,
                                 'preliminary': True, 'fall_observed': bool(delay and seed == 20000),
                                 'survived': not (delay and seed == 20000),
                                 'rmse_vx_m_s': startup / 100 + seed / 100000 + delay * .1})
        return rows

    def test_paired_cluster_offset_cancels_and_failure_counts_remain_visible(self):
        summaries = summarize(self.episodes(), 7, 40)
        full = next(s for s in summaries if s['observation_delay_steps'] == 1
                    and s['metric'] == 'rmse_vx_m_s' and s['subset'] == 'all_episodes')
        self.assertEqual(full['n'], 4)
        self.assertEqual(full['falls'], 2)
        self.assertEqual(full['startup_seeds'], 2)
        self.assertAlmostEqual(full['paired_delta_mean'], .1)
        np.testing.assert_allclose(full['paired_delta_ci95'], [.1, .1])
        conditional = next(s for s in summaries if s['observation_delay_steps'] == 1
                           and s['metric'] == 'rmse_vx_m_s' and s['subset'] == 'conditional_full_scenarios')
        self.assertEqual(conditional['available_n'], 2)
        self.assertEqual(conditional['paired_available_n'], 2)

    def test_missing_reset_pair_is_rejected(self):
        rows = self.episodes()
        rows.pop()
        with self.assertRaises(ValueError):
            summarize(rows, 7, 10)

    def test_no_cluster_interval_from_one_startup_seed(self):
        self.assertIsNone(hierarchical_interval({42: [1., 2., 3.]}, np.random.default_rng(7), 40))


if __name__ == '__main__':
    unittest.main()
