"""Offline episode aggregation/paired bootstrap/plots; never instantiate a simulator."""
import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import json
from pathlib import Path

import mlflow
import numpy as np
from omegaconf import OmegaConf

from locomotion.runtime import path, run


METRICS = ('rmse_vx_m_s', 'rmse_vy_m_s', 'rmse_yaw_rad_s', 'duration_s', 'return',
           'survived', 'survival_observation_s', 'time_to_fall_s',
           'applied_target_delta_mse_rad2', 'stop_time_s',
           'path_after_switch_until_stop_m', 'path_after_switch_until_episode_end_m',
           'path_after_switch_window_s', 'residual_speed_last_full_second_m_s',
           'before_switch_rmse_vx_m_s', 'after_switch_rmse_vx_m_s',
           'before_switch_rmse_vy_m_s', 'after_switch_rmse_vy_m_s',
           'before_switch_rmse_yaw_rad_s', 'after_switch_rmse_yaw_rad_s')


def load_episodes(studies: list[Path]) -> list[dict]:
    """Reuse referenced zero episodes once; reject duplicated experimental units."""
    runs, visited = {}, set()

    def visit(root):
        root = root.resolve()
        if root in visited:
            return
        visited.add(root)
        manifest = json.loads((root / 'study.json').read_text())
        if manifest['status'] != 'finished':
            raise ValueError(f'Incomplete study: {root}')
        if manifest.get('reference_study'):
            visit(path(manifest['reference_study']))
        for item in manifest['runs']:
            runs[path(item['directory']).resolve()] = item

    for study in studies:
        visit(study)
    episodes, units = [], set()
    for directory in runs:
        for episode in json.loads((directory / 'episodes.json').read_text()):
            key = tuple(episode[k] for k in ('scenario', 'startup_seed', 'seed', 'observation_delay_steps', 'action_delay_steps'))
            if key in units:
                raise ValueError(f'Duplicate experimental unit: {key}')
            units.add(key)
            episodes.append({**episode, 'run_directory': str(directory)})
    baseline = {(e['scenario'], e['startup_seed'], e['seed']): e for e in episodes
                if e['observation_delay_steps'] == e['action_delay_steps'] == 0}
    for episode in episodes:
        key = tuple(episode[k] for k in ('scenario', 'startup_seed', 'seed'))
        reference = baseline[key]
        if episode['initial_state_sha256'] != reference['initial_state_sha256']:
            raise ValueError(f'Realized state/DR mismatch: {key}')
        if episode['preliminary'] != reference['preliminary'] or episode['control_dt_s'] != reference['control_dt_s']:
            raise ValueError(f'Incompatible comparison protocol: {key}')
    return episodes


def hierarchical_interval(values: dict[int, list[float]], rng, repeats: int) -> list[float] | None:
    """Resample startup clusters, then reset episodes within each selected cluster."""
    seeds = sorted(values)
    if len(seeds) < 2:
        return None
    draws = []
    for _ in range(repeats):
        samples = []
        for seed in rng.choice(seeds, len(seeds), replace=True):
            sample = values[seed]
            samples.extend(rng.choice(sample, len(sample), replace=True))
        draws.append(np.mean(samples))
    return np.percentile(draws, [2.5, 97.5]).tolist()


def summarize(episodes: list[dict], bootstrap_seed: int, repeats: int) -> list[dict]:
    if repeats < 1:
        raise ValueError('bootstrap repeats must be positive')
    rng = np.random.default_rng(bootstrap_seed)
    grouped = defaultdict(list)
    for episode in episodes:
        grouped[(episode['scenario'], episode['observation_delay_steps'], episode['action_delay_steps'])].append(episode)
    summaries = []
    for (scenario, observation, action), sample in sorted(grouped.items()):
        baseline = {(e['startup_seed'], e['seed']): e for e in grouped[(scenario, 0, 0)]}
        keys = {(e['startup_seed'], e['seed']) for e in sample}
        if keys != set(baseline):
            raise ValueError('Conditions must cover exactly the same startup/reset pairs')
        counts = {'n': len(sample), 'startup_seeds': len({e['startup_seed'] for e in sample}),
                  'falls': sum(e['fall_observed'] for e in sample),
                  'full_scenarios': sum(e['survived'] for e in sample)}
        if any('stop_status' in e for e in sample):
            counts.update({'stop_reached': sum(e.get('stop_status') == 'reached' for e in sample),
                           'stop_censored': sum(e.get('stop_status') == 'censored' for e in sample),
                           'stop_failure': sum(e.get('stop_status') == 'failure' for e in sample)})
        # Conditional summaries are separate; pooled tick RMSE is never the primary statistic.
        for subset, selected in [('all_episodes', sample), ('conditional_full_scenarios', [e for e in sample if e['survived']])]:
            for metric in METRICS:
                available = [e for e in selected if e.get(metric) is not None]
                if not available:
                    continue
                values, deltas = defaultdict(list), defaultdict(list)
                for episode in available:
                    values[episode['startup_seed']].append(float(episode[metric]))
                    reference = baseline[episode['startup_seed'], episode['seed']]
                    if reference.get(metric) is not None and (subset == 'all_episodes' or reference['survived']):
                        deltas[episode['startup_seed']].append(float(episode[metric]) - float(reference[metric]))
                mean = float(np.mean([float(e[metric]) for e in available]))
                summaries.append({'scenario': scenario, 'observation_delay_steps': observation,
                    'action_delay_steps': action, 'observation_delay_ms': sample[0]['observation_delay_ms'],
                    'action_delay_ms': sample[0]['action_delay_ms'], 'preliminary': sample[0]['preliminary'],
                    'subset': subset, 'metric': metric, **counts, 'available_n': len(available),
                    'mean': mean, 'ci95': hierarchical_interval(values, rng, repeats),
                    'paired_delta_mean': float(np.mean([v for group in deltas.values() for v in group])) if deltas else None,
                    'paired_delta_ci95': hierarchical_interval(deltas, rng, repeats),
                    'paired_available_n': sum(map(len, deltas.values()))})
    return summaries


def write_csv(filename: Path, records: list[dict]) -> None:
    with filename.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for row in records for k in row}))
        writer.writeheader()
        writer.writerows(records)


def plot_results(directory: Path, summaries: list[dict], episodes: list[dict]) -> None:
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    metrics = [('rmse_vx_m_s', 'episode RMSE vx [m/s]'), ('rmse_vy_m_s', 'episode RMSE vy [m/s]'),
               ('rmse_yaw_rad_s', 'episode RMSE yaw [rad/s]'), ('survived', 'full scenario fraction'),
               ('duration_s', 'observed duration [s]'), ('applied_target_delta_mse_rad2', 'target smoothness [rad²]'),
               ('stop_time_s', 'stop time [s], reached only'), ('path_after_switch_until_stop_m', 'path to stop [m], reached only'),
               ('path_after_switch_until_episode_end_m', 'post-switch path to episode end [m]'),
               ('time_to_fall_s', 'time to fall [s], falls only'),
               ('residual_speed_last_full_second_m_s', 'last second speed [m/s], full only')]
    for scenario in sorted({e['scenario'] for e in episodes}):
        fig, axes = plt.subplots(4, 3, figsize=(14, 13))
        for axis, (metric, label) in zip(axes.flat, metrics):
            for kind in ('observation', 'action'):
                rows = [s for s in summaries if s['scenario'] == scenario and s['metric'] == metric
                        and s['subset'] == 'all_episodes' and s[('action' if kind == 'observation' else 'observation') + '_delay_steps'] == 0]
                rows.sort(key=lambda s: s[kind + '_delay_ms'])
                if not rows:
                    continue
                x, y = [s[kind + '_delay_ms'] for s in rows], [s['mean'] for s in rows]
                axis.plot(x, y, 'o-', label=kind)
                if all(s['ci95'] is not None for s in rows):
                    axis.fill_between(x, [s['ci95'][0] for s in rows], [s['ci95'][1] for s in rows], alpha=.15)
            axis.set_ylabel(label)
            axis.set_xlabel('delay [ms]')
        axes.flat[-1].axis('off')
        axes.flat[0].legend()
        fig.suptitle(scenario + ' — episode means; tracking must be read with survival/duration')
        fig.tight_layout()
        fig.savefig(directory / (scenario + '_delay_curves.png'))
        plt.close(fig)
        # Deterministic examples: smallest startup/reset pair, no selection by outcome.
        sample = sorted([e for e in episodes if e['scenario'] == scenario],
                        key=lambda e: (e['startup_seed'], e['seed'], e['observation_delay_steps'], e['action_delay_steps']))
        pair = sample[0]['startup_seed'], sample[0]['seed']
        examples = [e for e in sample if (e['startup_seed'], e['seed']) == pair]
        fig, axes = plt.subplots(3, 1, figsize=(10, 8))
        for episode in examples:
            data = np.genfromtxt(path(episode['run_directory']) / scenario / 'tracking.csv', delimiter=',', names=True)
            data = data[data['episode'] == episode['episode']]
            label = f"obs={episode['observation_delay_steps']}, action={episode['action_delay_steps']}"
            for axis, actual, command in zip(axes, ('vx', 'vy', 'yaw'), ('cmd_vx', 'cmd_vy', 'cmd_yaw')):
                axis.plot(data['time_s'], data[actual], label=label)
                axis.plot(data['time_s'], data[command], 'k--', alpha=.2)
                axis.set_ylabel(actual + (' [rad/s]' if actual == 'yaw' else ' [m/s]'))
        axes[0].legend(fontsize=6, ncol=3)
        axes[-1].set_xlabel('episode time [s]; dashed = command')
        fig.suptitle(f'{scenario}, startup/reset={pair}, includes all outcomes')
        fig.tight_layout()
        fig.savefig(directory / (scenario + '_example_timeseries.png'))
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True, nargs='+')
    parser.add_argument('--output', required=True)
    parser.add_argument('--bootstrap-seed', type=int, required=True)
    parser.add_argument('--bootstrap-repeats', type=int, required=True)
    args = parser.parse_args()
    studies = [path(value) for value in args.study]
    episodes = load_episodes(studies)
    summaries = summarize(episodes, args.bootstrap_seed, args.bootstrap_repeats)
    cfg = deepcopy(OmegaConf.load(studies[0] / 'config.yaml'))
    cfg.output_root, cfg.logging.run_name = args.output, 'delay-offline-summary'
    with run(cfg) as directory:
        metadata = {'studies': [str(study) for study in studies], 'bootstrap_seed': args.bootstrap_seed,
                    'bootstrap_repeats': args.bootstrap_repeats, 'bootstrap': 'startup cluster then reset; paired differences',
                    'limitations': 'five startup seeds give imprecise intervals; null metrics use available subsets',
                    'timeseries_selection': 'smallest startup/reset pair, every condition including failures'}
        (directory / 'analysis.json').write_text(json.dumps(metadata, indent=2))
        (directory / 'episodes.json').write_text(json.dumps(episodes, indent=2, allow_nan=False))
        (directory / 'summary.json').write_text(json.dumps(summaries, indent=2, allow_nan=False))
        write_csv(directory / 'episodes.csv', episodes)
        write_csv(directory / 'summary.csv', summaries)
        plot_results(directory, summaries, episodes)
        mlflow.log_params({'analysis.' + k: str(v) for k, v in metadata.items()})
        for summary in summaries:
            if summary['subset'] == 'all_episodes':
                key = f"{summary['scenario']}/obs{summary['observation_delay_steps']}_action{summary['action_delay_steps']}/{summary['metric']}"
                mlflow.log_metrics({key: summary['mean']}, step=sum(round(e['duration_s'] / e['control_dt_s']) for e in episodes))


if __name__ == '__main__':
    main()
