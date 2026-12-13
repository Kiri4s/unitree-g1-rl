"""G1 velocity evaluation on valid pre-reset physics states, through the native actor."""
from dataclasses import asdict
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
import mlflow
import yaml
from locomotion.mjlab_g1 import set_command
from locomotion.evaluation import write_results


def end_reason(terminated: bool, truncated: bool, active_terms: list[str]) -> str:
    if terminated:
        return 'fall:' + ','.join(t for t in active_terms if t != 'time_out')
    return 'time_limit' if truncated else 'scenario_horizon'


def metrics_from_rows(rows, episodes, target_deltas, latencies, dt):
    """Episode returns and cached-observation retrieval + normalized actor call latency."""
    data = np.asarray(rows)
    if not np.isfinite(data).all() or not np.isfinite(latencies).all():
        raise FloatingPointError('Nonfinite evaluation samples; refusing to report metrics')
    error = np.sqrt(np.mean((data[:, 2:5] - data[:, 5:8]) ** 2, axis=0))
    metrics = {'rmse_vx_m_s': float(error[0]), 'rmse_vy_m_s': float(error[1]),
               'rmse_yaw_rad_s': float(error[2]),
               'survival_rate': float(np.mean([e['survived'] for e in episodes])),
               'mean_episode_return': float(np.mean([e['return'] for e in episodes])),
               'mean_duration_s': float(np.mean([e['duration_s'] for e in episodes])),
               'completed_episodes': len(episodes), 'valid_transitions': len(rows), 'policy_hz': 1 / dt,
               'cached_obs_actor_latency_p50_ms': float(np.percentile(latencies, 50)),
               'cached_obs_actor_latency_p95_ms': float(np.percentile(latencies, 95))}
    if target_deltas:
        metrics['applied_target_delta_mse_rad2'] = float(np.mean(target_deltas))
    return metrics


class Evaluator:
    def __init__(self, scenarios, episodes: int, seed: int, warmup: int,
                 video: bool, video_seconds: float):
        self.scenarios, self.episodes, self.seed = scenarios, episodes, seed
        self.warmup, self.video, self.video_seconds = warmup, video, video_seconds
        if episodes < 1 or warmup < 1:
            raise ValueError('episodes and warmup must be positive')

    def __call__(self, model, env, directory: Path) -> None:
        if env.num_envs != 1 or env.cfg.auto_reset:
            raise ValueError('Evaluation requires one environment and auto_reset=false')
        if self.video and env.render_mode != 'rgb_array':
            raise ValueError('video requires env render=true')
        raw, robot = env.unwrapped, env.unwrapped.scene['robot']
        dt = raw.step_dt
        policy = model.get_inference_policy(device=str(env.device))
        if policy.is_recurrent:
            raise ValueError('This verified G1 policy is not recurrent')
        (directory / 'contract.json').write_text(json.dumps({**env.contract,
            'latency_scope': 'cached observation retrieval + actor normalization/forward; '
                             'excludes command-cache update, observation formation, physics and rendering',
            'latency_batch_size': 1, 'latency_warmup_calls': self.warmup}, indent=2))
        (directory / 'native_env.yaml').write_text(yaml.dump(asdict(env.cfg), sort_keys=False))
        observation_count = policy.obs_normalizer.count.clone()
        all_rows, all_episodes, all_deltas, all_latency = [], [], [], []
        total_steps = 0
        ranges = raw.cfg.commands['twist'].ranges
        for scenario in self.scenarios:
            for segment in scenario.segments:
                for value, limit in zip(segment.velocity, [ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z]):
                    if not limit[0] <= value <= limit[1]:
                        raise ValueError(f'Command {segment.velocity} outside native play limits')
                if segment.duration_s <= 0:
                    raise ValueError('Scenario segments must have positive duration')
            rows, episodes, deltas, latency, frames, targets = [], [], [], [], [], []
            for episode in range(self.episodes):
                env.seed(self.seed + episode)
                env.reset()
                set_command(env, scenario.segments[0].velocity)
                with torch.inference_mode():
                    for _ in range(self.warmup):
                        policy(env.get_observations())
                torch.cuda.synchronize(env.device)
                previous, total_return, count = None, 0., 0
                terminated = truncated = False
                for segment in scenario.segments:
                    set_command(env, segment.velocity)
                    for _ in range(round(segment.duration_s / dt)):
                        if self.video and episode == 0 and count * dt < self.video_seconds:
                            frames.append(raw.render())
                        torch.cuda.synchronize(env.device)
                        # get_observations() reads the prepared cache; term formation is not timed.
                        start = time.perf_counter()
                        with torch.inference_mode():
                            action = policy(env.get_observations())
                        torch.cuda.synchronize(env.device)
                        latency.append((time.perf_counter() - start) * 1000)
                        if action.shape != (1, 29) or not torch.isfinite(action).all():
                            raise ValueError('Invalid G1 actions')
                        _, rewards, dones, _ = env.step(action)
                        # Manual reset means these are terminal, never freshly reset, states.
                        velocity = [*robot.data.root_link_lin_vel_b[0, :2].tolist(), float(robot.data.root_link_ang_vel_b[0, 2])]
                        target = raw.sim.data.ctrl[0, robot.indexing.ctrl_ids].detach().cpu().numpy().copy()
                        if previous is not None:
                            deltas.append(float(np.mean(np.square(target - previous))))
                        previous = target
                        targets.append([episode, (count + 1) * dt, *target])
                        rows.append([episode, (count + 1) * dt, *list(segment.velocity), *velocity, float(rewards[0])])
                        total_return += float(rewards[0])
                        count += 1
                        total_steps += 1
                        terminated = bool(raw.reset_terminated[0])
                        truncated = bool(raw.reset_time_outs[0])
                        if bool(dones[0]):
                            break
                    if terminated or truncated:
                        break
                active = [name for name in raw.termination_manager.active_terms if bool(raw.termination_manager.get_term(name)[0])]
                horizon = sum(round(s.duration_s / dt) for s in scenario.segments)
                episodes.append({'scenario': scenario.name, 'episode': episode, 'seed': self.seed + episode,
                                 'duration_s': count * dt, 'return': total_return,
                                 'terminated': terminated, 'truncated': truncated,
                                 'survived': not terminated and count == horizon,
                                 'reason': end_reason(terminated, truncated, active)})
            metrics = metrics_from_rows(rows, episodes, deltas, latency, dt)
            output = directory / scenario.name
            output.mkdir()
            write_results(output, metrics, rows, [e['duration_s'] for e in episodes], frames)
            (output / 'episodes.json').write_text(json.dumps(episodes, indent=2))
            with (output / 'applied_targets.csv').open('w') as f:
                writer = csv.writer(f)
                writer.writerow(['episode', 'time_s', *robot.actuator_names])
                writer.writerows(targets)
            mlflow.log_metrics({scenario.name + '/' + k: v for k, v in metrics.items()}, step=total_steps)
            all_rows.extend(rows)
            all_episodes.extend(episodes)
            all_deltas.extend(deltas)
            all_latency.extend(latency)
        torch.testing.assert_close(policy.obs_normalizer.count, observation_count, rtol=0, atol=0)
        final = metrics_from_rows(all_rows, all_episodes, all_deltas, all_latency, dt)
        (directory / 'metrics.json').write_text(json.dumps(final, indent=2))
        (directory / 'episodes.json').write_text(json.dumps(all_episodes, indent=2))
        mlflow.log_metrics({'eval/' + k: v for k, v in final.items()}, step=total_steps)
