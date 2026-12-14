"""G1 velocity evaluation on valid pre-reset physics states, through the native actor."""
from dataclasses import asdict
import csv
import json
from pathlib import Path
import time
import logging
import numpy as np
import torch
import mlflow
import yaml
from locomotion.mjlab_g1 import set_command, initial_state_snapshot
from locomotion.evaluation import write_results
from locomotion.delays import ConstantDelays, validate_actor_layout
from locomotion.delay_metrics import stopping_metrics
from locomotion.runtime import path


def end_reason(terminated: bool, truncated: bool, active_terms: list[str]) -> str:
    if terminated:
        return 'fall:' + ','.join(t for t in active_terms if t != 'time_out')
    return 'time_limit' if truncated else 'scenario_horizon'


def tracking_rmse(rows) -> dict[str, float]:
    data = np.asarray(rows)
    error = np.sqrt(np.mean((data[:, 2:5] - data[:, 5:8]) ** 2, axis=0))
    return dict(zip(('rmse_vx_m_s', 'rmse_vy_m_s', 'rmse_yaw_rad_s'), map(float, error)))


def metrics_from_rows(rows, episodes, target_deltas, latencies, dt):
    """Episode returns and cached-observation retrieval + normalized actor call latency."""
    data = np.asarray(rows)
    if not np.isfinite(data).all() or not np.isfinite(latencies).all():
        raise FloatingPointError('Nonfinite evaluation samples; refusing to report metrics')
    metrics = {**tracking_rmse(rows),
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
                 video: bool, video_seconds: float, observation_delay_steps: int = 0,
                 action_delay_steps: int = 0, reset_seeds=None, preliminary: bool = True,
                 pairing_reference: str | None = None):
        self.scenarios, self.episodes, self.seed = scenarios, episodes, seed
        self.warmup, self.video, self.video_seconds = warmup, video, video_seconds
        self.observation_delay_steps, self.action_delay_steps = observation_delay_steps, action_delay_steps
        self.reset_seeds = list(reset_seeds) if reset_seeds is not None else list(range(seed, seed + episodes))
        self.preliminary, self.pairing_reference = preliminary, pairing_reference
        if episodes < 1 or warmup < 1:
            raise ValueError('episodes and warmup must be positive')
        if len(self.reset_seeds) != episodes or len(set(self.reset_seeds)) != episodes:
            raise ValueError('reset_seeds must contain exactly episodes distinct seeds')
        if any(type(value) is not int or value < 0 for value in self.reset_seeds):
            raise ValueError('reset seeds must be nonnegative integers')

    def __call__(self, model, env, directory: Path) -> None:
        if env.num_envs != 1 or env.cfg.auto_reset:
            raise ValueError('Evaluation requires one environment and auto_reset=false')
        if self.video and env.render_mode != 'rgb_array':
            raise ValueError('video requires env render=true')
        raw, robot = env.unwrapped, env.unwrapped.scene['robot']
        dt = raw.step_dt
        native_layout = validate_actor_layout(raw.observation_manager)
        delays = self.delays = ConstantDelays(self.observation_delay_steps, self.action_delay_steps, native_layout)
        protocol = {'observation_delay_steps': delays.observation_delay_steps,
                    'action_delay_steps': delays.action_delay_steps,
                    'observation_delay_ms': delays.observation_delay_steps * dt * 1000,
                    'action_delay_ms': delays.action_delay_steps * dt * 1000,
                    'control_dt_s': dt, 'previous_action': 'previous issued normalized action',
                    'sensor_prehistory': 'reset measurement; padding timestamp=null',
                    'action_prehistory': 'normalized zero; padding timestamp=null',
                    'startup_seed': raw.cfg.seed, 'reset_seeds': self.reset_seeds,
                    'preliminary': self.preliminary}
        policy = model.get_inference_policy(device=str(env.device))
        if policy.is_recurrent:
            raise ValueError('This verified G1 policy is not recurrent')
        (directory / 'contract.json').write_text(json.dumps({**env.contract,
            'latency_scope': 'cached observation retrieval + actor normalization/forward; '
                             'excludes command-cache update, observation formation, physics and rendering',
            'latency_batch_size': 1, 'latency_warmup_calls': self.warmup}, indent=2))
        (directory / 'native_env.yaml').write_text(yaml.dump(asdict(env.cfg), sort_keys=False))
        policy.eval()
        policy.requires_grad_(False)
        frozen_state = {k: v.detach().clone() for k, v in policy.state_dict().items()}
        (directory / 'delay_protocol.json').write_text(json.dumps(protocol, indent=2))
        mlflow.log_params({'delay.' + k: v for k, v in protocol.items()})
        all_rows, all_episodes, all_deltas, all_latency = [], [], [], []
        total_steps = 0
        ranges = raw.cfg.commands['twist'].ranges
        if not self.scenarios or len({s.name for s in self.scenarios}) != len(self.scenarios):
            raise ValueError('Scenarios must be nonempty with distinct names')
        for scenario in self.scenarios:
            if not scenario.segments or Path(scenario.name).name != scenario.name:
                raise ValueError('Each scenario needs segments and a plain directory name')
            if scenario.name == 'walk_stop' and (len(scenario.segments) != 2
                    or list(scenario.segments[1].velocity) != [0., 0., 0.]):
                raise ValueError('walk_stop requires exactly a moving segment followed by zero command')
            for segment in scenario.segments:
                if len(segment.velocity) != 3:
                    raise ValueError('Expected [vx, vy, yaw_rate] command')
                for value, limit in zip(segment.velocity, [ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z]):
                    if not limit[0] <= value <= limit[1]:
                        raise ValueError(f'Command {segment.velocity} outside native play limits')
                ticks = round(segment.duration_s / dt)
                if ticks < 1 or not np.isclose(ticks * dt, segment.duration_s, rtol=0, atol=1e-9):
                    raise ValueError('Scenario durations must be positive integer control ticks')
            rows, episodes, deltas, latency, frames, targets = [], [], [], [], [], []
            output = directory / scenario.name
            output.mkdir()
            diagnostic = (output / 'delay_trace.jsonl').open('w')
            # Streaming avoids retaining 99+ action/target values for the whole study in RAM.
            try:
                self._evaluate_scenario(env, policy, scenario, output, diagnostic,
                                        rows, episodes, deltas, latency, frames, targets, protocol, total_steps)
            finally:
                diagnostic.close()
            total_steps += len(rows)
            metrics = metrics_from_rows(rows, episodes, deltas, latency, dt)
            write_results(output, metrics, rows, [e['duration_s'] for e in episodes], frames)
            (output / 'episodes.json').write_text(json.dumps(episodes, indent=2, allow_nan=False))
            with (output / 'applied_targets.csv').open('w') as f:
                writer = csv.writer(f)
                writer.writerow(['episode', 'time_s', *robot.actuator_names])
                writer.writerows(targets)
            mlflow.log_metrics({scenario.name + '/' + k: v for k, v in metrics.items()}, step=total_steps)
            all_rows.extend(rows)
            all_episodes.extend(episodes)
            all_deltas.extend(deltas)
            all_latency.extend(latency)
        for name, value in policy.state_dict().items():
            torch.testing.assert_close(value, frozen_state[name], rtol=0, atol=0)
        final = metrics_from_rows(all_rows, all_episodes, all_deltas, all_latency, dt)
        (directory / 'metrics.json').write_text(json.dumps(final, indent=2))
        (directory / 'episodes.json').write_text(json.dumps(all_episodes, indent=2, allow_nan=False))
        with (directory / 'episodes.csv').open('w') as f:
            fields = sorted({key for episode in all_episodes for key in episode})
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_episodes)
        mlflow.log_metrics({'eval/' + k: v for k, v in final.items()}, step=total_steps)

    def _evaluate_scenario(self, env, policy, scenario, output, diagnostic,
                           rows, episodes, deltas, latency, frames, targets, protocol, step_offset) -> None:
        raw, robot, dt, delays = env.unwrapped, env.unwrapped.scene['robot'], env.unwrapped.step_dt, self.delays
        for episode in range(self.episodes):
            logging.getLogger(__name__).info('scenario=%s startup=%s reset=%s delays=(%s,%s)',
                scenario.name, protocol['startup_seed'], self.reset_seeds[episode],
                delays.observation_delay_steps, delays.action_delay_steps)
            env.seed(self.reset_seeds[episode])
            env.reset()
            set_command(env, scenario.segments[0].velocity)
            snapshot = initial_state_snapshot(env, output / f'initial_state_{episode}.npz')
            snapshot_file = output / f'initial_state_{episode}.json'
            snapshot_file.write_text(json.dumps(snapshot, indent=2))
            if self.pairing_reference:
                reference = json.loads((path(self.pairing_reference) / scenario.name / snapshot_file.name).read_text())
                if reference != snapshot:
                    raise ValueError(f'Unpaired realized initial state: {scenario.name}, reset={self.reset_seeds[episode]}')
            delays.reset(env.get_observations()['actor'])
            warmup_input = env.get_observations().clone()
            warmup_input['actor'] = delays.actor_input(warmup_input['actor'])
            with torch.inference_mode():
                for _ in range(self.warmup):
                    policy(warmup_input)
            torch.cuda.synchronize(env.device)
            previous, total_return, count = None, 0., 0
            episode_rows, episode_deltas, speeds, distances = [], [], [], []
            position = robot.data.root_link_pos_w[0, :2].detach().cpu().numpy().copy()
            terminated = truncated = False
            for segment in scenario.segments:
                set_command(env, segment.velocity)
                for _ in range(round(segment.duration_s / dt)):
                    if self.video and episode == 0 and count * dt < self.video_seconds:
                        frames.append(raw.render())
                    torch.cuda.synchronize(env.device)
                    # get_observations() reads the prepared cache; term formation is not timed.
                    current = env.get_observations()
                    actor_input = current.clone()
                    actor_input['actor'] = delays.actor_input(current['actor'])
                    torch.cuda.synchronize(env.device)
                    start = time.perf_counter()
                    with torch.inference_mode():
                        # Preserve the exact metric name/scope: retrieval + normalized actor,
                        # excluding delay assembly and queue management.
                        env.get_observations()
                        action = policy(actor_input)
                    torch.cuda.synchronize(env.device)
                    latency.append((time.perf_counter() - start) * 1000)
                    selected, trace = delays.advance(current['actor'], action)
                    _, rewards, dones, _ = env.step(selected)
                    # Manual reset means these are terminal, never freshly reset, states.
                    velocity = [*robot.data.root_link_lin_vel_b[0, :2].tolist(), float(robot.data.root_link_ang_vel_b[0, 2])]
                    target = raw.sim.data.ctrl[0, robot.indexing.ctrl_ids].detach().cpu().numpy().copy()
                    if previous is not None:
                        delta = float(np.mean(np.square(target - previous)))
                        deltas.append(delta)
                        episode_deltas.append(delta)
                    previous = target
                    targets.append([episode, (count + 1) * dt, *target])
                    row = [episode, (count + 1) * dt, *list(segment.velocity), *velocity, float(rewards[0])]
                    rows.append(row)
                    episode_rows.append(row)
                    speeds.append(float(torch.linalg.vector_norm(robot.data.root_link_lin_vel_w[0, :2])))
                    new_position = robot.data.root_link_pos_w[0, :2].detach().cpu().numpy().copy()
                    distances.append(float(np.linalg.norm(new_position - position)))
                    position = new_position
                    trace.update(episode=episode, time_s=(count + 1) * dt,
                                 command=list(segment.velocity), measured_velocity_body=velocity,
                                 horizontal_speed_m_s=speeds[-1], horizontal_path_increment_m=distances[-1],
                                 issued_action_policy_order=action[0].tolist(),
                                 selected_action_policy_order=selected[0].tolist(),
                                 applied_target_actuator_order_rad=target.tolist())
                    for age in ('actor_sensor_age', 'action_age', 'measurement_age'):
                        trace[age + '_ms'] = None if trace[age + '_steps'] is None else trace[age + '_steps'] * dt * 1000
                    diagnostic.write(json.dumps(trace, allow_nan=False) + '\n')
                    total_return += float(rewards[0])
                    count += 1
                    terminated = bool(raw.reset_terminated[0])
                    truncated = bool(raw.reset_time_outs[0])
                    if bool(dones[0]):
                        break
                if terminated or truncated:
                    break
            active = [name for name in raw.termination_manager.active_terms if bool(raw.termination_manager.get_term(name)[0])]
            horizon = sum(round(s.duration_s / dt) for s in scenario.segments)
            survived = not terminated and count == horizon
            result = {'scenario': scenario.name, 'episode': episode, 'seed': self.reset_seeds[episode],
                             **{k: protocol[k] for k in ('startup_seed', 'observation_delay_steps', 'action_delay_steps',
                                  'observation_delay_ms', 'action_delay_ms', 'control_dt_s', 'preliminary')},
                             'initial_state_sha256': snapshot['sha256_by_field'],
                             'duration_s': count * dt, 'return': total_return,
                             'terminated': terminated, 'truncated': truncated,
                             'survived': survived, 'fall_observed': terminated,
                             'time_to_fall_s': count * dt if terminated else None,
                             'survival_observation_s': count * dt,
                             'survival_right_censored': not terminated,
                             **tracking_rmse(episode_rows),
                             'applied_target_delta_mse_rad2': float(np.mean(episode_deltas)) if episode_deltas else None,
                             'reason': end_reason(terminated, truncated, active)}
            if scenario.name == 'walk_stop':
                switch = round(scenario.segments[0].duration_s / dt)
                for label, phase_rows in [('before_switch', episode_rows[:switch]), ('after_switch', episode_rows[switch:])]:
                    result[label + '_duration_s'] = len(phase_rows) * dt
                    phase_metrics = (tracking_rmse(phase_rows) if phase_rows else
                                     dict.fromkeys(('rmse_vx_m_s', 'rmse_vy_m_s', 'rmse_yaw_rad_s')))
                    result.update({label + '_' + key: value for key, value in phase_metrics.items()})
                result.update(stopping_metrics(speeds, distances, dt, switch, horizon, terminated, survived))
            episodes.append(result)
            mlflow.log_metrics({scenario.name + '/episode/' + key: float(value)
                                for key, value in result.items()
                                if isinstance(value, (int, float, bool)) and key not in {'seed', 'startup_seed'}},
                               step=step_offset + len(rows))
