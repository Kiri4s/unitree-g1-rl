"""Legacy SB3 G1 evaluation; batch-one predict latency excludes environment observations."""
import csv
import json
import time
import numpy as np
import torch
import mlflow


def sync(model):
    if model.device.type == 'cuda':
        torch.cuda.synchronize(model.device)


def evaluate(model, env, episodes, seed, warmup=0, video=False):
    if env.num_envs != 1 or episodes < 1:
        raise ValueError('Evaluation requires one environment and positive episodes')
    env.seed(seed)
    obs = env.reset()
    for _ in range(warmup):
        model.predict(obs, deterministic=True)
    sync(model)
    rows, returns, durations, survived, latency, changes, frames = [], [], [], [], [], [], []
    dt = env.get_attr('dt')[0]
    command = np.array([env.get_attr('_rew_cfg')[0]['v_target'], 0., 0.])
    total, length, previous = 0., 0, None
    episode = 0
    while episode < episodes:
        if video and episode == 0:
            frames.append(env.env_method('render')[0])
        sync(model)
        start = time.perf_counter()
        action, _ = model.predict(obs, deterministic=True)
        sync(model)
        latency.append((time.perf_counter() - start) * 1000)
        obs, reward, done, infos = env.step(action)
        info = infos[0]
        applied = info['applied_action']
        if previous is not None:
            changes.append(float(np.mean((applied - previous) ** 2)))
        previous = applied.copy()
        # G1 reward's target is world vx, so compare world velocity for this legacy task.
        velocity = info['world_velocity']
        rows.append([episode, length * dt, *command, *velocity, float(reward[0])])
        total += float(reward[0])
        length += 1
        if done[0]:
            returns.append(total)
            durations.append(length * dt)
            survived.append(not info['fell'])
            episode += 1
            total, length, previous = 0., 0, None
    data = np.array(rows)
    rmse = np.sqrt(np.mean((data[:, 2:5] - data[:, 5:8]) ** 2, axis=0))
    metrics = {'mean_episode_return': float(np.mean(returns)), 'mean_duration_s': float(np.mean(durations)),
               'survival_rate': float(np.mean(survived)), 'rmse_vx_m_s': float(rmse[0]),
               'rmse_vy_m_s': float(rmse[1]), 'rmse_yaw_rad_s': float(rmse[2]),
               'policy_predict_latency_p50_ms': float(np.percentile(latency, 50)),
               'policy_predict_latency_p95_ms': float(np.percentile(latency, 95)), 'policy_hz': 1 / dt}
    if changes:
        metrics['applied_action_delta_mse'] = float(np.mean(changes))
    return metrics, rows, frames, durations


class Evaluator:
    def __init__(self, episodes, seed, warmup, video):
        self.episodes, self.seed, self.warmup, self.video = episodes, seed, warmup, video

    def __call__(self, model, env, directory):
        metrics, rows, frames, durations = evaluate(model, env, self.episodes, self.seed, self.warmup, self.video)
        write_results(directory, metrics, rows, durations, frames)
        mlflow.log_metrics({'eval/' + k: v for k, v in metrics.items()}, step=len(rows))


def write_results(directory, metrics, rows, durations, frames=()):
    (directory / 'metrics.json').write_text(json.dumps({**metrics, 'episode_durations_s': durations}, indent=2))
    with (directory / 'tracking.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['episode', 'time_s', 'cmd_vx', 'cmd_vy', 'cmd_yaw', 'vx', 'vy', 'yaw', 'reward'])
        writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    data = np.array(rows)
    fig, axes = plt.subplots(3, 1, figsize=(8, 6))
    for i, axis in enumerate(axes):
        for ep in np.unique(data[:, 0]):
            d = data[data[:, 0] == ep]
            axis.plot(d[:, 1], d[:, 2 + i], '--', label='command' if ep == 0 else None)
            axis.plot(d[:, 1], d[:, 5 + i], label='measured' if ep == 0 else None)
        axis.set_ylabel(['vx [m/s]', 'vy [m/s]', 'yaw [rad/s]'][i])
    axes[0].legend()
    axes[-1].set_xlabel('episode time [s]')
    fig.tight_layout()
    fig.savefig(directory / 'tracking.png')
    plt.close(fig)
    if frames:
        import imageio.v2 as imageio
        imageio.mimsave(directory / 'video.mp4', frames, fps=round(metrics['policy_hz']))
