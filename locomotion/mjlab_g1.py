"""Pinned upstream G1 task and RSL-RL models; project MLflow/checkpoint adapter."""
from copy import deepcopy
from dataclasses import asdict
from math import prod
import json
import os
from pathlib import Path
import random
import yaml
import numpy as np
import torch
from omegaconf import OmegaConf
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.observations import generated_commands
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
import mjlab.tasks
from mjlab.tasks.registry import load_env_cfg
from locomotion.mjlab_contract import TASK, FRAMEWORK_REVISION, CHECKPOINT_SHA256, validate_published_env
from locomotion.runtime import path, sha256
from locomotion.delays import validate_actor_layout


def make_env(task: str, num_envs: int, seed: int, device: str, play: bool,
             auto_reset: bool, episode_length_s: float, physics_dt: float,
             decimation: int, contract_source: str | None, render: bool,
             domain_randomization: str, camera_width: int, camera_height: int) -> RslRlVecEnvWrapper:
    """Instantiate the native task; evaluation uses manual reset to retain terminal state."""
    if task != TASK:
        raise ValueError(f'Only the verified task {TASK} is supported')
    if not device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('G1 mjlab backend requires explicitly available CUDA; no CPU fallback')
    os.environ.setdefault('WARP_CACHE_PATH', str(path('outputs/warp_cache')))
    os.environ.setdefault('MPLCONFIGDIR', str(path('outputs/matplotlib')))
    cfg = load_env_cfg(task, play=False)
    contract = validate_published_env(cfg, path(contract_source)) if contract_source else {'task': task}
    if play:
        cfg = load_env_cfg(task, play=True)
    if physics_dt != cfg.sim.mujoco.timestep or decimation != cfg.decimation:
        raise ValueError('Changing the published policy/physics frequency requires a separate experiment')
    cfg.scene.num_envs, cfg.seed = num_envs, seed
    cfg.auto_reset, cfg.episode_length_s = auto_reset, episode_length_s
    cfg.viewer.width, cfg.viewer.height = camera_width, camera_height
    if domain_randomization == 'off':
        for name in ['foot_friction', 'encoder_bias', 'base_com', 'push_robot']:
            cfg.events.pop(name, None)
    elif domain_randomization != 'native':
        raise ValueError('domain_randomization must be native or off')
    raw = ManagerBasedRlEnv(cfg, device=device, render_mode='rgb_array' if render else None)
    try:
        env = RslRlVecEnvWrapper(raw)
        if env.num_actions != 29:
            raise ValueError('Expected the full 29-DoF G1')
        actor_layout = validate_actor_layout(raw.observation_manager)
        env.contract = {**contract, 'framework_revision': FRAMEWORK_REVISION,
                        'auto_reset': auto_reset, 'domain_randomization': domain_randomization,
                        'physics_dt': raw.physics_dt, 'policy_dt': raw.step_dt,
                        'quaternion': 'wxyz', 'velocity_frame': 'root/pelvis body',
                        'actor_observations': list(raw.cfg.observations['actor'].terms),
                        'actor_term_slices': {name: [block.start, block.stop] for name, block in actor_layout.items()},
                        'joint_order': list(raw.action_manager.get_term('joint_pos').target_names),
                        'actuator_order': list(raw.scene['robot'].actuator_names),
                        'actuator_to_policy_index': [raw.action_manager.get_term('joint_pos').target_names.index(n)
                                                     for n in raw.scene['robot'].actuator_names],
                        'action_scale_policy_order': torch.as_tensor(raw.action_manager.get_term('joint_pos').scale).detach().cpu().tolist(),
                        'action_offset_policy_order': torch.as_tensor(raw.action_manager.get_term('joint_pos').offset).detach().cpu().tolist(),
                        'applied_target_formula': 'offset + scale * action - encoder_bias; ctrl reordered to actuator order',
                        'target_measurement': 'MuJoCo ctrl of builtin position actuators after final physics substep; rad'}
        return env
    except BaseException:
        raw.close()
        raise


def initial_state_snapshot(env, filename: Path) -> dict:
    """Save realized startup DR and reset state; compare bytes rather than seed labels."""
    raw, robot = env.unwrapped, env.unwrapped.scene['robot']
    tensors = {'qpos': raw.sim.data.qpos, 'qvel': raw.sim.data.qvel,
               'encoder_bias': robot.data.encoder_bias,
               'actor': env.get_observations()['actor']}
    for name in sorted(raw.sim.expanded_fields | {'geom_friction', 'body_ipos'}):
        tensors['model.' + name] = getattr(raw.sim.model, name)
    arrays = {name: value.detach().cpu().numpy().copy() for name, value in tensors.items()}
    np.savez_compressed(filename, **arrays)
    # Hash individual array content: ZIP archive timestamps are not reproducible.
    import hashlib
    hashes = {name: hashlib.sha256(str((value.shape, value.dtype)).encode() + value.tobytes()).hexdigest()
              for name, value in arrays.items()}
    return {'sha256_by_field': hashes,
            'scope': 'qpos, qvel, initial actor cache, encoder bias, all expanded model fields, friction, COM'}


def set_command(env, velocity) -> None:
    """Set a body-frame command and patch its cached observation, without advancing time."""
    raw = env.unwrapped
    manager = raw.observation_manager
    # Pinned mjlab caches compute() results here. Invalidating/recomputing that
    # cache would also resample noise and append to other terms' delay buffers.
    cache = manager._obs_buffer
    if cache is None:
        raise RuntimeError('reset/step must populate observations before setting a command')
    command_views = []
    for group, names in manager.active_terms.items():
        if 'command' not in names:
            continue
        cfg = manager.get_term_cfg(group, 'command')
        group_cfg = manager.cfg[group]
        if (cfg.func is not generated_commands or cfg.params != {'command_name': 'twist'}
                or cfg.noise is not None or cfg.clip is not None or cfg.scale is not None
                or cfg.history_length or cfg.delay_min_lag or cfg.delay_max_lag
                or not group_cfg.concatenate_terms or group_cfg.concatenate_dim != -1):
            raise ValueError('Command cache patch requires the native stateless, unscaled G1 command term')
        index = names.index('command')
        dims = manager.group_obs_term_dim[group]
        if tuple(dims[index]) != (3,) or cache[group].ndim != 2:
            raise ValueError('Expected a three-component command in a flat observation group')
        start = sum(prod(shape) for shape in dims[:index])
        command_views.append(cache[group][:, start:start + 3])
    if not command_views:
        raise ValueError('No cached command observation found')
    cmd = raw.command_manager.get_term('twist')
    for name in ['is_heading_env', 'is_standing_env', 'is_world_env', 'is_forward_env']:
        getattr(cmd, name).fill_(False)
    cmd.time_left.fill_(1e9)
    cmd.vel_command_b[:] = torch.as_tensor(velocity, device=env.device)
    # _update_command otherwise derives heading targets when heading_command=True.
    cmd.cfg.heading_command = False
    # raw.obs_buf and TensorDicts returned by the wrapper share these tensors.
    # Only this stateless term changes; all history/delay state remains untouched.
    for view in command_views:
        view.copy_(cmd.command)


def safe_load(checkpoint: str, device: str) -> dict:
    """Never fall back to unbounded pickle execution for third-party weights."""
    return torch.load(path(checkpoint), map_location=device, weights_only=True)


class Runner(MjlabOnPolicyRunner):
    """Native PPO, plus safe full checkpoints on completed update boundaries."""
    def save(self, filename: str, infos=None) -> None:
        state = self.alg.save()
        numpy_state = np.random.get_state()
        state.update(iter=self.current_learning_iteration, infos=infos,
                     project_state={'format': 'g1-mjlab-v1', 'transitions': self.transitions,
                                    'common_step_counter': self.env.unwrapped.common_step_counter,
                                    'sim_step_counter': self.env.unwrapped._sim_step_counter,
                                    'learning_rate': self.alg.learning_rate,
                                    'agent': self.agent_config,
                                    'python_rng': random.getstate(),
                                    'numpy_rng': [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
                                    'torch_rng': torch.get_rng_state(),
                                    'cuda_rng': torch.cuda.get_rng_state_all()})
        torch.save(state, filename)


def make_model(env, agent, mode: str, checkpoint: str | None, device: str) -> Runner:
    """fresh, actor_init, inference, or resume of our full state (not just actor weights)."""
    import mlflow
    original = OmegaConf.to_container(agent, resolve=True) if OmegaConf.is_config(agent) else deepcopy(agent)
    runner = Runner(env, deepcopy(original), log_dir=None, device=device)
    runner.agent_config = original
    runner.transitions = 0
    if mode not in ['fresh', 'actor_init', 'inference', 'resume']:
        raise ValueError(f'Unsupported mode {mode}')
    if mode == 'fresh':
        if checkpoint is not None:
            raise ValueError('fresh requires checkpoint=null')
    else:
        if not checkpoint:
            raise ValueError(f'{mode} requires checkpoint')
        # Keep Adam's non-capturable scalar step on CPU; load_state_dict maps parameter states.
        state = safe_load(checkpoint, 'cpu')
        approved = sha256(path(checkpoint)) == CHECKPOINT_SHA256
        if not approved and 'project_state' not in state:
            raise ValueError('Unrecognized third-party checkpoint; expected the approved SHA-256')
        if approved:
            from locomotion.mjlab_contract import MODEL_REPOSITORY, MODEL_REVISION
            mlflow.log_params({'baseline.repository': MODEL_REPOSITORY, 'baseline.revision': MODEL_REVISION,
                               'baseline.license': 'apache-2.0', 'baseline.framework_revision': FRAMEWORK_REVISION})
        if mode == 'resume':
            saved = state['project_state']
            if saved['format'] != 'g1-mjlab-v1':
                raise ValueError('Unsupported checkpoint format')
            for key in ['actor', 'critic', 'algorithm', 'num_steps_per_env']:
                if saved['agent'][key] != original[key]:
                    raise ValueError(f'resume must retain saved {key}')
            runner.alg.load(state, None, strict=True)
            runner.current_learning_iteration = state['iter']  # next iteration; original upstream checkpoint uses last iteration
            runner.transitions = saved['transitions']
            runner.env.unwrapped.common_step_counter = saved['common_step_counter']
            runner.env.unwrapped._sim_step_counter = saved['sim_step_counter']
            runner.alg.learning_rate = saved['learning_rate']
            random.setstate(saved['python_rng'])
            n = saved['numpy_rng']
            np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
            torch.set_rng_state(saved['torch_rng'].cpu())
            torch.cuda.set_rng_state_all([s.cpu() for s in saved['cuda_rng']])
        else:
            runner.alg.load(state, {'actor': True}, strict=True)
        mlflow.log_params({'input_checkpoint.path': str(path(checkpoint)),
                           'input_checkpoint.sha256': sha256(path(checkpoint))})
    runner.alg.eval_mode() if mode == 'inference' else runner.alg.train_mode()
    return runner


class MLflowLogger:
    """Native runner logger contract; no TensorBoard/W&B writer is started."""
    writer = None

    def __init__(self, runner: Runner, directory: Path, checkpoint_interval: int, log_interval: int):
        self.runner, self.directory = runner, directory
        self.checkpoint_interval, self.log_interval = checkpoint_interval, log_interval
        self.returns = torch.zeros(runner.env.num_envs, device=runner.env.device)
        self.lengths = torch.zeros_like(self.returns)
        self.completed = []
        self.reward_extras = []
        self.elapsed = 0.
        self.start_transitions = runner.transitions

    def init_logging_writer(self) -> None:
        return None

    def process_env_step(self, rewards: torch.Tensor, dones: torch.Tensor, extras: dict,
                         intrinsic_rewards: torch.Tensor | None) -> None:
        self.reward_extras.extend((key.split('/', 1)[1], float(value))
                                  for key, value in extras.get('log', {}).items() if key.startswith('Episode_Reward/'))
        self.returns += rewards
        self.lengths += 1
        for i in dones.nonzero(as_tuple=False).flatten().tolist():
            self.completed.append((float(self.returns[i]), float(self.lengths[i]),
                                   bool(self.runner.env.unwrapped.reset_terminated[i])))
        self.returns[dones.bool()] = 0
        self.lengths[dones.bool()] = 0

    def log(self, **values) -> None:
        import mlflow
        runner = self.runner
        iteration = values['it'] + 1
        runner.current_learning_iteration = iteration
        runner.transitions += runner.cfg['num_steps_per_env'] * runner.env.num_envs
        self.elapsed += values['collect_time'] + values['learn_time']
        metrics = {'loss/' + key: float(value) for key, value in values['loss_dict'].items()}
        metrics.update({'train/ppo_iterations': iteration, 'policy/learning_rate': runner.alg.learning_rate,
                        'perf/elapsed_training_s': self.elapsed,
                        'perf/env_steps_per_sec': (runner.transitions - self.start_transitions) / self.elapsed,
                        'perf/torch_peak_allocated_bytes_since_learn': torch.cuda.max_memory_allocated(runner.device)})
        if self.reward_extras:
            for key in {k for k, _ in self.reward_extras}:
                metrics['train/reward_over_max_episode_s/' + key] = float(np.mean([v for k, v in self.reward_extras if k == key]))
            self.reward_extras.clear()
        if self.completed:
            metrics.update({'train/episode_return': float(np.mean([x[0] for x in self.completed])),
                            'train/episode_length_s': float(np.mean([x[1] for x in self.completed])) * runner.env.unwrapped.step_dt,
                            'train/fall_rate': float(np.mean([x[2] for x in self.completed]))})
            self.completed.clear()
        if not all(np.isfinite(v) for v in metrics.values()):
            raise FloatingPointError(f'Nonfinite PPO metrics: {metrics}')
        if iteration % self.log_interval == 0:
            mlflow.log_metrics(metrics, step=runner.transitions)
        if self.checkpoint_interval and iteration % self.checkpoint_interval == 0:
            runner.save(str(self.directory / f'step_{runner.transitions}.pt'))


class Trainer:
    def __init__(self, model, env, directory, eval_env_config, iterations: int,
                 checkpoint_interval: int, log_interval: int):
        self.model, self.env, self.directory = model, env, Path(directory)
        self.iterations = iterations
        if iterations < 1 or log_interval < 1:
            raise ValueError('iterations and log_interval must be positive')
        self.logger = MLflowLogger(model, self.directory, checkpoint_interval, log_interval)

    def learn(self) -> None:
        import mlflow
        model = self.model
        before = {k: v.clone() for k, v in model.alg.get_policy().state_dict().items() if k.startswith('mlp.')}
        model.logger = self.logger
        (self.directory / 'contract.json').write_text(json.dumps(self.env.contract, indent=2))
        (self.directory / 'native_env.yaml').write_text(yaml.dump(asdict(self.env.cfg), sort_keys=False))
        torch.cuda.reset_peak_memory_stats(model.device)
        model.learn(self.iterations)
        changed = any(not torch.equal(value, model.alg.get_policy().state_dict()[key]) for key, value in before.items())
        if not changed or not all(torch.isfinite(p).all() for p in model.alg.actor.parameters()):
            raise FloatingPointError('PPO did not change actor weights to finite values')
        if not all(torch.isfinite(p).all() for p in model.alg.critic.parameters()):
            raise FloatingPointError('Nonfinite critic')
        model.save(str(self.directory / 'last.pt'))
        (self.directory / 'training.json').write_text(json.dumps({'transitions': model.transitions,
              'next_iteration': model.current_learning_iteration, 'weights_changed': changed,
              'optimizer_states': len(model.alg.optimizer.state)}, indent=2))
        mlflow.log_params({'output_checkpoint.path': str(self.directory / 'last.pt'),
                           'output_checkpoint.sha256': sha256(self.directory / 'last.pt')})
