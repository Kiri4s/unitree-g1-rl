"""SB3 PPO, full checkpoints and validation at update boundaries."""
from pathlib import Path
import json
import random
import time
import numpy as np
import torch
import mlflow
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize, sync_envs_normalization
from locomotion.runtime import path, sha256


def restore_normalization(env: VecNormalize, directory: Path) -> None:
    restored = VecNormalize.load(str(directory / 'normalizer.pkl'), env.venv)
    env.__dict__.update(restored.__dict__)


def load_policy(env: VecNormalize, checkpoint: str, device: str, freeze: bool = True) -> PPO:
    if not checkpoint:
        raise ValueError('checkpoint must name a full checkpoint directory')
    directory = path(checkpoint)
    restore_normalization(env, directory)
    if freeze:
        env.training, env.norm_reward = False, False
    model = PPO.load(directory / 'model.zip', env=env, device=device)
    mlflow.log_params({'input_checkpoint.path': str(directory), 'input_checkpoint.sha256': sha256(directory / 'model.zip')})
    return model


def make_model(env: VecNormalize, mode: str, checkpoint: str | None, device: str, **kwargs) -> PPO:
    if mode not in ('fresh', 'resume'):
        raise ValueError('Supported training modes: fresh, resume. Actor-only initialization is not implemented for SB3.')
    if mode == 'fresh':
        if checkpoint is not None:
            raise ValueError('fresh requires checkpoint=null; use mode=resume')
        return PPO(env=env, device=device, **kwargs)
    model = load_policy(env, checkpoint, device, freeze=False)
    env.training = True
    state = torch.load(path(checkpoint) / 'state.pt', map_location='cpu', weights_only=False)
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    if torch.cuda.is_available() and state['cuda_rng'] is not None:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    model.validation_best = state['validation_best']
    model.resume_best_source = str(path(checkpoint).parent / 'best')
    return model


def save_checkpoint(model, directory: Path, best) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model.save(directory / 'model.zip')  # includes actor, critic, optimizer and PPO counters
    model.get_vec_normalize_env().save(str(directory / 'normalizer.pkl'))
    torch.save({'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                'validation_best': best}, directory / 'state.pt')
    (directory / 'manifest.json').write_text(json.dumps({
        'transitions': model.num_timesteps, 'ppo_updates': model._n_updates,
        'sha256': sha256(directory / 'model.zip'),
        'simulator_state_restored': False}, indent=2))


class Trainer(BaseCallback):
    def __init__(self, model, env, directory, eval_env_config, budget, checkpoint_freq,
                 log_freq, eval_freq, eval_episodes, eval_seed):
        super().__init__()
        self.learner, self.env, self.directory = model, env, Path(directory)
        self.eval_config = eval_env_config
        self.budget, self.checkpoint_freq, self.log_freq = budget, checkpoint_freq, log_freq
        self.eval_freq, self.eval_episodes, self.eval_seed = eval_freq, eval_episodes, eval_seed
        self.best = getattr(model, 'validation_best', [-float('inf')] * 3)
        self.last_eval = self.last_checkpoint = model.num_timesteps
        self.last_update = model._n_updates
        self.completed = []
        self.reward_components = []
        self.eval_env = None
        previous_best = getattr(model, 'resume_best_source', None)
        if previous_best and Path(previous_best).is_dir():
            import shutil
            shutil.copytree(previous_best, self.directory / 'best')
        self.initial = {k: v.detach().clone() for k, v in model.policy.state_dict().items()}

    def learn(self):
        from hydra.utils import instantiate
        self.started = time.perf_counter()
        self.start_steps = self.learner.num_timesteps
        if self.learner.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.learner.device)
        self.learner.set_logger(configure(str(self.directory), ['csv']))
        try:
            if self.eval_freq > 0:
                self.eval_env = instantiate(self.eval_config, num_envs=1, seed=self.eval_seed, render_mode=None)
                self.eval_env.training, self.eval_env.norm_reward = False, False
            self.learner.learn(self.budget, callback=self, reset_num_timesteps=False, log_interval=1)
            changed = any(not torch.equal(self.initial[k], v) for k, v in self.learner.policy.state_dict().items())
            if not changed:
                raise RuntimeError('No policy parameters changed')
            if not all(torch.isfinite(p).all() for p in self.learner.policy.parameters()):
                raise FloatingPointError('Nonfinite model parameters')
            summary = {'transitions': self.learner.num_timesteps, 'ppo_updates': self.learner._n_updates,
                       'weights_changed': changed, 'elapsed_s': time.perf_counter() - self.started}
            (self.directory / 'training.json').write_text(json.dumps(summary, indent=2))
            save_checkpoint(self.learner, self.directory / 'last', self.best)
            mlflow.log_params({'output_checkpoint.path': str(self.directory / 'last'),
                               'output_checkpoint.sha256': sha256(self.directory / 'last/model.zip')})
            self.learner.logger.dump(self.learner.num_timesteps)
        finally:
            if self.eval_env is not None:
                self.eval_env.close()

    def _on_step(self):
        self.reward_components.extend(i['reward_components'] for i in self.locals['infos'])
        self.completed.extend(info for done, info in zip(self.locals['dones'], self.locals['infos']) if done)
        return True

    def _on_rollout_start(self):
        self.report_update()

    def _on_training_end(self):
        self.report_update()

    def report_update(self):
        if self.model._n_updates == self.last_update:
            return
        self.last_update = self.model._n_updates
        step = self.model.num_timesteps
        elapsed = time.perf_counter() - self.started
        metrics = {'train/ppo_iterations': self.model._n_updates / self.model.n_epochs,
                   'train/optimizer_epochs': self.model._n_updates,
                   'perf/env_steps_per_sec': (step - self.start_steps) / elapsed,
                   'perf/elapsed_training_s': elapsed}
        names = {'policy_gradient_loss': 'loss/policy', 'value_loss': 'loss/value',
                 'approx_kl': 'policy/approx_kl', 'clip_fraction': 'policy/clip_fraction',
                 'learning_rate': 'policy/learning_rate'}
        for source, dest in names.items():
            value = self.model.logger.name_to_value.get('train/' + source)
            if value is not None:
                metrics[dest] = float(value)
        entropy = self.model.logger.name_to_value.get('train/entropy_loss')
        if entropy is not None:
            metrics['policy/entropy'] = -float(entropy)
        if self.reward_components:
            metrics.update({'train/reward/' + k: float(np.mean([r[k] for r in self.reward_components]))
                            for k in self.reward_components[0]})
            self.reward_components.clear()
        if self.completed:
            dt = self.env.get_attr('dt')[0]
            metrics.update({'train/episode_return': float(np.mean([i['episode']['r'] for i in self.completed])),
                            'train/episode_length_s': float(np.mean([i['episode']['l'] for i in self.completed]) * dt),
                            'train/fall_rate': float(np.mean([i['fell'] for i in self.completed]))})
            self.completed.clear()
        if self.model.device.type == 'cuda':
            metrics['perf/torch_peak_allocated_bytes_since_learn'] = torch.cuda.max_memory_allocated(self.model.device)
        if not all(np.isfinite(x) for x in metrics.values()):
            raise FloatingPointError(f'Nonfinite PPO metrics: {metrics}')
        if (self.model._n_updates // self.model.n_epochs) % self.log_freq == 0:
            mlflow.log_metrics(metrics, step=step)
        if self.eval_env is not None and step - self.last_eval >= self.eval_freq:
            from locomotion.evaluation import evaluate
            sync_envs_normalization(self.env, self.eval_env)
            self.eval_env.training, self.eval_env.norm_reward = False, False
            from locomotion.evaluation import write_results
            result, rows, frames, durations = evaluate(self.model, self.eval_env, self.eval_episodes, self.eval_seed)
            validation_dir = self.directory / 'validation'
            validation_dir.mkdir(exist_ok=True)
            write_results(validation_dir, result, rows, durations)
            mlflow.log_metrics({'eval/' + k: v for k, v in result.items()}, step=step)
            score = [result['survival_rate'], result['mean_duration_s'], result['mean_episode_return']]
            if score > list(self.best):
                self.best = score
                save_checkpoint(self.model, self.directory / 'best', self.best)
                (self.directory / 'validation.json').write_text(json.dumps({'score': score, 'transitions': step}))
            self.last_eval = step
        if self.checkpoint_freq > 0 and step - self.last_checkpoint >= self.checkpoint_freq:
            save_checkpoint(self.model, self.directory / f'step_{step}', self.best)
            self.last_checkpoint = step
