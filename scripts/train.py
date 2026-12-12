"""PPO training script for Unitree G1 standing/walking.

Usage (local debug):
    export PROJECT_ROOT=$(pwd)
    python scripts/train.py --config configs/local_debug.yaml

Usage (Kaggle):
    python scripts/train.py --config configs/kaggle_train.yaml --device cuda
"""

import argparse
import json
import logging
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Optional

# Must be set before any mujoco import
if platform.system() == "Linux" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import yaml
from torch import nn

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", str(Path(__file__).resolve().parent.parent)
)
os.environ.setdefault("PROJECT_ROOT", PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from configs.loader import load_config
from envs.humanoid_env import G1StandingEnv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


class StandingEvalCallback(EvalCallback):
    """Evaluate fixed reset seeds and save the policy that stands longest.

    Rank by full-episode success rate, then mean length, then raw reward.
    Always save the training normalizer alongside its policy checkpoint.
    """

    def __init__(self, eval_env, save_dir: Path, seed: int, **kwargs) -> None:
        super().__init__(eval_env, log_path=str(save_dir / "eval"), **kwargs)
        self.save_dir = save_dir
        self.eval_seed = seed
        self.best_score = (-np.inf, -np.inf, -np.inf)

    def _on_step(self) -> bool:
        evaluate = self.eval_freq > 0 and self.n_calls % self.eval_freq == 0
        if evaluate:
            self.eval_env.seed(self.eval_seed)
        keep_training = super()._on_step()
        if evaluate:
            lengths = self.evaluations_length[-1]
            success_rate = float(np.mean(self.evaluations_successes[-1]))
            score = (success_rate, float(np.mean(lengths)), self.last_mean_reward)
            if score > self.best_score:
                self.best_score = score
                self.model.save(str(self.save_dir / "best_model"))
                self.model.get_vec_normalize_env().save(
                    str(self.save_dir / "best_model_vecnorm.pkl")
                )
                metrics = dict(
                    timesteps=self.num_timesteps,
                    success_rate=score[0],
                    mean_length=score[1],
                    mean_reward=score[2],
                )
                with open(self.save_dir / "best_metrics.json", "w") as f:
                    json.dump(metrics, f, indent=2)
                logger.info("Saved best standing policy: %s", metrics)
        return keep_training


class TimerCallback(BaseCallback):
    """Stop training and save a final checkpoint after max_hours wall-clock time.

    Designed for environments with a session time limit (e.g. Kaggle: 9 h).
    """

    def __init__(
        self,
        max_hours: float,
        save_path: str,
        name_prefix: str,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self._max_seconds = max_hours * 3600.0
        self._save_path = Path(save_path)
        self._name_prefix = name_prefix
        self._start_time: Optional[float] = None

    def _on_training_start(self) -> None:
        self._start_time = time.time()

    def _on_step(self) -> bool:
        if self._start_time is None:
            return True
        elapsed = time.time() - self._start_time
        if elapsed >= self._max_seconds:
            logger.warning(
                "TimerCallback: %.1f h elapsed — saving emergency checkpoint and stopping.",
                elapsed / 3600.0,
            )
            out = self._save_path / f"{self._name_prefix}_timer_stop"
            self.model.save(str(out))
            if hasattr(self.training_env, "save"):
                self.training_env.save(str(out) + "_vecnorm.pkl")
            return False
        return True


def _make_env(config: dict, seed: int, rank: int):
    """Return a thunk that creates a single G1StandingEnv."""

    def _init() -> Monitor:
        if "worker_num_threads" in config["training"]:
            torch.set_num_threads(config["training"]["worker_num_threads"])
        env = G1StandingEnv(
            model_path=config["env"]["model_path"],
            config=config,
        )
        env = Monitor(env, info_keywords=("is_success",))
        env.reset(seed=seed + rank)
        return env

    set_random_seed(seed + rank)
    return _init


def _resolve_device(arg: str) -> str:
    if arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but PyTorch cannot access the GPU. "
            "Check the NVIDIA Windows driver and WSL GPU access, and run "
            "the CUDA preflight in README.md. Use --device cpu for a CPU run."
        )
    return arg


def _log_system_info(device: str, n_envs: int) -> None:
    import mujoco

    logger.info("Python       : %s", sys.version.split()[0])
    logger.info("MuJoCo       : %s", mujoco.__version__)
    logger.info("PyTorch      : %s", torch.__version__)
    logger.info("CUDA build   : %s", torch.version.cuda)
    logger.info("CUDA avail   : %s", torch.cuda.is_available())
    if device == "cuda":
        gpu = torch.cuda.get_device_properties(0)
        logger.info("GPU          : %s (%.1f GiB)", gpu.name, gpu.total_memory / 2**30)
    logger.info("CPU count    : %s", os.cpu_count())
    logger.info("Torch threads: %d", torch.get_num_threads())
    logger.info("Device       : %s", device)
    logger.info("n_envs       : %d", n_envs)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train G1 policy with PPO")
    p.add_argument("--config", required=True, help="Path to YAML config file")
    p.add_argument("--resume", default=None, help="Checkpoint path to resume from (no .zip)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--exp_name", default="g1_standing")
    p.add_argument(
        "--device", default=None, choices=["auto", "cpu", "cuda"],
        help="Override training.device from the config (default: auto)",
    )
    p.add_argument("--n_envs", type=int, default=None)
    p.add_argument("--total_timesteps", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    config = load_config(args.config)
    t = config["training"]

    # CLI overrides
    if args.seed is not None:
        t["seed"] = args.seed
    if args.n_envs is not None:
        t["n_envs"] = args.n_envs
    if args.total_timesteps is not None:
        t["total_timesteps"] = args.total_timesteps

    seed: int = t["seed"]
    n_envs: int = t["n_envs"]
    device = _resolve_device(args.device or t.get("device", "auto"))
    t["device"] = device
    if "torch_num_threads" in t:
        torch.set_num_threads(t["torch_num_threads"])
    if "worker_num_threads" in t:
        # SubprocVecEnv children import NumPy/PyTorch afresh. Set their native
        # thread limits before spawning so workers cannot oversubscribe the CPU.
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = str(t["worker_num_threads"])

    _log_system_info(device, n_envs)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_random_seed(seed)

    checkpoint_dir = Path(PROJECT_ROOT) / "checkpoints" / args.exp_name
    log_dir = Path(PROJECT_ROOT) / "logs" / args.exp_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Persist the resolved config next to checkpoints
    with open(checkpoint_dir / "config.yaml", "w") as f:
        yaml.dump(config, f, allow_unicode=True)

    # ---------- environments ----------
    logger.info("Creating %d SubprocVecEnv workers …", n_envs)
    vec_env = SubprocVecEnv([_make_env(config, seed, i) for i in range(n_envs)])

    vecnorm_path = (args.resume + "_vecnorm.pkl") if args.resume else None
    if vecnorm_path and Path(vecnorm_path).exists():
        vec_env = VecNormalize.load(vecnorm_path, vec_env)
        logger.info("Loaded VecNormalize stats from %s", vecnorm_path)
    else:
        vec_env = VecNormalize(
            vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=t["gamma"]
        )

    # ---------- policy ----------
    policy_kwargs = {
        "net_arch": t["policy_kwargs"]["net_arch"],
        "activation_fn": nn.Tanh,
        "log_std_init": t["policy_kwargs"].get("log_std_init", 0.0),
    }

    reset_timesteps = True
    if args.resume and Path(args.resume + ".zip").exists():
        logger.info("Resuming from %s …", args.resume)
        model = PPO.load(
            args.resume,
            env=vec_env,
            device=device,
            tensorboard_log=str(log_dir),
        )
        reset_timesteps = False
    else:
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=t["learning_rate"],
            n_steps=t["n_steps"],
            batch_size=t["batch_size"],
            n_epochs=t["n_epochs"],
            gamma=t["gamma"],
            gae_lambda=t["gae_lambda"],
            clip_range=t["clip_range"],
            ent_coef=t["ent_coef"],
            vf_coef=t["vf_coef"],
            max_grad_norm=t["max_grad_norm"],
            target_kl=t.get("target_kl"),
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(log_dir),
            verbose=1,
            seed=seed,
            device=device,
        )

    # ---------- callbacks ----------
    checkpoint_cb = CheckpointCallback(
        save_freq=max(t["checkpoint_freq"] // n_envs, 1),
        save_path=str(checkpoint_dir),
        name_prefix=args.exp_name,
        save_vecnormalize=True,
    )
    callbacks = [checkpoint_cb]
    eval_env = None
    evaluation = config.get("evaluation", {})
    if evaluation.get("freq", 0) > 0:
        eval_seed = evaluation.get("seed", seed + 10_000)
        eval_env = VecNormalize(
            DummyVecEnv([_make_env(config, eval_seed, 0)]),
            training=False,
            norm_obs=True,
            norm_reward=False,
            clip_obs=10.0,
            gamma=t["gamma"],
        )
        callbacks.append(
            StandingEvalCallback(
                eval_env,
                save_dir=checkpoint_dir,
                seed=eval_seed,
                eval_freq=max(evaluation["freq"] // n_envs, 1),
                n_eval_episodes=evaluation.get("n_episodes", 10),
                deterministic=True,
            )
        )
    max_hours = t.get("max_hours", 8.5)
    if max_hours is not None:
        callbacks.append(
            TimerCallback(
                max_hours=max_hours,
                save_path=str(checkpoint_dir),
                name_prefix=args.exp_name,
            )
        )

    # ---------- train ----------
    logger.info("Training for %d timesteps …", t["total_timesteps"])
    model.learn(
        total_timesteps=t["total_timesteps"],
        callback=callbacks,
        reset_num_timesteps=reset_timesteps,
        tb_log_name=args.exp_name,
        progress_bar=True,
        log_interval=t.get("log_interval", 1),
    )

    final_path = checkpoint_dir / f"{args.exp_name}_final"
    model.save(str(final_path))
    vec_env.save(str(final_path) + "_vecnorm.pkl")
    logger.info("Saved final model → %s", final_path)

    vec_env.close()
    if eval_env is not None:
        eval_env.close()


if __name__ == "__main__":
    main()
