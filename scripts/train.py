"""PPO training script for Unitree G1 standing/walking.

Usage (local debug):
    export PROJECT_ROOT=$(pwd)
    python scripts/train.py --config configs/local_debug.yaml

Usage (Kaggle):
    python scripts/train.py --config configs/kaggle_train.yaml --device cuda
"""

import argparse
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
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from configs.loader import load_config
from envs.humanoid_env import G1StandingEnv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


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

    def _init() -> G1StandingEnv:
        env = G1StandingEnv(
            model_path=config["env"]["model_path"],
            config=config,
        )
        env.reset(seed=seed + rank)
        return env

    set_random_seed(seed + rank)
    return _init


def _resolve_device(arg: str) -> str:
    if arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return arg


def _log_system_info(device: str, n_envs: int) -> None:
    import mujoco

    logger.info("Python       : %s", sys.version.split()[0])
    logger.info("MuJoCo       : %s", mujoco.__version__)
    logger.info("PyTorch      : %s", torch.__version__)
    logger.info("CUDA avail   : %s", torch.cuda.is_available())
    logger.info("CPU count    : %s", os.cpu_count())
    logger.info("Device       : %s", device)
    logger.info("n_envs       : %d", n_envs)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train G1 policy with PPO")
    p.add_argument("--config", required=True, help="Path to YAML config file")
    p.add_argument("--resume", default=None, help="Checkpoint path to resume from (no .zip)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--exp_name", default="g1_standing")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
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
    device = _resolve_device(args.device)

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
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # ---------- policy ----------
    policy_kwargs = {
        "net_arch": t["policy_kwargs"]["net_arch"],
        "activation_fn": nn.Tanh,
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
    timer_cb = TimerCallback(
        max_hours=8.5,
        save_path=str(checkpoint_dir),
        name_prefix=args.exp_name,
    )

    # ---------- train ----------
    logger.info("Training for %d timesteps …", t["total_timesteps"])
    model.learn(
        total_timesteps=t["total_timesteps"],
        callback=[checkpoint_cb, timer_cb],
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


if __name__ == "__main__":
    main()
