"""Evaluate a trained G1 policy and optionally record a video.

Usage:
    export PROJECT_ROOT=$(pwd)
    python scripts/evaluate.py \\
        --model checkpoints/g1_standing/g1_standing_final \\
        --config configs/local_debug.yaml \\
        --n_episodes 10 \\
        --output_dir eval_output
"""

import argparse
import json
import logging
import os
import platform
import sys
from pathlib import Path

if platform.system() == "Linux" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", str(Path(__file__).resolve().parent.parent)
)
os.environ.setdefault("PROJECT_ROOT", PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from configs.loader import load_config
from envs.humanoid_env import G1StandingEnv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained G1 policy")
    p.add_argument("--model", required=True, help="Path to saved model (no .zip suffix)")
    p.add_argument("--config", required=True, help="Path to YAML config")
    p.add_argument("--vecnorm", default=None, help="VecNormalize .pkl path (auto-detected if omitted)")
    p.add_argument("--n_episodes", type=int, default=10)
    p.add_argument("--output_dir", default="eval_output")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-video", action="store_true", help="Evaluate without graphics or video recording")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if args.n_episodes < 1:
        raise ValueError("--n_episodes must be positive")
    torch.set_num_threads(1)
    config = load_config(args.config)
    model_path = str(Path(args.model).with_suffix("")) if args.model.endswith(".zip") else args.model

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Single env with rgb_array rendering for video recording
    def _make():
        return G1StandingEnv(
            model_path=config["env"]["model_path"],
            config=config,
            render_mode=None if args.no_video else "rgb_array",
        )

    vec_env = DummyVecEnv([_make])

    vecnorm_path = args.vecnorm or (model_path + "_vecnorm.pkl")
    if not Path(vecnorm_path).is_file():
        vec_env.close()
        raise FileNotFoundError(
            f"Missing normalization statistics: {vecnorm_path}. "
            "Pass --vecnorm with the statistics saved alongside this checkpoint."
        )
    vec_env = VecNormalize.load(vecnorm_path, vec_env)
    vec_env.training = False
    vec_env.norm_reward = False
    logger.info("VecNormalize loaded from %s", vecnorm_path)

    model = PPO.load(model_path, env=vec_env, device="cpu")
    # Loading PPO reapplies its training seed to the attached environment.
    # Apply the requested evaluation seed afterwards, before the first reset.
    vec_env.seed(args.seed)
    logger.info("Model loaded from %s", model_path)

    ep_rewards, ep_lengths, ep_x_dists, ep_successes = [], [], [], []
    video_frames: list = []
    record_video = not args.no_video  # record only the first episode
    obs = vec_env.reset()

    for ep in range(args.n_episodes):
        # VecEnv auto-resets after a terminal step. Reuse that reset instead
        # of sampling another state and skipping every other reset seed.
        done = False
        total_r = 0.0
        steps = 0
        x_start = float(vec_env.get_attr("data")[0].qpos[0])
        ep_frames: list = []

        while not done:
            # Render before stepping: VecEnv resets immediately on a terminal
            # step, so rendering afterwards would append the next episode.
            if record_video:
                frame = vec_env.env_method("render")[0]
                if frame is not None:
                    ep_frames.append(frame)
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done_arr, info_arr = vec_env.step(action)
            done = bool(done_arr[0])
            total_r += float(reward[0])
            steps += 1

        x_end = float(info_arr[0].get("x_pos", x_start))
        x_dist = x_end - x_start

        ep_rewards.append(total_r)
        ep_lengths.append(steps)
        ep_x_dists.append(x_dist)
        ep_successes.append(bool(info_arr[0]["is_success"]))

        if record_video and ep_frames:
            video_frames.extend(ep_frames)
            record_video = False

        logger.info(
            "Episode %2d/%d  reward=%7.2f  length=%4d  x_dist=%+.3f m",
            ep + 1, args.n_episodes, total_r, steps, x_dist,
        )

    success_rate = float(np.mean(ep_successes))

    metrics = {
        "mean_reward": float(np.mean(ep_rewards)),
        "std_reward": float(np.std(ep_rewards)),
        "mean_length": float(np.mean(ep_lengths)),
        "mean_duration_s": float(np.mean(ep_lengths) * vec_env.get_attr("dt")[0]),
        "mean_x_distance_m": float(np.mean(ep_x_dists)),
        "success_rate": success_rate,
        "n_episodes": args.n_episodes,
        "seed": args.seed,
    }

    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics → %s  %s", metrics_path, metrics)

    if video_frames:
        try:
            import imageio

            video_path = output_dir / "video.mp4"
            imageio.mimsave(
                str(video_path), video_frames, fps=vec_env.get_attr("metadata")[0]["render_fps"]
            )
            logger.info("Video → %s (%d frames)", video_path, len(video_frames))
        except Exception as exc:
            logger.warning("Could not save video: %s", exc)

    vec_env.close()


if __name__ == "__main__":
    main()
