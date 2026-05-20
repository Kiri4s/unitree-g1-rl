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
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    config = load_config(args.config)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Single env with rgb_array rendering for video recording
    def _make():
        return G1StandingEnv(
            model_path=config["env"]["model_path"],
            config=config,
            render_mode="rgb_array",
        )

    vec_env = DummyVecEnv([_make])

    vecnorm_path = args.vecnorm or (args.model + "_vecnorm.pkl")
    if Path(vecnorm_path).exists():
        vec_env = VecNormalize.load(vecnorm_path, vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
        logger.info("VecNormalize loaded from %s", vecnorm_path)

    model = PPO.load(args.model, env=vec_env, device="cpu")
    logger.info("Model loaded from %s", args.model)

    ep_rewards, ep_lengths, ep_x_dists = [], [], []
    video_frames: list = []
    record_video = True  # record only the first episode

    for ep in range(args.n_episodes):
        obs = vec_env.reset()
        done = False
        total_r = 0.0
        steps = 0
        x_start: float | None = None
        ep_frames: list = []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done_arr, info_arr = vec_env.step(action)
            done = bool(done_arr[0])
            total_r += float(reward[0])
            steps += 1

            if x_start is None:
                x_start = float(info_arr[0].get("x_pos", 0.0))

            if record_video:
                frame = vec_env.env_method("render")[0]
                if frame is not None:
                    ep_frames.append(frame)

        x_end = float(info_arr[0].get("x_pos", x_start or 0.0))
        x_dist = x_end - (x_start or 0.0)

        ep_rewards.append(total_r)
        ep_lengths.append(steps)
        ep_x_dists.append(x_dist)

        if record_video and ep_frames:
            video_frames.extend(ep_frames)
            record_video = False

        logger.info(
            "Episode %2d/%d  reward=%7.2f  length=%4d  x_dist=%+.3f m",
            ep + 1, args.n_episodes, total_r, steps, x_dist,
        )

    success_threshold = config["env"]["episode_length"] * 0.9
    success_rate = sum(l >= success_threshold for l in ep_lengths) / len(ep_lengths)

    metrics = {
        "mean_reward": float(np.mean(ep_rewards)),
        "std_reward": float(np.std(ep_rewards)),
        "mean_length": float(np.mean(ep_lengths)),
        "mean_x_distance_m": float(np.mean(ep_x_dists)),
        "success_rate": success_rate,
        "n_episodes": args.n_episodes,
    }

    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics → %s  %s", metrics_path, metrics)

    if video_frames:
        try:
            import imageio

            video_path = output_dir / "video.mp4"
            imageio.mimsave(str(video_path), video_frames, fps=50)
            logger.info("Video → %s (%d frames)", video_path, len(video_frames))
        except Exception as exc:
            logger.warning("Could not save video: %s", exc)

    vec_env.close()


if __name__ == "__main__":
    main()
