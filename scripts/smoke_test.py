"""Smoke test: 100 random steps through G1StandingEnv.

Checks observation/action shapes, dtype, reward type, and termination logic.
Run after any change to envs/humanoid_env.py to catch regressions quickly.

Usage:
    export PROJECT_ROOT=$(pwd)
    python scripts/smoke_test.py
"""

import logging
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", str(Path(__file__).resolve().parent.parent)
)
os.environ.setdefault("PROJECT_ROOT", PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

from configs.loader import load_config
from envs.humanoid_env import G1StandingEnv


def main() -> None:
    config_path = Path(PROJECT_ROOT) / "configs" / "local_debug.yaml"
    config = load_config(str(config_path))

    env = G1StandingEnv(
        model_path=config["env"]["model_path"],
        config=config,
    )

    obs, info = env.reset(seed=42)

    assert obs.shape == env.observation_space.shape, (
        f"obs shape mismatch: {obs.shape} vs {env.observation_space.shape}"
    )
    assert obs.dtype == np.float32, f"obs dtype: {obs.dtype}"
    logger.info("obs shape   : %s  dtype=%s", obs.shape, obs.dtype)
    logger.info("action shape: %s  dtype=%s", env.action_space.shape, env.action_space.dtype)

    terminated_count = 0
    truncated_count = 0

    for step in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        assert obs.shape == env.observation_space.shape
        assert obs.dtype == np.float32
        assert isinstance(reward, float), f"reward type: {type(reward)}"
        assert isinstance(terminated, (bool, np.bool_))
        assert isinstance(truncated, (bool, np.bool_))

        if terminated or truncated:
            obs, _ = env.reset()
            terminated_count += int(terminated)
            truncated_count += int(truncated)

    logger.info(
        "100 steps completed — terminated=%d  truncated=%d  PASSED",
        terminated_count,
        truncated_count,
    )
    env.close()


if __name__ == "__main__":
    main()
