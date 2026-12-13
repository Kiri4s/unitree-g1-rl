"""Legacy SB3 G1 reset/step check; the default train.py uses mjlab instead."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import numpy as np

with initialize_config_dir(version_base=None, config_dir=str(Path(__file__).resolve().parents[1] / 'configs')):
    cfg = compose(config_name='legacy_sb3_train')
env = instantiate(cfg.env)
try:
    obs = env.reset()
    assert obs.shape == (cfg.num_envs, *env.observation_space.shape)
    for _ in range(100):
        obs, rewards, dones, infos = env.step(np.zeros((cfg.num_envs, *env.action_space.shape)))
        assert np.isfinite(obs).all() and np.isfinite(rewards).all()
    print(f'G1 reset/100 steps OK: obs={obs.shape}, action={env.action_space.shape}')
finally:
    env.close()
