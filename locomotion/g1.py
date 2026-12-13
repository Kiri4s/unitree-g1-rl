"""Use the original G1 physics/rewards with SB3 vectorization."""
from locomotion.runtime import path


def make_env(model_path: str, settings, rewards, num_envs: int, seed: int, render_mode: str | None,
             gamma: float, **normalization) -> "VecNormalize":
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from envs.humanoid_env import G1StandingEnv
    from omegaconf import OmegaConf
    config = {'env': OmegaConf.to_container(settings), 'rewards': OmegaConf.to_container(rewards)}
    def single():
        return Monitor(G1StandingEnv(str(path(model_path)), config, render_mode), info_keywords=('is_success',))
    env = VecNormalize(DummyVecEnv([single for _ in range(num_envs)]), gamma=gamma, **normalization)
    env.seed(seed)
    return env
