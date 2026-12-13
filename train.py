"""Train PPO using Hydra components."""
import hydra
from omegaconf import DictConfig
from locomotion.runtime import bootstrap


@hydra.main(version_base=None, config_path='configs', config_name='mjlab_smoke')
def main(cfg: DictConfig) -> None:
    bootstrap(cfg, training=True)


if __name__ == '__main__':
    main()
