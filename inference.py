"""Evaluate a saved policy using Hydra components."""
import hydra
from omegaconf import DictConfig
from locomotion.runtime import bootstrap


@hydra.main(version_base=None, config_path='configs', config_name='baseline')
def main(cfg: DictConfig) -> None:
    bootstrap(cfg, training=False)


if __name__ == '__main__':
    main()
