"""Hydra entry point for the paired, frozen-policy delay study."""
import hydra
from omegaconf import DictConfig
from locomotion.delay_study import run_study


@hydra.main(version_base=None, config_path='configs', config_name='delay_study')
def main(cfg: DictConfig) -> None:
    run_study(cfg)


if __name__ == '__main__':
    main()
