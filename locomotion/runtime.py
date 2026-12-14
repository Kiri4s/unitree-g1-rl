"""Paths, run ownership and reproducibility."""
from pathlib import Path
from omegaconf import DictConfig
import os
import random
import subprocess
import hashlib
import json
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


def path(value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p


def sha256(file: Path) -> str:
    h = hashlib.sha256()
    with file.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def seed_all(seed: int, threads: int) -> None:
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


def commit(directory: Path = ROOT) -> str:
    result = subprocess.run(['git', '-C', str(directory), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else 'unavailable'


def save_sources(directory: Path, head: str, dirty: str) -> None:
    """Snapshot only project sources/configuration; never copy weights or arbitrary data."""
    roots = ['locomotion', 'envs', 'scripts', 'tests', 'configs', 'docs',
             'train.py', 'inference.py', 'delay_study.py', 'pyproject.toml', 'uv.lock',
             'README.md', 'AGENTS.md', '.gitignore']
    result = subprocess.run(['git', '-C', str(ROOT), 'ls-files', '-z', '--cached', '--others',
                             '--exclude-standard', '--', *roots], capture_output=True, check=True)
    destination = directory / 'sources'
    hashes = {}
    for name in sorted(set(result.stdout.decode().split('\0')) - {''}):
        source = ROOT / name
        if ((source.suffix not in {'.py', '.yaml', '.md', '.toml', '.lock'} and name != '.gitignore')
                or not source.is_file() or source.is_symlink()):
            continue
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        hashes[name] = sha256(source)
    diff = subprocess.run(['git', '-C', str(ROOT), 'diff', 'HEAD', '--', *roots],
                          capture_output=True, check=True)
    (directory / 'source.diff').write_bytes(diff.stdout)
    (directory / 'source_manifest.json').write_text(json.dumps(
        {'git_commit': head, 'dirty': dirty, 'sha256': hashes,
         'scope': roots, 'restore': 'checkout commit, apply source.diff, overlay sources/'}, indent=2))


@contextmanager
def run(cfg: DictConfig):
    import mlflow
    from mlflow import MlflowClient
    from omegaconf import OmegaConf
    import importlib.metadata
    directory = path(cfg.output_root) / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid4().hex[:8])
    directory.mkdir(parents=True)
    os.environ.setdefault('MPLCONFIGDIR', str(path('outputs/matplotlib')))
    os.environ.setdefault('MLFLOW_ENABLE_TELEMETRY', 'false')
    uri = cfg.logging.tracking_uri
    if uri.startswith('sqlite:///'):
        database = path(uri[len('sqlite:///'):])
        database.parent.mkdir(parents=True, exist_ok=True)
        uri = 'sqlite:///' + str(database)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    experiment = client.get_experiment_by_name(cfg.logging.experiment)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        cfg.logging.experiment, artifact_location=(path(cfg.logging.artifacts).as_uri()
                                                  if cfg.logging.artifacts else None))
    with mlflow.start_run(experiment_id=experiment_id, run_name=cfg.logging.run_name):
        resolved = OmegaConf.to_container(cfg, resolve=True)
        (directory / 'config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))
        mlflow.log_artifact(str(directory / 'config.yaml'))
        def flatten(obj, prefix=''):
            for k, v in obj.items():
                key = f'{prefix}.{k}' if prefix else k
                if isinstance(v, dict):
                    yield from flatten(v, key)
                elif isinstance(v, (str, int, float, bool)) or v is None:
                    yield key, str(v)
        mlflow.log_params(dict(flatten(resolved)))
        run_head = commit()
        status = subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain'], capture_output=True, text=True)
        dirty = str(bool(status.stdout)).lower() if status.returncode == 0 else 'unknown'
        save_sources(directory, run_head, dirty)
        # HEAD alone does not identify the executed source when the working tree is dirty.
        mlflow.set_tags({'git_commit': run_head, 'run_git_commit': run_head, 'run_git_dirty': dirty,
                         'metric_step': 'total environment transitions',
                         'output_directory': str(directory)})
        import platform
        mlflow.log_params({'runtime.python': platform.python_version(), 'runtime.platform': platform.platform()})
        mlflow.log_params({f'version.{p}': importlib.metadata.version(p) for p in
                           ['torch', 'mujoco', 'stable-baselines3', 'hydra-core', 'mlflow', 'numpy',
                            'mjlab', 'mjviser', 'mujoco-warp', 'warp-lang', 'rsl-rl-lib']})
        try:
            yield directory
        finally:
            # MLflow's context marks failures FAILED and propagates tracking errors.
            mlflow.log_artifacts(str(directory))


def bootstrap(cfg: DictConfig, training: bool) -> Path:
    from hydra.utils import instantiate
    # Headless rendering backend must be selected before importing the simulator adapter.
    if cfg.headless and os.name == 'posix':
        os.environ.setdefault('MUJOCO_GL', 'egl')
    env = None
    try:
        with run(cfg) as directory:
            seed_all(cfg.seed, cfg.threads)
            env = instantiate(cfg.env)
            model = instantiate(cfg.model, env=env)
            import mlflow
            mlflow.log_param('runtime.policy_device', str(model.device))
            import torch
            mlflow.log_param('runtime.torch_cuda_runtime', str(torch.version.cuda))
            if torch.cuda.is_available():
                mlflow.log_param('runtime.visible_gpu', torch.cuda.get_device_name())
            if training:
                trainer = instantiate(cfg.trainer, model=model, env=env, directory=directory,
                                      eval_env_config=cfg.env, _recursive_=False)
                trainer.learn()
            else:
                evaluator = instantiate(cfg.evaluator, _recursive_=False)
                evaluator(model, env, directory)
        return directory
    finally:
        if env is not None:
            env.close()
