"""Sequential conditions, recreating the native environment for each startup seed."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import logging
from uuid import uuid4

from omegaconf import DictConfig, OmegaConf

from locomotion.delays import ConstantDelays
from locomotion.mjlab_contract import CHECKPOINT_SHA256
from locomotion.runtime import bootstrap, path, sha256


def run_study(cfg: DictConfig) -> None:
    """One MLflow run per condition/startup seed; zero is shared by both axes."""
    if cfg.mode != 'inference' or sha256(path(cfg.checkpoint)) != CHECKPOINT_SHA256:
        raise ValueError('Stage 2 requires the approved frozen baseline checkpoint')
    if not cfg.env.play or cfg.env.num_envs != 1 or cfg.env.auto_reset or not cfg.env.contract_source:
        raise ValueError('Stage 2 requires native play, one environment, manual reset and published contract_source')
    conditions = [tuple(pair) for pair in cfg.study.conditions]
    reference_study = cfg.study.reference_study
    if len(set(conditions)) != len(conditions) or not conditions:
        raise ValueError('Conditions must be nonempty and distinct')
    if not reference_study and conditions[0] != (0, 0):
        raise ValueError('Start with zero or supply study.reference_study')
    if reference_study and (0, 0) in conditions:
        raise ValueError('Do not repeat zero when reusing a reference study')
    for pair in conditions:
        if len(pair) != 2:
            raise ValueError('Each condition is [observation_delay_steps, action_delay_steps]')
        ConstantDelays(*pair)
    startup_seeds = list(cfg.study.startup_seeds)
    if not startup_seeds or len(set(startup_seeds)) != len(startup_seeds):
        raise ValueError('Startup seeds must be nonempty and distinct')
    if any(type(value) is not int or value < 0 for value in startup_seeds):
        raise ValueError('Startup seeds must be nonnegative integers')
    references = {}
    if reference_study:
        reference_root = path(reference_study)
        saved_cfg = OmegaConf.load(reference_root / 'config.yaml')
        for key in ('env', 'model', 'threads', 'device', 'headless', 'checkpoint', 'mode', 'evaluator'):
            old, new = saved_cfg[key], cfg[key]
            if key == 'evaluator':
                excluded = {'observation_delay_steps', 'action_delay_steps', 'pairing_reference'}
                old = {k: v for k, v in old.items() if k not in excluded}
                new = {k: v for k, v in new.items() if k not in excluded}
            if old != new:
                raise ValueError(f'Reference study has different {key}')
        saved = json.loads((reference_root / 'study.json').read_text())
        if saved['status'] != 'finished':
            raise ValueError('Reference study must be complete')
        for run in saved['runs']:
            if (run['observation_delay_steps'], run['action_delay_steps']) != (0, 0):
                continue
            source_manifest = json.loads((path(run['directory']) / 'source_manifest.json').read_text())
            for name, checksum in source_manifest['sha256'].items():
                if not path(name).is_file() or sha256(path(name)) != checksum:
                    raise ValueError(f'Reference study was produced by different source: {name}')
            references[run['startup_seed']] = run['directory']
        if any(seed not in references for seed in startup_seeds):
            raise ValueError('Reference study does not cover all startup seeds')
    directory = path(cfg.output_root) / ('study-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid4().hex[:8])
    directory.mkdir(parents=True)
    (directory / 'config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))
    manifest = {'status': 'running', 'preliminary': cfg.evaluator.preliminary,
                'reference_study': str(path(reference_study)) if reference_study else None, 'runs': []}
    manifest_file = directory / 'study.json'
    try:
        for observation, action in conditions:
            for startup in startup_seeds:
                current = deepcopy(cfg)
                current.seed = startup
                current.evaluator.observation_delay_steps = observation
                current.evaluator.action_delay_steps = action
                current.evaluator.pairing_reference = references.get(startup)
                current.output_root = str(directory / f'obs{observation}_action{action}' / f'startup{startup}')
                current.logging.run_name = f'obs{observation}_action{action}_startup{startup}'
                manifest_file.write_text(json.dumps(manifest, indent=2))
                result = bootstrap(current, training=False)
                if (observation, action) == (0, 0):
                    references[startup] = str(result)
                manifest['runs'].append({'observation_delay_steps': observation, 'action_delay_steps': action,
                                         'startup_seed': startup, 'directory': str(result)})
                logging.getLogger(__name__).info('Completed condition=(%s,%s) startup=%s: %s', observation, action, startup, result)
        manifest['status'] = 'finished'
    except BaseException:
        manifest['status'] = 'failed'
        raise
    finally:
        manifest_file.write_text(json.dumps(manifest, indent=2))
        logging.getLogger(__name__).info('Study manifest (%s): %s', manifest['status'], manifest_file)
