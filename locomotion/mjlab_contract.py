"""Static inspection of published YAML; Python-tagged values never execute."""
from dataclasses import asdict
from pathlib import Path
import yaml

FRAMEWORK_REVISION = '0fb8a681136be94ffc636a3dd423cabb97d91f10'
MODEL_REPOSITORY = 'edgarmoreau/toolbot-g1-velocity'
MODEL_REVISION = '92def0762e0be189d3b97a8bc834e16c77d5b33d'
TASK = 'Mjlab-Velocity-Flat-Unitree-G1'
CHECKPOINT_SHA256 = '97a5dfbce0964456273543ace1ecee4481c9c345fc54a927b1be8d98bea387a0'


class StaticLoader(yaml.SafeLoader):
    """Keep function names and supported tagged values as inert data."""


def tagged_value(loader, suffix, node):
    allowed = {'builtins.slice', 'mjlab.actuator.actuator.TransmissionType',
               'mjlab.viewer.viewer_config.OriginType'}
    if suffix not in allowed:
        raise ValueError(f'Unsupported inert YAML type {suffix}')
    return {'type': suffix, 'args': loader.construct_sequence(node)}


StaticLoader.add_constructor('tag:yaml.org,2002:python/tuple', lambda l, n: l.construct_sequence(n))
StaticLoader.add_multi_constructor('tag:yaml.org,2002:python/name:', lambda l, s, n: s)
StaticLoader.add_multi_constructor('tag:yaml.org,2002:python/object/apply:', tagged_value)


def static_yaml(text: str) -> dict:
    return yaml.load(text, Loader=StaticLoader)


def validate_published_env(cfg, directory: Path) -> dict:
    """Reject unaccounted changes from the published training environment."""
    reference = static_yaml((directory / 'params/env.yaml').read_text())
    current = static_yaml(yaml.dump(asdict(cfg), sort_keys=False))
    # These runtime overrides do not change the policy/physics contract.
    for data in (reference, current):
        data['scene']['num_envs'] = 1
        data['scene']['terrain']['num_envs'] = 1
        data['seed'] = None
    if reference != current:
        different = [key for key in reference.keys() | current.keys() if reference.get(key) != current.get(key)]
        raise ValueError(f'Published environment does not match pinned upstream: {different}')
    return {'training_environment_match': True, 'ignored_runtime_fields': ['scene.num_envs', 'scene.terrain.num_envs', 'seed'],
            'framework_revision': FRAMEWORK_REVISION, 'training_framework_commit': 'not published',
            'model_revision': MODEL_REVISION, 'task': TASK}
