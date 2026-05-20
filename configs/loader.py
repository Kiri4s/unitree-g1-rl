"""YAML config loader with base-config inheritance and ${ENV_VAR} expansion."""

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge override into base, overriding scalar values."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _expand_env_vars(obj: Any) -> Any:
    """Recursively substitute ${VAR} placeholders with environment variable values."""
    if isinstance(obj, str):
        return re.sub(
            r"\$\{(\w+)\}",
            lambda m: os.environ.get(m.group(1), m.group(0)),
            obj,
        )
    if isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_vars(v) for v in obj]
    return obj


def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML config file, merging with _base parent if present.

    Inheritance: child values override parent values (deep-merged for dicts).
    Environment variables in string values are expanded via ${VAR} syntax.
    """
    config_path = Path(path)
    with open(config_path) as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    if "_base" in cfg:
        base_name: str = cfg.pop("_base")
        base_path = config_path.parent / base_name
        base_cfg = load_config(str(base_path))
        cfg = _deep_merge(base_cfg, cfg)

    cfg = _expand_env_vars(cfg)
    logger.debug("Loaded config: %s", path)
    return cfg
