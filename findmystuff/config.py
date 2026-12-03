"""Configuration loading: YAML defaults ← user YAML ← environment variables."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"
if not DEFAULT_CONFIG.exists():  # installed as a package
    DEFAULT_CONFIG = PACKAGE_ROOT / "default.yaml"


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _coerce(value: str) -> Any:
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        return value


def env_overrides(environ=None) -> dict:
    """``FMS_SECTION__KEY=value`` → ``{"section": {"key": value}}``. ``FMS_MODE`` → ``{"mode": ...}``."""
    environ = os.environ if environ is None else environ
    out: dict = {}
    for k, v in environ.items():
        if not k.startswith("FMS_") or k == "FMS_CONFIG":
            continue
        path = k[4:].lower().split("__")
        node = out
        for part in path[:-1]:
            node = node.setdefault(part, {})
        node[path[-1]] = _coerce(v)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None, environ=None) -> dict:
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    path = path or (environ or os.environ).get("FMS_CONFIG")
    if path:
        with open(path, encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    cfg = deep_merge(cfg, env_overrides(environ))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    if cfg["mode"] not in ("simulation", "camera"):
        raise ValueError(f"mode must be 'simulation' or 'camera', got {cfg['mode']!r}")
    return cfg
