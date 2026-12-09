"""Configuration loading with dotted-key overrides."""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, Iterable

import yaml


class Cfg(dict):
    """dict with attribute access (recursive)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def __setattr__(self, k, v):
        self[k] = v

    def to_dict(self):
        return json.loads(json.dumps(self))


def _parse_value(v: str) -> Any:
    try:
        return yaml.safe_load(v)
    except Exception:
        return v


def set_dotted(d: Dict, key: str, value: Any) -> None:
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def get_dotted(d: Dict, key: str, default=None):
    cur = d
    for p in key.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def deep_update(base: Dict, upd: Dict) -> Dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def load_config(path: str, overrides: Iterable[str] | Dict | None = None) -> Cfg:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "inherit" in cfg:
        parent = os.path.join(os.path.dirname(path), cfg.pop("inherit"))
        base = load_config(parent).to_dict()
        cfg = deep_update(base, cfg)
    if overrides:
        if isinstance(overrides, dict):
            for k, v in overrides.items():
                set_dotted(cfg, k, v)
        else:
            for o in overrides:
                k, v = o.split("=", 1)
                set_dotted(cfg, k, _parse_value(v))
    return Cfg(cfg)
