"""YAML config loading.

A dataset config (e.g. configs/wiki.yaml) is deep-merged over configs/base.yaml
(found in the same directory, or named explicitly by a top-level ``base:`` key).
``--set a.b=value`` overrides are applied last; values are parsed as YAML so
``--set scorer.pair_feats=true`` gives a bool and ``--set train.lr=3e-4`` a float.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base_name = cfg.pop("base", "base.yaml")
    base_path = path.parent / base_name
    if base_name and base_path.resolve() != path.resolve() and base_path.exists():
        cfg = deep_merge(load_config(base_path), cfg)
    return cfg


def _parse_value(s: str) -> Any:
    try:
        v = yaml.safe_load(s)
    except yaml.YAMLError:
        return s
    # yaml parses "1e-4" as a string; try float as well
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


def apply_overrides(cfg: dict, overrides: Iterable[str] | None) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, val = item.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ValueError(f"cannot set {key}: {p} is not a mapping")
        node[parts[-1]] = _parse_value(val)
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
