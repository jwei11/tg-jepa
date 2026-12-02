"""YAML config loading.

A dataset config (e.g. configs/wiki.yaml) is deep-merged over configs/base.yaml
(found in the same directory, or named explicitly by a top-level ``base:`` key).
``--set a.b=value`` overrides are applied last; values are parsed as YAML so
``--set scorer.pair_feats=true`` gives a bool and ``--set train.lr=3e-4`` a float.

Both are strict: an override, or a dataset-config key merged over a base, must name a key that already exists
(a typo such as ``train.min_epoch`` is an error, not a silent no-op), and a mapping can only be replaced key by
key. New keys are added to configs/base.yaml with their default first.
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


def _check_known_keys(base: dict, override: dict, base_path: Path, source: Path, prefix: str = "") -> None:
    """Every key of `override` must exist in `base` (membership: null defaults count); a mapping in `base`
    can only be overridden by a mapping, whose keys are checked the same way."""
    for k, v in override.items():
        key = f"{prefix}{k}"
        if k not in base:
            raise ValueError(f"unknown config key {key} in {source}; add it to {base_path} with its default")
        if isinstance(base[k], dict):
            if not isinstance(v, dict):
                raise ValueError(f"{source}: {key} is a mapping in {base_path}, cannot replace it with {v!r}")
            _check_known_keys(base[k], v, base_path, source, f"{key}.")


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base_name = cfg.pop("base", "base.yaml")
    base_path = path.parent / base_name
    if base_name and base_path.resolve() != path.resolve() and base_path.exists():
        base = load_config(base_path)
        _check_known_keys(base, cfg, base_path, path)
        cfg = deep_merge(base, cfg)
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
    """Apply ``a.b=value`` overrides. Every part of the key path must already exist in `cfg` (keys whose default
    is null exist); an unknown key, or an attempt to replace a whole mapping, raises ValueError."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, val = item.split("=", 1)
        key = key.strip()
        node = cfg
        parts = key.split(".")
        for i, p in enumerate(parts):
            if not isinstance(node, dict):
                raise ValueError(f"cannot set {key}: {'.'.join(parts[:i])} is not a mapping")
            if p not in node:
                missing = ".".join(parts[: i + 1])
                where = "" if missing == key else f" (no section {missing})"
                raise ValueError(f"unknown config key {key}{where}; add it to configs/base.yaml with its default")
            if i < len(parts) - 1:
                node = node[p]
        if isinstance(node[parts[-1]], dict):
            raise ValueError(f"cannot set {key}: it is a mapping; set its keys one by one ({key}.<name>=value)")
        node[parts[-1]] = _parse_value(val)
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
