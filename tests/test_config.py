"""Strict config keys (HANDOFF 3.1.8): an unknown --set key or a typo in a dataset YAML is an error, not a no-op."""
import json
import re
import shutil
from pathlib import Path

import pytest
import yaml

from tgjepa.utils import apply_overrides, load_config

ROOT = Path(__file__).resolve().parents[1]
BASE_CFG = ROOT / "configs" / "base.yaml"


def _leaves(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _leaves(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v


def test_known_keys_are_set_and_parsed():
    base = load_config(BASE_CFG)
    cfg = apply_overrides(base, ["train.lr=3e-4", "scorer.pair_feats=true", "pretrain.horizons=[1, 2]", "seed=3",
                                 " model.L =16"])
    assert cfg["train"]["lr"] == 3e-4 and cfg["scorer"]["pair_feats"] is True
    assert cfg["pretrain"]["horizons"] == [1, 2] and cfg["seed"] == 3 and cfg["model"]["L"] == 16
    assert cfg["train"]["epochs"] == base["train"]["epochs"]  # siblings untouched
    assert base["seed"] == 0 and base["model"]["L"] == 32  # input not modified


def test_null_default_keys_accepted():
    base = load_config(BASE_CFG)
    nulls = [k for k, v in _leaves(base) if v is None]
    assert {"dataset", "init_encoder", "train.grad_clip", "train.max_minutes", "train.train_frac"} <= set(nulls)
    cfg = apply_overrides(base, [f"{k}=1" for k in nulls])
    for k in nulls:
        node = cfg
        for p in k.split("."):
            node = node[p]
        assert node == 1, k


@pytest.mark.parametrize("item, msg", [
    ("model.dd=3", "unknown config key model.dd; add it to configs/base.yaml with its default"),
    ("train.min_epoch=59", "unknown config key train.min_epoch; add it to configs/base.yaml with its default"),
    ("seeed=1", "unknown config key seeed; add it to configs/base.yaml"),
    ("trian.epochs=3", "unknown config key trian.epochs (no section trian); add it to configs/base.yaml"),
    ("model.sub.d=3", "unknown config key model.sub.d (no section model.sub)"),
])
def test_unknown_key_refused(item, msg):
    base = load_config(BASE_CFG)
    with pytest.raises(ValueError, match=re.escape(msg)):
        apply_overrides(base, ["train.lr=0.5", item])


@pytest.mark.parametrize("item, msg", [
    ("model=3", "cannot set model: it is a mapping"),
    ("train=null", "cannot set train: it is a mapping"),
    ("edgebank={time_window_ratio: 0.2}", "cannot set edgebank: it is a mapping"),
    ("seed.x=1", "cannot set seed.x: seed is not a mapping"),
    ("pretrain.horizons.0=3", "cannot set pretrain.horizons.0: pretrain.horizons is not a mapping"),
    ("train.lr", "override must be key=value"),
])
def test_bad_override_refused(item, msg):
    with pytest.raises(ValueError, match=re.escape(msg)):
        apply_overrides(load_config(BASE_CFG), [item])


@pytest.fixture
def cfg_dir(tmp_path):
    shutil.copy(BASE_CFG, tmp_path / "base.yaml")
    return tmp_path


def _write(path, d):
    path.write_text(yaml.safe_dump(d))
    return path


def test_dataset_yaml_merge(cfg_dir):
    cfg = load_config(_write(cfg_dir / "ds.yaml", {"dataset": "x", "use_edge_feat": False, "train": {"lr": 0.5}}))
    base = load_config(BASE_CFG)
    assert cfg["dataset"] == "x" and cfg["use_edge_feat"] is False and cfg["train"]["lr"] == 0.5
    assert cfg["train"]["epochs"] == base["train"]["epochs"] and cfg["model"] == base["model"]


@pytest.mark.parametrize("content, msg", [
    ({"dataset": "x", "train": {"min_epoch": 5}}, "unknown config key train.min_epoch in "),
    ({"dataset": "x", "use_edge_feats": False}, "unknown config key use_edge_feats in "),
    ({"dataset": "x", "trian": {"lr": 0.5}}, "unknown config key trian in "),
    ({"dataset": "x", "model": 3}, "model is a mapping in "),
])
def test_dataset_yaml_typo_refused(cfg_dir, content, msg):
    with pytest.raises(ValueError, match=re.escape(msg)) as ei:
        load_config(_write(cfg_dir / "ds.yaml", content))
    assert "ds.yaml" in str(ei.value) and "base.yaml" in str(ei.value)


def test_dataset_yaml_named_base_is_strict(cfg_dir):
    (cfg_dir / "base.yaml").rename(cfg_dir / "other.yaml")
    with pytest.raises(ValueError, match=re.escape("unknown config key train.min_epoch in ")):
        load_config(_write(cfg_dir / "ds.yaml", {"base": "other.yaml", "train": {"min_epoch": 5}}))


def test_no_base_yaml_keeps_lenient_loading(tmp_path):
    cfg = load_config(_write(tmp_path / "ds.yaml", {"dataset": "x", "anything": {"goes": 1}}))
    assert cfg == {"dataset": "x", "anything": {"goes": 1}}


def test_repo_configs_load():
    for p in sorted((ROOT / "configs").glob("*.yaml")):
        cfg = load_config(p)
        assert "train" in cfg and "model" in cfg, p


def _sweep_jobs():
    for f in sorted((ROOT / "sweeps").glob("*.json")):
        for j in json.loads(f.read_text())["jobs"]:
            a = j["argv"]
            if "--config" not in a:
                continue
            sets = []
            if "--set" in a:  # nargs="*": values run up to the next option
                for x in a[a.index("--set") + 1:]:
                    if x.startswith("--"):
                        break
                    sets.append(x)
            yield f.name, a[a.index("--config") + 1], sets


def test_every_sweep_set_is_a_known_key():
    jobs = list(_sweep_jobs())
    assert len(jobs) > 100 and sum(len(s) for _, _, s in jobs) > 100  # not vacuous
    configs = {}
    for name, config, sets in jobs:
        if config not in configs:
            configs[config] = load_config(ROOT / config)
        apply_overrides(configs[config], sets)  # raises on an unknown key
