"""YAML configuration with `--set a.b.c=value` command-line overrides."""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Iterable

import yaml


def load_config(path: str, overrides: Iterable[str] = ()) -> Dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    for item in overrides:
        key, sep, val = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like a.b.c=value, got {item!r}")
        node = cfg
        parts = key.strip().split(".")
        for k in parts[:-1]:
            node = node.setdefault(k, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config entry, e.g. --set detector.epochs=100")


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
