# src/utils/config.py
import yaml
from pathlib import Path
from types import SimpleNamespace

def load_config(*paths):
    """Merge multiple YAML files into one nested namespace."""
    merged = {}
    for p in paths:
        with open(p) as f:
            merged.update(yaml.safe_load(f))
    return _dict_to_namespace(merged)

def _dict_to_namespace(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _dict_to_namespace(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_dict_to_namespace(x) for x in d]
    return d