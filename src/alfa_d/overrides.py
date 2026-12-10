"""Shared override resolution for encoder and algorithm configs.

Override files are slim YAMLs that contain only deltas vs the base config. They
live in scope-rooted trees, where the scope is a list of progressively more
specific tokens (e.g. ``[suite, mode, robot, task]``). Files at any prefix of
the scope are applied, broadest first; the most-specific layer wins ties.

Layout (uniform for encoder and algorithm overrides):
    <root>/<scope[0]>/<name>.yaml
    <root>/<scope[0]>/<scope[1]>/<name>.yaml
    <root>/<scope[0]>/<scope[1]>/<scope[2]>/<name>.yaml
    ...

Lists replace; nested dicts merge recursively. Missing or empty YAMLs are
silently skipped.
"""
from pathlib import Path

import yaml


def deep_merge(base, overlay):
    """Recursively merge ``overlay`` into ``base``. Mutates and returns ``base``."""
    if not overlay:
        return base
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def override_paths(root, scope, name):
    """Yield candidate override paths in apply order (broadest -> narrowest)."""
    root = Path(root)
    scope = [str(s) for s in scope if s is not None]
    for i in range(1, len(scope) + 1):
        yield root.joinpath(*scope[:i], f"{name}.yaml")


def load_overlay(root, scope, name):
    """Read and deep-merge override YAMLs for the given scope.

    Returns ``(overlay, used_paths)``.
    """
    overlay = {}
    used = []
    for path in override_paths(root, scope, name):
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not data:
            continue
        deep_merge(overlay, data)
        used.append(str(path))
    return overlay, used


def apply_overrides(base_config, root, scope, name):
    """Load the overlay and merge it into ``base_config``.

    Returns ``(merged_config, used_paths, overlay)``.
    """
    overlay, used = load_overlay(root, scope, name)
    return deep_merge(base_config, overlay), used, overlay
