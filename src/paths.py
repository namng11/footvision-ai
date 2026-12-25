from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_paths_config(config_path: str | Path = "configs/paths.yaml") -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _expand(path_str: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(path_str)))


def resolve_drive_root(config: dict[str, Any] | None = None) -> Path | None:
    """Resolve FootVisionAI Google Drive root for local/Colab without hardcoding machine-specific paths.

    Priority: FOOTVISION_DRIVE_ROOT env var -> Colab root -> configured local candidates.
    Returns None when no candidate exists.
    """
    cfg = config or load_paths_config()
    drive_cfg = cfg.get("drive", {})

    env_var = drive_cfg.get("env_var", "FOOTVISION_DRIVE_ROOT")
    env_val = os.environ.get(env_var)
    if env_val:
        p = _expand(env_val)
        if p.exists():
            return p

    colab_root = drive_cfg.get("colab_root")
    if colab_root:
        p = _expand(str(colab_root))
        if p.exists():
            return p

    for candidate in drive_cfg.get("local_candidates", []):
        p = _expand(str(candidate))
        if p.exists():
            return p
    return None


def drive_path(*parts: str, config: dict[str, Any] | None = None, must_exist: bool = False) -> Path | None:
    root = resolve_drive_root(config)
    if root is None:
        return None
    p = root.joinpath(*parts)
    if must_exist and not p.exists():
        return None
    return p


def artifact_dir(name: str, config: dict[str, Any] | None = None) -> Path | None:
    cfg = config or load_paths_config()
    rel = cfg.get("artifacts", {}).get(name)
    if not rel:
        return None
    return drive_path(str(rel), config=cfg)
