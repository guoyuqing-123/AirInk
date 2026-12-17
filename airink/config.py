import os
import sys
import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

APP_DIR = Path(os.environ.get("APPDATA", Path.home())) / "AirInk"
APP_DIR.mkdir(parents=True, exist_ok=True)
USER_CONFIG_PATH = APP_DIR / "config.yaml"


def _project_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent.parent


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge_dict(base: dict, override: dict) -> dict:
    result = base.copy()
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = merge_dict(result[k], v)
        else:
            result[k] = v
    return result


def load_config() -> dict:
    """Load config from default.yaml, overlay user config, resolve relative paths."""
    default_path = _project_root() / "configs" / "default.yaml"
    cfg = load_yaml(default_path)
    if USER_CONFIG_PATH.exists():
        try:
            user_cfg = load_yaml(USER_CONFIG_PATH)
            cfg = merge_dict(cfg, user_cfg)
        except Exception as e:
            logger.error("Failed to load user config: %s", e)
    cfg["_project_root"] = str(_project_root())
    cfg["_models_dir"] = str(_project_root() / "models")
    return cfg


def save_config(cfg: dict) -> None:
    """Persist user-level config, stripping internal keys."""
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with open(USER_CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.dump(clean, f, allow_unicode=True, default_flow_style=False)
    logger.info("Config saved to %s", USER_CONFIG_PATH)


def resolve_model_path(cfg: dict) -> Path:
    model_path = cfg.get("tracking", {}).get("model_path", "models/hand_landmarker.task")
    root = Path(cfg.get("_project_root", _project_root()))
    p = Path(model_path)
    if not p.is_absolute():
        p = root / p
    return p