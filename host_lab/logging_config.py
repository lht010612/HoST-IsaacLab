"""Repository-wide logging defaults shared by Isaac Lab and Isaac Gym trainers."""

import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[1] / "wandb_config.json"


def resolve_logging_config(task_name, run_name=None, backend=None, project=None, entity=None, group=None, mode=None):
    defaults = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.is_file() else {}
    backend = backend or ("wandb" if defaults.get("enabled", False) else "tensorboard")
    if backend not in ("tensorboard", "wandb"):
        raise ValueError("Logger must be tensorboard or wandb")
    if backend == "tensorboard":
        return {"backend": backend}
    mode = mode or defaults.get("mode", "online")
    if mode not in ("online", "offline", "disabled"):
        raise ValueError("W&B mode must be online, offline, or disabled")
    return {"backend": "wandb", "project": project or defaults.get("project", "host-isaaclab"),
            "entity": entity or defaults.get("entity"), "mode": mode,
            "group": group or task_name, "name": run_name or None}


def plain_config(value):
    """Convert both legacy nested config instances and new dictionaries to JSON."""
    if isinstance(value, dict):
        return {key: plain_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_config(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dict__"):
        return {key: plain_config(getattr(value, key)) for key in dir(value)
                if not key.startswith("_") and not callable(getattr(value, key))}
    return value
