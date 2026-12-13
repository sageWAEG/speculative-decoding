"""Configuration utilities for speculative decoding experiments."""

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file."""

    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(
            f"Invalid YAML configuration: {path}"
        )

    return config


def load_model_config() -> dict[str, Any]:
    """Load the pinned target and draft model specifications."""

    config = load_yaml(CONFIG_DIR / "models.yaml")

    for role in ("target", "draft"):
        if role not in config:
            raise ValueError(f"Missing model role: {role}")

        for field in ("model_id", "revision", "dtype"):
            if field not in config[role]:
                raise ValueError(
                    f"Missing {role}.{field}"
                )

    return config


def load_environment_config() -> dict[str, Any]:
    """Load HPC and experimental environment settings."""

    return load_yaml(CONFIG_DIR / "environment.yaml")
