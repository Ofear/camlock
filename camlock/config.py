"""
Configuration management for CamLock.

Handles loading and saving YAML configuration files, with sensible defaults.
"""

import os
from pathlib import Path
from typing import Any

import yaml
from appdirs import user_config_dir, user_data_dir

APP_NAME = "camlock"
APP_AUTHOR = "camlock"

# Default configuration
DEFAULT_CONFIG = {
    "detection": {
        "lock_timeout_seconds": 30,
        "unlock_check_interval_seconds": 5,
        "monitor_interval_ms": 500,
    },
    "deepface": {
        "model": "ArcFace",
        "detector": "opencv",  # opencv is faster for real-time, retinaface more accurate
        "distance_threshold": 0.6,
    },
    "liveness": {
        "enabled": True,
        "require_blink": True,
        "timeout_seconds": 3,
    },
    "behavior": {
        "lock_on_suspend": True,
        "use_howdy": True,
        "fallback_loginctl": True,
    },
    "notifications": {
        "enabled": True,
        "on_lock": True,
        "on_unlock": True,
        "on_error": True,
    },
    "shortcuts": {
        "pause_resume": "Super+Shift+L",
    },
    "camera": {
        "device_index": 0,
        "width": 640,
        "height": 480,
    },
}


class Config:
    """Configuration manager for CamLock."""

    def __init__(self):
        self._config_dir = Path(user_config_dir(APP_NAME, APP_AUTHOR))
        self._data_dir = Path(user_data_dir(APP_NAME, APP_AUTHOR))
        self._config_file = self._config_dir / "config.yaml"
        self._config: dict[str, Any] = {}
        self._ensure_dirs()
        self._load()

    def _ensure_dirs(self) -> None:
        """Ensure config and data directories exist with proper permissions."""
        self._config_dir.mkdir(parents=True, exist_ok=True)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        # Set restrictive permissions on config dir (contains face data)
        os.chmod(self._config_dir, 0o700)
        os.chmod(self._data_dir, 0o700)

    def _load(self) -> None:
        """Load configuration from file, or create default if not exists."""
        if self._config_file.exists():
            with open(self._config_file, "r") as f:
                loaded = yaml.safe_load(f) or {}
            # Merge with defaults (loaded values override defaults)
            self._config = self._deep_merge(DEFAULT_CONFIG.copy(), loaded)
        else:
            self._config = DEFAULT_CONFIG.copy()
            self.save()

    def _deep_merge(self, base: dict, override: dict) -> dict:
        """Deep merge two dictionaries, with override taking precedence."""
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    def save(self) -> None:
        """Save current configuration to file."""
        with open(self._config_file, "w") as f:
            yaml.dump(self._config, f, default_flow_style=False, sort_keys=False)
        # Ensure config file has restrictive permissions
        os.chmod(self._config_file, 0o600)

    def get(self, *keys: str, default: Any = None) -> Any:
        """
        Get a configuration value by dot-separated keys.
        
        Example: config.get("detection", "lock_timeout_seconds")
        """
        value = self._config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value

    def set(self, *keys_and_value: Any) -> None:
        """
        Set a configuration value by keys.
        
        Example: config.set("detection", "lock_timeout_seconds", 60)
        """
        if len(keys_and_value) < 2:
            raise ValueError("Need at least one key and a value")
        
        *keys, value = keys_and_value
        target = self._config
        for key in keys[:-1]:
            if key not in target:
                target[key] = {}
            target = target[key]
        target[keys[-1]] = value

    @property
    def config_dir(self) -> Path:
        """Get the configuration directory path."""
        return self._config_dir

    @property
    def data_dir(self) -> Path:
        """Get the data directory path."""
        return self._data_dir

    @property
    def face_data_file(self) -> Path:
        """Get the path to the face embeddings file."""
        return self._data_dir / "face_data.pkl"

    @property
    def all(self) -> dict[str, Any]:
        """Get the entire configuration dictionary."""
        return self._config.copy()


# Global config instance
_config: Config | None = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config()
    return _config
