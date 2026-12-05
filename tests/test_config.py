"""Tests for the config module."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch, mock_open

import pytest
import yaml

from camlock.config import Config, DEFAULT_CONFIG, get_config, APP_NAME, APP_AUTHOR


class TestConfig:
    """Tests for Config class."""

    @pytest.fixture
    def temp_config_dir(self):
        """Create a temporary config directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    @pytest.fixture
    def config_with_temp_dir(self, temp_config_dir):
        """Create a Config instance with temporary directories."""
        with patch("camlock.config.user_config_dir", return_value=str(temp_config_dir / "config")):
            with patch("camlock.config.user_data_dir", return_value=str(temp_config_dir / "data")):
                yield Config()

    def test_default_config_created(self, config_with_temp_dir):
        """Test that default config is created on first run."""
        config = config_with_temp_dir
        
        # Should have default values
        assert config.get("detection", "lock_timeout_seconds") == 30
        assert config.get("liveness", "enabled") is True
        assert config.get("deepface", "model") == "ArcFace"

    def test_config_file_created(self, config_with_temp_dir):
        """Test that config file is created with proper permissions."""
        config = config_with_temp_dir
        
        assert config._config_file.exists()
        # Check permissions (0600 = owner read/write only)
        mode = config._config_file.stat().st_mode & 0o777
        assert mode == 0o600

    def test_get_nested_value(self, config_with_temp_dir):
        """Test getting nested config values."""
        config = config_with_temp_dir
        
        # Should return nested value
        assert config.get("detection", "lock_timeout_seconds") == 30
        
        # Should return default for missing keys
        assert config.get("nonexistent", "key", default="default") == "default"

    def test_get_with_non_dict_intermediate(self, config_with_temp_dir):
        """Test get when intermediate value is not a dict."""
        config = config_with_temp_dir
        config._config["detection"]["lock_timeout_seconds"] = 30
        
        # Try to access nested key under a non-dict value
        result = config.get("detection", "lock_timeout_seconds", "nested", default="default")
        assert result == "default"

    def test_set_value(self, config_with_temp_dir):
        """Test setting config values."""
        config = config_with_temp_dir
        
        config.set("detection", "lock_timeout_seconds", 60)
        assert config.get("detection", "lock_timeout_seconds") == 60

    def test_set_creates_nested_dicts(self, config_with_temp_dir):
        """Test that set creates nested dicts if needed."""
        config = config_with_temp_dir
        
        config.set("new", "nested", "key", "value")
        assert config.get("new", "nested", "key") == "value"

    def test_set_requires_key_and_value(self, config_with_temp_dir):
        """Test that set raises error without enough arguments."""
        config = config_with_temp_dir
        
        with pytest.raises(ValueError, match="Need at least one key and a value"):
            config.set("only_one_arg")

    def test_save_and_reload(self, temp_config_dir):
        """Test saving and reloading config."""
        with patch("camlock.config.user_config_dir", return_value=str(temp_config_dir / "config")):
            with patch("camlock.config.user_data_dir", return_value=str(temp_config_dir / "data")):
                config1 = Config()
                config1.set("detection", "lock_timeout_seconds", 45)
                config1.save()
                
                # Create new instance, should load saved value
                config2 = Config()
                assert config2.get("detection", "lock_timeout_seconds") == 45

    def test_deep_merge(self, config_with_temp_dir):
        """Test deep merge of config dictionaries."""
        config = config_with_temp_dir
        
        base = {"a": {"b": 1, "c": 2}, "d": 3}
        override = {"a": {"b": 10}, "e": 5}
        
        result = config._deep_merge(base, override)
        
        assert result["a"]["b"] == 10  # Overridden
        assert result["a"]["c"] == 2   # Preserved from base
        assert result["d"] == 3        # Preserved from base
        assert result["e"] == 5        # New from override

    def test_deep_merge_non_dict_override(self, config_with_temp_dir):
        """Test deep merge when override value is not a dict."""
        config = config_with_temp_dir
        
        base = {"a": {"b": 1}}
        override = {"a": "replaced"}
        
        result = config._deep_merge(base, override)
        assert result["a"] == "replaced"

    def test_face_data_file_path(self, config_with_temp_dir):
        """Test face data file path property."""
        config = config_with_temp_dir
        
        path = config.face_data_file
        assert path.name == "face_data.pkl"
        assert path.parent == config.data_dir

    def test_config_dir_property(self, config_with_temp_dir):
        """Test config_dir property."""
        config = config_with_temp_dir
        assert config.config_dir.exists()

    def test_data_dir_property(self, config_with_temp_dir):
        """Test data_dir property."""
        config = config_with_temp_dir
        assert config.data_dir.exists()

    def test_all_property(self, config_with_temp_dir):
        """Test all property returns copy of config."""
        config = config_with_temp_dir
        
        all_config = config.all
        assert isinstance(all_config, dict)
        assert "detection" in all_config
        
        # Should be a copy, not the original
        all_config["detection"]["lock_timeout_seconds"] = 999
        assert config.get("detection", "lock_timeout_seconds") != 999

    def test_load_existing_config(self, temp_config_dir):
        """Test loading an existing config file."""
        config_file = temp_config_dir / "config" / "config.yaml"
        config_file.parent.mkdir(parents=True)
        
        existing_config = {"detection": {"lock_timeout_seconds": 99}}
        with open(config_file, "w") as f:
            yaml.dump(existing_config, f)
        
        with patch("camlock.config.user_config_dir", return_value=str(temp_config_dir / "config")):
            with patch("camlock.config.user_data_dir", return_value=str(temp_config_dir / "data")):
                config = Config()
                assert config.get("detection", "lock_timeout_seconds") == 99
                # Should also have defaults merged in
                assert config.get("liveness", "enabled") is True

    def test_load_empty_config_file(self, temp_config_dir):
        """Test loading an empty config file."""
        config_file = temp_config_dir / "config" / "config.yaml"
        config_file.parent.mkdir(parents=True)
        config_file.touch()  # Empty file
        
        with patch("camlock.config.user_config_dir", return_value=str(temp_config_dir / "config")):
            with patch("camlock.config.user_data_dir", return_value=str(temp_config_dir / "data")):
                config = Config()
                # Should use defaults
                assert config.get("detection", "lock_timeout_seconds") == 30


class TestGetConfig:
    """Tests for get_config function."""

    def test_returns_singleton(self):
        """Test that get_config returns the same instance."""
        # Reset global
        import camlock.config
        camlock.config._config = None
        
        config1 = get_config()
        config2 = get_config()
        
        assert config1 is config2

    def test_creates_new_if_none(self):
        """Test that get_config creates new instance if none exists."""
        import camlock.config
        camlock.config._config = None
        
        config = get_config()
        assert config is not None
        assert isinstance(config, Config)
