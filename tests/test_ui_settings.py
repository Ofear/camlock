"""Tests for the settings UI module."""

from unittest.mock import MagicMock, patch

import pytest


class TestSettingsDialog:
    """Tests for SettingsDialog class."""

    @pytest.fixture
    def mock_qt(self):
        """Mock Qt components."""
        with patch("camlock.ui.settings.QDialog.__init__", return_value=None):
            with patch("camlock.ui.settings.QVBoxLayout"):
                with patch("camlock.ui.settings.QTabWidget"):
                    with patch("camlock.ui.settings.QDialogButtonBox"):
                        with patch("camlock.ui.settings.QSpinBox") as mock_spin:
                            with patch("camlock.ui.settings.QCheckBox") as mock_check:
                                with patch("camlock.ui.settings.QComboBox") as mock_combo:
                                    with patch("camlock.ui.settings.QLineEdit") as mock_line:
                                        mock_spin_instance = MagicMock()
                                        mock_spin.return_value = mock_spin_instance
                                        
                                        mock_check_instance = MagicMock()
                                        mock_check.return_value = mock_check_instance
                                        
                                        mock_combo_instance = MagicMock()
                                        mock_combo.return_value = mock_combo_instance
                                        
                                        mock_line_instance = MagicMock()
                                        mock_line.return_value = mock_line_instance
                                        
                                        yield {
                                            "spin": mock_spin_instance,
                                            "check": mock_check_instance,
                                            "combo": mock_combo_instance,
                                            "line": mock_line_instance,
                                        }

    @pytest.fixture
    def mock_config(self):
        """Create mock config."""
        config = MagicMock()
        config.get.side_effect = lambda *args, default=None: default
        return config

    @pytest.fixture
    def settings_dialog(self, mock_qt, mock_config):
        """Create SettingsDialog instance."""
        with patch("camlock.ui.settings.get_config", return_value=mock_config):
            with patch.object(MagicMock, "setWindowTitle"):
                with patch.object(MagicMock, "setMinimumWidth"):
                    with patch.object(MagicMock, "setMinimumHeight"):
                        from camlock.ui.settings import SettingsDialog
                        
                        # Create the dialog with mocked parent class
                        dialog = SettingsDialog.__new__(SettingsDialog)
                        dialog._config = mock_config
                        
                        # Mock the UI elements that would be created in _setup_ui
                        dialog._lock_timeout = mock_qt["spin"]
                        dialog._unlock_interval = mock_qt["spin"]
                        dialog._monitor_interval = mock_qt["spin"]
                        dialog._model = mock_qt["combo"]
                        dialog._detector = mock_qt["combo"]
                        dialog._lock_on_suspend = mock_qt["check"]
                        dialog._use_howdy = mock_qt["check"]
                        dialog._fallback_loginctl = mock_qt["check"]
                        dialog._liveness_enabled = mock_qt["check"]
                        dialog._require_blink = mock_qt["check"]
                        dialog._liveness_timeout = mock_qt["spin"]
                        dialog._notif_enabled = mock_qt["check"]
                        dialog._notif_on_lock = mock_qt["check"]
                        dialog._notif_on_unlock = mock_qt["check"]
                        dialog._notif_on_error = mock_qt["check"]
                        dialog._pause_shortcut = mock_qt["line"]
                        dialog._camera_device = mock_qt["spin"]
                        dialog._camera_width = mock_qt["spin"]
                        dialog._camera_height = mock_qt["spin"]
                        
                        return dialog

    def test_load_settings(self, settings_dialog, mock_qt):
        """Test _load_settings method."""
        settings_dialog._load_settings()
        
        mock_qt["spin"].setValue.assert_called()
        mock_qt["check"].setChecked.assert_called()

    def test_save_settings(self, settings_dialog, mock_config, mock_qt):
        """Test _save_settings method."""
        mock_qt["spin"].value.return_value = 30
        mock_qt["check"].isChecked.return_value = True
        mock_qt["combo"].currentText.return_value = "ArcFace"
        mock_qt["line"].text.return_value = "Super+Shift+L"
        
        settings_dialog._save_settings()
        
        mock_config.set.assert_called()
        mock_config.save.assert_called_once()

    def test_on_accept(self, settings_dialog):
        """Test _on_accept method."""
        with patch.object(settings_dialog, "_save_settings") as mock_save:
            with patch.object(settings_dialog, "accept") as mock_accept:
                # Mock the signal
                settings_dialog.settings_changed = MagicMock()
                
                settings_dialog._on_accept()
                
                mock_save.assert_called_once()
                settings_dialog.settings_changed.emit.assert_called_once()
                mock_accept.assert_called_once()

    def test_on_apply(self, settings_dialog):
        """Test _on_apply method."""
        with patch.object(settings_dialog, "_save_settings") as mock_save:
            # Mock the signal
            settings_dialog.settings_changed = MagicMock()
            
            settings_dialog._on_apply()
            
            mock_save.assert_called_once()
            settings_dialog.settings_changed.emit.assert_called_once()


class TestSettingsDialogCreation:
    """Tests for SettingsDialog creation tabs."""

    def test_create_detection_tab(self):
        """Test _create_detection_tab creates proper widgets."""
        with patch("camlock.ui.settings.QDialog.__init__", return_value=None):
            with patch("camlock.ui.settings.get_config") as mock_config:
                with patch("camlock.ui.settings.QVBoxLayout"):
                    with patch("camlock.ui.settings.QTabWidget"):
                        with patch("camlock.ui.settings.QDialogButtonBox"):
                            with patch("camlock.ui.settings.QSpinBox"):
                                with patch("camlock.ui.settings.QCheckBox"):
                                    with patch("camlock.ui.settings.QComboBox"):
                                        with patch("camlock.ui.settings.QLineEdit"):
                                            with patch("camlock.ui.settings.QWidget"):
                                                with patch("camlock.ui.settings.QGroupBox"):
                                                    with patch("camlock.ui.settings.QFormLayout"):
                                                        mock_config.return_value = MagicMock()
                                                        mock_config.return_value.get.return_value = 30
                                                        
                                                        from camlock.ui.settings import SettingsDialog
                                                        # Should not raise
                                                        dialog = SettingsDialog()
