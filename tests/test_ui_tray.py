"""Tests for the tray UI module."""

from unittest.mock import MagicMock, patch, PropertyMock

import pytest


class TestTrayIcon:
    """Tests for TrayIcon class."""

    @pytest.fixture
    def mock_qt(self):
        """Mock Qt components."""
        with patch("camlock.ui.tray.QSystemTrayIcon") as mock_tray:
            with patch("camlock.ui.tray.QMenu") as mock_menu:
                with patch("camlock.ui.tray.QAction") as mock_action:
                    with patch("camlock.ui.tray.QPixmap") as mock_pixmap:
                        with patch("camlock.ui.tray.QPainter") as mock_painter:
                            with patch("camlock.ui.tray.QIcon") as mock_icon:
                                mock_tray_instance = MagicMock()
                                mock_tray.return_value = mock_tray_instance
                                
                                mock_menu_instance = MagicMock()
                                mock_menu.return_value = mock_menu_instance
                                
                                mock_action_instance = MagicMock()
                                mock_action.return_value = mock_action_instance
                                
                                mock_pixmap_instance = MagicMock()
                                mock_pixmap.return_value = mock_pixmap_instance
                                
                                mock_painter_instance = MagicMock()
                                mock_painter.return_value = mock_painter_instance
                                
                                yield {
                                    "tray": mock_tray_instance,
                                    "menu": mock_menu_instance,
                                    "action": mock_action_instance,
                                }

    @pytest.fixture
    def tray_icon(self, mock_qt):
        """Create TrayIcon instance."""
        from camlock.ui.tray import TrayIcon
        return TrayIcon()

    def test_initialization(self, tray_icon, mock_qt):
        """Test TrayIcon initialization."""
        from camlock.state import State
        
        assert tray_icon._current_state == State.INITIALIZING
        mock_qt["tray"].setContextMenu.assert_called_once()
        mock_qt["tray"].setToolTip.assert_called()

    def test_show(self, tray_icon, mock_qt):
        """Test show method."""
        tray_icon.show()
        mock_qt["tray"].show.assert_called_once()

    def test_hide(self, tray_icon, mock_qt):
        """Test hide method."""
        tray_icon.hide()
        mock_qt["tray"].hide.assert_called_once()

    def test_update_state(self, tray_icon, mock_qt):
        """Test update_state method."""
        from camlock.state import StateInfo, State
        
        info = StateInfo(
            state=State.MONITORING,
            message="Test message",
            countdown_remaining=10.0,
        )
        
        tray_icon.update_state(info)
        
        assert tray_icon._current_state == State.MONITORING
        mock_qt["tray"].setToolTip.assert_called()

    def test_update_state_paused(self, tray_icon, mock_qt):
        """Test update_state with PAUSED state."""
        from camlock.state import StateInfo, State
        
        info = StateInfo(state=State.PAUSED, message="Paused")
        
        tray_icon.update_state(info)
        
        assert tray_icon._is_paused is True

    def test_update_state_not_paused(self, tray_icon, mock_qt):
        """Test update_state with non-PAUSED state."""
        from camlock.state import StateInfo, State
        
        tray_icon._is_paused = True
        info = StateInfo(state=State.MONITORING, message="Monitoring")
        
        tray_icon.update_state(info)
        
        assert tray_icon._is_paused is False

    def test_show_message(self, tray_icon, mock_qt):
        """Test show_message method."""
        from PyQt6.QtWidgets import QSystemTrayIcon
        
        tray_icon.show_message("Title", "Message")
        
        mock_qt["tray"].showMessage.assert_called_once()

    def test_is_visible_property(self, tray_icon, mock_qt):
        """Test is_visible property."""
        mock_qt["tray"].isVisible.return_value = True
        assert tray_icon.is_visible is True
        
        mock_qt["tray"].isVisible.return_value = False
        assert tray_icon.is_visible is False

    def test_pause_signal(self, tray_icon):
        """Test pause_toggled signal."""
        callback = MagicMock()
        tray_icon.pause_toggled.connect(callback)
        
        tray_icon._on_pause_clicked()
        
        callback.assert_called_once()

    def test_on_activated_trigger(self, tray_icon):
        """Test tray activation with left click."""
        from PyQt6.QtWidgets import QSystemTrayIcon
        
        callback = MagicMock()
        tray_icon.pause_toggled.connect(callback)
        
        tray_icon._on_activated(QSystemTrayIcon.ActivationReason.Trigger)
        
        callback.assert_called_once()

    def test_on_activated_middle_click(self, tray_icon):
        """Test tray activation with middle click."""
        from PyQt6.QtWidgets import QSystemTrayIcon
        
        callback = MagicMock()
        tray_icon.settings_requested.connect(callback)
        
        tray_icon._on_activated(QSystemTrayIcon.ActivationReason.MiddleClick)
        
        callback.assert_called_once()

    def test_create_icon(self, tray_icon):
        """Test _create_icon method."""
        from PyQt6.QtGui import QColor
        
        with patch("camlock.ui.tray.QPixmap") as mock_pixmap:
            with patch("camlock.ui.tray.QPainter") as mock_painter:
                with patch("camlock.ui.tray.QIcon") as mock_icon:
                    color = QColor(0, 255, 0)
                    icon = tray_icon._create_icon(color)
                    
                    mock_pixmap.assert_called()
                    mock_painter.assert_called()
                    mock_icon.assert_called()

    def test_state_colors(self, tray_icon):
        """Test STATE_COLORS mapping."""
        from camlock.state import State
        
        assert State.INITIALIZING in tray_icon.STATE_COLORS
        assert State.MONITORING in tray_icon.STATE_COLORS
        assert State.COUNTING_DOWN in tray_icon.STATE_COLORS
        assert State.LOCKED in tray_icon.STATE_COLORS
        assert State.UNLOCKING in tray_icon.STATE_COLORS
        assert State.PAUSED in tray_icon.STATE_COLORS
        assert State.ERROR in tray_icon.STATE_COLORS
