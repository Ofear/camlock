"""
System tray icon and menu for CamLock.

Provides a PyQt6-based system tray icon with:
- Status indication (colors for different states)
- Quick access menu (pause, settings, quit)
- State change notifications
"""

import logging
from pathlib import Path

from PyQt6.QtCore import QTimer, pyqtSignal, QObject
from PyQt6.QtGui import QAction, QIcon, QPixmap, QPainter, QColor, QBrush
from PyQt6.QtWidgets import (
    QApplication,
    QMenu,
    QSystemTrayIcon,
)

from camlock.state import State, StateInfo

logger = logging.getLogger(__name__)


class TrayIcon(QObject):
    """
    System tray icon for CamLock.
    
    Shows status via icon color:
    - Green: Monitoring, user present
    - Yellow: Paused or counting down
    - Red: Locked or error
    - Blue: Unlocking (liveness check)
    """
    
    # Signals
    pause_toggled = pyqtSignal()
    settings_requested = pyqtSignal()
    enrollment_requested = pyqtSignal()
    quit_requested = pyqtSignal()
    
    # Icon colors for different states
    STATE_COLORS = {
        State.INITIALIZING: QColor(128, 128, 128),   # Gray
        State.MONITORING: QColor(76, 175, 80),       # Green
        State.COUNTING_DOWN: QColor(255, 193, 7),    # Yellow/Amber
        State.LOCKED: QColor(244, 67, 54),           # Red
        State.UNLOCKING: QColor(33, 150, 243),       # Blue
        State.PAUSED: QColor(255, 152, 0),           # Orange
        State.ERROR: QColor(156, 39, 176),           # Purple
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        
        self._tray = QSystemTrayIcon(parent)
        self._current_state = State.INITIALIZING
        self._is_paused = False
        
        # Create menu
        self._menu = QMenu()
        self._setup_menu()
        
        # Set initial icon
        self._update_icon(State.INITIALIZING)
        
        self._tray.setContextMenu(self._menu)
        self._tray.setToolTip("CamLock - Initializing")
        
        # Connect tray activation
        self._tray.activated.connect(self._on_activated)

    def _setup_menu(self) -> None:
        """Set up the context menu."""
        # Status (non-clickable)
        self._status_action = QAction("Status: Initializing", self._menu)
        self._status_action.setEnabled(False)
        self._menu.addAction(self._status_action)
        
        self._menu.addSeparator()
        
        # Pause/Resume
        self._pause_action = QAction("Pause Monitoring", self._menu)
        self._pause_action.triggered.connect(self._on_pause_clicked)
        self._menu.addAction(self._pause_action)
        
        self._menu.addSeparator()
        
        # Enroll Face
        self._enroll_action = QAction("Enroll Face...", self._menu)
        self._enroll_action.triggered.connect(lambda: self.enrollment_requested.emit())
        self._menu.addAction(self._enroll_action)
        
        # Settings
        self._settings_action = QAction("Settings...", self._menu)
        self._settings_action.triggered.connect(lambda: self.settings_requested.emit())
        self._menu.addAction(self._settings_action)
        
        self._menu.addSeparator()
        
        # Quit
        self._quit_action = QAction("Quit", self._menu)
        self._quit_action.triggered.connect(lambda: self.quit_requested.emit())
        self._menu.addAction(self._quit_action)

    def _create_icon(self, color: QColor) -> QIcon:
        """Create a circular icon with the given color."""
        size = 64
        pixmap = QPixmap(size, size)
        pixmap.fill(QColor(0, 0, 0, 0))  # Transparent background
        
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # Draw filled circle
        painter.setBrush(QBrush(color))
        painter.setPen(color.darker(120))
        margin = 4
        painter.drawEllipse(margin, margin, size - 2*margin, size - 2*margin)
        
        painter.end()
        
        return QIcon(pixmap)

    def _update_icon(self, state: State) -> None:
        """Update the tray icon for the given state."""
        color = self.STATE_COLORS.get(state, QColor(128, 128, 128))
        icon = self._create_icon(color)
        self._tray.setIcon(icon)

    def _on_pause_clicked(self) -> None:
        """Handle pause/resume click."""
        self.pause_toggled.emit()

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        """Handle tray icon activation."""
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            # Left click - toggle pause
            self.pause_toggled.emit()
        elif reason == QSystemTrayIcon.ActivationReason.MiddleClick:
            # Middle click - show settings
            self.settings_requested.emit()

    def show(self) -> None:
        """Show the tray icon."""
        self._tray.show()
        logger.info("Tray icon shown")

    def hide(self) -> None:
        """Hide the tray icon."""
        self._tray.hide()

    def update_state(self, info: StateInfo) -> None:
        """
        Update the tray to reflect new state.
        
        Args:
            info: StateInfo with current state information
        """
        self._current_state = info.state
        self._update_icon(info.state)
        
        # Update tooltip
        tooltip = f"CamLock - {info.state.name}"
        if info.countdown_remaining is not None and info.countdown_remaining > 0:
            tooltip += f" ({info.countdown_remaining:.0f}s)"
        if info.message:
            tooltip += f"\n{info.message}"
        self._tray.setToolTip(tooltip)
        
        # Update status in menu
        status_text = info.state.name
        if info.countdown_remaining is not None and info.countdown_remaining > 0:
            status_text += f" ({info.countdown_remaining:.0f}s)"
        self._status_action.setText(f"Status: {status_text}")
        
        # Update pause action text
        if info.state == State.PAUSED:
            self._pause_action.setText("Resume Monitoring")
            self._is_paused = True
        else:
            self._pause_action.setText("Pause Monitoring")
            self._is_paused = False

    def show_message(
        self,
        title: str,
        message: str,
        icon: QSystemTrayIcon.MessageIcon = QSystemTrayIcon.MessageIcon.Information,
        duration_ms: int = 3000,
    ) -> None:
        """
        Show a balloon notification.
        
        Args:
            title: Notification title
            message: Notification message
            icon: Icon type
            duration_ms: How long to show the notification
        """
        self._tray.showMessage(title, message, icon, duration_ms)

    @property
    def is_visible(self) -> bool:
        """Check if tray icon is visible."""
        return self._tray.isVisible()
