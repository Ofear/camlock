"""
Main entry point for CamLock.

Provides the daemon, CLI, and GUI entry points.
"""

import argparse
import logging
import signal
import sys
from typing import Optional

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

from camlock import __version__
from camlock.config import get_config
from camlock.state import CamLockStateMachine, State, StateInfo
from camlock.ui.enrollment import EnrollmentWizard
from camlock.ui.notify import get_notification_manager
from camlock.ui.settings import SettingsDialog
from camlock.ui.tray import TrayIcon

logger = logging.getLogger(__name__)


class CamLockApp:
    """
    Main CamLock application.
    
    Manages the state machine, tray icon, and dialogs.
    """

    def __init__(self):
        self._app: Optional[QApplication] = None
        self._tray: Optional[TrayIcon] = None
        self._state_machine: Optional[CamLockStateMachine] = None
        self._settings_dialog: Optional[SettingsDialog] = None
        self._enrollment_wizard: Optional[EnrollmentWizard] = None
        self._notifications = get_notification_manager()
        self._update_timer: Optional[QTimer] = None

    def _setup_logging(self, verbose: bool = False) -> None:
        """Configure logging."""
        level = logging.DEBUG if verbose else logging.INFO
        logging.basicConfig(
            level=level,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        # Reduce noise from libraries
        logging.getLogger("PIL").setLevel(logging.WARNING)
        logging.getLogger("tensorflow").setLevel(logging.WARNING)
        logging.getLogger("deepface").setLevel(logging.WARNING)

    def _on_state_change(self, info: StateInfo) -> None:
        """Handle state machine state changes."""
        if self._tray:
            self._tray.update_state(info)
        
        logger.debug(f"State changed: {info.state.name} - {info.message}")

    def _on_lock(self) -> None:
        """Handle screen lock event."""
        self._notifications.notify_lock()

    def _on_unlock(self) -> None:
        """Handle screen unlock event."""
        self._notifications.notify_unlock()

    def _on_error(self, error: str) -> None:
        """Handle error event."""
        self._notifications.notify_error(error)

    def _on_pause_toggle(self) -> None:
        """Handle pause/resume toggle."""
        if self._state_machine:
            self._state_machine.toggle_pause()
            
            if self._state_machine.state == State.PAUSED:
                self._notifications.notify_paused()
            else:
                self._notifications.notify_resumed()

    def _on_settings_requested(self) -> None:
        """Handle settings dialog request."""
        if self._settings_dialog is None:
            self._settings_dialog = SettingsDialog()
            self._settings_dialog.settings_changed.connect(self._on_settings_changed)
        
        self._settings_dialog.show()
        self._settings_dialog.raise_()
        self._settings_dialog.activateWindow()

    def _on_settings_changed(self) -> None:
        """Handle settings change."""
        logger.info("Settings changed, may need restart for some changes")
        # Some settings can be applied dynamically
        # Others may require daemon restart

    def _on_enrollment_requested(self) -> None:
        """Handle enrollment wizard request."""
        # Pause monitoring during enrollment
        was_monitoring = False
        if self._state_machine and self._state_machine.state != State.PAUSED:
            was_monitoring = True
            self._state_machine.pause()
        
        if self._enrollment_wizard is None:
            self._enrollment_wizard = EnrollmentWizard()
            self._enrollment_wizard.enrollment_complete.connect(
                lambda success: self._on_enrollment_complete(success, was_monitoring)
            )
        
        self._enrollment_wizard.show()
        self._enrollment_wizard.raise_()
        self._enrollment_wizard.activateWindow()

    def _on_enrollment_complete(self, success: bool, was_monitoring: bool) -> None:
        """Handle enrollment completion."""
        if was_monitoring and self._state_machine:
            self._state_machine.resume()
        
        if success:
            logger.info("Face enrollment completed successfully")
        else:
            logger.warning("Face enrollment failed or was cancelled")

    def _on_quit_requested(self) -> None:
        """Handle quit request."""
        logger.info("Quit requested")
        self.stop()

    def _update_state(self) -> None:
        """Periodic state update for UI."""
        if self._state_machine and self._tray:
            info = self._state_machine.get_info()
            self._tray.update_state(info)

    def start(self, verbose: bool = False, no_tray: bool = False) -> int:
        """
        Start the CamLock application.
        
        Args:
            verbose: Enable verbose logging
            no_tray: Run without system tray (headless mode)
            
        Returns:
            Exit code
        """
        self._setup_logging(verbose)
        logger.info(f"Starting CamLock v{__version__}")
        
        # Create Qt application
        self._app = QApplication(sys.argv)
        self._app.setQuitOnLastWindowClosed(False)
        self._app.setApplicationName("CamLock")
        self._app.setApplicationVersion(__version__)
        
        # Set up signal handlers
        signal.signal(signal.SIGINT, lambda *args: self._on_quit_requested())
        signal.signal(signal.SIGTERM, lambda *args: self._on_quit_requested())
        
        # Create state machine
        self._state_machine = CamLockStateMachine(
            on_state_change=self._on_state_change,
            on_lock=self._on_lock,
            on_unlock=self._on_unlock,
            on_error=self._on_error,
        )
        
        # Create tray icon
        if not no_tray:
            self._tray = TrayIcon()
            self._tray.pause_toggled.connect(self._on_pause_toggle)
            self._tray.settings_requested.connect(self._on_settings_requested)
            self._tray.enrollment_requested.connect(self._on_enrollment_requested)
            self._tray.quit_requested.connect(self._on_quit_requested)
            self._tray.show()
        
        # Start state machine
        if not self._state_machine.start():
            logger.error("Failed to start state machine")
            return 1
        
        # Check if face is enrolled
        if not self._state_machine.is_enrolled:
            logger.warning("No face enrolled - prompting for enrollment")
            self._notifications.notify_enrollment_required()
            # Automatically open enrollment wizard
            QTimer.singleShot(1000, self._on_enrollment_requested)
        
        # Set up periodic state update for UI
        self._update_timer = QTimer()
        self._update_timer.timeout.connect(self._update_state)
        self._update_timer.start(1000)  # Update UI every second
        
        logger.info("CamLock started successfully")
        
        # Run Qt event loop
        return self._app.exec()

    def stop(self) -> None:
        """Stop the application."""
        logger.info("Stopping CamLock...")
        
        if self._update_timer:
            self._update_timer.stop()
        
        if self._state_machine:
            self._state_machine.stop()
        
        if self._tray:
            self._tray.hide()
        
        if self._app:
            self._app.quit()


def main() -> int:
    """Main entry point for CamLock daemon."""
    parser = argparse.ArgumentParser(
        description="CamLock - Face recognition screen lock/unlock",
        prog="camlock",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--no-tray",
        action="store_true",
        help="Run without system tray (headless mode)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    
    args = parser.parse_args()
    
    app = CamLockApp()
    return app.start(verbose=args.verbose, no_tray=args.no_tray)


def enroll_cli() -> int:
    """CLI entry point for face enrollment."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(True)
    
    wizard = EnrollmentWizard()
    wizard.show()
    
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
