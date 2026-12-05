"""
Screen lock/unlock control module.

Handles locking and unlocking the screen using:
- loginctl for session management
- howdy for PAM-based face authentication (if available)
- D-Bus for screen saver control
"""

import logging
import os
import shutil
import subprocess
from enum import Enum, auto

from camlock.config import get_config

logger = logging.getLogger(__name__)


class LockMethod(Enum):
    """Available screen lock methods."""
    LOGINCTL = auto()
    GNOME_SCREENSAVER = auto()
    DBUS = auto()


class UnlockMethod(Enum):
    """Available screen unlock methods."""
    HOWDY = auto()
    LOGINCTL = auto()


class ScreenController:
    """
    Controls screen locking and unlocking.
    
    Supports multiple methods for compatibility across different
    Linux desktop environments.
    """

    def __init__(self):
        """Initialize screen controller and detect available methods."""
        self._config = get_config()
        
        # Detect available tools
        self._howdy_available = shutil.which("howdy") is not None
        self._loginctl_available = shutil.which("loginctl") is not None
        self._gnome_screensaver_available = shutil.which("gnome-screensaver-command") is not None
        
        # Get config preferences
        self._use_howdy = self._config.get("behavior", "use_howdy", default=True)
        self._fallback_loginctl = self._config.get("behavior", "fallback_loginctl", default=True)
        
        # Log available methods
        logger.info(f"Screen controller initialized:")
        logger.info(f"  - howdy available: {self._howdy_available}")
        logger.info(f"  - loginctl available: {self._loginctl_available}")
        logger.info(f"  - gnome-screensaver available: {self._gnome_screensaver_available}")

    @property
    def howdy_available(self) -> bool:
        """Check if howdy is available for face authentication."""
        return self._howdy_available and self._use_howdy

    def lock(self) -> bool:
        """
        Lock the screen.
        
        Tries multiple methods in order of preference:
        1. loginctl lock-session
        2. gnome-screensaver-command --lock
        3. D-Bus screensaver activation
        
        Returns:
            True if lock succeeded, False otherwise
        """
        logger.info("Attempting to lock screen...")
        
        # Try loginctl first (most universal on systemd)
        if self._loginctl_available:
            try:
                result = subprocess.run(
                    ["loginctl", "lock-session"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    logger.info("Screen locked via loginctl")
                    return True
                else:
                    logger.warning(f"loginctl lock failed: {result.stderr}")
            except subprocess.TimeoutExpired:
                logger.warning("loginctl lock timed out")
            except Exception as e:
                logger.warning(f"loginctl lock error: {e}")
        
        # Try gnome-screensaver
        if self._gnome_screensaver_available:
            try:
                result = subprocess.run(
                    ["gnome-screensaver-command", "--lock"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    logger.info("Screen locked via gnome-screensaver")
                    return True
            except Exception as e:
                logger.warning(f"gnome-screensaver lock error: {e}")
        
        # Try D-Bus as fallback
        try:
            result = subprocess.run(
                [
                    "dbus-send",
                    "--type=method_call",
                    "--dest=org.gnome.ScreenSaver",
                    "/org/gnome/ScreenSaver",
                    "org.gnome.ScreenSaver.Lock",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                logger.info("Screen locked via D-Bus")
                return True
        except Exception as e:
            logger.warning(f"D-Bus lock error: {e}")
        
        logger.error("Failed to lock screen with any method")
        return False

    def unlock(self) -> bool:
        """
        Attempt to unlock the screen.
        
        Tries methods in order:
        1. howdy test (if available) - verifies face matches
        2. loginctl unlock-session
        
        Note: Full unlock usually requires PAM authentication.
        This method may only work if howdy is properly configured
        or if the session allows programmatic unlock.
        
        Returns:
            True if unlock attempt succeeded, False otherwise
        """
        logger.info("Attempting to unlock screen...")
        
        # Try howdy first if available
        if self.howdy_available:
            try:
                logger.debug("Attempting unlock via howdy...")
                result = subprocess.run(
                    ["howdy", "test"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if result.returncode == 0:
                    logger.info("Face verified via howdy")
                    # howdy test succeeded, now try to unlock session
                    return self._unlock_session()
                else:
                    logger.debug(f"howdy test failed: {result.stderr}")
            except subprocess.TimeoutExpired:
                logger.warning("howdy test timed out")
            except Exception as e:
                logger.warning(f"howdy test error: {e}")
        
        # Fallback to direct loginctl unlock
        if self._fallback_loginctl:
            return self._unlock_session()
        
        logger.warning("No unlock method available")
        return False

    def _unlock_session(self) -> bool:
        """
        Unlock the session via loginctl.
        
        Note: This may not work with all screen lockers as they
        may require proper PAM authentication.
        """
        if not self._loginctl_available:
            return False
        
        try:
            result = subprocess.run(
                ["loginctl", "unlock-session"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                logger.info("Session unlocked via loginctl")
                return True
            else:
                logger.warning(f"loginctl unlock failed: {result.stderr}")
        except subprocess.TimeoutExpired:
            logger.warning("loginctl unlock timed out")
        except Exception as e:
            logger.warning(f"loginctl unlock error: {e}")
        
        return False

    def is_locked(self) -> bool:
        """
        Check if the screen is currently locked.
        
        Uses D-Bus to query the screensaver state.
        
        Returns:
            True if screen is locked, False otherwise
        """
        # Try GNOME screensaver D-Bus
        try:
            result = subprocess.run(
                [
                    "dbus-send",
                    "--type=method_call",
                    "--print-reply",
                    "--dest=org.gnome.ScreenSaver",
                    "/org/gnome/ScreenSaver",
                    "org.gnome.ScreenSaver.GetActive",
                ],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if "boolean true" in result.stdout:
                return True
            elif "boolean false" in result.stdout:
                return False
        except Exception as e:
            logger.debug(f"Could not query GNOME screensaver state: {e}")
        
        # Try loginctl to check session state
        try:
            result = subprocess.run(
                ["loginctl", "show-session", self._get_session_id(), "-p", "LockedHint"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if "LockedHint=yes" in result.stdout:
                return True
            elif "LockedHint=no" in result.stdout:
                return False
        except Exception as e:
            logger.debug(f"Could not query loginctl session state: {e}")
        
        # Default to unknown (assume not locked)
        return False

    def _get_session_id(self) -> str:
        """Get the current session ID."""
        try:
            result = subprocess.run(
                ["loginctl", "show-user", os.getlogin(), "-p", "Display"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            # Parse Display=N from output
            for line in result.stdout.split('\n'):
                if line.startswith("Display="):
                    return line.split("=")[1].strip()
        except Exception:
            pass
        
        # Fallback: try XDG_SESSION_ID
        return os.environ.get("XDG_SESSION_ID", "")

    def get_status(self) -> dict:
        """
        Get the current status of screen controller.
        
        Returns:
            Dict with status information
        """
        return {
            "locked": self.is_locked(),
            "howdy_available": self._howdy_available,
            "loginctl_available": self._loginctl_available,
            "gnome_screensaver_available": self._gnome_screensaver_available,
            "use_howdy": self._use_howdy,
            "fallback_loginctl": self._fallback_loginctl,
        }
