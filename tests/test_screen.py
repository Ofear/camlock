"""Tests for the screen module."""

import subprocess
from unittest.mock import MagicMock, patch, call

import pytest

from camlock.screen import ScreenController


class TestScreenController:
    """Tests for ScreenController class."""

    @pytest.fixture
    def screen_controller(self):
        """Create a ScreenController instance."""
        with patch("shutil.which") as mock_which:
            mock_which.return_value = "/usr/bin/howdy"
            yield ScreenController()

    @pytest.fixture
    def screen_controller_no_howdy(self):
        """Create a ScreenController without howdy."""
        with patch("shutil.which") as mock_which:
            mock_which.return_value = None
            yield ScreenController()

    def test_initialization_with_howdy(self, screen_controller):
        """Test initialization when howdy is available."""
        assert screen_controller.howdy_available is True

    def test_initialization_without_howdy(self, screen_controller_no_howdy):
        """Test initialization when howdy is not available."""
        assert screen_controller_no_howdy.howdy_available is False

    def test_lock_loginctl(self, screen_controller):
        """Test lock using loginctl."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            
            result = screen_controller.lock()
            
            assert result is True
            mock_run.assert_called_once_with(
                ["loginctl", "lock-session"],
                check=False,
                capture_output=True,
                timeout=5
            )

    def test_lock_gnome_screensaver_fallback(self, screen_controller):
        """Test lock falls back to gnome-screensaver."""
        with patch("subprocess.run") as mock_run:
            # First call (loginctl) fails, second (gnome-screensaver) succeeds
            mock_run.side_effect = [
                MagicMock(returncode=1),  # loginctl fails
                MagicMock(returncode=0),  # gnome-screensaver succeeds
            ]
            
            result = screen_controller.lock()
            
            assert result is True
            assert mock_run.call_count == 2

    def test_lock_dbus_fallback(self, screen_controller):
        """Test lock falls back to D-Bus."""
        with patch("subprocess.run") as mock_run:
            # First two calls fail, third (dbus) succeeds
            mock_run.side_effect = [
                MagicMock(returncode=1),  # loginctl fails
                MagicMock(returncode=1),  # gnome-screensaver fails
                MagicMock(returncode=0),  # dbus succeeds
            ]
            
            result = screen_controller.lock()
            
            assert result is True
            assert mock_run.call_count == 3

    def test_lock_all_fail(self, screen_controller):
        """Test lock when all methods fail."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=1)
            
            result = screen_controller.lock()
            
            assert result is False

    def test_lock_exception(self, screen_controller):
        """Test lock handles exceptions."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = Exception("Test error")
            
            result = screen_controller.lock()
            
            assert result is False

    def test_lock_timeout(self, screen_controller):
        """Test lock handles timeout."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.TimeoutExpired("loginctl", 5)
            
            result = screen_controller.lock()
            
            assert result is False

    def test_unlock_loginctl(self, screen_controller):
        """Test unlock using loginctl."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            
            result = screen_controller.unlock()
            
            assert result is True
            mock_run.assert_called_once_with(
                ["loginctl", "unlock-session"],
                check=False,
                capture_output=True,
                timeout=5
            )

    def test_unlock_with_howdy(self, screen_controller):
        """Test unlock attempts howdy first when available."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            
            result = screen_controller.unlock_with_face_auth()
            
            # Should call howdy test first
            calls = mock_run.call_args_list
            assert any("howdy" in str(c) for c in calls)

    def test_unlock_howdy_fail_fallback(self, screen_controller):
        """Test unlock falls back when howdy fails."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [
                MagicMock(returncode=1),  # howdy test fails
                MagicMock(returncode=0),  # loginctl succeeds
            ]
            
            result = screen_controller.unlock_with_face_auth()
            
            assert result is True

    def test_unlock_no_howdy(self, screen_controller_no_howdy):
        """Test unlock skips howdy when not available."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            
            result = screen_controller_no_howdy.unlock_with_face_auth()
            
            # Should only call loginctl, not howdy
            assert result is True
            mock_run.assert_called_once_with(
                ["loginctl", "unlock-session"],
                check=False,
                capture_output=True,
                timeout=5
            )

    def test_unlock_exception(self, screen_controller):
        """Test unlock handles exceptions."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = Exception("Test error")
            
            result = screen_controller.unlock()
            
            assert result is False

    def test_unlock_timeout(self, screen_controller):
        """Test unlock handles timeout."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.TimeoutExpired("loginctl", 5)
            
            result = screen_controller.unlock()
            
            assert result is False

    def test_is_locked_true(self, screen_controller):
        """Test is_locked returns True when locked."""
        with patch("subprocess.run") as mock_run:
            with patch.object(screen_controller, "_get_session_id", return_value="1"):
                mock_run.return_value = MagicMock(
                    returncode=0,
                    stdout="LockedHint=yes\n"
                )
                
                result = screen_controller.is_locked()
                
                assert result is True

    def test_is_locked_false(self, screen_controller):
        """Test is_locked returns False when not locked."""
        with patch("subprocess.run") as mock_run:
            with patch.object(screen_controller, "_get_session_id", return_value="1"):
                mock_run.return_value = MagicMock(
                    returncode=0,
                    stdout="LockedHint=no\n"
                )
                
                result = screen_controller.is_locked()
                
                assert result is False

    def test_is_locked_no_session(self, screen_controller):
        """Test is_locked returns False when no session."""
        with patch.object(screen_controller, "_get_session_id", return_value=None):
            result = screen_controller.is_locked()
            assert result is False

    def test_is_locked_exception(self, screen_controller):
        """Test is_locked handles exceptions."""
        with patch.object(screen_controller, "_get_session_id") as mock_get:
            mock_get.side_effect = Exception("Test error")
            
            result = screen_controller.is_locked()
            
            assert result is False

    def test_is_locked_command_fails(self, screen_controller):
        """Test is_locked when command fails."""
        with patch("subprocess.run") as mock_run:
            with patch.object(screen_controller, "_get_session_id", return_value="1"):
                mock_run.return_value = MagicMock(returncode=1, stdout="")
                
                result = screen_controller.is_locked()
                
                assert result is False

    def test_get_session_id_success(self, screen_controller):
        """Test getting session ID."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="SESSION        UID USER   SEAT  TTY\n1           1000 user   seat0 tty1\n"
            )
            
            result = screen_controller._get_session_id()
            
            assert result == "1"

    def test_get_session_id_no_sessions(self, screen_controller):
        """Test get_session_id with no sessions."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="SESSION        UID USER   SEAT  TTY\n"
            )
            
            result = screen_controller._get_session_id()
            
            assert result is None

    def test_get_session_id_exception(self, screen_controller):
        """Test get_session_id handles exceptions."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = Exception("Test error")
            
            result = screen_controller._get_session_id()
            
            assert result is None

    def test_get_session_id_command_fails(self, screen_controller):
        """Test get_session_id when command fails."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=1, stdout="")
            
            result = screen_controller._get_session_id()
            
            assert result is None

    def test_unlock_with_face_auth_howdy_timeout(self, screen_controller):
        """Test unlock_with_face_auth handles howdy timeout."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = [
                subprocess.TimeoutExpired("howdy", 10),  # howdy times out
                MagicMock(returncode=0),  # loginctl succeeds
            ]
            
            result = screen_controller.unlock_with_face_auth()
            
            assert result is True
