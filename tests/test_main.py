"""Tests for the main module."""

import sys
from unittest.mock import MagicMock, patch

import pytest


class TestCamLockApp:
    """Tests for CamLockApp class."""

    @pytest.fixture
    def mock_qt(self):
        """Mock Qt components."""
        with patch("camlock.main.QApplication") as mock_qapp:
            with patch("camlock.main.QTimer") as mock_timer:
                mock_qapp_instance = MagicMock()
                mock_qapp.return_value = mock_qapp_instance
                mock_qapp_instance.exec.return_value = 0
                
                mock_timer_instance = MagicMock()
                mock_timer.return_value = mock_timer_instance
                
                yield {
                    "qapp": mock_qapp_instance,
                    "timer": mock_timer_instance,
                }

    @pytest.fixture
    def mock_dependencies(self, mock_qt):
        """Mock all dependencies."""
        with patch("camlock.main.CamLockStateMachine") as mock_state:
            with patch("camlock.main.get_notification_manager") as mock_notif:
                with patch("camlock.main.TrayIcon") as mock_tray:
                    mock_state_instance = MagicMock()
                    mock_state_instance.start.return_value = True
                    mock_state_instance.is_enrolled = True
                    mock_state.return_value = mock_state_instance
                    
                    mock_notif_instance = MagicMock()
                    mock_notif.return_value = mock_notif_instance
                    
                    mock_tray_instance = MagicMock()
                    mock_tray.return_value = mock_tray_instance
                    
                    yield {
                        "state_machine": mock_state_instance,
                        "notifications": mock_notif_instance,
                        "tray": mock_tray_instance,
                        **mock_qt,
                    }

    @pytest.fixture
    def app(self, mock_dependencies):
        """Create CamLockApp instance."""
        from camlock.main import CamLockApp
        return CamLockApp()

    def test_initialization(self, app):
        """Test CamLockApp initialization."""
        assert app._app is None
        assert app._tray is None
        assert app._state_machine is None

    def test_setup_logging(self, app):
        """Test _setup_logging method."""
        with patch("logging.basicConfig") as mock_config:
            app._setup_logging(verbose=True)
            mock_config.assert_called_once()

    def test_on_state_change(self, app, mock_dependencies):
        """Test _on_state_change callback."""
        from camlock.state import StateInfo, State
        
        app._tray = mock_dependencies["tray"]
        info = StateInfo(state=State.MONITORING, message="Test")
        
        app._on_state_change(info)
        
        mock_dependencies["tray"].update_state.assert_called_once_with(info)

    def test_on_lock(self, app, mock_dependencies):
        """Test _on_lock callback."""
        app._notifications = mock_dependencies["notifications"]
        
        app._on_lock()
        
        mock_dependencies["notifications"].notify_lock.assert_called_once()

    def test_on_unlock(self, app, mock_dependencies):
        """Test _on_unlock callback."""
        app._notifications = mock_dependencies["notifications"]
        
        app._on_unlock()
        
        mock_dependencies["notifications"].notify_unlock.assert_called_once()

    def test_on_error(self, app, mock_dependencies):
        """Test _on_error callback."""
        app._notifications = mock_dependencies["notifications"]
        
        app._on_error("Test error")
        
        mock_dependencies["notifications"].notify_error.assert_called_once_with("Test error")

    def test_on_pause_toggle(self, app, mock_dependencies):
        """Test _on_pause_toggle."""
        from camlock.state import State
        
        app._state_machine = mock_dependencies["state_machine"]
        app._notifications = mock_dependencies["notifications"]
        mock_dependencies["state_machine"].state = State.PAUSED
        
        app._on_pause_toggle()
        
        mock_dependencies["state_machine"].toggle_pause.assert_called_once()
        mock_dependencies["notifications"].notify_paused.assert_called_once()

    def test_on_quit_requested(self, app):
        """Test _on_quit_requested."""
        with patch.object(app, "stop") as mock_stop:
            app._on_quit_requested()
            mock_stop.assert_called_once()

    def test_start_success(self, app, mock_dependencies):
        """Test successful start."""
        with patch("signal.signal"):
            result = app.start(verbose=False, no_tray=False)
        
        assert result == 0
        mock_dependencies["state_machine"].start.assert_called_once()

    def test_start_state_machine_fails(self, mock_qt):
        """Test start when state machine fails."""
        with patch("camlock.main.CamLockStateMachine") as mock_state:
            with patch("camlock.main.get_notification_manager"):
                with patch("camlock.main.TrayIcon"):
                    with patch("signal.signal"):
                        mock_state_instance = MagicMock()
                        mock_state_instance.start.return_value = False
                        mock_state.return_value = mock_state_instance
                        
                        from camlock.main import CamLockApp
                        app = CamLockApp()
                        result = app.start()
                        
                        assert result == 1

    def test_start_no_tray(self, mock_dependencies):
        """Test start without tray."""
        with patch("signal.signal"):
            from camlock.main import CamLockApp
            app = CamLockApp()
            result = app.start(no_tray=True)
        
        assert result == 0
        assert app._tray is None

    def test_stop(self, app, mock_dependencies):
        """Test stop method."""
        app._update_timer = mock_dependencies["timer"]
        app._state_machine = mock_dependencies["state_machine"]
        app._tray = mock_dependencies["tray"]
        app._app = mock_dependencies["qapp"]
        
        app.stop()
        
        mock_dependencies["timer"].stop.assert_called_once()
        mock_dependencies["state_machine"].stop.assert_called_once()
        mock_dependencies["tray"].hide.assert_called_once()
        mock_dependencies["qapp"].quit.assert_called_once()


class TestMain:
    """Tests for main function."""

    def test_main(self):
        """Test main function."""
        with patch("camlock.main.CamLockApp") as mock_app:
            mock_app_instance = MagicMock()
            mock_app_instance.start.return_value = 0
            mock_app.return_value = mock_app_instance
            
            from camlock.main import main
            
            with patch.object(sys, "argv", ["camlock"]):
                result = main()
            
            assert result == 0

    def test_main_verbose(self):
        """Test main with verbose flag."""
        with patch("camlock.main.CamLockApp") as mock_app:
            mock_app_instance = MagicMock()
            mock_app_instance.start.return_value = 0
            mock_app.return_value = mock_app_instance
            
            from camlock.main import main
            
            with patch.object(sys, "argv", ["camlock", "-v"]):
                result = main()
            
            mock_app_instance.start.assert_called_with(verbose=True, no_tray=False)


class TestEnrollCli:
    """Tests for enroll_cli function."""

    def test_enroll_cli(self):
        """Test enroll_cli function."""
        with patch("camlock.main.QApplication") as mock_qapp:
            with patch("camlock.main.EnrollmentWizard") as mock_wizard:
                mock_qapp_instance = MagicMock()
                mock_qapp_instance.exec.return_value = 0
                mock_qapp.return_value = mock_qapp_instance
                
                mock_wizard_instance = MagicMock()
                mock_wizard.return_value = mock_wizard_instance
                
                from camlock.main import enroll_cli
                result = enroll_cli()
                
                assert result == 0
                mock_wizard_instance.show.assert_called_once()
