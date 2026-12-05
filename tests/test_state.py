"""Tests for the state module."""

import time
import threading
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

from camlock.state import State, StateInfo, CamLockStateMachine


class TestState:
    """Tests for State enum."""

    def test_states_exist(self):
        """Test all expected states exist."""
        assert State.INITIALIZING
        assert State.MONITORING
        assert State.COUNTING_DOWN
        assert State.LOCKED
        assert State.UNLOCKING
        assert State.PAUSED
        assert State.ERROR


class TestStateInfo:
    """Tests for StateInfo dataclass."""

    def test_state_info_creation(self):
        """Test StateInfo creation."""
        info = StateInfo(
            state=State.MONITORING,
            message="Test message",
            countdown_remaining=10.5,
            face_detected=True,
            verified=True,
        )
        assert info.state == State.MONITORING
        assert info.message == "Test message"
        assert info.countdown_remaining == 10.5
        assert info.face_detected is True
        assert info.verified is True

    def test_state_info_defaults(self):
        """Test StateInfo default values."""
        info = StateInfo(state=State.LOCKED, message="")
        assert info.countdown_remaining is None
        assert info.face_detected is False
        assert info.verified is False
        assert info.error is None


class TestCamLockStateMachine:
    """Tests for CamLockStateMachine class."""

    @pytest.fixture
    def mock_config(self):
        """Create a mock config."""
        config = MagicMock()
        config.get.side_effect = lambda *args, default=None: {
            ("detection", "lock_timeout_seconds"): 30,
            ("detection", "unlock_check_interval_seconds"): 5,
            ("detection", "monitor_interval_ms"): 500,
            ("liveness", "enabled"): True,
        }.get(args, default)
        return config

    @pytest.fixture
    def state_machine(self, mock_config):
        """Create a CamLockStateMachine with mocked config."""
        with patch("camlock.state.get_config", return_value=mock_config):
            sm = CamLockStateMachine()
            yield sm

    def test_initialization(self, state_machine):
        """Test CamLockStateMachine initialization."""
        assert state_machine.state == State.INITIALIZING
        assert state_machine.is_running is False

    def test_initialization_with_callbacks(self, mock_config):
        """Test initialization with callbacks."""
        on_state = MagicMock()
        on_lock = MagicMock()
        on_unlock = MagicMock()
        on_error = MagicMock()
        
        with patch("camlock.state.get_config", return_value=mock_config):
            sm = CamLockStateMachine(
                on_state_change=on_state,
                on_lock=on_lock,
                on_unlock=on_unlock,
                on_error=on_error,
            )
            assert sm._on_state_change == on_state
            assert sm._on_lock == on_lock
            assert sm._on_unlock == on_unlock
            assert sm._on_error == on_error

    def test_state_property(self, state_machine):
        """Test state property."""
        assert state_machine.state == State.INITIALIZING
        state_machine._state = State.MONITORING
        assert state_machine.state == State.MONITORING

    def test_is_running_property(self, state_machine):
        """Test is_running property."""
        assert state_machine.is_running is False
        state_machine._running = True
        assert state_machine.is_running is True

    def test_is_enrolled_no_face_manager(self, state_machine):
        """Test is_enrolled when no face manager."""
        assert state_machine.is_enrolled is False

    def test_is_enrolled_with_face_manager(self, state_machine):
        """Test is_enrolled with face manager."""
        mock_fm = MagicMock()
        mock_fm.is_enrolled = True
        state_machine._face_manager = mock_fm
        assert state_machine.is_enrolled is True

    def test_set_state(self, state_machine):
        """Test _set_state method."""
        callback = MagicMock()
        state_machine._on_state_change = callback
        
        state_machine._set_state(State.MONITORING, "Test message")
        
        assert state_machine.state == State.MONITORING
        callback.assert_called_once()
        
        # Check the StateInfo passed to callback
        call_args = callback.call_args[0][0]
        assert isinstance(call_args, StateInfo)
        assert call_args.state == State.MONITORING
        assert call_args.message == "Test message"

    def test_set_state_same_state(self, state_machine):
        """Test _set_state when setting same state."""
        callback = MagicMock()
        state_machine._on_state_change = callback
        state_machine._state = State.MONITORING
        
        # Setting same state should still call callback
        state_machine._set_state(State.MONITORING, "Same state")
        callback.assert_called_once()

    def test_set_state_callback_exception(self, state_machine):
        """Test _set_state handles callback exceptions."""
        callback = MagicMock(side_effect=Exception("Callback error"))
        state_machine._on_state_change = callback
        
        # Should not raise
        state_machine._set_state(State.MONITORING, "Test")
        assert state_machine.state == State.MONITORING

    def test_initialize_components_camera_fail(self, state_machine):
        """Test _initialize_components when camera fails."""
        with patch("camlock.state.CameraCapture") as mock_cam:
            mock_cam_instance = MagicMock()
            mock_cam_instance.open.return_value = False
            mock_cam.return_value = mock_cam_instance
            
            result = state_machine._initialize_components()
            
            assert result is False
            assert state_machine.state == State.ERROR

    def test_initialize_components_success(self, state_machine):
        """Test successful _initialize_components."""
        with patch("camlock.state.CameraCapture") as mock_cam:
            with patch("camlock.state.FaceManager") as mock_fm:
                with patch("camlock.state.LivenessDetector") as mock_liveness:
                    with patch("camlock.state.ScreenController") as mock_screen:
                        mock_cam_instance = MagicMock()
                        mock_cam_instance.open.return_value = True
                        mock_cam.return_value = mock_cam_instance
                        
                        result = state_machine._initialize_components()
                        
                        assert result is True

    def test_initialize_components_exception(self, state_machine):
        """Test _initialize_components handles exceptions."""
        on_error = MagicMock()
        state_machine._on_error = on_error
        
        with patch("camlock.state.CameraCapture") as mock_cam:
            mock_cam.side_effect = Exception("Camera error")
            
            result = state_machine._initialize_components()
            
            assert result is False
            on_error.assert_called_once()

    def test_start_already_running(self, state_machine):
        """Test start when already running."""
        state_machine._running = True
        result = state_machine.start()
        assert result is False

    def test_start_init_fails(self, state_machine):
        """Test start when initialization fails."""
        with patch.object(state_machine, "_initialize_components", return_value=False):
            result = state_machine.start()
            assert result is False

    def test_start_success(self, state_machine):
        """Test successful start."""
        with patch.object(state_machine, "_initialize_components", return_value=True):
            with patch("threading.Thread") as mock_thread:
                mock_thread_instance = MagicMock()
                mock_thread.return_value = mock_thread_instance
                
                state_machine._face_manager = MagicMock()
                state_machine._face_manager.is_enrolled = True
                
                result = state_machine.start()
                
                assert result is True
                assert state_machine._running is True
                mock_thread_instance.start.assert_called_once()

    def test_stop(self, state_machine):
        """Test stop method."""
        state_machine._running = True
        mock_thread = MagicMock()
        state_machine._thread = mock_thread
        mock_camera = MagicMock()
        state_machine._camera = mock_camera
        
        state_machine.stop()
        
        assert state_machine._running is False
        mock_thread.join.assert_called_once_with(timeout=5.0)
        mock_camera.close.assert_called_once()

    def test_pause(self, state_machine):
        """Test pause method."""
        state_machine._state = State.MONITORING
        mock_camera = MagicMock()
        state_machine._camera = mock_camera
        
        state_machine.pause()
        
        assert state_machine.state == State.PAUSED
        mock_camera.close.assert_called_once()

    def test_pause_already_paused(self, state_machine):
        """Test pause when already paused."""
        state_machine._state = State.PAUSED
        mock_camera = MagicMock()
        state_machine._camera = mock_camera
        
        state_machine.pause()
        
        # Camera close should not be called again
        mock_camera.close.assert_not_called()

    def test_resume(self, state_machine):
        """Test resume method."""
        state_machine._state = State.PAUSED
        mock_camera = MagicMock()
        state_machine._camera = mock_camera
        
        state_machine.resume()
        
        assert state_machine.state == State.MONITORING
        mock_camera.open.assert_called_once()

    def test_resume_not_paused(self, state_machine):
        """Test resume when not paused."""
        state_machine._state = State.MONITORING
        state_machine.resume()
        # Should do nothing
        assert state_machine.state == State.MONITORING

    def test_toggle_pause_from_monitoring(self, state_machine):
        """Test toggle_pause from monitoring state."""
        state_machine._state = State.MONITORING
        state_machine._camera = MagicMock()
        
        state_machine.toggle_pause()
        
        assert state_machine.state == State.PAUSED

    def test_toggle_pause_from_paused(self, state_machine):
        """Test toggle_pause from paused state."""
        state_machine._state = State.PAUSED
        state_machine._camera = MagicMock()
        
        state_machine.toggle_pause()
        
        assert state_machine.state == State.MONITORING

    def test_handle_monitoring_no_camera(self, state_machine):
        """Test _handle_monitoring without camera."""
        state_machine._camera = None
        
        with patch("time.sleep"):
            state_machine._handle_monitoring()
        # Should not crash

    def test_handle_monitoring_camera_read_fails(self, state_machine):
        """Test _handle_monitoring when camera read fails."""
        mock_camera = MagicMock()
        mock_camera.read.return_value = None
        state_machine._camera = mock_camera
        
        with patch("time.sleep"):
            state_machine._handle_monitoring()
        # Should not crash

    def test_handle_monitoring_face_detected(self, state_machine):
        """Test _handle_monitoring with face detected."""
        mock_camera = MagicMock()
        mock_camera.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        state_machine._camera = mock_camera
        
        mock_fm = MagicMock()
        mock_fm.is_enrolled = True
        mock_fm.verify.return_value = (True, 0.3)
        state_machine._face_manager = mock_fm
        
        with patch("time.sleep"):
            state_machine._handle_monitoring()
        
        assert state_machine._last_face_seen is not None

    def test_handle_monitoring_no_face_starts_countdown(self, state_machine):
        """Test _handle_monitoring starts countdown when no face."""
        mock_camera = MagicMock()
        mock_camera.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        state_machine._camera = mock_camera
        state_machine._last_face_seen = time.time()
        
        mock_fm = MagicMock()
        mock_fm.is_enrolled = True
        mock_fm.verify.return_value = (False, None)
        state_machine._face_manager = mock_fm
        
        with patch("time.sleep"):
            state_machine._handle_monitoring()
        
        assert state_machine.state == State.COUNTING_DOWN

    def test_handle_monitoring_not_enrolled(self, state_machine):
        """Test _handle_monitoring when not enrolled."""
        mock_camera = MagicMock()
        mock_camera.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        state_machine._camera = mock_camera
        state_machine._last_face_seen = time.time()
        
        mock_fm = MagicMock()
        mock_fm.is_enrolled = False
        mock_fm.detect_face.return_value = True
        state_machine._face_manager = mock_fm
        
        with patch("time.sleep"):
            state_machine._handle_monitoring()
        
        # Should still work with detect_face

    def test_handle_counting_down_user_returns(self, state_machine):
        """Test _handle_counting_down when user returns."""
        state_machine._state = State.COUNTING_DOWN
        mock_camera = MagicMock()
        mock_camera.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        state_machine._camera = mock_camera
        
        mock_fm = MagicMock()
        mock_fm.is_enrolled = True
        mock_fm.verify.return_value = (True, 0.3)
        state_machine._face_manager = mock_fm
        
        with patch("time.sleep"):
            state_machine._handle_counting_down()
        
        assert state_machine.state == State.MONITORING

    def test_handle_counting_down_timeout(self, state_machine):
        """Test _handle_counting_down triggers lock on timeout."""
        state_machine._state = State.COUNTING_DOWN
        state_machine._last_face_seen = time.time() - 60  # Past timeout
        
        mock_camera = MagicMock()
        mock_camera.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        state_machine._camera = mock_camera
        
        mock_fm = MagicMock()
        mock_fm.is_enrolled = True
        mock_fm.verify.return_value = (False, None)
        state_machine._face_manager = mock_fm
        
        with patch.object(state_machine, "_do_lock") as mock_lock:
            with patch("time.sleep"):
                state_machine._handle_counting_down()
            mock_lock.assert_called_once()

    def test_handle_locked_no_face(self, state_machine):
        """Test _handle_locked without face."""
        state_machine._state = State.LOCKED
        state_machine._last_unlock_check = None
        
        mock_camera = MagicMock()
        mock_camera.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        state_machine._camera = mock_camera
        
        mock_fm = MagicMock()
        mock_fm.is_enrolled = True
        mock_fm.verify.return_value = (False, None)
        state_machine._face_manager = mock_fm
        
        state_machine._handle_locked()
        
        assert state_machine.state == State.LOCKED

    def test_handle_locked_face_detected(self, state_machine):
        """Test _handle_locked starts unlocking when face detected."""
        state_machine._state = State.LOCKED
        state_machine._last_unlock_check = None
        
        mock_camera = MagicMock()
        mock_camera.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        state_machine._camera = mock_camera
        
        mock_fm = MagicMock()
        mock_fm.is_enrolled = True
        mock_fm.verify.return_value = (True, 0.3)
        state_machine._face_manager = mock_fm
        
        mock_liveness = MagicMock()
        state_machine._liveness = mock_liveness
        
        state_machine._handle_locked()
        
        assert state_machine.state == State.UNLOCKING
        mock_liveness.start.assert_called_once()

    def test_handle_unlocking_verified(self, state_machine):
        """Test _handle_unlocking with liveness verified."""
        state_machine._state = State.UNLOCKING
        
        mock_camera = MagicMock()
        mock_camera.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        state_machine._camera = mock_camera
        
        from camlock.liveness import LivenessResult, LivenessState
        mock_liveness = MagicMock()
        mock_liveness.process_frame.return_value = LivenessResult(
            verified=True,
            state=LivenessState.VERIFIED,
            blink_count=1,
            elapsed_seconds=1.0,
            message="Verified"
        )
        state_machine._liveness = mock_liveness
        
        with patch.object(state_machine, "_do_unlock") as mock_unlock:
            with patch("time.sleep"):
                state_machine._handle_unlocking()
            mock_unlock.assert_called_once()

    def test_handle_unlocking_timeout(self, state_machine):
        """Test _handle_unlocking with liveness timeout."""
        state_machine._state = State.UNLOCKING
        
        mock_camera = MagicMock()
        mock_camera.read.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        state_machine._camera = mock_camera
        
        from camlock.liveness import LivenessResult, LivenessState
        mock_liveness = MagicMock()
        mock_liveness.process_frame.return_value = LivenessResult(
            verified=False,
            state=LivenessState.TIMEOUT,
            blink_count=0,
            elapsed_seconds=5.0,
            message="Timeout"
        )
        state_machine._liveness = mock_liveness
        
        with patch("time.sleep"):
            state_machine._handle_unlocking()
        
        assert state_machine.state == State.LOCKED

    def test_do_lock_success(self, state_machine):
        """Test _do_lock success."""
        mock_screen = MagicMock()
        mock_screen.lock.return_value = True
        state_machine._screen = mock_screen
        
        on_lock = MagicMock()
        state_machine._on_lock = on_lock
        
        state_machine._do_lock()
        
        mock_screen.lock.assert_called_once()
        assert state_machine.state == State.LOCKED
        on_lock.assert_called_once()

    def test_do_lock_failure(self, state_machine):
        """Test _do_lock failure."""
        mock_screen = MagicMock()
        mock_screen.lock.return_value = False
        state_machine._screen = mock_screen
        
        state_machine._do_lock()
        
        assert state_machine.state == State.ERROR

    def test_do_unlock_success(self, state_machine):
        """Test _do_unlock success."""
        mock_screen = MagicMock()
        mock_screen.unlock.return_value = True
        state_machine._screen = mock_screen
        
        on_unlock = MagicMock()
        state_machine._on_unlock = on_unlock
        
        state_machine._do_unlock()
        
        mock_screen.unlock.assert_called_once()
        assert state_machine.state == State.MONITORING
        on_unlock.assert_called_once()

    def test_do_unlock_failure(self, state_machine):
        """Test _do_unlock failure."""
        mock_screen = MagicMock()
        mock_screen.unlock.return_value = False
        state_machine._screen = mock_screen
        
        state_machine._do_unlock()
        
        assert state_machine.state == State.LOCKED

    def test_try_recover_success(self, state_machine):
        """Test _try_recover success."""
        mock_camera = MagicMock()
        mock_camera.open.return_value = True
        state_machine._camera = mock_camera
        
        state_machine._try_recover()
        
        assert state_machine.state == State.MONITORING

    def test_try_recover_failure(self, state_machine):
        """Test _try_recover failure."""
        mock_camera = MagicMock()
        mock_camera.open.return_value = False
        state_machine._camera = mock_camera
        
        state_machine._state = State.ERROR
        state_machine._try_recover()
        
        # Should still be in error state since recovery failed
        assert state_machine.state == State.ERROR

    def test_get_info(self, state_machine):
        """Test get_info method."""
        state_machine._state = State.MONITORING
        state_machine._last_face_seen = time.time()
        
        info = state_machine.get_info()
        
        assert isinstance(info, StateInfo)
        assert info.state == State.MONITORING
        assert info.countdown_remaining is not None

    def test_get_info_locked(self, state_machine):
        """Test get_info when locked."""
        state_machine._state = State.LOCKED
        
        info = state_machine.get_info()
        
        assert info.state == State.LOCKED
        assert info.countdown_remaining is None

    def test_main_loop_paused_state(self, state_machine):
        """Test main loop skips processing in paused state."""
        state_machine._running = True
        state_machine._state = State.PAUSED
        
        call_count = [0]
        def stop_after_one(*args):
            call_count[0] += 1
            if call_count[0] >= 1:
                state_machine._running = False
        
        with patch("time.sleep", side_effect=stop_after_one):
            state_machine._main_loop()

    def test_main_loop_exception_handling(self, state_machine):
        """Test main loop handles exceptions."""
        state_machine._running = True
        state_machine._state = State.MONITORING
        
        on_error = MagicMock()
        state_machine._on_error = on_error
        
        call_count = [0]
        def raise_exception():
            call_count[0] += 1
            if call_count[0] == 1:
                raise Exception("Test error")
            state_machine._running = False
        
        with patch.object(state_machine, "_handle_monitoring", side_effect=raise_exception):
            with patch("time.sleep"):
                state_machine._main_loop()
        
        on_error.assert_called()
