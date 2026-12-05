"""Tests for the liveness module."""

import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from camlock.liveness import EyeBlinkDetector, LivenessDetector, LivenessState, LivenessResult


class TestLivenessState:
    """Tests for LivenessState enum."""

    def test_states_exist(self):
        """Test all expected states exist."""
        assert LivenessState.WAITING
        assert LivenessState.DETECTING
        assert LivenessState.BLINK_START
        assert LivenessState.VERIFIED
        assert LivenessState.TIMEOUT


class TestLivenessResult:
    """Tests for LivenessResult dataclass."""

    def test_result_creation(self):
        """Test LivenessResult creation."""
        result = LivenessResult(
            verified=True,
            state=LivenessState.VERIFIED,
            blink_count=1,
            elapsed_seconds=2.5,
            message="Test"
        )
        assert result.verified is True
        assert result.state == LivenessState.VERIFIED
        assert result.blink_count == 1
        assert result.elapsed_seconds == 2.5
        assert result.message == "Test"


class TestEyeBlinkDetector:
    """Tests for EyeBlinkDetector class."""

    @pytest.fixture
    def blink_detector(self):
        """Create EyeBlinkDetector."""
        return EyeBlinkDetector()

    def test_initialization(self, blink_detector):
        """Test EyeBlinkDetector initialization."""
        assert blink_detector._consecutive_frames == 0
        assert blink_detector._blink_count == 0
        assert blink_detector.EAR_THRESHOLD == 0.21
        assert blink_detector.CONSEC_FRAMES_THRESHOLD == 2

    def test_reset(self, blink_detector):
        """Test reset method."""
        blink_detector._consecutive_frames = 10
        blink_detector._blink_count = 5
        blink_detector._ear_history.append(0.3)
        
        blink_detector.reset()
        
        assert blink_detector._consecutive_frames == 0
        assert blink_detector._blink_count == 0
        assert len(blink_detector._ear_history) == 0

    def test_blink_count_property(self, blink_detector):
        """Test blink_count property."""
        assert blink_detector.blink_count == 0
        blink_detector._blink_count = 3
        assert blink_detector.blink_count == 3

    def test_detect_eyes_no_face(self, blink_detector):
        """Test detect_eyes when no face."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        face_detected, num_eyes = blink_detector.detect_eyes(frame)
        
        assert face_detected is False
        assert num_eyes == 0

    def test_detect_eyes_with_face(self, blink_detector):
        """Test detect_eyes with mock face detection."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Mock the face cascade
        with patch.object(blink_detector._face_cascade, "detectMultiScale") as mock_face:
            with patch.object(blink_detector._eye_cascade, "detectMultiScale") as mock_eye:
                mock_face.return_value = np.array([[100, 100, 200, 200]])
                mock_eye.return_value = np.array([[10, 10, 30, 30], [60, 10, 30, 30]])
                
                face_detected, num_eyes = blink_detector.detect_eyes(frame)
                
                assert face_detected is True
                assert num_eyes == 2

    def test_process_frame_no_face(self, blink_detector):
        """Test process_frame when no face detected."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch.object(blink_detector, "detect_eyes", return_value=(False, 0)):
            face_detected, blink_detected = blink_detector.process_frame(frame)
        
        assert face_detected is False
        assert blink_detected is False

    def test_process_frame_eyes_open(self, blink_detector):
        """Test process_frame with eyes open (2 eyes detected)."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch.object(blink_detector, "detect_eyes", return_value=(True, 2)):
            face_detected, blink_detected = blink_detector.process_frame(frame)
        
        assert face_detected is True
        assert blink_detected is False
        assert blink_detector._consecutive_frames == 0

    def test_process_frame_eyes_closing(self, blink_detector):
        """Test process_frame with eyes closing (< 2 eyes detected)."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch.object(blink_detector, "detect_eyes", return_value=(True, 1)):
            face_detected, blink_detected = blink_detector.process_frame(frame)
        
        assert face_detected is True
        assert blink_detected is False
        assert blink_detector._consecutive_frames == 1

    def test_process_frame_blink_detected(self, blink_detector):
        """Test process_frame detects blink after eyes reopen."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Simulate eyes closed for consecutive frames
        with patch.object(blink_detector, "detect_eyes", return_value=(True, 0)):
            for _ in range(blink_detector.CONSEC_FRAMES_THRESHOLD):
                blink_detector.process_frame(frame)
        
        # Now eyes open - should detect blink
        with patch.object(blink_detector, "detect_eyes", return_value=(True, 2)):
            face_detected, blink_detected = blink_detector.process_frame(frame)
        
        assert blink_detected is True
        assert blink_detector._blink_count == 1

    def test_process_frame_insufficient_closed_frames(self, blink_detector):
        """Test process_frame with insufficient closed frames for blink."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Close eyes for fewer than threshold frames
        with patch.object(blink_detector, "detect_eyes", return_value=(True, 1)):
            blink_detector.process_frame(frame)
        
        # Eyes open - should NOT detect blink
        with patch.object(blink_detector, "detect_eyes", return_value=(True, 2)):
            face_detected, blink_detected = blink_detector.process_frame(frame)
        
        assert blink_detected is False
        assert blink_detector._blink_count == 0


class TestLivenessDetector:
    """Tests for LivenessDetector class."""

    @pytest.fixture
    def mock_config(self):
        """Create a mock config."""
        config = MagicMock()
        config.get.side_effect = lambda *args, default=None: {
            ("liveness", "timeout_seconds"): 3.0,
            ("liveness", "require_blink"): True,
            ("liveness", "enabled"): True,
        }.get(args, default)
        return config

    @pytest.fixture
    def liveness_detector(self, mock_config):
        """Create LivenessDetector with mocked config."""
        with patch("camlock.liveness.get_config", return_value=mock_config):
            yield LivenessDetector()

    def test_initialization(self, liveness_detector):
        """Test LivenessDetector initialization."""
        assert liveness_detector.timeout_seconds == 3.0
        assert liveness_detector.require_blink is True
        assert liveness_detector.enabled is True
        assert liveness_detector._state == LivenessState.WAITING

    def test_initialization_custom_params(self, mock_config):
        """Test LivenessDetector with custom parameters."""
        with patch("camlock.liveness.get_config", return_value=mock_config):
            detector = LivenessDetector(
                timeout_seconds=10.0,
                require_blink=False,
            )
            assert detector.timeout_seconds == 10.0
            assert detector.require_blink is False

    def test_reset(self, liveness_detector):
        """Test reset method."""
        liveness_detector._state = LivenessState.DETECTING
        liveness_detector._start_time = time.time()
        liveness_detector._blink_detector._blink_count = 3
        
        liveness_detector.reset()
        
        assert liveness_detector._state == LivenessState.WAITING
        assert liveness_detector._start_time is None
        assert liveness_detector._blink_detector._blink_count == 0

    def test_state_property(self, liveness_detector):
        """Test state property."""
        assert liveness_detector.state == LivenessState.WAITING
        liveness_detector._state = LivenessState.DETECTING
        assert liveness_detector.state == LivenessState.DETECTING

    def test_start(self, liveness_detector):
        """Test start method."""
        liveness_detector.start()
        
        assert liveness_detector._state == LivenessState.DETECTING
        assert liveness_detector._start_time is not None

    def test_process_frame_disabled(self, liveness_detector):
        """Test process_frame when disabled."""
        liveness_detector.enabled = False
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        result = liveness_detector.process_frame(frame)
        
        assert result.verified is True
        assert result.state == LivenessState.VERIFIED

    def test_process_frame_auto_starts(self, liveness_detector):
        """Test process_frame auto-starts if not started."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch.object(liveness_detector._blink_detector, "process_frame", return_value=(True, False)):
            result = liveness_detector.process_frame(frame)
        
        assert liveness_detector._start_time is not None

    def test_process_frame_timeout(self, liveness_detector):
        """Test process_frame timeout."""
        liveness_detector.start()
        liveness_detector._start_time = time.time() - 10  # Past timeout
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        result = liveness_detector.process_frame(frame)
        
        assert result.verified is False
        assert result.state == LivenessState.TIMEOUT

    def test_process_frame_no_face(self, liveness_detector):
        """Test process_frame when no face detected."""
        liveness_detector.start()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch.object(liveness_detector._blink_detector, "process_frame", return_value=(False, False)):
            result = liveness_detector.process_frame(frame)
        
        assert result.verified is False
        assert result.state == LivenessState.WAITING

    def test_process_frame_blink_detected(self, liveness_detector):
        """Test process_frame with blink detected."""
        liveness_detector.start()
        liveness_detector._blink_detector._blink_count = 1
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch.object(liveness_detector._blink_detector, "process_frame", return_value=(True, True)):
            result = liveness_detector.process_frame(frame)
        
        assert result.verified is True
        assert result.state == LivenessState.VERIFIED

    def test_process_frame_waiting_for_blink(self, liveness_detector):
        """Test process_frame waiting for blink."""
        liveness_detector.start()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch.object(liveness_detector._blink_detector, "process_frame", return_value=(True, False)):
            result = liveness_detector.process_frame(frame)
        
        assert result.verified is False
        assert result.state == LivenessState.DETECTING
        assert "blink" in result.message.lower()

    def test_process_frame_blink_not_required(self, liveness_detector):
        """Test process_frame when blink not required."""
        liveness_detector.require_blink = False
        liveness_detector.start()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch.object(liveness_detector._blink_detector, "process_frame", return_value=(True, False)):
            result = liveness_detector.process_frame(frame)
        
        assert result.verified is True
        assert result.state == LivenessState.VERIFIED

    def test_check_single_frame(self, liveness_detector):
        """Test check_single_frame method."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch.object(liveness_detector._blink_detector, "detect_eyes", return_value=(True, 2)):
            result = liveness_detector.check_single_frame(frame)
        
        assert result is True

    def test_check_single_frame_no_face(self, liveness_detector):
        """Test check_single_frame when no face."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch.object(liveness_detector._blink_detector, "detect_eyes", return_value=(False, 0)):
            result = liveness_detector.check_single_frame(frame)
        
        assert result is False
