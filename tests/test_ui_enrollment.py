"""Tests for the enrollment UI module."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest


class TestEnrollmentWizard:
    """Tests for EnrollmentWizard class."""

    @pytest.fixture
    def mock_qt(self):
        """Mock Qt components."""
        with patch("camlock.ui.enrollment.QDialog.__init__", return_value=None):
            with patch("camlock.ui.enrollment.QVBoxLayout"):
                with patch("camlock.ui.enrollment.QHBoxLayout"):
                    with patch("camlock.ui.enrollment.QLabel") as mock_label:
                        with patch("camlock.ui.enrollment.QPushButton") as mock_btn:
                            with patch("camlock.ui.enrollment.QProgressBar") as mock_progress:
                                with patch("camlock.ui.enrollment.QTimer") as mock_timer:
                                    with patch("camlock.ui.enrollment.QMessageBox"):
                                        mock_label_instance = MagicMock()
                                        mock_label.return_value = mock_label_instance
                                        
                                        mock_btn_instance = MagicMock()
                                        mock_btn.return_value = mock_btn_instance
                                        
                                        mock_progress_instance = MagicMock()
                                        mock_progress.return_value = mock_progress_instance
                                        
                                        mock_timer_instance = MagicMock()
                                        mock_timer.return_value = mock_timer_instance
                                        
                                        yield {
                                            "label": mock_label_instance,
                                            "btn": mock_btn_instance,
                                            "progress": mock_progress_instance,
                                            "timer": mock_timer_instance,
                                        }

    @pytest.fixture
    def enrollment_wizard(self, mock_qt):
        """Create EnrollmentWizard instance."""
        from camlock.ui.enrollment import EnrollmentWizard
        
        wizard = EnrollmentWizard.__new__(EnrollmentWizard)
        wizard._camera = None
        wizard._face_manager = None
        wizard._captured_frames = []
        wizard._is_capturing = False
        wizard._preview_timer = None
        wizard._preview_label = mock_qt["label"]
        wizard._progress = mock_qt["progress"]
        wizard._start_button = mock_qt["btn"]
        wizard._instructions = mock_qt["label"]
        wizard._face_indicator = mock_qt["label"]
        wizard.enrollment_complete = MagicMock()
        
        return wizard

    def test_initialization(self, enrollment_wizard):
        """Test EnrollmentWizard initialization."""
        assert enrollment_wizard._camera is None
        assert enrollment_wizard._face_manager is None
        assert enrollment_wizard._captured_frames == []
        assert enrollment_wizard._is_capturing is False

    def test_start_preview_success(self, enrollment_wizard, mock_qt):
        """Test _start_preview success."""
        with patch("camlock.ui.enrollment.CameraCapture") as mock_cam:
            with patch("camlock.ui.enrollment.FaceManager") as mock_fm:
                with patch("camlock.ui.enrollment.QTimer") as mock_timer:
                    mock_cam_instance = MagicMock()
                    mock_cam_instance.open.return_value = True
                    mock_cam.return_value = mock_cam_instance
                    
                    mock_timer_instance = MagicMock()
                    mock_timer.return_value = mock_timer_instance
                    
                    enrollment_wizard._start_preview()
                    
                    assert enrollment_wizard._camera is not None
                    assert enrollment_wizard._face_manager is not None

    def test_start_preview_camera_fail(self, enrollment_wizard, mock_qt):
        """Test _start_preview when camera fails."""
        with patch("camlock.ui.enrollment.CameraCapture") as mock_cam:
            with patch("camlock.ui.enrollment.QMessageBox") as mock_msg:
                mock_cam_instance = MagicMock()
                mock_cam_instance.open.return_value = False
                mock_cam.return_value = mock_cam_instance
                
                enrollment_wizard._start_preview()
                
                mock_msg.critical.assert_called_once()

    def test_stop_preview(self, enrollment_wizard, mock_qt):
        """Test _stop_preview method."""
        mock_camera = MagicMock()
        mock_timer = MagicMock()
        
        enrollment_wizard._camera = mock_camera
        enrollment_wizard._preview_timer = mock_timer
        
        enrollment_wizard._stop_preview()
        
        mock_timer.stop.assert_called_once()
        mock_camera.close.assert_called_once()
        assert enrollment_wizard._camera is None
        assert enrollment_wizard._preview_timer is None

    def test_update_preview_no_camera(self, enrollment_wizard):
        """Test _update_preview without camera."""
        enrollment_wizard._camera = None
        enrollment_wizard._update_preview()
        # Should not crash

    def test_update_preview_no_frame(self, enrollment_wizard):
        """Test _update_preview when camera returns None."""
        mock_camera = MagicMock()
        mock_camera.read.return_value = None
        enrollment_wizard._camera = mock_camera
        
        enrollment_wizard._update_preview()
        # Should not crash

    def test_update_preview_with_frame(self, enrollment_wizard, mock_qt):
        """Test _update_preview with valid frame."""
        mock_camera = MagicMock()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_camera.read.return_value = frame
        enrollment_wizard._camera = mock_camera
        
        mock_fm = MagicMock()
        mock_fm.get_face_location.return_value = None
        enrollment_wizard._face_manager = mock_fm
        
        with patch("camlock.ui.enrollment.cv2.flip", return_value=frame):
            with patch("camlock.ui.enrollment.cv2.cvtColor", return_value=frame):
                with patch("camlock.ui.enrollment.QImage"):
                    with patch("camlock.ui.enrollment.QPixmap"):
                        enrollment_wizard._update_preview()

    def test_on_start_capture_begin(self, enrollment_wizard, mock_qt):
        """Test _on_start_capture when starting capture."""
        enrollment_wizard._is_capturing = False
        
        enrollment_wizard._on_start_capture()
        
        assert enrollment_wizard._is_capturing is True
        assert len(enrollment_wizard._captured_frames) == 0

    def test_on_start_capture_abort(self, enrollment_wizard, mock_qt):
        """Test _on_start_capture when aborting capture."""
        enrollment_wizard._is_capturing = True
        enrollment_wizard._captured_frames = [np.zeros((480, 640, 3))]
        
        enrollment_wizard._on_start_capture()
        
        assert enrollment_wizard._is_capturing is False
        assert len(enrollment_wizard._captured_frames) == 0

    def test_capture_frame_rate_limit(self, enrollment_wizard):
        """Test _capture_frame respects rate limit."""
        import time
        
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        enrollment_wizard._last_capture_time = time.time() * 1000  # Just now
        
        with patch("camlock.ui.enrollment.cv2.flip", return_value=frame):
            enrollment_wizard._capture_frame(frame)
        
        # Should not capture due to rate limit
        assert len(enrollment_wizard._captured_frames) == 0

    def test_capture_frame_success(self, enrollment_wizard, mock_qt):
        """Test _capture_frame stores frame."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        enrollment_wizard._last_capture_time = 0  # Long ago
        
        with patch("camlock.ui.enrollment.cv2.flip", return_value=frame):
            enrollment_wizard._capture_frame(frame)
        
        assert len(enrollment_wizard._captured_frames) == 1

    def test_capture_frame_finishes_capture(self, enrollment_wizard, mock_qt):
        """Test _capture_frame finishes when enough frames."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        enrollment_wizard._last_capture_time = 0
        enrollment_wizard._captured_frames = [frame] * 9  # One less than needed
        
        with patch("camlock.ui.enrollment.cv2.flip", return_value=frame):
            with patch.object(enrollment_wizard, "_finish_capture") as mock_finish:
                enrollment_wizard._capture_frame(frame)
                mock_finish.assert_called_once()

    def test_finish_capture_success(self, enrollment_wizard, mock_qt):
        """Test _finish_capture with successful enrollment."""
        mock_fm = MagicMock()
        mock_fm.enroll.return_value = True
        enrollment_wizard._face_manager = mock_fm
        enrollment_wizard._captured_frames = [np.zeros((480, 640, 3))] * 10
        
        with patch("camlock.ui.enrollment.QMessageBox"):
            enrollment_wizard._finish_capture()
        
        mock_fm.enroll.assert_called_once()
        enrollment_wizard.enrollment_complete.emit.assert_called_with(True)

    def test_finish_capture_failure(self, enrollment_wizard, mock_qt):
        """Test _finish_capture with failed enrollment."""
        mock_fm = MagicMock()
        mock_fm.enroll.return_value = False
        enrollment_wizard._face_manager = mock_fm
        enrollment_wizard._captured_frames = [np.zeros((480, 640, 3))] * 10
        
        with patch("camlock.ui.enrollment.QMessageBox"):
            enrollment_wizard._finish_capture()
        
        enrollment_wizard.enrollment_complete.emit.assert_called_with(False)

    def test_show_event(self, enrollment_wizard):
        """Test showEvent starts preview."""
        mock_event = MagicMock()
        
        with patch.object(enrollment_wizard, "_start_preview") as mock_start:
            with patch("camlock.ui.enrollment.QDialog.showEvent"):
                enrollment_wizard.showEvent(mock_event)
                mock_start.assert_called_once()

    def test_close_event(self, enrollment_wizard):
        """Test closeEvent stops preview."""
        mock_event = MagicMock()
        
        with patch.object(enrollment_wizard, "_stop_preview") as mock_stop:
            with patch("camlock.ui.enrollment.QDialog.closeEvent"):
                enrollment_wizard.closeEvent(mock_event)
                mock_stop.assert_called_once()
