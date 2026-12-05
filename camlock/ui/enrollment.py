"""
Face enrollment wizard for CamLock.

Guides the user through capturing their face for recognition.
"""

import logging
import time
from typing import List

import cv2
import numpy as np
from PyQt6.QtCore import QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QMessageBox,
)

from camlock.face import CameraCapture, FaceManager

logger = logging.getLogger(__name__)


class EnrollmentWizard(QDialog):
    """
    Face enrollment wizard dialog.
    
    Captures multiple frames of the user's face for enrollment.
    """
    
    enrollment_complete = pyqtSignal(bool)
    
    # Number of frames to capture
    FRAMES_TO_CAPTURE = 10
    # Delay between captures (ms)
    CAPTURE_DELAY_MS = 500

    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.setWindowTitle("CamLock - Face Enrollment")
        self.setMinimumSize(640, 520)
        
        self._camera: CameraCapture | None = None
        self._face_manager: FaceManager | None = None
        self._captured_frames: List[np.ndarray] = []
        self._is_capturing = False
        self._preview_timer: QTimer | None = None
        
        self._setup_ui()

    def _setup_ui(self) -> None:
        """Set up the wizard UI."""
        layout = QVBoxLayout(self)
        
        # Title
        title = QLabel("Face Enrollment")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        
        # Instructions
        self._instructions = QLabel(
            "Position your face in the center of the frame.\n"
            "Click 'Start Capture' when ready."
        )
        self._instructions.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._instructions.setWordWrap(True)
        layout.addWidget(self._instructions)
        
        # Camera preview
        self._preview_label = QLabel()
        self._preview_label.setMinimumSize(640, 480)
        self._preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_label.setStyleSheet(
            "background-color: #333; border: 2px solid #555; border-radius: 8px;"
        )
        layout.addWidget(self._preview_label)
        
        # Progress bar
        self._progress = QProgressBar()
        self._progress.setRange(0, self.FRAMES_TO_CAPTURE)
        self._progress.setValue(0)
        self._progress.setTextVisible(True)
        self._progress.setFormat("Captured: %v / %m frames")
        layout.addWidget(self._progress)
        
        # Face detection indicator
        self._face_indicator = QLabel("Face: Not detected")
        self._face_indicator.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._face_indicator)
        
        # Buttons
        button_layout = QHBoxLayout()
        
        self._start_button = QPushButton("Start Capture")
        self._start_button.clicked.connect(self._on_start_capture)
        button_layout.addWidget(self._start_button)
        
        self._cancel_button = QPushButton("Cancel")
        self._cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(self._cancel_button)
        
        layout.addLayout(button_layout)

    def showEvent(self, event) -> None:
        """Handle dialog show event."""
        super().showEvent(event)
        self._start_preview()

    def closeEvent(self, event) -> None:
        """Handle dialog close event."""
        self._stop_preview()
        super().closeEvent(event)

    def _start_preview(self) -> None:
        """Start camera preview."""
        try:
            self._camera = CameraCapture()
            if not self._camera.open():
                QMessageBox.critical(
                    self,
                    "Camera Error",
                    "Could not open camera. Please check your camera connection."
                )
                return
            
            self._face_manager = FaceManager()
            
            # Start preview timer
            self._preview_timer = QTimer(self)
            self._preview_timer.timeout.connect(self._update_preview)
            self._preview_timer.start(33)  # ~30 FPS
            
            logger.info("Camera preview started")
            
        except Exception as e:
            logger.error(f"Failed to start preview: {e}")
            QMessageBox.critical(
                self,
                "Error",
                f"Failed to start camera: {e}"
            )

    def _stop_preview(self) -> None:
        """Stop camera preview."""
        if self._preview_timer:
            self._preview_timer.stop()
            self._preview_timer = None
        
        if self._camera:
            self._camera.close()
            self._camera = None
        
        logger.info("Camera preview stopped")

    def _update_preview(self) -> None:
        """Update the camera preview."""
        if not self._camera:
            return
        
        frame = self._camera.read()
        if frame is None:
            return
        
        # Flip horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Detect face and draw rectangle
        face_detected = False
        if self._face_manager:
            face_info = self._face_manager.get_face_location(frame)
            if face_info and "facial_area" in face_info:
                face_detected = True
                area = face_info["facial_area"]
                x, y, w, h = area["x"], area["y"], area["w"], area["h"]
                # Draw rectangle around face
                color = (0, 255, 0) if not self._is_capturing else (0, 165, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        
        # Update face indicator
        if face_detected:
            self._face_indicator.setText("Face: ✓ Detected")
            self._face_indicator.setStyleSheet("color: green; font-weight: bold;")
        else:
            self._face_indicator.setText("Face: Not detected")
            self._face_indicator.setStyleSheet("color: red;")
        
        # If capturing and face detected, capture frame
        if self._is_capturing and face_detected:
            self._capture_frame(frame)
        
        # Convert to QImage and display
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        
        # Scale to fit label
        scaled = pixmap.scaled(
            self._preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self._preview_label.setPixmap(scaled)

    def _on_start_capture(self) -> None:
        """Handle start capture button click."""
        if self._is_capturing:
            # Already capturing, abort
            self._is_capturing = False
            self._start_button.setText("Start Capture")
            self._instructions.setText(
                "Capture cancelled.\n"
                "Click 'Start Capture' to try again."
            )
            self._captured_frames.clear()
            self._progress.setValue(0)
            return
        
        # Start capturing
        self._is_capturing = True
        self._captured_frames.clear()
        self._progress.setValue(0)
        self._start_button.setText("Cancel Capture")
        self._instructions.setText(
            "Capturing... Please keep your face in frame.\n"
            "Try moving your head slightly for better results."
        )
        self._last_capture_time = 0

    def _capture_frame(self, frame: np.ndarray) -> None:
        """Capture a frame for enrollment."""
        # Rate limit captures
        now = time.time() * 1000
        if hasattr(self, '_last_capture_time'):
            if now - self._last_capture_time < self.CAPTURE_DELAY_MS:
                return
        self._last_capture_time = now
        
        # Store frame (flip back to normal orientation for storage)
        stored_frame = cv2.flip(frame, 1)
        self._captured_frames.append(stored_frame)
        self._progress.setValue(len(self._captured_frames))
        
        logger.debug(f"Captured frame {len(self._captured_frames)}/{self.FRAMES_TO_CAPTURE}")
        
        # Check if we have enough frames
        if len(self._captured_frames) >= self.FRAMES_TO_CAPTURE:
            self._finish_capture()

    def _finish_capture(self) -> None:
        """Finish the capture process and enroll."""
        self._is_capturing = False
        self._start_button.setEnabled(False)
        self._instructions.setText("Processing... Please wait.")
        
        # Process enrollment
        if self._face_manager:
            success = self._face_manager.enroll(self._captured_frames)
            
            if success:
                self._instructions.setText(
                    "✓ Face enrolled successfully!\n"
                    "You can now close this window."
                )
                self._instructions.setStyleSheet("color: green; font-weight: bold;")
                self._start_button.setText("Done")
                self._start_button.setEnabled(True)
                self._start_button.clicked.disconnect()
                self._start_button.clicked.connect(self.accept)
                self.enrollment_complete.emit(True)
                
                QMessageBox.information(
                    self,
                    "Enrollment Complete",
                    "Your face has been enrolled successfully!\n\n"
                    "CamLock will now recognize you automatically."
                )
            else:
                self._instructions.setText(
                    "✗ Enrollment failed.\n"
                    "Please try again with better lighting."
                )
                self._instructions.setStyleSheet("color: red;")
                self._start_button.setText("Try Again")
                self._start_button.setEnabled(True)
                self._captured_frames.clear()
                self._progress.setValue(0)
                self.enrollment_complete.emit(False)
                
                QMessageBox.warning(
                    self,
                    "Enrollment Failed",
                    "Could not enroll your face.\n\n"
                    "Please ensure:\n"
                    "- Good lighting on your face\n"
                    "- Face is clearly visible\n"
                    "- Camera lens is clean"
                )
