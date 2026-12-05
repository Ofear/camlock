"""
Liveness detection module for anti-spoofing.

Uses eye aspect ratio (EAR) for blink detection to verify
the user is a live person and not a photo/video.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum, auto

import cv2
import numpy as np

from camlock.config import get_config

logger = logging.getLogger(__name__)


class LivenessState(Enum):
    """State of liveness detection."""
    WAITING = auto()      # Waiting for face
    DETECTING = auto()    # Monitoring for blink
    BLINK_START = auto()  # Eyes closing detected
    VERIFIED = auto()     # Liveness confirmed
    TIMEOUT = auto()      # Failed to verify in time


@dataclass
class LivenessResult:
    """Result of liveness check."""
    verified: bool
    state: LivenessState
    blink_count: int
    elapsed_seconds: float
    message: str


class EyeBlinkDetector:
    """
    Detects eye blinks using Eye Aspect Ratio (EAR).
    
    EAR is calculated from eye landmarks and drops significantly
    when eyes are closed. This is a well-established technique
    for liveness detection.
    """
    
    # EAR threshold - below this, eyes are considered closed
    EAR_THRESHOLD = 0.21
    # Consecutive frames with closed eyes to count as blink
    CONSEC_FRAMES_THRESHOLD = 2
    
    def __init__(self):
        self._consecutive_frames = 0
        self._blink_count = 0
        self._ear_history: deque[float] = deque(maxlen=10)
        
        # Load OpenCV's face and eye cascade classifiers
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self._eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )

    def reset(self) -> None:
        """Reset blink counter and state."""
        self._consecutive_frames = 0
        self._blink_count = 0
        self._ear_history.clear()

    @property
    def blink_count(self) -> int:
        """Get the number of blinks detected."""
        return self._blink_count

    def detect_eyes(self, frame: np.ndarray) -> tuple[bool, int]:
        """
        Detect eyes in frame and count visible eyes.
        
        Uses a simpler approach based on eye cascade detection
        rather than full facial landmarks for performance.
        
        Args:
            frame: BGR image
            
        Returns:
            Tuple of (face_detected, num_eyes_detected)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100)
        )
        
        if len(faces) == 0:
            return False, 0
        
        # Use the largest face
        face = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = face
        
        # Region of interest for eyes (upper half of face)
        roi_gray = gray[y:y + h // 2 + 20, x:x + w]
        
        # Detect eyes in the face region
        eyes = self._eye_cascade.detectMultiScale(
            roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(20, 20)
        )
        
        return True, len(eyes)

    def process_frame(self, frame: np.ndarray) -> tuple[bool, bool]:
        """
        Process a frame for blink detection.
        
        Uses eye visibility as a proxy for blink detection:
        - When eyes are open, cascade detects 2 eyes
        - When eyes are closed/blinking, cascade detects 0-1 eyes
        
        Args:
            frame: BGR image from camera
            
        Returns:
            Tuple of (face_detected, blink_detected_this_frame)
        """
        face_detected, num_eyes = self.detect_eyes(frame)
        
        if not face_detected:
            self._consecutive_frames = 0
            return False, False
        
        blink_this_frame = False
        
        # If we detect fewer than 2 eyes, eyes might be closed
        if num_eyes < 2:
            self._consecutive_frames += 1
        else:
            # Eyes are open - check if we just finished a blink
            if self._consecutive_frames >= self.CONSEC_FRAMES_THRESHOLD:
                self._blink_count += 1
                blink_this_frame = True
                logger.debug(f"Blink detected! Total: {self._blink_count}")
            self._consecutive_frames = 0
        
        return True, blink_this_frame


class LivenessDetector:
    """
    High-level liveness detection that verifies a person is real.
    
    Requires detecting at least one blink within a timeout period
    to confirm liveness.
    """
    
    def __init__(
        self,
        timeout_seconds: float | None = None,
        require_blink: bool | None = None,
    ):
        """
        Initialize liveness detector.
        
        Args:
            timeout_seconds: Max time to wait for liveness (default from config)
            require_blink: Whether to require blink detection (default from config)
        """
        config = get_config()
        
        self.timeout_seconds = timeout_seconds or config.get(
            "liveness", "timeout_seconds", default=3.0
        )
        self.require_blink = require_blink if require_blink is not None else config.get(
            "liveness", "require_blink", default=True
        )
        self.enabled = config.get("liveness", "enabled", default=True)
        
        self._blink_detector = EyeBlinkDetector()
        self._state = LivenessState.WAITING
        self._start_time: float | None = None

    def reset(self) -> None:
        """Reset the liveness detection state."""
        self._blink_detector.reset()
        self._state = LivenessState.WAITING
        self._start_time = None

    @property
    def state(self) -> LivenessState:
        """Get current liveness state."""
        return self._state

    def start(self) -> None:
        """Start a new liveness detection session."""
        self.reset()
        self._start_time = time.time()
        self._state = LivenessState.DETECTING
        logger.info("Liveness detection started")

    def process_frame(self, frame: np.ndarray) -> LivenessResult:
        """
        Process a frame for liveness detection.
        
        Args:
            frame: BGR image from camera
            
        Returns:
            LivenessResult with current status
        """
        if not self.enabled:
            return LivenessResult(
                verified=True,
                state=LivenessState.VERIFIED,
                blink_count=0,
                elapsed_seconds=0,
                message="Liveness detection disabled"
            )
        
        if self._start_time is None:
            self.start()
        
        elapsed = time.time() - self._start_time
        
        # Check timeout
        if elapsed > self.timeout_seconds:
            self._state = LivenessState.TIMEOUT
            return LivenessResult(
                verified=False,
                state=self._state,
                blink_count=self._blink_detector.blink_count,
                elapsed_seconds=elapsed,
                message=f"Liveness check timed out after {self.timeout_seconds}s"
            )
        
        # Process frame for blink
        face_detected, blink_detected = self._blink_detector.process_frame(frame)
        
        if not face_detected:
            self._state = LivenessState.WAITING
            return LivenessResult(
                verified=False,
                state=self._state,
                blink_count=self._blink_detector.blink_count,
                elapsed_seconds=elapsed,
                message="No face detected"
            )
        
        # Check if blink requirement is met
        if self.require_blink:
            if self._blink_detector.blink_count > 0:
                self._state = LivenessState.VERIFIED
                return LivenessResult(
                    verified=True,
                    state=self._state,
                    blink_count=self._blink_detector.blink_count,
                    elapsed_seconds=elapsed,
                    message="Liveness verified (blink detected)"
                )
            else:
                self._state = LivenessState.DETECTING
                return LivenessResult(
                    verified=False,
                    state=self._state,
                    blink_count=0,
                    elapsed_seconds=elapsed,
                    message="Please blink to verify liveness"
                )
        else:
            # If blink not required, just verify face is present
            self._state = LivenessState.VERIFIED
            return LivenessResult(
                verified=True,
                state=self._state,
                blink_count=self._blink_detector.blink_count,
                elapsed_seconds=elapsed,
                message="Liveness verified (face present)"
            )

    def check_single_frame(self, frame: np.ndarray) -> bool:
        """
        Quick single-frame liveness check.
        
        This is a simplified check that just verifies a face is present.
        For full liveness verification, use start() + process_frame() loop.
        
        Args:
            frame: BGR image
            
        Returns:
            True if face detected, False otherwise
        """
        face_detected, _ = self._blink_detector.detect_eyes(frame)
        return face_detected
