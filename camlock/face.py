"""
Face detection and recognition module using deepface.

Provides a simplified wrapper around deepface for:
- Face detection (presence check)
- Face embedding generation (enrollment)
- Face verification (identity matching)
"""

import logging
import pickle
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from deepface import DeepFace

from camlock.config import get_config

logger = logging.getLogger(__name__)


class FaceManager:
    """
    Manages face detection, enrollment, and verification using deepface.
    
    Uses ArcFace model by default for high accuracy face embeddings.
    """

    def __init__(
        self,
        model_name: str | None = None,
        detector_backend: str | None = None,
        distance_threshold: float | None = None,
    ):
        """
        Initialize the FaceManager.
        
        Args:
            model_name: Face recognition model (default from config: "ArcFace")
            detector_backend: Face detector (default from config: "opencv")
            distance_threshold: Max distance for verification (default from config: 0.6)
        """
        config = get_config()
        
        self.model_name = model_name or config.get("deepface", "model", default="ArcFace")
        self.detector_backend = detector_backend or config.get(
            "deepface", "detector", default="opencv"
        )
        self.distance_threshold = distance_threshold or config.get(
            "deepface", "distance_threshold", default=0.6
        )
        
        self._enrolled_embedding: np.ndarray | None = None
        self._embedding_file = config.face_data_file
        
        # Load existing enrollment if available
        self._load_enrollment()
        
        # Warm up the model on first use
        self._model_loaded = False

    def _load_enrollment(self) -> bool:
        """Load existing face enrollment from disk."""
        if self._embedding_file.exists():
            try:
                with open(self._embedding_file, "rb") as f:
                    data = pickle.load(f)
                self._enrolled_embedding = np.array(data["embedding"])
                logger.info("Loaded existing face enrollment")
                return True
            except Exception as e:
                logger.warning(f"Failed to load face enrollment: {e}")
        return False

    def _save_enrollment(self) -> None:
        """Save face enrollment to disk."""
        if self._enrolled_embedding is not None:
            # Ensure directory exists with proper permissions
            self._embedding_file.parent.mkdir(parents=True, exist_ok=True)
            
            data = {
                "embedding": self._enrolled_embedding.tolist(),
                "model": self.model_name,
                "detector": self.detector_backend,
            }
            with open(self._embedding_file, "wb") as f:
                pickle.dump(data, f)
            
            # Set restrictive permissions
            self._embedding_file.chmod(0o600)
            logger.info(f"Saved face enrollment to {self._embedding_file}")

    def _ensure_model_loaded(self) -> None:
        """Ensure the face recognition model is loaded (warm up)."""
        if not self._model_loaded:
            logger.info(f"Loading face recognition model: {self.model_name}")
            # Trigger model download/load by running a dummy operation
            try:
                # Create a small dummy image
                dummy = np.zeros((100, 100, 3), dtype=np.uint8)
                dummy[30:70, 30:70] = 128  # Gray square
                DeepFace.extract_faces(
                    dummy,
                    detector_backend=self.detector_backend,
                    enforce_detection=False,
                )
                self._model_loaded = True
                logger.info("Face recognition model loaded")
            except Exception as e:
                logger.warning(f"Model warm-up failed (will retry on use): {e}")

    @property
    def is_enrolled(self) -> bool:
        """Check if a face is enrolled."""
        return self._enrolled_embedding is not None

    def detect_face(self, frame: np.ndarray) -> bool:
        """
        Quick presence check - detect if any face is in the frame.
        
        This is used for the monitoring loop to detect when user leaves.
        Uses faster detection without recognition for performance.
        
        Args:
            frame: BGR image from camera (numpy array)
            
        Returns:
            True if at least one face is detected, False otherwise
        """
        try:
            faces = DeepFace.extract_faces(
                frame,
                detector_backend=self.detector_backend,
                enforce_detection=False,
                align=False,  # Skip alignment for speed
            )
            # extract_faces returns a list of dicts with 'face' and 'confidence'
            # Filter by confidence threshold
            detected = any(
                face.get("confidence", 0) > 0.5 
                for face in faces 
                if face.get("face") is not None
            )
            return detected
        except Exception as e:
            logger.debug(f"Face detection failed: {e}")
            return False

    def get_face_location(self, frame: np.ndarray) -> dict[str, Any] | None:
        """
        Get the location and details of detected face.
        
        Args:
            frame: BGR image from camera
            
        Returns:
            Dict with 'facial_area', 'confidence', etc. or None if no face
        """
        try:
            faces = DeepFace.extract_faces(
                frame,
                detector_backend=self.detector_backend,
                enforce_detection=False,
            )
            if faces and faces[0].get("confidence", 0) > 0.5:
                return faces[0]
        except Exception as e:
            logger.debug(f"Face location failed: {e}")
        return None

    def generate_embedding(self, frame: np.ndarray) -> np.ndarray | None:
        """
        Generate a face embedding from an image.
        
        Args:
            frame: BGR image containing a face
            
        Returns:
            Face embedding vector, or None if no face detected
        """
        self._ensure_model_loaded()
        
        try:
            result = DeepFace.represent(
                frame,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=True,
            )
            if result and len(result) > 0:
                return np.array(result[0]["embedding"])
        except Exception as e:
            logger.debug(f"Embedding generation failed: {e}")
        return None

    def enroll(self, frames: list[np.ndarray]) -> bool:
        """
        Enroll a face using multiple frames for better accuracy.
        
        Takes multiple frames and averages the embeddings for a more
        robust face template.
        
        Args:
            frames: List of BGR images containing the user's face
            
        Returns:
            True if enrollment succeeded, False otherwise
        """
        if not frames:
            logger.error("No frames provided for enrollment")
            return False
        
        self._ensure_model_loaded()
        
        embeddings = []
        for i, frame in enumerate(frames):
            try:
                embedding = self.generate_embedding(frame)
                if embedding is not None:
                    embeddings.append(embedding)
                    logger.debug(f"Captured embedding {len(embeddings)}/{len(frames)}")
            except Exception as e:
                logger.warning(f"Failed to generate embedding for frame {i}: {e}")
        
        if len(embeddings) < 1:
            logger.error("Could not generate any face embeddings")
            return False
        
        if len(embeddings) < len(frames) // 2:
            logger.warning(
                f"Only {len(embeddings)}/{len(frames)} frames had detectable faces"
            )
        
        # Average the embeddings for a more robust template
        self._enrolled_embedding = np.mean(embeddings, axis=0)
        self._save_enrollment()
        
        logger.info(f"Successfully enrolled face using {len(embeddings)} frames")
        return True

    def enroll_single(self, frame: np.ndarray) -> bool:
        """
        Enroll a face using a single frame.
        
        Args:
            frame: BGR image containing the user's face
            
        Returns:
            True if enrollment succeeded, False otherwise
        """
        return self.enroll([frame])

    def verify(self, frame: np.ndarray) -> tuple[bool, float | None]:
        """
        Verify if the face in the frame matches the enrolled face.
        
        Args:
            frame: BGR image from camera
            
        Returns:
            Tuple of (verified: bool, distance: float or None)
            - verified: True if face matches enrolled user within threshold
            - distance: The distance metric (lower = more similar), or None on error
        """
        if not self.is_enrolled:
            logger.warning("Cannot verify: no face enrolled")
            return False, None
        
        self._ensure_model_loaded()
        
        try:
            # Generate embedding for the current frame
            current_embedding = self.generate_embedding(frame)
            if current_embedding is None:
                return False, None
            
            # Calculate distance between embeddings
            # Using cosine distance for ArcFace (most appropriate)
            distance = self._cosine_distance(
                self._enrolled_embedding, current_embedding
            )
            
            verified = distance <= self.distance_threshold
            logger.debug(f"Verification: distance={distance:.4f}, verified={verified}")
            
            return verified, distance
            
        except Exception as e:
            logger.debug(f"Verification failed: {e}")
            return False, None

    def verify_with_detection(self, frame: np.ndarray) -> tuple[bool, float | None, bool]:
        """
        Detect face and verify identity in one call.
        
        Args:
            frame: BGR image from camera
            
        Returns:
            Tuple of (verified, distance, face_detected)
        """
        face_detected = self.detect_face(frame)
        if not face_detected:
            return False, None, False
        
        verified, distance = self.verify(frame)
        return verified, distance, True

    @staticmethod
    def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine distance between two vectors."""
        a_norm = a / np.linalg.norm(a)
        b_norm = b / np.linalg.norm(b)
        return 1 - np.dot(a_norm, b_norm)

    def clear_enrollment(self) -> None:
        """Clear the current face enrollment."""
        self._enrolled_embedding = None
        if self._embedding_file.exists():
            self._embedding_file.unlink()
            logger.info("Cleared face enrollment")


class CameraCapture:
    """
    OpenCV camera capture wrapper with resource management.
    """

    def __init__(
        self,
        device_index: int | None = None,
        width: int | None = None,
        height: int | None = None,
    ):
        """
        Initialize camera capture.
        
        Args:
            device_index: Camera device index (default from config: 0)
            width: Frame width (default from config: 640)
            height: Frame height (default from config: 480)
        """
        config = get_config()
        
        self.device_index = device_index if device_index is not None else config.get(
            "camera", "device_index", default=0
        )
        self.width = width or config.get("camera", "width", default=640)
        self.height = height or config.get("camera", "height", default=480)
        
        self._cap: cv2.VideoCapture | None = None
        self._is_open = False

    def open(self) -> bool:
        """Open the camera for capture."""
        if self._is_open:
            return True
        
        try:
            self._cap = cv2.VideoCapture(self.device_index)
            if not self._cap.isOpened():
                logger.error(f"Cannot open camera {self.device_index}")
                return False
            
            # Set resolution
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            
            # Read a test frame
            ret, _ = self._cap.read()
            if not ret:
                logger.error("Camera opened but cannot read frames")
                self._cap.release()
                return False
            
            self._is_open = True
            logger.info(f"Camera {self.device_index} opened ({self.width}x{self.height})")
            return True
            
        except Exception as e:
            logger.error(f"Failed to open camera: {e}")
            return False

    def read(self) -> np.ndarray | None:
        """
        Read a frame from the camera.
        
        Returns:
            BGR image as numpy array, or None on failure
        """
        if not self._is_open or self._cap is None:
            if not self.open():
                return None
        
        try:
            ret, frame = self._cap.read()
            if ret:
                return frame
            else:
                logger.warning("Failed to read frame from camera")
                return None
        except Exception as e:
            logger.error(f"Camera read error: {e}")
            return None

    def close(self) -> None:
        """Release the camera."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._is_open = False
        logger.debug("Camera released")

    @property
    def is_open(self) -> bool:
        """Check if camera is open."""
        return self._is_open

    def __enter__(self) -> "CameraCapture":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()
