"""Tests for the face module."""

import pickle
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

from camlock.face import CameraCapture, FaceManager


class TestFaceManager:
    """Tests for FaceManager class."""

    @pytest.fixture
    def temp_data_dir(self):
        """Create a temporary data directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    @pytest.fixture
    def mock_config(self, temp_data_dir):
        """Create a mock config."""
        config = MagicMock()
        config.get.side_effect = lambda *args, default=None: {
            ("deepface", "model"): "ArcFace",
            ("deepface", "detector"): "opencv",
            ("deepface", "distance_threshold"): 0.6,
        }.get(args, default)
        config.face_data_file = temp_data_dir / "face_data.pkl"
        return config

    @pytest.fixture
    def face_manager(self, mock_config):
        """Create a FaceManager with mocked config."""
        with patch("camlock.face.get_config", return_value=mock_config):
            yield FaceManager()

    def test_initialization(self, face_manager):
        """Test FaceManager initialization."""
        assert face_manager.model_name == "ArcFace"
        assert face_manager.detector_backend == "opencv"
        assert face_manager.distance_threshold == 0.6
        assert not face_manager.is_enrolled

    def test_initialization_with_custom_params(self, mock_config):
        """Test FaceManager initialization with custom parameters."""
        with patch("camlock.face.get_config", return_value=mock_config):
            fm = FaceManager(
                model_name="Facenet",
                detector_backend="retinaface",
                distance_threshold=0.5
            )
            assert fm.model_name == "Facenet"
            assert fm.detector_backend == "retinaface"
            assert fm.distance_threshold == 0.5

    def test_cosine_distance(self, face_manager):
        """Test cosine distance calculation."""
        # Same vector should have distance 0
        vec = np.array([1.0, 0.0, 0.0])
        assert face_manager._cosine_distance(vec, vec) == pytest.approx(0.0)
        
        # Orthogonal vectors should have distance 1
        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([0.0, 1.0, 0.0])
        assert face_manager._cosine_distance(vec1, vec2) == pytest.approx(1.0)
        
        # Opposite vectors should have distance 2
        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([-1.0, 0.0, 0.0])
        assert face_manager._cosine_distance(vec1, vec2) == pytest.approx(2.0)

    def test_detect_face_with_deepface(self, face_manager):
        """Test face detection calls DeepFace."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch("camlock.face.DeepFace.extract_faces") as mock_extract:
            mock_extract.return_value = [{"face": np.zeros((100, 100, 3)), "confidence": 0.9}]
            result = face_manager.detect_face(frame)
            assert result is True
            mock_extract.assert_called_once()

    def test_detect_face_no_face(self, face_manager):
        """Test face detection returns False when no face."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch("camlock.face.DeepFace.extract_faces") as mock_extract:
            mock_extract.return_value = []
            result = face_manager.detect_face(frame)
            assert result is False

    def test_detect_face_low_confidence(self, face_manager):
        """Test face detection returns False for low confidence."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch("camlock.face.DeepFace.extract_faces") as mock_extract:
            mock_extract.return_value = [{"face": np.zeros((100, 100, 3)), "confidence": 0.3}]
            result = face_manager.detect_face(frame)
            assert result is False

    def test_detect_face_exception(self, face_manager):
        """Test face detection handles exceptions."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch("camlock.face.DeepFace.extract_faces") as mock_extract:
            mock_extract.side_effect = Exception("Test error")
            result = face_manager.detect_face(frame)
            assert result is False

    def test_get_face_location(self, face_manager):
        """Test getting face location."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch("camlock.face.DeepFace.extract_faces") as mock_extract:
            mock_extract.return_value = [{
                "face": np.zeros((100, 100, 3)),
                "confidence": 0.9,
                "facial_area": {"x": 10, "y": 20, "w": 100, "h": 100}
            }]
            result = face_manager.get_face_location(frame)
            assert result is not None
            assert "facial_area" in result

    def test_get_face_location_no_face(self, face_manager):
        """Test get_face_location returns None when no face."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch("camlock.face.DeepFace.extract_faces") as mock_extract:
            mock_extract.return_value = []
            result = face_manager.get_face_location(frame)
            assert result is None

    def test_get_face_location_exception(self, face_manager):
        """Test get_face_location handles exceptions."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch("camlock.face.DeepFace.extract_faces") as mock_extract:
            mock_extract.side_effect = Exception("Test error")
            result = face_manager.get_face_location(frame)
            assert result is None

    def test_generate_embedding(self, face_manager):
        """Test embedding generation."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch("camlock.face.DeepFace.represent") as mock_represent:
            mock_represent.return_value = [{"embedding": [1.0] * 512}]
            result = face_manager.generate_embedding(frame)
            assert result is not None
            assert len(result) == 512

    def test_generate_embedding_no_face(self, face_manager):
        """Test embedding generation returns None when no face."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch("camlock.face.DeepFace.represent") as mock_represent:
            mock_represent.return_value = []
            result = face_manager.generate_embedding(frame)
            assert result is None

    def test_generate_embedding_exception(self, face_manager):
        """Test embedding generation handles exceptions."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch("camlock.face.DeepFace.represent") as mock_represent:
            mock_represent.side_effect = Exception("Test error")
            result = face_manager.generate_embedding(frame)
            assert result is None

    def test_verify_not_enrolled(self, face_manager):
        """Test verify returns False when not enrolled."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        verified, distance = face_manager.verify(frame)
        
        assert verified is False
        assert distance is None

    def test_verify_enrolled(self, face_manager):
        """Test verify with enrolled face."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face_manager._enrolled_embedding = np.array([1.0] * 512)
        
        with patch.object(face_manager, "generate_embedding") as mock_gen:
            mock_gen.return_value = np.array([1.0] * 512)  # Same embedding
            verified, distance = face_manager.verify(frame)
            assert verified is True
            assert distance == pytest.approx(0.0)

    def test_verify_no_embedding_generated(self, face_manager):
        """Test verify when embedding generation fails."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face_manager._enrolled_embedding = np.array([1.0] * 512)
        
        with patch.object(face_manager, "generate_embedding") as mock_gen:
            mock_gen.return_value = None
            verified, distance = face_manager.verify(frame)
            assert verified is False
            assert distance is None

    def test_verify_exception(self, face_manager):
        """Test verify handles exceptions."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face_manager._enrolled_embedding = np.array([1.0] * 512)
        
        with patch.object(face_manager, "generate_embedding") as mock_gen:
            mock_gen.side_effect = Exception("Test error")
            verified, distance = face_manager.verify(frame)
            assert verified is False
            assert distance is None

    def test_verify_with_detection(self, face_manager):
        """Test verify_with_detection method."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch.object(face_manager, "detect_face", return_value=False):
            verified, distance, face_detected = face_manager.verify_with_detection(frame)
            assert verified is False
            assert distance is None
            assert face_detected is False

    def test_verify_with_detection_face_found(self, face_manager):
        """Test verify_with_detection when face is detected."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face_manager._enrolled_embedding = np.array([1.0] * 512)
        
        with patch.object(face_manager, "detect_face", return_value=True):
            with patch.object(face_manager, "verify", return_value=(True, 0.1)):
                verified, distance, face_detected = face_manager.verify_with_detection(frame)
                assert verified is True
                assert distance == 0.1
                assert face_detected is True

    def test_enroll_empty_frames(self, face_manager):
        """Test enrollment with empty frame list."""
        result = face_manager.enroll([])
        assert result is False

    def test_enroll_success(self, face_manager):
        """Test successful enrollment."""
        frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(5)]
        
        with patch.object(face_manager, "generate_embedding") as mock_gen:
            mock_gen.return_value = np.array([1.0] * 512)
            result = face_manager.enroll(frames)
            assert result is True
            assert face_manager.is_enrolled

    def test_enroll_no_embeddings_generated(self, face_manager):
        """Test enrollment fails when no embeddings generated."""
        frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(5)]
        
        with patch.object(face_manager, "generate_embedding") as mock_gen:
            mock_gen.return_value = None
            result = face_manager.enroll(frames)
            assert result is False

    def test_enroll_partial_success(self, face_manager):
        """Test enrollment with some frames failing."""
        frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(10)]
        
        with patch.object(face_manager, "generate_embedding") as mock_gen:
            # Only half succeed
            mock_gen.side_effect = [np.array([1.0] * 512) if i < 5 else None for i in range(10)]
            result = face_manager.enroll(frames)
            assert result is True  # Still succeeds if >= half work

    def test_enroll_single(self, face_manager):
        """Test single frame enrollment."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        with patch.object(face_manager, "enroll") as mock_enroll:
            mock_enroll.return_value = True
            result = face_manager.enroll_single(frame)
            mock_enroll.assert_called_once_with([frame])

    def test_clear_enrollment(self, face_manager, mock_config):
        """Test clearing enrollment."""
        # Set up fake enrollment
        face_manager._enrolled_embedding = np.array([1.0, 2.0, 3.0])
        
        # Create the file
        mock_config.face_data_file.parent.mkdir(parents=True, exist_ok=True)
        mock_config.face_data_file.touch()
        
        face_manager.clear_enrollment()
        
        assert face_manager._enrolled_embedding is None
        assert not mock_config.face_data_file.exists()

    def test_clear_enrollment_no_file(self, face_manager):
        """Test clearing enrollment when no file exists."""
        face_manager._enrolled_embedding = np.array([1.0, 2.0, 3.0])
        face_manager.clear_enrollment()
        assert face_manager._enrolled_embedding is None

    def test_load_enrollment(self, face_manager, mock_config):
        """Test loading existing enrollment."""
        # Save embedding to file
        mock_config.face_data_file.parent.mkdir(parents=True, exist_ok=True)
        data = {"embedding": [1.0] * 512, "model": "ArcFace", "detector": "opencv"}
        with open(mock_config.face_data_file, "wb") as f:
            pickle.dump(data, f)
        
        result = face_manager._load_enrollment()
        assert result is True
        assert face_manager.is_enrolled

    def test_load_enrollment_corrupt_file(self, face_manager, mock_config):
        """Test loading corrupt enrollment file."""
        mock_config.face_data_file.parent.mkdir(parents=True, exist_ok=True)
        with open(mock_config.face_data_file, "wb") as f:
            f.write(b"corrupt data")
        
        result = face_manager._load_enrollment()
        assert result is False

    def test_save_enrollment(self, face_manager, mock_config):
        """Test saving enrollment."""
        face_manager._enrolled_embedding = np.array([1.0] * 512)
        face_manager._save_enrollment()
        
        assert mock_config.face_data_file.exists()
        # Check permissions
        mode = mock_config.face_data_file.stat().st_mode & 0o777
        assert mode == 0o600

    def test_ensure_model_loaded(self, face_manager):
        """Test model warm-up."""
        with patch("camlock.face.DeepFace.extract_faces") as mock_extract:
            mock_extract.return_value = []
            face_manager._ensure_model_loaded()
            assert face_manager._model_loaded is True

    def test_ensure_model_loaded_failure(self, face_manager):
        """Test model warm-up handles failure."""
        with patch("camlock.face.DeepFace.extract_faces") as mock_extract:
            mock_extract.side_effect = Exception("Model load error")
            face_manager._ensure_model_loaded()
            # Should not crash, just log warning


class TestCameraCapture:
    """Tests for CameraCapture class."""

    @pytest.fixture
    def mock_config(self):
        """Create a mock config."""
        config = MagicMock()
        config.get.side_effect = lambda *args, default=None: {
            ("camera", "device_index"): 0,
            ("camera", "width"): 640,
            ("camera", "height"): 480,
        }.get(args, default)
        return config

    def test_initialization(self, mock_config):
        """Test CameraCapture initialization."""
        with patch("camlock.face.get_config", return_value=mock_config):
            camera = CameraCapture()
            
            assert camera.device_index == 0
            assert camera.width == 640
            assert camera.height == 480
            assert not camera.is_open

    def test_initialization_custom_params(self, mock_config):
        """Test CameraCapture with custom parameters."""
        with patch("camlock.face.get_config", return_value=mock_config):
            camera = CameraCapture(device_index=1, width=1280, height=720)
            
            assert camera.device_index == 1
            assert camera.width == 1280
            assert camera.height == 720

    def test_open_success(self, mock_config):
        """Test successful camera open."""
        with patch("camlock.face.get_config", return_value=mock_config):
            with patch("cv2.VideoCapture") as mock_cap:
                mock_instance = MagicMock()
                mock_instance.isOpened.return_value = True
                mock_instance.read.return_value = (True, np.zeros((480, 640, 3)))
                mock_cap.return_value = mock_instance
                
                camera = CameraCapture()
                result = camera.open()
                
                assert result is True
                assert camera.is_open

    def test_open_already_open(self, mock_config):
        """Test open when already open."""
        with patch("camlock.face.get_config", return_value=mock_config):
            camera = CameraCapture()
            camera._is_open = True
            
            result = camera.open()
            assert result is True

    def test_open_failure(self, mock_config):
        """Test camera open failure."""
        with patch("camlock.face.get_config", return_value=mock_config):
            with patch("cv2.VideoCapture") as mock_cap:
                mock_instance = MagicMock()
                mock_instance.isOpened.return_value = False
                mock_cap.return_value = mock_instance
                
                camera = CameraCapture()
                result = camera.open()
                
                assert result is False
                assert not camera.is_open

    def test_open_read_failure(self, mock_config):
        """Test camera open when read fails."""
        with patch("camlock.face.get_config", return_value=mock_config):
            with patch("cv2.VideoCapture") as mock_cap:
                mock_instance = MagicMock()
                mock_instance.isOpened.return_value = True
                mock_instance.read.return_value = (False, None)
                mock_cap.return_value = mock_instance
                
                camera = CameraCapture()
                result = camera.open()
                
                assert result is False
                mock_instance.release.assert_called_once()

    def test_open_exception(self, mock_config):
        """Test camera open handles exception."""
        with patch("camlock.face.get_config", return_value=mock_config):
            with patch("cv2.VideoCapture") as mock_cap:
                mock_cap.side_effect = Exception("Camera error")
                
                camera = CameraCapture()
                result = camera.open()
                
                assert result is False

    def test_read_success(self, mock_config):
        """Test successful frame read."""
        with patch("camlock.face.get_config", return_value=mock_config):
            with patch("cv2.VideoCapture") as mock_cap:
                mock_instance = MagicMock()
                mock_instance.isOpened.return_value = True
                frame = np.zeros((480, 640, 3))
                mock_instance.read.return_value = (True, frame)
                mock_cap.return_value = mock_instance
                
                camera = CameraCapture()
                camera.open()
                result = camera.read()
                
                assert result is not None

    def test_read_auto_opens(self, mock_config):
        """Test read auto-opens camera."""
        with patch("camlock.face.get_config", return_value=mock_config):
            with patch("cv2.VideoCapture") as mock_cap:
                mock_instance = MagicMock()
                mock_instance.isOpened.return_value = True
                mock_instance.read.return_value = (True, np.zeros((480, 640, 3)))
                mock_cap.return_value = mock_instance
                
                camera = CameraCapture()
                result = camera.read()
                
                assert result is not None

    def test_read_failure(self, mock_config):
        """Test read failure."""
        with patch("camlock.face.get_config", return_value=mock_config):
            camera = CameraCapture()
            camera._is_open = True
            camera._cap = MagicMock()
            camera._cap.read.return_value = (False, None)
            
            result = camera.read()
            assert result is None

    def test_read_exception(self, mock_config):
        """Test read handles exception."""
        with patch("camlock.face.get_config", return_value=mock_config):
            camera = CameraCapture()
            camera._is_open = True
            camera._cap = MagicMock()
            camera._cap.read.side_effect = Exception("Read error")
            
            result = camera.read()
            assert result is None

    def test_read_open_fails(self, mock_config):
        """Test read when open fails."""
        with patch("camlock.face.get_config", return_value=mock_config):
            with patch("cv2.VideoCapture") as mock_cap:
                mock_instance = MagicMock()
                mock_instance.isOpened.return_value = False
                mock_cap.return_value = mock_instance
                
                camera = CameraCapture()
                result = camera.read()
                
                assert result is None

    def test_close(self, mock_config):
        """Test camera close."""
        with patch("camlock.face.get_config", return_value=mock_config):
            camera = CameraCapture()
            camera._cap = MagicMock()
            camera._is_open = True
            
            camera.close()
            
            camera._cap.release.assert_called_once()
            assert not camera.is_open
            assert camera._cap is None

    def test_context_manager(self, mock_config):
        """Test camera as context manager."""
        with patch("camlock.face.get_config", return_value=mock_config):
            with patch("cv2.VideoCapture") as mock_cap:
                mock_instance = MagicMock()
                mock_instance.isOpened.return_value = True
                mock_instance.read.return_value = (True, np.zeros((480, 640, 3)))
                mock_cap.return_value = mock_instance
                
                camera = CameraCapture()
                
                with camera:
                    assert camera.is_open
                
                # After context exit, should be closed
                mock_instance.release.assert_called()
