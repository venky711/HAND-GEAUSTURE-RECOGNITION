"""Automated tests for HandDetector and CameraManager failure handling."""

from __future__ import annotations
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
import pytest
from src.camera import CameraManager
from src.hand_detector import HandDetector


def test_hand_detector_initialization():
    """Verify HandDetector initializes cleanly with custom parameters."""
    detector = HandDetector(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    assert detector.max_num_hands == 1
    assert detector.min_detection_confidence == 0.6
    detector.close()


def test_hand_detector_empty_or_invalid_frame():
    """Verify detector safely returns empty list for None, empty, or single-channel images."""
    detector = HandDetector(static_image_mode=True)

    assert detector.process_frame(None) == []
    assert detector.process_frame(np.array([])) == []

    # Single-channel grayscale image (not 3-channel BGR)
    gray = np.zeros((200, 200), dtype=np.uint8)
    assert detector.process_frame(gray) == []

    detector.close()


def test_hand_detector_blank_frame_no_hand():
    """Verify detector returns empty list when processing a blank image with no hands."""
    detector = HandDetector(static_image_mode=True)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)

    hands = detector.process_frame(blank)
    assert isinstance(hands, list)
    assert len(hands) == 0

    detector.close()


def test_hand_detector_draw_empty_data():
    """Verify draw_landmarks does not crash when passed an empty list of hands."""
    detector = HandDetector(static_image_mode=True)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)

    drawn = detector.draw_landmarks(blank, [])
    assert isinstance(drawn, np.ndarray)
    assert drawn.shape == blank.shape

    detector.close()


def test_camera_manager_open_failure_handling():
    """Verify CameraManager records descriptive error when device cannot be opened."""
    with patch("cv2.VideoCapture") as mock_cap_cls:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_cap_cls.return_value = mock_cap

        cam = CameraManager(camera_index=99)
        opened = cam.open()

        assert opened is False
        assert cam.is_opened() is False
        assert cam.last_error is not None
        assert "Unable to open camera index 99" in cam.last_error

        # Safe read while closed
        success, frame, err = cam.read_frame()
        assert success is False
        assert frame is None
        assert "Camera is not open" in err


def test_camera_manager_read_failure():
    """Verify CameraManager handles failed frame grabs safely."""
    with patch("cv2.VideoCapture") as mock_cap_cls:
        mock_cap = MagicMock()
        # Pretend it opened successfully, but grab fails
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (False, None)
        mock_cap_cls.return_value = mock_cap

        cam = CameraManager(camera_index=0)
        # Directly assign mock cap to test read_frame
        cam.cap = mock_cap
        success, frame, err = cam.read_frame()

        assert success is False
        assert frame is None
        assert "Failed to grab frame" in err
        cam.release()
        assert cam.cap is None
