"""Camera capture module using OpenCV.

Handles:
- VideoCapture device discovery, initialization, and configuration.
- Graceful error handling for missing/busy cameras and permission issues.
- Safe frame acquisition and horizontal mirroring.
- Clean resource release to prevent camera lockups.
"""

from __future__ import annotations
import logging
import platform
from typing import Optional, Tuple, Dict, Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraError(Exception):
    """Custom exception raised when camera fails to initialize or acquire frames."""
    pass


def get_available_cameras(max_to_test: int = 4) -> List[int]:
    """Scan and return list of active camera device indices."""
    available = []
    for idx in range(max_to_test):
        cap_test = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if platform.system() == "Windows" else cv2.VideoCapture(idx)
        if cap_test.isOpened():
            available.append(idx)
            cap_test.release()
    return available if available else [0]


class CameraManager:
    """Manages OpenCV VideoCapture lifecycle safely across platforms."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        mirror: bool = True,
    ) -> None:
        """Initialize camera settings.

        Args:
            camera_index: System camera index (default 0 for built-in webcam).
            width: Desired frame width in pixels (default 640 for lightweight processing).
            height: Desired frame height in pixels (default 480).
            mirror: Whether to horizontally flip frames for intuitive mirror experience.
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.mirror = mirror
        self.cap: Optional[cv2.VideoCapture] = None
        self._last_error: Optional[str] = None

    @property
    def last_error(self) -> Optional[str]:
        """Return the most recent error message encountered, if any."""
        return self._last_error

    def is_opened(self) -> bool:
        """Check whether camera device is currently open and valid."""
        return self.cap is not None and self.cap.isOpened()

    def open(self) -> bool:
        """Open the video capture device.

        Attempts Windows DirectShow (CAP_DSHOW) backend first for fast initialization,
        falling back to default backend if unavailable. Automatically falls back to
        Camera 0 if a non-zero index is invalid.

        Returns:
            bool: True if camera was opened and verified successfully, False otherwise.
        """
        if self.is_opened():
            logger.info("Camera is already open on index %d.", self.camera_index)
            return True

        self._last_error = None

        orig_index = self.camera_index
        try:
            # On Windows, cv2.CAP_DSHOW often prevents startup delays and access conflicts
            if platform.system() == "Windows":
                self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
                if not self.cap.isOpened():
                    logger.debug("DirectShow failed, falling back to default VideoCapture backend.")
                    self.cap = cv2.VideoCapture(self.camera_index)
            else:
                self.cap = cv2.VideoCapture(self.camera_index)

            # If specified index failed and is not 0, attempt fallback to default camera 0
            if not self.cap.isOpened() and self.camera_index != 0:
                logger.warning(
                    "Camera index %d unavailable. Attempting fallback to default camera 0.",
                    self.camera_index,
                )
                if platform.system() == "Windows":
                    self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                    if not self.cap.isOpened():
                        self.cap = cv2.VideoCapture(0)
                else:
                    self.cap = cv2.VideoCapture(0)
                if self.cap.isOpened():
                    self.camera_index = 0

            if not self.cap.isOpened():
                self._last_error = (
                    f"Unable to open camera index {orig_index}. "
                    "Ensure webcam is connected, drivers are active, and permissions are granted."
                )
                logger.error(self._last_error)
                self.release()
                return False

            # Configure resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

            # Verification: Attempt to read a single frame to verify active capture stream
            ret, test_frame = self.cap.read()
            if not ret or test_frame is None or test_frame.size == 0:
                self._last_error = (
                    f"Camera index {self.camera_index} opened but failed to deliver video frames. "
                    "It may be reserved by another application (e.g. Teams, Zoom, or Windows Camera app)."
                )
                logger.warning(self._last_error)
                self.release()
                return False

            return True

        except Exception as exc:
            self._last_error = f"Exception opening camera {self.camera_index}: {exc}"
            logger.exception(self._last_error)
            self.release()
            return False

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray], Optional[str]]:
        """Safely read a single frame from the active camera.

        Returns:
            Tuple of:
                - bool: True if read succeeded, False otherwise
                - Optional[np.ndarray]: Frame in BGR format if successful, None otherwise
                - Optional[str]: Error message if read failed, None otherwise
        """
        if not self.is_opened():
            msg = "Camera is not open. Call open() first."
            self._last_error = msg
            return False, None, msg

        try:
            ret, frame = self.cap.read()
            if not ret or frame is None or frame.size == 0:
                msg = "Failed to grab frame from video device."
                self._last_error = msg
                return False, None, msg

            if self.mirror:
                frame = cv2.flip(frame, 1)

            return True, frame, None

        except Exception as exc:
            msg = f"Error reading frame: {exc}"
            self._last_error = msg
            logger.exception(msg)
            return False, None, msg

    def release(self) -> None:
        """Release the camera hardware and clean up references."""
        if self.cap is not None:
            try:
                self.cap.release()
                logger.info("Camera %d successfully released.", self.camera_index)
            except Exception as exc:
                logger.warning("Error releasing camera: %s", exc)
            finally:
                self.cap = None

    def get_camera_info(self) -> Dict[str, Any]:
        """Query active camera device properties."""
        if not self.is_opened():
            return {
                "is_open": False,
                "camera_index": self.camera_index,
                "configured_resolution": (self.width, self.height),
                "actual_resolution": (0, 0),
            }

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self.cap.get(cv2.CAP_PROP_FPS))

        return {
            "is_open": True,
            "camera_index": self.camera_index,
            "configured_resolution": (self.width, self.height),
            "actual_resolution": (actual_w, actual_h),
            "hardware_fps": fps,
            "mirror": self.mirror,
        }

    def __enter__(self) -> "CameraManager":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

    def __del__(self) -> None:
        self.release()
