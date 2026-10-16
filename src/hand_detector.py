"""MediaPipe Hand Landmark Detection module.

Features:
- Encapsulates MediaPipe Hands detection graph.
- Converts OpenCV BGR frames to RGB safely.
- Extracts 21 3D normalized landmarks, pixel coordinates, and handedness.
- Calculates pixel bounding boxes for detected hands.
- Renders hand landmarks and skeletal connections.
- Safely handles empty frames, missing hands, and resource cleanup.
"""

from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except ImportError:
    mp = None  # type: ignore
    MP_AVAILABLE = False

logger = logging.getLogger(__name__)


class HandDetector:
    """Detects hands and extracts 21 anatomical landmarks using MediaPipe."""

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """Initialize MediaPipe Hands detector.

        Args:
            static_image_mode: If True, treats each frame as independent image (slower).
                If False, leverages temporal tracking between video frames (faster).
            max_num_hands: Maximum number of hands to detect (1 or 2).
            min_detection_confidence: Minimum confidence threshold [0.0, 1.0] for detection.
            min_tracking_confidence: Minimum confidence threshold [0.0, 1.0] for landmark tracking.
        """
        if not MP_AVAILABLE:
            raise RuntimeError(
                "MediaPipe is not installed. Please install 'mediapipe' in your environment."
            )

        self.static_image_mode = static_image_mode
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self._hands = self.mp_hands.Hands(
            static_image_mode=self.static_image_mode,
            max_num_hands=self.max_num_hands,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    def process_frame(
        self, frame: Optional[np.ndarray]
    ) -> List[Dict[str, Any]]:
        """Process an OpenCV BGR frame and return detected hand structures.

        Args:
            frame: Input BGR numpy image array.

        Returns:
            List of hand dictionaries containing:
                - 'landmarks': List of 21 (x, y, z) normalized coordinates [0.0, 1.0].
                - 'pixel_landmarks': List of 21 (px, py) integer coordinates in frame space.
                - 'handedness': 'Left' or 'Right' (or 'Unknown').
                - 'handedness_score': Confidence score of handedness classification.
                - 'bbox': (x_min, y_min, x_max, y_max) in pixel coordinates.
                - 'raw_landmarks': Original MediaPipe landmark object for rendering.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return []

        if len(frame.shape) != 3 or frame.shape[2] != 3:
            logger.warning("Expected 3-channel BGR image, got shape %s", frame.shape)
            return []

        h, w = frame.shape[:2]

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        try:
            results = self._hands.process(rgb_frame)
        except Exception as exc:
            logger.error("MediaPipe process failed: %s", exc)
            return []

        hands_data: List[Dict[str, Any]] = []

        if not results or not results.multi_hand_landmarks:
            return hands_data

        handedness_list = results.multi_handedness or []

        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            norm_landmarks: List[Tuple[float, float, float]] = []
            pixel_landmarks: List[Tuple[int, int]] = []
            xs: List[int] = []
            ys: List[int] = []

            for lm in hand_landmarks.landmark:
                norm_landmarks.append((float(lm.x), float(lm.y), float(lm.z)))
                px = int(np.clip(round(lm.x * w), 0, w - 1))
                py = int(np.clip(round(lm.y * h), 0, h - 1))
                pixel_landmarks.append((px, py))
                xs.append(px)
                ys.append(py)

            handedness_label = "Unknown"
            handedness_score = 1.0
            if idx < len(handedness_list) and handedness_list[idx].classification:
                cls_info = handedness_list[idx].classification[0]
                handedness_label = cls_info.label
                handedness_score = float(cls_info.score)

            padding = 15
            x_min = max(0, min(xs) - padding)
            y_min = max(0, min(ys) - padding)
            x_max = min(w - 1, max(xs) + padding)
            y_max = min(h - 1, max(ys) + padding)

            hands_data.append({
                "landmarks": norm_landmarks,
                "pixel_landmarks": pixel_landmarks,
                "handedness": handedness_label,
                "handedness_score": handedness_score,
                "bbox": (x_min, y_min, x_max, y_max),
                "raw_landmarks": hand_landmarks,
            })

        return hands_data

    def draw_landmarks(
        self,
        frame: np.ndarray,
        hands_data: List[Dict[str, Any]],
        draw_bounding_box: bool = False,
    ) -> np.ndarray:
        """Render standard MediaPipe landmarks and connections onto a copy of the frame.

        Args:
            frame: Input BGR image array.
            hands_data: List of detected hands returned by process_frame().
            draw_bounding_box: If True, draws enclosing bounding boxes.

        Returns:
            np.ndarray: Modified image copy with visual landmarks rendered.
        """
        if frame is None or frame.size == 0:
            return frame

        output = frame.copy()

        for hand in hands_data:
            raw_lm = hand.get("raw_landmarks")
            if raw_lm is not None:
                self.mp_drawing.draw_landmarks(
                    output,
                    raw_lm,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style(),
                )

            if draw_bounding_box and "bbox" in hand:
                x1, y1, x2, y2 = hand["bbox"]
                cv2.rectangle(output, (x1, y1), (x2, y2), (0, 220, 100), 2)
                label = f"{hand.get('handedness', '')} ({hand.get('handedness_score', 0):.2f})"
                cv2.putText(
                    output,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 220, 100),
                    1,
                    cv2.LINE_AA,
                )

        return output

    def close(self) -> None:
        """Release underlying MediaPipe graph resources safely."""
        hands = getattr(self, "_hands", None)
        self._hands = None
        if hands is not None:
            try:
                hands.close()
            except Exception as exc:
                logger.warning("Error closing MediaPipe hands: %s", exc)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
