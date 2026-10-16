"""Visualization utilities for rendering hand landmarks and CV dashboard HUD.

Features:
- Premium HUD overlay with gesture badges, confidence indicators, and FPS counter.
- Landmark rendering with custom aesthetic color palettes.
- Hand bounding box drawing with corner accents.
- Optional landmark index numbering for educational reference.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from src.gesture_classifier import (
    GESTURE_FIST,
    GESTURE_FOUR_FINGERS,
    GESTURE_NO_HAND,
    GESTURE_OPEN_PALM,
    GESTURE_POINTING,
    GESTURE_THREE_FINGERS,
    GESTURE_THUMBS_UP,
    GESTURE_UNKNOWN,
    GESTURE_VICTORY,
)
from src.utils import HAND_CONNECTIONS

# BGR color palette
PALETTE = {
    GESTURE_OPEN_PALM: (46, 204, 113),      # Emerald Green
    GESTURE_FIST: (39, 128, 243),           # Amber Orange
    GESTURE_THUMBS_UP: (235, 152, 52),      # Sky Blue
    GESTURE_VICTORY: (211, 84, 155),        # Violet / Magenta
    GESTURE_POINTING: (189, 68, 142),       # Purple
    GESTURE_THREE_FINGERS: (170, 188, 26),  # Teal
    GESTURE_FOUR_FINGERS: (15, 196, 241),   # Golden Yellow
    GESTURE_UNKNOWN: (140, 140, 140),       # Neutral Grey
    GESTURE_NO_HAND: (80, 80, 80),          # Muted Dark Grey
}


def get_gesture_color(gesture: str) -> Tuple[int, int, int]:
    """Return BGR color corresponding to a gesture."""
    return PALETTE.get(gesture, (140, 140, 140))


def draw_hud(
    frame: np.ndarray,
    gesture: str,
    confidence: float,
    fps: float,
    hand_count: int,
    is_stable: bool = True,
    show_fps: bool = True,
) -> np.ndarray:
    """Render a modern computer-vision heads-up display (HUD) onto the frame.

    Args:
        frame: OpenCV BGR image array.
        gesture: Detected gesture label.
        confidence: Classification confidence score [0.0, 1.0].
        fps: Processing frames per second.
        hand_count: Number of hands detected.
        is_stable: Whether current gesture label is temporally stable.
        show_fps: Whether to render the FPS counter.

    Returns:
        np.ndarray: Modified frame with HUD overlay.
    """
    if frame is None or frame.size == 0:
        return frame

    h, w = frame.shape[:2]
    out = frame.copy()

    # Top overlay bar (semi-transparent dark banner)
    banner_height = 65
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_height), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.75, out, 0.25, 0, out)

    # Accent top border
    accent_color = get_gesture_color(gesture)
    cv2.line(out, (0, banner_height), (w, banner_height), accent_color, 2)

    # Left: Gesture Badge
    status_prefix = "STABLE" if is_stable else "DETECTING"
    badge_text = f"{gesture}"
    cv2.putText(
        out,
        badge_text,
        (15, 36),
        cv2.FONT_HERSHEY_DUPLEX,
        0.85,
        accent_color,
        2,
        cv2.LINE_AA,
    )

    sub_text = f"Status: {status_prefix}  |  Confidence: {int(confidence * 100)}%"
    cv2.putText(
        out,
        sub_text,
        (16, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (200, 205, 215),
        1,
        cv2.LINE_AA,
    )

    # Right: Hand count & FPS badges
    right_x = w - 160
    if show_fps and fps > 0:
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            out,
            fps_text,
            (right_x, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 230, 120),
            1,
            cv2.LINE_AA,
        )

    hand_text = f"Hands: {hand_count}"
    cv2.putText(
        out,
        hand_text,
        (right_x, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (220, 220, 225),
        1,
        cv2.LINE_AA,
    )

    return out


def draw_styled_landmarks(
    frame: np.ndarray,
    pixel_landmarks: List[Tuple[int, int]],
    color: Optional[Tuple[int, int, int]] = None,
    show_numbers: bool = False,
) -> np.ndarray:
    """Render custom-styled hand skeleton and landmark nodes.

    Args:
        frame: OpenCV BGR image array.
        pixel_landmarks: List of 21 (x, y) coordinates in pixel space.
        color: Primary connection color in BGR.
        show_numbers: If True, draws index numbers (0-20) adjacent to joints.

    Returns:
        np.ndarray: Image with rendered landmarks.
    """
    if frame is None or len(pixel_landmarks) != 21:
        return frame

    out = frame.copy()
    line_color = color or (230, 230, 230)

    # 1. Draw connections
    for start_idx, end_idx in HAND_CONNECTIONS:
        pt1 = pixel_landmarks[start_idx]
        pt2 = pixel_landmarks[end_idx]
        cv2.line(out, pt1, pt2, (40, 40, 40), 4, cv2.LINE_AA)  # shadow
        cv2.line(out, pt1, pt2, line_color, 2, cv2.LINE_AA)

    # 2. Draw landmark joints
    for idx, (px, py) in enumerate(pixel_landmarks):
        # Outer ring
        cv2.circle(out, (px, py), 5, (20, 20, 20), -1, cv2.LINE_AA)
        # Inner node
        if idx in [4, 8, 12, 16, 20]:  # Fingertips
            cv2.circle(out, (px, py), 4, (0, 255, 255), -1, cv2.LINE_AA)
        elif idx == 0:  # Wrist
            cv2.circle(out, (px, py), 5, (0, 120, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(out, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)

        if show_numbers:
            cv2.putText(
                out,
                str(idx),
                (px + 6, py - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )

    return out


def draw_corner_bounding_box(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color: Tuple[int, int, int] = (0, 220, 120),
    corner_len: int = 15,
    thickness: int = 2,
) -> np.ndarray:
    """Draw a bounding box with stylish corner accents."""
    x1, y1, x2, y2 = bbox
    out = frame.copy()

    # Subtle bounding box outline
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)

    # Corner brackets: Top-Left
    cv2.line(out, (x1, y1), (x1 + corner_len, y1), color, thickness)
    cv2.line(out, (x1, y1), (x1, y1 + corner_len), color, thickness)

    # Top-Right
    cv2.line(out, (x2, y1), (x2 - corner_len, y1), color, thickness)
    cv2.line(out, (x2, y1), (x2, y1 + corner_len), color, thickness)

    # Bottom-Left
    cv2.line(out, (x1, y2), (x1 + corner_len, y2), color, thickness)
    cv2.line(out, (x1, y2), (x1, y2 - corner_len), color, thickness)

    # Bottom-Right
    cv2.line(out, (x2, y2), (x2 - corner_len, y2), color, thickness)
    cv2.line(out, (x2, y2), (x2, y2 - corner_len), color, thickness)

    return out
