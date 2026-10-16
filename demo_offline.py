"""Offline Demonstration and Synthetic Hand Visualizer.

Generates:
- High-contrast synthetic hand landmark visualizations for all 7 canonical gestures.
- Offline classification verification without needing a physical webcam.
- Saves illustrative demonstration images to assets/sample_gestures/ folder.
"""

from __future__ import annotations
import os
import sys
from typing import Dict, List, Tuple
import cv2
import numpy as np

# Ensure root directory is on PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.gesture_classifier import (
    classify_gesture,
    GESTURE_FIST,
    GESTURE_FOUR_FINGERS,
    GESTURE_OPEN_PALM,
    GESTURE_POINTING,
    GESTURE_THREE_FINGERS,
    GESTURE_THUMBS_UP,
    GESTURE_VICTORY,
)
from tests.test_gesture_classifier import build_synthetic_hand
from src.visualization import draw_hud, draw_styled_landmarks


def generate_sample_gestures(output_dir: str = "assets/sample_gestures") -> None:
    """Generate and save labeled synthetic demonstration frames for all 7 gestures."""
    os.makedirs(output_dir, exist_ok=True)

    gestures_spec = [
        ("open_palm", ("extended", "extended", "extended", "extended", "extended"), GESTURE_OPEN_PALM),
        ("fist", ("curled", "curled", "curled", "curled", "curled"), GESTURE_FIST),
        ("thumbs_up", ("thumbs_up", "curled", "curled", "curled", "curled"), GESTURE_THUMBS_UP),
        ("victory", ("curled", "extended", "extended", "curled", "curled"), GESTURE_VICTORY),
        ("pointing", ("curled", "extended", "curled", "curled", "curled"), GESTURE_POINTING),
        ("three_fingers", ("curled", "extended", "extended", "extended", "curled"), GESTURE_THREE_FINGERS),
        ("four_fingers", ("curled", "extended", "extended", "extended", "extended"), GESTURE_FOUR_FINGERS),
    ]

    print("=" * 70)
    print("  OFFLINE DEMONSTRATION & SYNTHETIC GESTURE VERIFICATION")
    print("=" * 70)
    print(f"Generating synthetic demonstration frames into: {output_dir}\n")

    canvas_w, canvas_h = 640, 480

    for name, specs, expected_label in gestures_spec:
        # 1. Build synthetic 21-landmark fixture
        landmarks = build_synthetic_hand(*specs)

        # 2. Run deterministic rule-based classifier
        res = classify_gesture(landmarks)
        predicted = res["gesture"]
        conf = res["confidence"]
        states = res["finger_states"]

        match_str = "[PASS]" if predicted == expected_label else "[FAIL]"
        active_fingers = [k[0].upper() for k, v in states.items() if v]
        active_str = ",".join(active_fingers) if active_fingers else "None"

        print(
            f"{match_str} Expected: {expected_label:<14} -> "
            f"Classified: {predicted:<14} | Conf: {conf:.2f} | Extended: {active_str}"
        )

        # 3. Render synthetic illustration
        # Dark grid background canvas
        frame = np.full((canvas_h, canvas_w, 3), 28, dtype=np.uint8)

        # Draw subtle background grid lines
        for x in range(0, canvas_w, 40):
            cv2.line(frame, (x, 0), (x, canvas_h), (38, 42, 50), 1)
        for y in range(0, canvas_h, 40):
            cv2.line(frame, (0, y), (canvas_w, y), (38, 42, 50), 1)

        # Convert normalized coordinates to pixel space
        pixel_landmarks: List[Tuple[int, int]] = [
            (int(x * canvas_w), int(y * canvas_h)) for x, y, _ in landmarks
        ]

        # Draw hand skeleton and nodes
        frame = draw_styled_landmarks(frame, pixel_landmarks, show_numbers=True)

        # Overlay HUD banner
        frame = draw_hud(
            frame=frame,
            gesture=predicted,
            confidence=conf,
            fps=60.0,
            hand_count=1,
            is_stable=True,
            show_fps=False,
        )

        # Watermark explaining synthetic demo
        cv2.putText(
            frame,
            "[OFFLINE SYNTHETIC DEMONSTRATION FIXTURE]",
            (20, canvas_h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (160, 160, 160),
            1,
            cv2.LINE_AA,
        )

        # Save to disk
        filepath = os.path.join(output_dir, f"{name}.png")
        cv2.imwrite(filepath, frame)

    print("\n" + "=" * 70)
    print(f"All 7 synthetic gesture demonstration images successfully saved to:\n{os.path.abspath(output_dir)}")
    print("=" * 70)


if __name__ == "__main__":
    generate_sample_gestures()
