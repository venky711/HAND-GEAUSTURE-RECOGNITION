"""Automated tests for rule-based gesture classification engine and temporal smoothing."""

from __future__ import annotations
from typing import Any, Dict, List, Tuple
import pytest
from src.gesture_classifier import (
    classify_gesture,
    GESTURE_FIST,
    GESTURE_FOUR_FINGERS,
    GESTURE_NO_HAND,
    GESTURE_OPEN_PALM,
    GESTURE_POINTING,
    GESTURE_THREE_FINGERS,
    GESTURE_THUMBS_UP,
    GESTURE_UNKNOWN,
    GESTURE_VICTORY,
    TemporalSmoother,
)


class MockProtobufLandmark:
    """Mock object mimicking MediaPipe Landmark protobuf."""

    def __init__(self, x: float, y: float, z: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.z = z


def build_synthetic_hand(
    thumb_mode: str = "curled",
    index_mode: str = "curled",
    middle_mode: str = "curled",
    ring_mode: str = "curled",
    pinky_mode: str = "curled",
) -> List[Tuple[float, float, float]]:
    """Build a deterministic 21-landmark hand coordinate set.

    Wrist is positioned at (0.50, 0.85, 0.0).
    Modes:
        - 'extended': Joint points extend upwards away from wrist.
        - 'curled': Joint points fold downward towards palm.
        - 'thumbs_up': Thumb points straight up towards (0.38, 0.18, 0.0).
    """
    wrist = (0.50, 0.85, 0.0)

    # 1. Thumb
    if thumb_mode == "extended":
        thumb = [
            (0.42, 0.75, 0.0),  # CMC
            (0.36, 0.65, 0.0),  # MCP
            (0.28, 0.55, 0.0),  # IP
            (0.18, 0.45, 0.0),  # TIP (far from index base)
        ]
    elif thumb_mode == "thumbs_up":
        thumb = [
            (0.42, 0.70, 0.0),  # CMC
            (0.38, 0.55, 0.0),  # MCP
            (0.38, 0.38, 0.0),  # IP
            (0.38, 0.18, 0.0),  # TIP (pointing straight up)
        ]
    else:  # 'curled'
        thumb = [
            (0.44, 0.74, 0.0),  # CMC
            (0.40, 0.68, 0.0),  # MCP
            (0.39, 0.62, 0.0),  # IP
            (0.39, 0.58, 0.0),  # TIP (folded close to index MCP)
        ]

    # 2. Index Finger
    if index_mode == "extended":
        index = [
            (0.40, 0.55, 0.0),  # MCP
            (0.40, 0.42, 0.0),  # PIP
            (0.40, 0.30, 0.0),  # DIP
            (0.40, 0.18, 0.0),  # TIP
        ]
    else:
        index = [
            (0.40, 0.55, 0.0),  # MCP
            (0.40, 0.48, 0.0),  # PIP
            (0.40, 0.58, 0.0),  # DIP
            (0.40, 0.65, 0.0),  # TIP
        ]

    # 3. Middle Finger
    if middle_mode == "extended":
        middle = [
            (0.50, 0.53, 0.0),  # MCP
            (0.50, 0.40, 0.0),  # PIP
            (0.50, 0.28, 0.0),  # DIP
            (0.50, 0.15, 0.0),  # TIP
        ]
    else:
        middle = [
            (0.50, 0.53, 0.0),  # MCP
            (0.50, 0.48, 0.0),  # PIP
            (0.50, 0.58, 0.0),  # DIP
            (0.50, 0.65, 0.0),  # TIP
        ]

    # 4. Ring Finger
    if ring_mode == "extended":
        ring = [
            (0.60, 0.55, 0.0),  # MCP
            (0.60, 0.42, 0.0),  # PIP
            (0.60, 0.30, 0.0),  # DIP
            (0.60, 0.18, 0.0),  # TIP
        ]
    else:
        ring = [
            (0.60, 0.55, 0.0),  # MCP
            (0.60, 0.48, 0.0),  # PIP
            (0.60, 0.58, 0.0),  # DIP
            (0.60, 0.65, 0.0),  # TIP
        ]

    # 5. Pinky Finger
    if pinky_mode == "extended":
        pinky = [
            (0.70, 0.60, 0.0),  # MCP
            (0.70, 0.48, 0.0),  # PIP
            (0.70, 0.38, 0.0),  # DIP
            (0.70, 0.25, 0.0),  # TIP
        ]
    else:
        pinky = [
            (0.70, 0.60, 0.0),  # MCP
            (0.70, 0.54, 0.0),  # PIP
            (0.70, 0.62, 0.0),  # DIP
            (0.70, 0.68, 0.0),  # TIP
        ]

    landmarks = [wrist] + thumb + index + middle + ring + pinky
    assert len(landmarks) == 21, "Synthetic hand must contain 21 points"
    return landmarks


# ===================== Tests for 7 Canonical Gestures =====================


def test_classify_open_palm():
    """Verify that an open hand with all 5 fingers extended classifies as OPEN PALM."""
    lm = build_synthetic_hand("extended", "extended", "extended", "extended", "extended")
    res = classify_gesture(lm)
    assert res["gesture"] == GESTURE_OPEN_PALM
    assert res["confidence"] >= 0.90
    assert all(res["finger_states"].values())


def test_classify_fist():
    """Verify that a closed hand with all fingers curled classifies as FIST."""
    lm = build_synthetic_hand("curled", "curled", "curled", "curled", "curled")
    res = classify_gesture(lm)
    assert res["gesture"] == GESTURE_FIST
    assert res["confidence"] >= 0.90
    assert not any(res["finger_states"].values())


def test_classify_thumbs_up():
    """Verify that thumb extended upwards while 4 fingers are curled classifies as THUMBS UP."""
    lm = build_synthetic_hand("thumbs_up", "curled", "curled", "curled", "curled")
    res = classify_gesture(lm)
    assert res["gesture"] == GESTURE_THUMBS_UP
    assert res["confidence"] >= 0.90


def test_classify_victory():
    """Verify that index and middle extended while others curled classifies as VICTORY."""
    lm = build_synthetic_hand("curled", "extended", "extended", "curled", "curled")
    res = classify_gesture(lm)
    assert res["gesture"] == GESTURE_VICTORY
    assert res["finger_states"]["index"] is True
    assert res["finger_states"]["middle"] is True
    assert res["finger_states"]["ring"] is False


def test_classify_pointing():
    """Verify that only index extended classifies as POINTING."""
    lm = build_synthetic_hand("curled", "extended", "curled", "curled", "curled")
    res = classify_gesture(lm)
    assert res["gesture"] == GESTURE_POINTING
    assert res["finger_states"]["index"] is True
    assert res["finger_states"]["middle"] is False


def test_classify_three_fingers():
    """Verify that index, middle, and ring extended classifies as THREE FINGERS."""
    lm = build_synthetic_hand("curled", "extended", "extended", "extended", "curled")
    res = classify_gesture(lm)
    assert res["gesture"] == GESTURE_THREE_FINGERS
    assert res["finger_states"]["pinky"] is False


def test_classify_four_fingers():
    """Verify that index, middle, ring, and pinky extended with thumb curled classifies as FOUR FINGERS."""
    lm = build_synthetic_hand("curled", "extended", "extended", "extended", "extended")
    res = classify_gesture(lm)
    assert res["gesture"] == GESTURE_FOUR_FINGERS
    assert res["finger_states"]["thumb"] is False
    assert res["finger_states"]["pinky"] is True


# ===================== Tests for Edge Cases & Formats =====================


def test_classify_no_hand_missing():
    """Verify that None, empty list, or empty input returns NO HAND DETECTED."""
    assert classify_gesture(None)["gesture"] == GESTURE_NO_HAND
    assert classify_gesture([])["gesture"] == GESTURE_NO_HAND


def test_classify_invalid_landmark_count():
    """Verify that landmark sequences with count != 21 return NO HAND DETECTED."""
    partial = [(0.5, 0.5, 0.0)] * 10
    assert classify_gesture(partial)["gesture"] == GESTURE_NO_HAND

    excess = [(0.5, 0.5, 0.0)] * 25
    assert classify_gesture(excess)["gesture"] == GESTURE_NO_HAND


def test_classify_invalid_types():
    """Verify handling of completely invalid inputs."""
    assert classify_gesture("invalid_string")["gesture"] == GESTURE_NO_HAND  # type: ignore
    assert classify_gesture([1, 2, 3])["gesture"] == GESTURE_NO_HAND  # type: ignore


def test_classify_dict_representation():
    """Verify that dictionary coordinates [{'x': 0.5, 'y': 0.5, 'z': 0.0}, ...] work correctly."""
    lm_tuples = build_synthetic_hand("extended", "extended", "extended", "extended", "extended")
    lm_dicts = [{"x": x, "y": y, "z": z} for x, y, z in lm_tuples]
    res = classify_gesture(lm_dicts)
    assert res["gesture"] == GESTURE_OPEN_PALM


def test_classify_mock_protobuf_objects():
    """Verify that objects with .x, .y, .z attributes work correctly."""
    lm_tuples = build_synthetic_hand("curled", "curled", "curled", "curled", "curled")
    lm_objs = [MockProtobufLandmark(x, y, z) for x, y, z in lm_tuples]
    res = classify_gesture(lm_objs)
    assert res["gesture"] == GESTURE_FIST


def test_classify_unknown_gesture():
    """Verify that non-canonical gesture (e.g. pinky-only) classifies as UNKNOWN GESTURE."""
    lm = build_synthetic_hand("curled", "curled", "curled", "curled", "extended")
    res = classify_gesture(lm)
    assert res["gesture"] == GESTURE_UNKNOWN


# ===================== Temporal Smoother Tests =====================


def test_temporal_smoother_noise_filtering():
    """Verify that occasional single-frame classification noise does not flip the stable label."""
    smoother = TemporalSmoother(window_size=5, min_consensus=3)

    # Establish initial stable state with OPEN PALM
    for _ in range(3):
        smoother.update(GESTURE_OPEN_PALM)
    assert smoother.stable_gesture == GESTURE_OPEN_PALM

    # Single spurious noise frame (e.g. FIST due to motion blur)
    label, is_stable = smoother.update(GESTURE_FIST)
    # The stable label should still remain OPEN PALM
    assert label == GESTURE_OPEN_PALM
    assert smoother.stable_gesture == GESTURE_OPEN_PALM


def test_temporal_smoother_state_transition():
    """Verify that sustaining a new gesture transitions the stable label once consensus is reached."""
    smoother = TemporalSmoother(window_size=5, min_consensus=3)

    for _ in range(3):
        smoother.update(GESTURE_OPEN_PALM)
    assert smoother.stable_gesture == GESTURE_OPEN_PALM

    # Feed 3 consecutive VICTORY frames
    for _ in range(3):
        smoother.update(GESTURE_VICTORY)

    assert smoother.stable_gesture == GESTURE_VICTORY


def test_temporal_smoother_reset_on_no_hand():
    """Verify that NO HAND immediately clears history and resets stable label."""
    smoother = TemporalSmoother(window_size=5, min_consensus=3)
    for _ in range(4):
        smoother.update(GESTURE_OPEN_PALM)
    assert smoother.stable_gesture == GESTURE_OPEN_PALM

    label, is_stable = smoother.update(GESTURE_NO_HAND)
    assert label == GESTURE_NO_HAND
    assert smoother.stable_gesture == GESTURE_NO_HAND
    assert len(smoother.history) == 0
