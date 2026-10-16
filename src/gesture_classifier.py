"""Deterministic rule-based gesture classification engine.

Implements:
- Finger extension detection for Thumb, Index, Middle, Ring, Pinky.
- Geometric distance ratios and joint angles invariant to scale and slight rotations.
- Distinct classification functions for:
    1. OPEN PALM
    2. FIST
    3. THUMBS UP
    4. VICTORY
    5. POINTING
    6. THREE FINGERS
    7. FOUR FINGERS
- Strict disambiguation priority.
- Temporal smoothing with rolling consensus window to prevent frame flickering.
"""

from __future__ import annotations
from collections import Counter, deque
from typing import Any, Dict, List, Optional, Sequence, Tuple
from src.utils import (
    calculate_angle,
    calculate_hand_scale,
    euclidean_distance,
    extract_coords,
    validate_landmarks,
    INDEX_FINGER_DIP,
    INDEX_FINGER_MCP,
    INDEX_FINGER_PIP,
    INDEX_FINGER_TIP,
    MIDDLE_FINGER_DIP,
    MIDDLE_FINGER_MCP,
    MIDDLE_FINGER_PIP,
    MIDDLE_FINGER_TIP,
    PINKY_DIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_FINGER_DIP,
    RING_FINGER_MCP,
    RING_FINGER_PIP,
    RING_FINGER_TIP,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
)

# Supported canonical gesture names
GESTURE_OPEN_PALM = "OPEN PALM"
GESTURE_FIST = "FIST"
GESTURE_THUMBS_UP = "THUMBS UP"
GESTURE_VICTORY = "VICTORY"
GESTURE_POINTING = "POINTING"
GESTURE_THREE_FINGERS = "THREE FINGERS"
GESTURE_FOUR_FINGERS = "FOUR FINGERS"
GESTURE_UNKNOWN = "UNKNOWN GESTURE"
GESTURE_NO_HAND = "NO HAND DETECTED"

CANONICAL_GESTURES = [
    GESTURE_OPEN_PALM,
    GESTURE_FIST,
    GESTURE_THUMBS_UP,
    GESTURE_VICTORY,
    GESTURE_POINTING,
    GESTURE_THREE_FINGERS,
    GESTURE_FOUR_FINGERS,
]


def is_finger_extended(
    landmarks: Sequence[Any],
    tip_idx: int,
    pip_idx: int,
    mcp_idx: int,
    dip_idx: Optional[int] = None,
) -> Tuple[bool, float]:
    """Determine if a non-thumb finger is extended.

    Uses a combination of:
    1. Distance from WRIST to TIP vs WRIST to PIP.
    2. Distance from MCP to TIP vs MCP to PIP.
    3. Joint angle at PIP (MCP -> PIP -> TIP).

    Returns:
        Tuple[bool, float]: (is_extended, confidence_margin)
    """
    scale = calculate_hand_scale(landmarks)

    dist_wrist_tip = euclidean_distance(landmarks[WRIST], landmarks[tip_idx])
    dist_wrist_pip = euclidean_distance(landmarks[WRIST], landmarks[pip_idx])
    dist_mcp_tip = euclidean_distance(landmarks[mcp_idx], landmarks[tip_idx])
    dist_mcp_pip = euclidean_distance(landmarks[mcp_idx], landmarks[pip_idx])

    # Extension ratios
    wrist_ratio = dist_wrist_tip / max(dist_wrist_pip, 1e-4)
    mcp_ratio = dist_mcp_tip / max(dist_mcp_pip, 1e-4)

    # PIP Joint angle
    pip_angle = calculate_angle(landmarks[mcp_idx], landmarks[pip_idx], landmarks[tip_idx])

    # An extended finger has wrist_ratio > 1.15, mcp_ratio > 1.25, and pip_angle > 140 deg
    is_ext = (wrist_ratio > 1.12) and (mcp_ratio > 1.20) and (pip_angle > 135.0)

    # Calculate normalized confidence margin
    margin = min(1.0, max(0.5, (wrist_ratio - 1.0) * 0.8 + (pip_angle / 180.0) * 0.4))
    return is_ext, margin


def is_thumb_extended(
    landmarks: Sequence[Any],
    handedness: Optional[str] = None,
) -> Tuple[bool, float]:
    """Determine if the thumb is extended outward or folded against palm.

    The thumb has unique biomechanics. We measure:
    1. Distance of Thumb TIP (4) from Index MCP (5) relative to hand scale.
    2. Angle at Thumb IP (2 -> 3 -> 4).
    3. Distance of Thumb TIP (4) from Pinky MCP (17).

    Returns:
        Tuple[bool, float]: (is_extended, confidence_margin)
    """
    scale = calculate_hand_scale(landmarks)

    dist_thumb_index_mcp = euclidean_distance(landmarks[THUMB_TIP], landmarks[INDEX_FINGER_MCP])
    dist_thumb_pinky_mcp = euclidean_distance(landmarks[THUMB_TIP], landmarks[PINKY_MCP])
    dist_thumb_mcp_index_mcp = euclidean_distance(landmarks[THUMB_MCP], landmarks[INDEX_FINGER_MCP])

    thumb_angle = calculate_angle(landmarks[THUMB_MCP], landmarks[THUMB_IP], landmarks[THUMB_TIP])

    # Normalized distance to index base
    norm_dist = dist_thumb_index_mcp / scale

    # In open/extended thumb, norm_dist is typically > 0.45 and thumb_angle > 140
    # In folded/tucked thumb, thumb tip is closer to palm base (norm_dist < 0.38)
    is_ext = (norm_dist > 0.42) and (thumb_angle > 135.0) and (dist_thumb_pinky_mcp / scale > 0.60)

    margin = min(1.0, max(0.5, norm_dist * 1.2))
    return is_ext, margin


def is_thumb_pointing_up(landmarks: Sequence[Any]) -> bool:
    """Check if thumb is pointing vertically upwards for THUMBS UP gesture."""
    tip_x, tip_y, _ = extract_coords(landmarks[THUMB_TIP])
    ip_x, ip_y, _ = extract_coords(landmarks[THUMB_IP])
    mcp_x, mcp_y, _ = extract_coords(landmarks[THUMB_MCP])
    wrist_x, wrist_y, _ = extract_coords(landmarks[WRIST])

    # In standard upright thumbs up, tip is significantly above IP, MCP, and WRIST (smaller y)
    vertical_order = (tip_y < ip_y) and (ip_y < mcp_y) and (mcp_y < wrist_y + 0.05)
    tip_dist_wrist = euclidean_distance(landmarks[THUMB_TIP], landmarks[WRIST])
    mcp_dist_wrist = euclidean_distance(landmarks[THUMB_MCP], landmarks[WRIST])

    return vertical_order and (tip_dist_wrist > mcp_dist_wrist * 1.15)


def get_all_finger_states(
    landmarks: Sequence[Any],
    handedness: Optional[str] = None,
) -> Dict[str, bool]:
    """Detect extension state for all 5 fingers."""
    thumb_ext, _ = is_thumb_extended(landmarks, handedness)
    index_ext, _ = is_finger_extended(
        landmarks, INDEX_FINGER_TIP, INDEX_FINGER_PIP, INDEX_FINGER_MCP, INDEX_FINGER_DIP
    )
    middle_ext, _ = is_finger_extended(
        landmarks, MIDDLE_FINGER_TIP, MIDDLE_FINGER_PIP, MIDDLE_FINGER_MCP, MIDDLE_FINGER_DIP
    )
    ring_ext, _ = is_finger_extended(
        landmarks, RING_FINGER_TIP, RING_FINGER_PIP, RING_FINGER_MCP, RING_FINGER_DIP
    )
    pinky_ext, _ = is_finger_extended(
        landmarks, PINKY_TIP, PINKY_PIP, PINKY_MCP, PINKY_DIP
    )

    return {
        "thumb": thumb_ext,
        "index": index_ext,
        "middle": middle_ext,
        "ring": ring_ext,
        "pinky": pinky_ext,
    }


def classify_gesture(
    landmarks: Optional[Sequence[Any]],
    handedness: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministic rule-based classification of 21-point hand landmarks.

    Args:
        landmarks: 21 landmarks sequence or None.
        handedness: Optional 'Left' or 'Right'.

    Returns:
        Structured result dictionary:
            - 'gesture': str (one of CANONICAL_GESTURES, GESTURE_UNKNOWN, or GESTURE_NO_HAND)
            - 'finger_states': Dict[str, bool]
            - 'confidence': float (heuristic score in [0.0, 1.0])
            - 'raw_gesture': str
            - 'explanation': str describing matching rule
    """
    if landmarks is None or not validate_landmarks(landmarks):
        return {
            "gesture": GESTURE_NO_HAND,
            "finger_states": {f: False for f in ["thumb", "index", "middle", "ring", "pinky"]},
            "confidence": 0.0,
            "raw_gesture": GESTURE_NO_HAND,
            "explanation": "No valid hand landmarks provided.",
        }

    states = get_all_finger_states(landmarks, handedness)
    t = states["thumb"]
    i = states["index"]
    m = states["middle"]
    r = states["ring"]
    p = states["pinky"]

    num_extended_fingers = sum([t, i, m, r, p])
    num_extended_non_thumb = sum([i, m, r, p])

    # Rule 1: OPEN PALM (all 5 fingers extended)
    if t and i and m and r and p:
        return {
            "gesture": GESTURE_OPEN_PALM,
            "finger_states": states,
            "confidence": 0.96,
            "raw_gesture": GESTURE_OPEN_PALM,
            "explanation": "All 5 fingers extended outward.",
        }

    # Rule 2: FOUR FINGERS (index, middle, ring, pinky extended, thumb folded)
    if (not t) and i and m and r and p:
        return {
            "gesture": GESTURE_FOUR_FINGERS,
            "finger_states": states,
            "confidence": 0.94,
            "raw_gesture": GESTURE_FOUR_FINGERS,
            "explanation": "Four fingers raised with thumb curled across palm.",
        }

    # Rule 3: THREE FINGERS (index, middle, ring extended; pinky and thumb curled)
    if (not p) and i and m and r and (not t):
        return {
            "gesture": GESTURE_THREE_FINGERS,
            "finger_states": states,
            "confidence": 0.92,
            "raw_gesture": GESTURE_THREE_FINGERS,
            "explanation": "Index, middle, and ring fingers raised.",
        }

    # Rule 4: VICTORY / PEACE (index and middle extended, ring, pinky, thumb curled)
    if i and m and (not r) and (not p) and (not t):
        return {
            "gesture": GESTURE_VICTORY,
            "finger_states": states,
            "confidence": 0.95,
            "raw_gesture": GESTURE_VICTORY,
            "explanation": "V-sign: Index and middle fingers extended in peace/victory gesture.",
        }

    # Rule 5: POINTING (index extended, others curled)
    if i and (not m) and (not r) and (not p) and (not t):
        return {
            "gesture": GESTURE_POINTING,
            "finger_states": states,
            "confidence": 0.94,
            "raw_gesture": GESTURE_POINTING,
            "explanation": "Index finger extended forward/upward, remaining fingers curled.",
        }

    # Rule 6: THUMBS UP (thumb extended and pointing up, remaining 4 fingers curled)
    if t and (not i) and (not m) and (not r) and (not p) and is_thumb_pointing_up(landmarks):
        return {
            "gesture": GESTURE_THUMBS_UP,
            "finger_states": states,
            "confidence": 0.95,
            "raw_gesture": GESTURE_THUMBS_UP,
            "explanation": "Thumb extended upward with remaining 4 fingers tucked into fist.",
        }

    # Rule 7: FIST (all fingers curled)
    if (not t) and (not i) and (not m) and (not r) and (not p):
        return {
            "gesture": GESTURE_FIST,
            "finger_states": states,
            "confidence": 0.95,
            "raw_gesture": GESTURE_FIST,
            "explanation": "All fingers and thumb curled into closed fist.",
        }

    # Fallback: Hand is present but pose does not strictly match canonical gestures
    return {
        "gesture": GESTURE_UNKNOWN,
        "finger_states": states,
        "confidence": 0.60,
        "raw_gesture": GESTURE_UNKNOWN,
        "explanation": f"Non-canonical finger combination (T:{t}, I:{i}, M:{m}, R:{r}, P:{p}).",
    }


class TemporalSmoother:
    """Applies a sliding consensus window to filter out transient classification jitter."""

    def __init__(self, window_size: int = 5, min_consensus: int = 3) -> None:
        """Initialize smoother.

        Args:
            window_size: Number of recent frames stored in rolling queue.
            min_consensus: Minimum occurrences required for a gesture to become the stable label.
        """
        self.window_size = window_size
        self.min_consensus = min_consensus
        self.history: deque[str] = deque(maxlen=window_size)
        self.stable_gesture: str = GESTURE_NO_HAND

    def update(self, raw_gesture: str) -> Tuple[str, bool]:
        """Update smoother with frame's raw classification.

        Returns:
            Tuple[str, bool]: (smoothed_gesture, is_stable)
        """
        if raw_gesture == GESTURE_NO_HAND:
            self.history.clear()
            self.stable_gesture = GESTURE_NO_HAND
            return GESTURE_NO_HAND, True

        self.history.append(raw_gesture)

        if len(self.history) < self.min_consensus:
            # Not enough frames observed yet
            return self.stable_gesture, False

        counts = Counter(self.history)
        most_common_gesture, freq = counts.most_common(1)[0]

        if freq >= self.min_consensus:
            self.stable_gesture = most_common_gesture
            return self.stable_gesture, True

        return self.stable_gesture, False

    def reset(self) -> None:
        """Clear smoothing history."""
        self.history.clear()
        self.stable_gesture = GESTURE_NO_HAND
