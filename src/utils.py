"""Utility functions, geometric computations, and landmark definitions.

Provides:
- Landmark indices mapping the 21 MediaPipe hand points.
- Euclidean distance calculation (2D and 3D).
- 3-point joint angle calculation.
- Normalization and hand scale calculation.
- Coordinate extraction helper for diverse landmark data structures.
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Sequence, Tuple, Union

# MediaPipe 21 Hand Landmark Indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4

INDEX_FINGER_MCP = 5
INDEX_FINGER_PIP = 6
INDEX_FINGER_DIP = 7
INDEX_FINGER_TIP = 8

MIDDLE_FINGER_MCP = 9
MIDDLE_FINGER_PIP = 10
MIDDLE_FINGER_DIP = 11
MIDDLE_FINGER_TIP = 12

RING_FINGER_MCP = 13
RING_FINGER_PIP = 14
RING_FINGER_DIP = 15
RING_FINGER_TIP = 16

PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

# Standard hand skeleton connections (start_idx, end_idx)
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    # Palm base & Thumb
    (WRIST, THUMB_CMC),
    (THUMB_CMC, THUMB_MCP),
    (THUMB_MCP, THUMB_IP),
    (THUMB_IP, THUMB_TIP),
    # Index finger
    (WRIST, INDEX_FINGER_MCP),
    (INDEX_FINGER_MCP, INDEX_FINGER_PIP),
    (INDEX_FINGER_PIP, INDEX_FINGER_DIP),
    (INDEX_FINGER_DIP, INDEX_FINGER_TIP),
    # Middle finger
    (INDEX_FINGER_MCP, MIDDLE_FINGER_MCP),
    (MIDDLE_FINGER_MCP, MIDDLE_FINGER_PIP),
    (MIDDLE_FINGER_PIP, MIDDLE_FINGER_DIP),
    (MIDDLE_FINGER_DIP, MIDDLE_FINGER_TIP),
    # Ring finger
    (MIDDLE_FINGER_MCP, RING_FINGER_MCP),
    (RING_FINGER_MCP, RING_FINGER_PIP),
    (RING_FINGER_PIP, RING_FINGER_DIP),
    (RING_FINGER_DIP, RING_FINGER_TIP),
    # Pinky finger
    (RING_FINGER_MCP, PINKY_MCP),
    (PINKY_MCP, PINKY_PIP),
    (PINKY_PIP, PINKY_DIP),
    (PINKY_DIP, PINKY_TIP),
    (WRIST, PINKY_MCP),
]

FINGER_TIP_INDICES = [THUMB_TIP, INDEX_FINGER_TIP, MIDDLE_FINGER_TIP, RING_FINGER_TIP, PINKY_TIP]
FINGER_PIP_INDICES = [THUMB_IP, INDEX_FINGER_PIP, MIDDLE_FINGER_PIP, RING_FINGER_PIP, PINKY_PIP]
FINGER_MCP_INDICES = [THUMB_MCP, INDEX_FINGER_MCP, MIDDLE_FINGER_MCP, RING_FINGER_MCP, PINKY_MCP]


PointLike = Union[Tuple[float, ...], List[float], Dict[str, float], Any]


def extract_coords(point: PointLike) -> Tuple[float, float, float]:
    """Extract (x, y, z) coordinates safely from diverse data formats.

    Supports:
    - MediaPipe Landmark protobuf objects (attributes: x, y, z)
    - Dictionary with 'x', 'y' (and optional 'z')
    - Tuple or List of 2 or 3 floats
    """
    if hasattr(point, "x") and hasattr(point, "y"):
        z = getattr(point, "z", 0.0)
        return float(point.x), float(point.y), float(z)
    elif isinstance(point, dict):
        return float(point.get("x", 0.0)), float(point.get("y", 0.0)), float(point.get("z", 0.0))
    elif isinstance(point, (list, tuple)):
        x = float(point[0])
        y = float(point[1])
        z = float(point[2]) if len(point) > 2 else 0.0
        return x, y, z
    else:
        raise TypeError(f"Unsupported point coordinate type: {type(point)}")


def euclidean_distance(p1: PointLike, p2: PointLike, use_z: bool = False) -> float:
    """Calculate Euclidean distance between two points in 2D or 3D."""
    x1, y1, z1 = extract_coords(p1)
    x2, y2, z2 = extract_coords(p2)
    if use_z:
        return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def calculate_angle(a: PointLike, b: PointLike, c: PointLike) -> float:
    """Calculate the interior angle (in degrees) at joint point `b` formed by lines `ba` and `bc`.

    Returns angle in degrees [0.0, 180.0].
    """
    ax, ay, _ = extract_coords(a)
    bx, by, _ = extract_coords(b)
    cx, cy, _ = extract_coords(c)

    v1 = (ax - bx, ay - by)
    v2 = (cx - bx, cy - by)

    dot = v1[0] * v2[0] + v1[1] * v2[1]
    mag1 = math.hypot(v1[0], v1[1])
    mag2 = math.hypot(v2[0], v2[1])

    if mag1 == 0.0 or mag2 == 0.0:
        return 0.0

    cosine = dot / (mag1 * mag2)
    # Clamp cosine to valid range to avoid precision errors
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def calculate_hand_scale(landmarks: Sequence[PointLike]) -> float:
    """Calculate reference scale of the hand.

    Uses distance between WRIST (0) and MIDDLE_FINGER_MCP (9).
    Falls back to WRIST to INDEX_MCP (5) if degenerate.
    Guarantees a non-zero positive scale value.
    """
    if len(landmarks) < 21:
        return 1.0

    scale = euclidean_distance(landmarks[WRIST], landmarks[MIDDLE_FINGER_MCP])
    if scale < 1e-4:
        scale = euclidean_distance(landmarks[WRIST], landmarks[INDEX_FINGER_MCP])
    return max(scale, 1e-4)


def validate_landmarks(landmarks: Any) -> bool:
    """Validate that input sequence contains exactly 21 valid landmark points."""
    if not isinstance(landmarks, (list, tuple)):
        return False
    if len(landmarks) != 21:
        return False
    try:
        for pt in landmarks:
            extract_coords(pt)
        return True
    except Exception:
        return False
