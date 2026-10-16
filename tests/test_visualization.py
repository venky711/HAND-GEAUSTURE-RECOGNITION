"""Automated tests for visualization and HUD rendering functions."""

from __future__ import annotations
import numpy as np
import pytest
from src.gesture_classifier import GESTURE_FIST, GESTURE_NO_HAND, GESTURE_OPEN_PALM
from src.visualization import (
    draw_corner_bounding_box,
    draw_hud,
    draw_styled_landmarks,
    get_gesture_color,
)


@pytest.fixture
def blank_frame():
    """Create a standard synthetic 640x480 3-channel test image."""
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_pixel_landmarks():
    """Create synthetic pixel coordinates for 21 landmarks."""
    return [(100 + i * 10, 200 + (i % 5) * 20) for i in range(21)]


def test_draw_hud_valid_frame(blank_frame):
    """Verify HUD overlay renders without altering frame dimensions or crashing."""
    out = draw_hud(
        frame=blank_frame,
        gesture=GESTURE_OPEN_PALM,
        confidence=0.95,
        fps=30.0,
        hand_count=1,
        is_stable=True,
    )
    assert isinstance(out, np.ndarray)
    assert out.shape == blank_frame.shape
    assert out.dtype == blank_frame.dtype
    # The banner modifies pixels in the top region
    assert np.any(out[:65, :, :] > 0)


def test_draw_hud_empty_frame():
    """Verify graceful handling of empty or None frames."""
    assert draw_hud(None, GESTURE_NO_HAND, 0.0, 0.0, 0) is None  # type: ignore
    empty = np.array([])
    assert draw_hud(empty, GESTURE_NO_HAND, 0.0, 0.0, 0).size == 0


def test_draw_styled_landmarks(blank_frame, sample_pixel_landmarks):
    """Verify styled hand skeleton rendering."""
    out = draw_styled_landmarks(blank_frame, sample_pixel_landmarks, show_numbers=True)
    assert isinstance(out, np.ndarray)
    assert out.shape == blank_frame.shape
    # Ensure drawing added pixels
    assert np.any(out > 0)


def test_draw_corner_bounding_box(blank_frame):
    """Verify corner bounding box rendering."""
    bbox = (50, 50, 300, 350)
    out = draw_corner_bounding_box(blank_frame, bbox)
    assert isinstance(out, np.ndarray)
    assert np.any(out > 0)


def test_get_gesture_color():
    """Verify gesture color mapping returns 3-channel BGR tuples."""
    col = get_gesture_color(GESTURE_OPEN_PALM)
    assert isinstance(col, tuple)
    assert len(col) == 3
    assert all(0 <= c <= 255 for c in col)
