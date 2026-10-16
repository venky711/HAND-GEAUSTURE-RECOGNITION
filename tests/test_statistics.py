"""Automated tests for gesture statistics, event recording, and CSV export."""

from __future__ import annotations
import os
import pytest
from src.gesture_classifier import (
    GESTURE_FIST,
    GESTURE_NO_HAND,
    GESTURE_OPEN_PALM,
    GESTURE_VICTORY,
)
from src.gesture_statistics import GestureStatistics


def test_statistics_initial_state():
    """Verify clean initial statistics state."""
    stats = GestureStatistics(min_stable_frames_for_event=3)
    assert stats.get_total_events() == 0
    assert stats.total_frames_processed == 0
    assert len(stats.events_history) == 0
    df = stats.to_dataframe()
    assert len(df) == 0


def test_event_counting_no_per_frame_inflation():
    """Verify that holding the same gesture for 30 consecutive frames increments count exactly once."""
    stats = GestureStatistics(min_stable_frames_for_event=3)

    # Frame 1 and 2: Still building stability
    stats.record_frame(GESTURE_OPEN_PALM, is_stable=True, hand_count=1, confidence=0.95)
    assert stats.get_total_events() == 0

    stats.record_frame(GESTURE_OPEN_PALM, is_stable=True, hand_count=1, confidence=0.95)
    assert stats.get_total_events() == 0

    # Frame 3: Reaches min_stable_frames (3) -> Triggers 1 event
    ev = stats.record_frame(GESTURE_OPEN_PALM, is_stable=True, hand_count=1, confidence=0.95)
    assert ev is not None
    assert stats.get_total_events() == 1
    assert stats.event_counts[GESTURE_OPEN_PALM] == 1

    # Frames 4 to 30: Holding the same gesture must NOT inflate count!
    for _ in range(27):
        ev_subsequent = stats.record_frame(
            GESTURE_OPEN_PALM, is_stable=True, hand_count=1, confidence=0.95
        )
        assert ev_subsequent is None
        assert stats.get_total_events() == 1
        assert stats.event_counts[GESTURE_OPEN_PALM] == 1


def test_event_counting_state_transition():
    """Verify transition from OPEN PALM to VICTORY increments separate counters."""
    stats = GestureStatistics(min_stable_frames_for_event=2)

    # Trigger OPEN PALM event
    stats.record_frame(GESTURE_OPEN_PALM, is_stable=True)
    stats.record_frame(GESTURE_OPEN_PALM, is_stable=True)
    assert stats.event_counts[GESTURE_OPEN_PALM] == 1
    assert stats.event_counts[GESTURE_VICTORY] == 0

    # Transition to VICTORY
    stats.record_frame(GESTURE_VICTORY, is_stable=True)
    stats.record_frame(GESTURE_VICTORY, is_stable=True)
    assert stats.event_counts[GESTURE_OPEN_PALM] == 1
    assert stats.event_counts[GESTURE_VICTORY] == 1
    assert stats.get_total_events() == 2


def test_gesture_reentry_after_no_hand():
    """Verify that removing hand and showing same gesture again registers a second event."""
    stats = GestureStatistics(min_stable_frames_for_event=2)

    # First OPEN PALM
    stats.record_frame(GESTURE_OPEN_PALM, is_stable=True)
    stats.record_frame(GESTURE_OPEN_PALM, is_stable=True)
    assert stats.event_counts[GESTURE_OPEN_PALM] == 1

    # Remove hand
    stats.record_frame(GESTURE_NO_HAND, is_stable=True)

    # Show OPEN PALM again
    stats.record_frame(GESTURE_OPEN_PALM, is_stable=True)
    stats.record_frame(GESTURE_OPEN_PALM, is_stable=True)
    assert stats.event_counts[GESTURE_OPEN_PALM] == 2


def test_statistics_reset():
    """Verify reset clears all recorded data."""
    stats = GestureStatistics(min_stable_frames_for_event=1)
    stats.record_frame(GESTURE_FIST, is_stable=True)
    assert stats.get_total_events() == 1

    stats.reset()
    assert stats.get_total_events() == 0
    assert stats.total_frames_processed == 0
    assert len(stats.events_history) == 0


def test_csv_export(tmp_path):
    """Verify CSV export writes formatted table to disk."""
    stats = GestureStatistics(min_stable_frames_for_event=1)
    stats.record_frame(GESTURE_OPEN_PALM, is_stable=True, hand_count=1, confidence=0.96)
    stats.record_frame(GESTURE_VICTORY, is_stable=True, hand_count=1, confidence=0.94)

    target_csv = str(tmp_path / "gesture_log.csv")
    out_path = stats.export_csv(target_csv)

    assert os.path.exists(out_path)
    with open(out_path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "timestamp,gesture,hand_count,confidence,held_frames" in content
    assert "OPEN PALM" in content
    assert "VICTORY" in content
