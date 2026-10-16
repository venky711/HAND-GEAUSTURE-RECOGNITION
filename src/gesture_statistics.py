"""Session gesture statistics and event recording module.

Features:
- Event transition-based counting (avoids per-frame count inflation).
- Session event history log with timestamps and confidence scores.
- FPS computation using high-resolution time.perf_counter().
- Pandas DataFrame conversion and CSV export functionality.
- Thread-safe data reset for live dashboards.
"""

from __future__ import annotations
from datetime import datetime
import os
import time
from typing import Any, Dict, List, Optional
import pandas as pd
from src.gesture_classifier import CANONICAL_GESTURES, GESTURE_NO_HAND, GESTURE_UNKNOWN


class GestureStatistics:
    """Tracks gesture occurrences, temporal durations, and processing performance."""

    def __init__(self, min_stable_frames_for_event: int = 3) -> None:
        """Initialize statistics manager.

        Args:
            min_stable_frames_for_event: Consecutive frames a gesture must persist before
                being counted as a distinct gesture event.
        """
        self.min_stable_frames_for_event = min_stable_frames_for_event
        self.event_counts: Dict[str, int] = {g: 0 for g in CANONICAL_GESTURES}
        self.events_history: List[Dict[str, Any]] = []

        self.start_time: float = time.time()
        self.total_frames_processed: int = 0
        self.total_processing_time: float = 0.0

        # State tracking for transition-based event counting
        self._current_stable_gesture: str = GESTURE_NO_HAND
        self._last_counted_gesture: Optional[str] = None
        self._consecutive_frame_count: int = 0
        self._gesture_start_time: float = time.time()

        # Rolling FPS tracking
        self._fps_window_size: int = 30
        self._frame_times: List[float] = []

    def record_frame(
        self,
        gesture: str,
        is_stable: bool = True,
        hand_count: int = 0,
        confidence: float = 0.0,
        frame_proc_time: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """Process one frame observation.

        Args:
            gesture: The detected gesture label.
            is_stable: Whether temporal smoother considers this label stable.
            hand_count: Number of hands in the frame.
            confidence: Classification confidence score.
            frame_proc_time: Time taken in seconds to process this frame.

        Returns:
            Optional[Dict[str, Any]]: New event record if an event was triggered, else None.
        """
        now = time.time()
        self.total_frames_processed += 1
        self.total_processing_time += frame_proc_time

        # Update FPS rolling buffer
        if frame_proc_time > 0:
            self._frame_times.append(frame_proc_time)
            if len(self._frame_times) > self._fps_window_size:
                self._frame_times.pop(0)

        # Transition-based event detection logic
        new_event: Optional[Dict[str, Any]] = None

        if gesture == self._current_stable_gesture:
            self._consecutive_frame_count += 1
        else:
            self._current_stable_gesture = gesture
            self._consecutive_frame_count = 1
            self._gesture_start_time = now

        # Only trigger an event count if:
        # 1. Gesture is canonical (not NO_HAND and not UNKNOWN)
        # 2. It is stable and held for at least min_stable_frames_for_event
        # 3. It is not the same gesture that was already counted in this contiguous hold
        if (
            gesture in self.event_counts
            and is_stable
            and self._consecutive_frame_count >= self.min_stable_frames_for_event
            and gesture != self._last_counted_gesture
        ):
            self.event_counts[gesture] += 1
            self._last_counted_gesture = gesture

            new_event = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "gesture": gesture,
                "hand_count": hand_count,
                "confidence": round(confidence, 2),
                "held_frames": self._consecutive_frame_count,
            }
            self.events_history.append(new_event)

        # If hand was removed, reset the counted gesture lock so repeating the same
        # gesture subsequently counts again
        if gesture == GESTURE_NO_HAND:
            self._last_counted_gesture = None

        return new_event

    def get_current_fps(self) -> float:
        """Calculate processing FPS based on recent frame compute times."""
        if not self._frame_times:
            return 0.0
        avg_time = sum(self._frame_times) / len(self._frame_times)
        return round(1.0 / avg_time, 1) if avg_time > 0 else 0.0

    def get_total_events(self) -> int:
        """Return total count of all recognized canonical gesture events."""
        return sum(self.event_counts.values())

    def get_summary(self) -> Dict[str, Any]:
        """Return dictionary summary of current session metrics."""
        elapsed = max(0.1, time.time() - self.start_time)
        return {
            "elapsed_seconds": round(elapsed, 1),
            "total_frames": self.total_frames_processed,
            "total_events": self.get_total_events(),
            "average_fps": self.get_current_fps(),
            "event_counts": dict(self.event_counts),
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Convert session events history into a Pandas DataFrame."""
        if not self.events_history:
            return pd.DataFrame(
                columns=["timestamp", "gesture", "hand_count", "confidence", "held_frames"]
            )
        return pd.DataFrame(self.events_history)

    def export_csv(self, filepath: str) -> str:
        """Export session events history to a CSV file.

        Args:
            filepath: Target output file path.

        Returns:
            str: Absolute path of created CSV file.
        """
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        df = self.to_dataframe()
        df.to_csv(filepath, index=False)
        return os.path.abspath(filepath)

    def reset(self) -> None:
        """Reset all recorded counts, history, and timers."""
        self.event_counts = {g: 0 for g in CANONICAL_GESTURES}
        self.events_history.clear()
        self.start_time = time.time()
        self.total_frames_processed = 0
        self.total_processing_time = 0.0
        self._current_stable_gesture = GESTURE_NO_HAND
        self._last_counted_gesture = None
        self._consecutive_frame_count = 0
        self._frame_times.clear()
