"""Dataset management utilities for hand gesture image collection and exploration.

Handles:
- Structured folder layout under `dataset/<ClassName>/`.
- Mapping between disk folder names and canonical studio gesture labels.
- Genuine disk persistence for captured webcam frames and uploaded images.
- Counting, progress tracking, listing, previewing, and deleting dataset images.
"""

from __future__ import annotations

from datetime import datetime
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import uuid

import cv2
import numpy as np

from src.gesture_classifier import (
    GESTURE_FIST,
    GESTURE_FOUR_FINGERS,
    GESTURE_OPEN_PALM,
    GESTURE_POINTING,
    GESTURE_THREE_FINGERS,
    GESTURE_THUMBS_UP,
    GESTURE_VICTORY,
)

DEFAULT_DATASET_DIR = "dataset"
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DEFAULT_TARGET_IMAGES_PER_CLASS = 200

# (folder_name, display_name, canonical_gesture_label)
DEFAULT_GESTURE_CLASSES: List[Tuple[str, str, str]] = [
    ("Fist", "Fist", GESTURE_FIST),
    ("Open_Palm", "Open Palm", GESTURE_OPEN_PALM),
    ("Thumbs_Up", "Thumbs Up", GESTURE_THUMBS_UP),
    ("Peace", "Peace / Victory", GESTURE_VICTORY),
    ("One_Finger", "One Finger", GESTURE_POINTING),
    ("Three_Fingers", "Three Fingers", GESTURE_THREE_FINGERS),
    ("Four_Fingers", "Four Fingers", GESTURE_FOUR_FINGERS),
]

FOLDER_TO_CANONICAL: Dict[str, str] = {
    folder: canonical for folder, _, canonical in DEFAULT_GESTURE_CLASSES
}
FOLDER_TO_DISPLAY: Dict[str, str] = {
    folder: display for folder, display, _ in DEFAULT_GESTURE_CLASSES
}
CANONICAL_TO_FOLDER: Dict[str, str] = {
    canonical: folder for folder, _, canonical in DEFAULT_GESTURE_CLASSES
}


def sanitize_class_folder_name(raw_name: str) -> str:
    """Convert a user-entered gesture name into a safe folder name."""
    cleaned = re.sub(r"[^A-Za-z0-9_\- ]+", "", raw_name.strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned


def folder_to_canonical_label(folder_name: str) -> str:
    """Map a dataset folder name to a canonical gesture label (or uppercase custom name)."""
    if folder_name in FOLDER_TO_CANONICAL:
        return FOLDER_TO_CANONICAL[folder_name]
    return folder_name.replace("_", " ").strip().upper()


def folder_to_display_name(folder_name: str) -> str:
    """Map a dataset folder name to a human-readable display name."""
    if folder_name in FOLDER_TO_DISPLAY:
        return FOLDER_TO_DISPLAY[folder_name]
    return folder_name.replace("_", " ").strip()


def ensure_dataset_dirs(
    dataset_dir: str = DEFAULT_DATASET_DIR,
    class_names: Optional[List[str]] = None,
) -> List[str]:
    """Create the dataset root directory and class subdirectories if they do not exist."""
    os.makedirs(dataset_dir, exist_ok=True)
    targets = class_names or [c[0] for c in DEFAULT_GESTURE_CLASSES]
    created_paths: List[str] = []
    for cls_name in targets:
        safe_name = sanitize_class_folder_name(cls_name)
        if not safe_name:
            continue
        cls_path = os.path.join(dataset_dir, safe_name)
        os.makedirs(cls_path, exist_ok=True)
        created_paths.append(cls_path)
    return created_paths


def list_dataset_classes(
    dataset_dir: str = DEFAULT_DATASET_DIR,
    include_defaults: bool = True,
) -> List[str]:
    """Return ordered list of gesture class folder names."""
    classes: List[str] = []
    if include_defaults:
        classes.extend(folder for folder, _, _ in DEFAULT_GESTURE_CLASSES)

    if os.path.isdir(dataset_dir):
        disk_dirs = sorted(
            entry
            for entry in os.listdir(dataset_dir)
            if os.path.isdir(os.path.join(dataset_dir, entry)) and not entry.startswith(".")
        )
        for d in disk_dirs:
            if d not in classes:
                classes.append(d)
    return classes


def get_class_image_paths(
    class_name: str,
    dataset_dir: str = DEFAULT_DATASET_DIR,
) -> List[str]:
    """Return sorted (newest-first) image file paths inside `dataset_dir/class_name`."""
    class_dir = os.path.join(dataset_dir, class_name)
    if not os.path.isdir(class_dir):
        return []
    paths = [
        os.path.join(class_dir, fname)
        for fname in os.listdir(class_dir)
        if os.path.isfile(os.path.join(class_dir, fname))
        and fname.lower().endswith(SUPPORTED_IMAGE_EXTENSIONS)
    ]
    paths.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return paths


def get_dataset_summary(
    dataset_dir: str = DEFAULT_DATASET_DIR,
    target_per_class: int = DEFAULT_TARGET_IMAGES_PER_CLASS,
    include_defaults: bool = True,
) -> Dict[str, Any]:
    """Compute counts, disk usage, and collection progress across all gesture classes."""
    classes = list_dataset_classes(dataset_dir=dataset_dir, include_defaults=include_defaults)
    per_class: List[Dict[str, Any]] = []
    total_images = 0
    total_bytes = 0
    non_empty_classes = 0

    for cls_name in classes:
        imgs = get_class_image_paths(cls_name, dataset_dir=dataset_dir)
        count = len(imgs)
        cls_bytes = sum(os.path.getsize(p) for p in imgs if os.path.exists(p))
        total_images += count
        total_bytes += cls_bytes
        if count > 0:
            non_empty_classes += 1

        pct = min(1.0, count / max(1, target_per_class))
        per_class.append(
            {
                "folder": cls_name,
                "display_name": folder_to_display_name(cls_name),
                "canonical_label": folder_to_canonical_label(cls_name),
                "count": count,
                "target": target_per_class,
                "progress": pct,
                "size_mb": round(cls_bytes / (1024 * 1024), 2),
            }
        )

    return {
        "dataset_dir": os.path.abspath(dataset_dir),
        "classes": per_class,
        "total_classes": len(classes),
        "non_empty_classes": non_empty_classes,
        "total_images": total_images,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "target_per_class": target_per_class,
    }


def save_dataset_image(
    frame_bgr: np.ndarray,
    class_name: str,
    dataset_dir: str = DEFAULT_DATASET_DIR,
    prefix: str = "img",
) -> str:
    """Save a BGR OpenCV image directly to `dataset_dir/class_name/` and return its path."""
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        raise ValueError("Cannot save empty or invalid image frame.")

    safe_class = sanitize_class_folder_name(class_name)
    if not safe_class:
        raise ValueError(f"Invalid class folder name: {class_name!r}")

    class_dir = os.path.join(dataset_dir, safe_class)
    os.makedirs(class_dir, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    short_id = uuid.uuid4().hex[:6]
    filename = f"{prefix}_{safe_class}_{ts}_{short_id}.jpg"
    filepath = os.path.join(class_dir, filename)

    ok = cv2.imwrite(filepath, frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok or not os.path.exists(filepath):
        raise IOError(f"Failed to write image file to {filepath}")

    return filepath


def save_uploaded_image_bytes(
    image_bytes: bytes,
    class_name: str,
    dataset_dir: str = DEFAULT_DATASET_DIR,
    prefix: str = "upload",
) -> str:
    """Decode uploaded image bytes with OpenCV and save cleanly as JPEG in class folder."""
    arr = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Uploaded file could not be decoded as a valid image.")
    return save_dataset_image(img_bgr, class_name=class_name, dataset_dir=dataset_dir, prefix=prefix)


def delete_dataset_image(
    image_path: str,
    dataset_dir: str = DEFAULT_DATASET_DIR,
) -> bool:
    """Safely delete a single image file inside `dataset_dir`."""
    abs_root = os.path.abspath(dataset_dir)
    abs_target = os.path.abspath(image_path)
    if os.path.commonpath([abs_root, abs_target]) != abs_root:
        raise ValueError("Refusing to delete file outside dataset directory.")
    if os.path.isfile(abs_target):
        os.remove(abs_target)
        return True
    return False


def clear_class_images(
    class_name: str,
    dataset_dir: str = DEFAULT_DATASET_DIR,
) -> int:
    """Delete all image files inside `dataset_dir/class_name` and return count removed."""
    paths = get_class_image_paths(class_name, dataset_dir=dataset_dir)
    removed = 0
    for p in paths:
        if delete_dataset_image(p, dataset_dir=dataset_dir):
            removed += 1
    return removed
