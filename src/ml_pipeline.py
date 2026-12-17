"""Real Machine Learning Training, Evaluation & Inference Pipeline.

Implements:
- Scale- and translation-invariant 82-feature hand landmark extractor shared identically
  between dataset image training and live webcam prediction.
- Real OpenCV + MediaPipe image dataset loader (`dataset/<ClassName>/*`).
- Real scikit-learn training pipeline (Random Forest, Extra Trees, RBF SVM) with stratified
  train/test split, precision, recall, F1 score, and confusion matrix computation.
- Persistent model & metadata serialization in `models/`.
"""

from __future__ import annotations

from datetime import datetime
import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.dataset_manager import (
    DEFAULT_DATASET_DIR,
    folder_to_canonical_label,
    folder_to_display_name,
    get_class_image_paths,
    list_dataset_classes,
)
from src.hand_detector import HandDetector
from src.utils import (
    calculate_angle,
    calculate_hand_scale,
    euclidean_distance,
    extract_coords,
    INDEX_FINGER_DIP,
    INDEX_FINGER_MCP,
    INDEX_FINGER_PIP,
    INDEX_FINGER_TIP,
    MIDDLE_FINGER_MCP,
    MIDDLE_FINGER_PIP,
    MIDDLE_FINGER_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_FINGER_MCP,
    RING_FINGER_PIP,
    RING_FINGER_TIP,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    validate_landmarks,
    WRIST,
)

logger = logging.getLogger(__name__)

DEFAULT_MODELS_DIR = "models"
MODEL_FILENAME = "gesture_model.joblib"
METADATA_FILENAME = "model_metadata.json"
FEATURE_SCHEMA_VERSION = "v1_landmarks_82"

SUPPORTED_ML_ALGORITHMS = [
    "Random Forest",
    "Extra Trees",
    "SVM (RBF Kernel)",
]


def get_feature_names() -> List[str]:
    """Return ordered human-readable names for the 82 hand landmark features."""
    names: List[str] = []
    for lm_idx in range(1, 21):
        names.extend([f"lm{lm_idx}_dx", f"lm{lm_idx}_dy", f"lm{lm_idx}_dz"])

    for tip_idx in (THUMB_TIP, INDEX_FINGER_TIP, MIDDLE_FINGER_TIP, RING_FINGER_TIP, PINKY_TIP):
        names.append(f"dist_wrist_lm{tip_idx}")
    for tip_idx in (INDEX_FINGER_TIP, MIDDLE_FINGER_TIP, RING_FINGER_TIP, PINKY_TIP):
        names.append(f"dist_thumb_lm{tip_idx}")
    names.append("dist_thumb_index_mcp")
    names.extend(["dist_idx_mid_tips", "dist_mid_ring_tips", "dist_ring_pinky_tips"])

    names.extend(
        [
            "angle_thumb_mcp",
            "angle_thumb_ip",
            "angle_index_pip",
            "angle_index_dip",
            "angle_index_full",
            "angle_middle_full",
            "angle_ring_full",
            "angle_pinky_full",
            "thumb_tip_wrist_dy",
        ]
    )
    return names


def extract_hand_features(landmarks: Optional[Sequence[Any]]) -> Optional[np.ndarray]:
    """Extract an 82-dimensional translation- and scale-invariant feature vector.

    Used identically during both offline image training and live webcam inference.

    Features:
    - 60 normalized (dx, dy, dz) coordinates for landmarks 1..20 centered at WRIST (0)
      and divided by palm scale (WRIST -> MIDDLE_FINGER_MCP distance).
    - 13 palm-scale normalized Euclidean pairwise distances (wrist->tips, thumb->tips,
      thumb->index MCP, adjacent fingertips).
    - 8 normalized joint flexion angles (angle / 180.0).
    - 1 normalized vertical thumb-to-wrist offset.
    """
    if landmarks is None or not validate_landmarks(landmarks):
        return None

    coords = [extract_coords(pt) for pt in landmarks]
    wx, wy, wz = coords[WRIST]
    scale = calculate_hand_scale(coords)

    features: List[float] = []

    # 1. Normalized relative 3D coordinates (landmarks 1..20 -> 60 features)
    for idx in range(1, 21):
        lx, ly, lz = coords[idx]
        features.append((lx - wx) / scale)
        features.append((ly - wy) / scale)
        features.append((lz - wz) / scale)

    # 2. Normalized pairwise distances (13 features)
    tip_indices = (THUMB_TIP, INDEX_FINGER_TIP, MIDDLE_FINGER_TIP, RING_FINGER_TIP, PINKY_TIP)
    for tip_idx in tip_indices:
        features.append(euclidean_distance(coords[WRIST], coords[tip_idx]) / scale)

    for tip_idx in (INDEX_FINGER_TIP, MIDDLE_FINGER_TIP, RING_FINGER_TIP, PINKY_TIP):
        features.append(euclidean_distance(coords[THUMB_TIP], coords[tip_idx]) / scale)

    features.append(euclidean_distance(coords[THUMB_TIP], coords[INDEX_FINGER_MCP]) / scale)
    features.append(euclidean_distance(coords[INDEX_FINGER_TIP], coords[MIDDLE_FINGER_TIP]) / scale)
    features.append(euclidean_distance(coords[MIDDLE_FINGER_TIP], coords[RING_FINGER_TIP]) / scale)
    features.append(euclidean_distance(coords[RING_FINGER_TIP], coords[PINKY_TIP]) / scale)

    # 3. Joint angles normalized to [0.0, 1.0] (8 features)
    angle_triplets = [
        (THUMB_CMC, THUMB_MCP, THUMB_IP),
        (THUMB_MCP, THUMB_IP, THUMB_TIP),
        (INDEX_FINGER_MCP, INDEX_FINGER_PIP, INDEX_FINGER_DIP),
        (INDEX_FINGER_PIP, INDEX_FINGER_DIP, INDEX_FINGER_TIP),
        (INDEX_FINGER_MCP, INDEX_FINGER_PIP, INDEX_FINGER_TIP),
        (MIDDLE_FINGER_MCP, MIDDLE_FINGER_PIP, MIDDLE_FINGER_TIP),
        (RING_FINGER_MCP, RING_FINGER_PIP, RING_FINGER_TIP),
        (PINKY_MCP, PINKY_PIP, PINKY_TIP),
    ]
    for a_idx, b_idx, c_idx in angle_triplets:
        features.append(calculate_angle(coords[a_idx], coords[b_idx], coords[c_idx]) / 180.0)

    # 4. Thumb vertical orientation relative to wrist (1 feature)
    features.append((coords[THUMB_TIP][1] - wy) / scale)

    vec = np.asarray(features, dtype=np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def extract_features_from_image(
    image_path: str,
    detector: HandDetector,
    max_dim: int = 1280,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Load an image from disk with OpenCV, detect hand via MediaPipe, and extract features."""
    img_bgr = cv2.imread(image_path)
    if img_bgr is None or img_bgr.size == 0:
        return None, "unreadable_image"

    h, w = img_bgr.shape[:2]
    if max(h, w) > max_dim:
        ratio = max_dim / float(max(h, w))
        img_bgr = cv2.resize(
            img_bgr,
            (max(1, int(w * ratio)), max(1, int(h * ratio))),
            interpolation=cv2.INTER_AREA,
        )

    hands = detector.process_frame(img_bgr)
    if not hands:
        return None, "no_hand_detected"

    feats = extract_hand_features(hands[0]["landmarks"])
    if feats is None:
        return None, "invalid_landmarks"
    return feats, None


def load_dataset_features(
    dataset_dir: str = DEFAULT_DATASET_DIR,
    min_detection_confidence: float = 0.5,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    log_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Scan `dataset_dir`, extract MediaPipe features from all valid images, and build X, y."""
    def _log(msg: str) -> None:
        if log_callback is not None:
            log_callback(msg)

    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            f"Dataset folder '{dataset_dir}' does not exist. Please collect gesture images first."
        )

    class_folders = list_dataset_classes(dataset_dir=dataset_dir, include_defaults=False)
    image_items: List[Tuple[str, str]] = []
    class_file_counts: Dict[str, int] = {}

    for cls_folder in class_folders:
        paths = get_class_image_paths(cls_folder, dataset_dir=dataset_dir)
        if paths:
            class_file_counts[cls_folder] = len(paths)
            for p in paths:
                image_items.append((cls_folder, p))

    if not image_items:
        raise ValueError(
            f"No images found inside '{dataset_dir}'. Collect images in Dataset Studio before training."
        )

    _log(
        f"Found {len(image_items)} image(s) across {len(class_file_counts)} class folder(s): "
        + ", ".join(f"{k}={v}" for k, v in class_file_counts.items())
    )

    detector = HandDetector(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=0.5,
    )

    features_list: List[np.ndarray] = []
    labels_list: List[str] = []
    skipped_unreadable = 0
    skipped_no_hand = 0
    per_class_valid: Dict[str, int] = {cls_name: 0 for cls_name in class_file_counts}

    total = len(image_items)
    try:
        for idx, (cls_folder, img_path) in enumerate(image_items):
            feats, err_reason = extract_features_from_image(img_path, detector)
            if feats is not None:
                features_list.append(feats)
                labels_list.append(cls_folder)
                per_class_valid[cls_folder] = per_class_valid.get(cls_folder, 0) + 1
            else:
                if err_reason == "no_hand_detected":
                    skipped_no_hand += 1
                else:
                    skipped_unreadable += 1

            if progress_callback is not None and (idx % 5 == 0 or idx == total - 1):
                pct = 0.70 * ((idx + 1) / total)
                progress_callback(pct, f"Extracting hand landmarks ({idx + 1}/{total} images)...")
    finally:
        detector.close()

    _log(
        f"Feature extraction complete: {len(features_list)} valid samples extracted, "
        f"{skipped_no_hand} skipped (no hand detected), {skipped_unreadable} unreadable."
    )

    if not features_list:
        raise ValueError(
            "MediaPipe could not detect a hand in any of the collected dataset images. "
            "Ensure hands are clearly visible and well-lit when collecting images."
        )

    X = np.vstack(features_list)
    y = np.asarray(labels_list)

    return {
        "X": X,
        "y": y,
        "total_images_scanned": total,
        "valid_samples": len(features_list),
        "skipped_no_hand": skipped_no_hand,
        "skipped_unreadable": skipped_unreadable,
        "per_class_total": class_file_counts,
        "per_class_valid": per_class_valid,
    }


def build_classifier(
    algorithm: str = "Random Forest",
    n_estimators: int = 150,
    random_state: int = 42,
) -> Any:
    """Instantiate the requested scikit-learn classifier."""
    if algorithm == "Random Forest":
        return RandomForestClassifier(
            n_estimators=int(n_estimators),
            random_state=int(random_state),
            class_weight="balanced",
            n_jobs=-1,
        )
    if algorithm == "Extra Trees":
        return ExtraTreesClassifier(
            n_estimators=int(n_estimators),
            random_state=int(random_state),
            class_weight="balanced",
            n_jobs=-1,
        )
    if algorithm == "SVM (RBF Kernel)":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svc",
                    SVC(
                        kernel="rbf",
                        C=5.0,
                        gamma="scale",
                        probability=True,
                        class_weight="balanced",
                        random_state=int(random_state),
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported ML algorithm: {algorithm}")


def train_and_save_model(
    X: np.ndarray,
    y: np.ndarray,
    models_dir: str = DEFAULT_MODELS_DIR,
    algorithm: str = "Random Forest",
    test_size: float = 0.2,
    n_estimators: int = 150,
    random_state: int = 42,
    extraction_stats: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    log_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Split `(X, y)`, train classifier, evaluate real metrics, and save to `models/`."""
    def _log(msg: str) -> None:
        if log_callback is not None:
            log_callback(msg)

    unique_classes, class_counts = np.unique(y, return_counts=True)
    if len(unique_classes) < 2:
        raise ValueError(
            f"At least 2 gesture classes with valid hand samples are required to train a classifier "
            f"(currently found {len(unique_classes)}: {list(unique_classes)})."
        )

    too_small = {str(cls): int(cnt) for cls, cnt in zip(unique_classes, class_counts) if cnt < 2}
    if too_small:
        raise ValueError(
            f"Every class must have at least 2 valid hand images for train/test splitting. "
            f"Classes with too few valid samples: {too_small}"
        )

    n_samples = len(y)
    n_classes = len(unique_classes)
    # Ensure test set has at least one sample per class when stratifying
    min_test_samples = max(n_classes, int(round(n_samples * float(test_size))))
    if n_samples - min_test_samples < n_classes:
        raise ValueError(
            f"Not enough total valid samples ({n_samples}) across {n_classes} classes "
            f"for stratified train/test splitting. Collect at least {n_classes * 4} valid images."
        )

    if progress_callback is not None:
        progress_callback(0.75, "Splitting dataset into stratified Train / Test sets...")

    stratify_target = y if min(class_counts) >= 2 else None
    actual_test_count = max(n_classes, int(round(n_samples * float(test_size))))
    actual_test_ratio = min(0.5, actual_test_count / float(n_samples))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=actual_test_ratio,
        random_state=int(random_state),
        stratify=stratify_target,
    )
    _log(f"Stratified split: {len(X_train)} training samples, {len(X_test)} testing samples.")

    if progress_callback is not None:
        progress_callback(0.82, f"Training {algorithm} classifier...")

    estimator = build_classifier(
        algorithm=algorithm,
        n_estimators=n_estimators,
        random_state=random_state,
    )
    estimator.fit(X_train, y_train)
    _log(f"Model training complete ({algorithm}).")

    if progress_callback is not None:
        progress_callback(0.92, "Computing training & testing metrics and confusion matrix...")

    y_train_pred = estimator.predict(X_train)
    y_test_pred = estimator.predict(X_test)

    train_acc = float(accuracy_score(y_train, y_train_pred))
    test_acc = float(accuracy_score(y_test, y_test_pred))

    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_test, y_test_pred, average="weighted", zero_division=0
    )
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_test, y_test_pred, average="macro", zero_division=0
    )

    class_labels = sorted([str(c) for c in unique_classes])
    prec_cls, rec_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_test, y_test_pred, labels=class_labels, zero_division=0
    )
    cm = confusion_matrix(y_test, y_test_pred, labels=class_labels)

    per_class_metrics: List[Dict[str, Any]] = []
    for i, cls_name in enumerate(class_labels):
        per_class_metrics.append(
            {
                "folder": cls_name,
                "display_name": folder_to_display_name(cls_name),
                "canonical_label": folder_to_canonical_label(cls_name),
                "precision": round(float(prec_cls[i]), 4),
                "recall": round(float(rec_cls[i]), 4),
                "f1_score": round(float(f1_cls[i]), 4),
                "test_support": int(sup_cls[i]),
                "total_valid_samples": int(np.sum(y == cls_name)),
            }
        )

    top_features: List[Dict[str, Any]] = []
    if hasattr(estimator, "feature_importances_"):
        feature_names = get_feature_names()
        importances = estimator.feature_importances_
        ranked_idx = np.argsort(importances)[::-1][:12]
        for idx in ranked_idx:
            fname = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
            top_features.append(
                {"feature": fname, "importance": round(float(importances[idx]), 5)}
            )

    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, MODEL_FILENAME)
    metadata_path = os.path.join(models_dir, METADATA_FILENAME)

    trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    model_bundle = {
        "estimator": estimator,
        "algorithm": algorithm,
        "class_labels": class_labels,
        "feature_schema": FEATURE_SCHEMA_VERSION,
        "n_features": int(X.shape[1]),
        "trained_at": trained_at,
        "folder_to_canonical": {c: folder_to_canonical_label(c) for c in class_labels},
    }
    joblib.dump(model_bundle, model_path)

    metadata: Dict[str, Any] = {
        "algorithm": algorithm,
        "trained_at": trained_at,
        "feature_schema": FEATURE_SCHEMA_VERSION,
        "n_features": int(X.shape[1]),
        "n_estimators": int(n_estimators) if algorithm != "SVM (RBF Kernel)" else None,
        "test_size_requested": float(test_size),
        "test_size_actual": round(float(len(X_test) / n_samples), 4),
        "random_state": int(random_state),
        "total_valid_samples": int(n_samples),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "class_labels": class_labels,
        "class_display_names": [folder_to_display_name(c) for c in class_labels],
        "train_accuracy": round(train_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "precision_weighted": round(float(prec_w), 4),
        "recall_weighted": round(float(rec_w), 4),
        "f1_weighted": round(float(f1_w), 4),
        "precision_macro": round(float(prec_m), 4),
        "recall_macro": round(float(rec_m), 4),
        "f1_macro": round(float(f1_m), 4),
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "top_features": top_features,
        "extraction_stats": {
            "total_images_scanned": extraction_stats.get("total_images_scanned", int(n_samples))
            if extraction_stats
            else int(n_samples),
            "valid_samples": int(n_samples),
            "skipped_no_hand": extraction_stats.get("skipped_no_hand", 0)
            if extraction_stats
            else 0,
            "skipped_unreadable": extraction_stats.get("skipped_unreadable", 0)
            if extraction_stats
            else 0,
        },
        "model_path": os.path.abspath(model_path),
        "model_size_kb": round(os.path.getsize(model_path) / 1024.0, 2),
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    _log(
        f"Saved trained model to '{model_path}' "
        f"(Train Acc: {train_acc:.2%}, Test Acc: {test_acc:.2%}, F1: {float(f1_w):.2%})."
    )
    if progress_callback is not None:
        progress_callback(1.0, "Training & evaluation complete!")

    return {
        "model_bundle": model_bundle,
        "metadata": metadata,
        "model_path": model_path,
        "metadata_path": metadata_path,
    }


def train_gesture_model_from_dataset(
    dataset_dir: str = DEFAULT_DATASET_DIR,
    models_dir: str = DEFAULT_MODELS_DIR,
    algorithm: str = "Random Forest",
    test_size: float = 0.2,
    n_estimators: int = 150,
    random_state: int = 42,
    min_detection_confidence: float = 0.5,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    log_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Full end-to-end pipeline: load images from `dataset_dir`, extract landmarks, train, evaluate & save."""
    loaded = load_dataset_features(
        dataset_dir=dataset_dir,
        min_detection_confidence=min_detection_confidence,
        progress_callback=progress_callback,
        log_callback=log_callback,
    )
    return train_and_save_model(
        X=loaded["X"],
        y=loaded["y"],
        models_dir=models_dir,
        algorithm=algorithm,
        test_size=test_size,
        n_estimators=n_estimators,
        random_state=random_state,
        extraction_stats=loaded,
        progress_callback=progress_callback,
        log_callback=log_callback,
    )


def get_model_paths(models_dir: str = DEFAULT_MODELS_DIR) -> Tuple[str, str]:
    """Return `(model_joblib_path, metadata_json_path)`."""
    return (
        os.path.join(models_dir, MODEL_FILENAME),
        os.path.join(models_dir, METADATA_FILENAME),
    )


def is_trained_model_available(models_dir: str = DEFAULT_MODELS_DIR) -> bool:
    """Return True if a serialized trained ML model file exists on disk."""
    model_path, _ = get_model_paths(models_dir)
    return os.path.isfile(model_path)


def get_model_mtime(models_dir: str = DEFAULT_MODELS_DIR) -> float:
    """Return modification timestamp of saved model (0.0 if missing) for cache invalidation."""
    model_path, _ = get_model_paths(models_dir)
    if os.path.isfile(model_path):
        return float(os.path.getmtime(model_path))
    return 0.0


def load_trained_model(models_dir: str = DEFAULT_MODELS_DIR) -> Optional[Dict[str, Any]]:
    """Load saved ML model bundle from disk, returning None if unavailable or invalid."""
    model_path, _ = get_model_paths(models_dir)
    if not os.path.isfile(model_path):
        return None
    try:
        bundle = joblib.load(model_path)
        if not isinstance(bundle, dict) or "estimator" not in bundle:
            return None
        return bundle
    except Exception as exc:
        logger.error("Failed to load trained ML model from %s: %s", model_path, exc)
        return None


def load_model_metadata(models_dir: str = DEFAULT_MODELS_DIR) -> Optional[Dict[str, Any]]:
    """Load saved model evaluation metadata JSON from disk, returning None if missing."""
    _, metadata_path = get_model_paths(models_dir)
    if not os.path.isfile(metadata_path):
        return None
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.error("Failed to load model metadata from %s: %s", metadata_path, exc)
        return None


def delete_trained_model(models_dir: str = DEFAULT_MODELS_DIR) -> bool:
    """Delete saved ML model and metadata files from `models_dir`."""
    model_path, metadata_path = get_model_paths(models_dir)
    removed = False
    for path in (model_path, metadata_path):
        if os.path.isfile(path):
            os.remove(path)
            removed = True
    return removed


def predict_gesture_ml(
    landmarks: Optional[Sequence[Any]],
    model_bundle: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Predict gesture label & probability confidence using the trained ML model."""
    if model_bundle is None or "estimator" not in model_bundle:
        raise ValueError("Trained ML model is not loaded.")

    features = extract_hand_features(landmarks)
    if features is None:
        return {
            "gesture": "NO HAND DETECTED",
            "raw_class": "NO HAND DETECTED",
            "confidence": 0.0,
            "probabilities": {},
            "explanation": "No valid 21-point hand landmarks available for ML inference.",
            "engine": "ml",
        }

    estimator = model_bundle["estimator"]
    X_sample = features.reshape(1, -1)

    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(X_sample)[0]
        classes = [str(c) for c in estimator.classes_]
        best_idx = int(np.argmax(probs))
        raw_class = classes[best_idx]
        confidence = float(probs[best_idx])
        prob_map = {classes[i]: round(float(probs[i]), 4) for i in range(len(classes))}
    else:
        raw_class = str(estimator.predict(X_sample)[0])
        confidence = 1.0
        prob_map = {raw_class: 1.0}

    label_map = model_bundle.get("folder_to_canonical", {})
    canonical_label = label_map.get(raw_class, folder_to_canonical_label(raw_class))
    algo = model_bundle.get("algorithm", "ML Classifier")

    return {
        "gesture": canonical_label,
        "raw_class": raw_class,
        "display_name": folder_to_display_name(raw_class),
        "confidence": confidence,
        "probabilities": prob_map,
        "explanation": f"{algo} prediction for '{folder_to_display_name(raw_class)}' ({confidence * 100:.1f}% probability).",
        "engine": "ml",
    }
