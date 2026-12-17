"""Automated tests for dataset management, ML feature extraction, training, evaluation, and inference."""

from __future__ import annotations

import os
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from src.dataset_manager import (
    clear_class_images,
    DEFAULT_GESTURE_CLASSES,
    delete_dataset_image,
    ensure_dataset_dirs,
    folder_to_canonical_label,
    get_class_image_paths,
    get_dataset_summary,
    save_dataset_image,
)
from src.gesture_classifier import (
    GESTURE_FIST,
    GESTURE_OPEN_PALM,
    GESTURE_THUMBS_UP,
    GESTURE_VICTORY,
    TemporalSmoother,
)
from src.gesture_statistics import GestureStatistics
from src.ml_pipeline import (
    delete_trained_model,
    extract_hand_features,
    get_feature_names,
    is_trained_model_available,
    load_model_metadata,
    load_trained_model,
    predict_gesture_ml,
    train_and_save_model,
    train_gesture_model_from_dataset,
)
from tests.test_gesture_classifier import build_synthetic_hand


def test_dataset_dirs_and_persistence(tmp_path):
    """Verify dataset folder creation, real image saving, summary counting, and deletion."""
    ds_dir = str(tmp_path / "dataset")
    created = ensure_dataset_dirs(dataset_dir=ds_dir)
    assert len(created) == len(DEFAULT_GESTURE_CLASSES)
    for folder_name, _, _ in DEFAULT_GESTURE_CLASSES:
        assert os.path.isdir(os.path.join(ds_dir, folder_name))

    dummy_img = np.full((120, 160, 3), 128, dtype=np.uint8)
    p1 = save_dataset_image(dummy_img, "Fist", dataset_dir=ds_dir)
    p2 = save_dataset_image(dummy_img, "Fist", dataset_dir=ds_dir)
    p3 = save_dataset_image(dummy_img, "Open_Palm", dataset_dir=ds_dir)

    assert os.path.isfile(p1)
    assert os.path.isfile(p2)
    assert os.path.isfile(p3)
    assert len(get_class_image_paths("Fist", dataset_dir=ds_dir)) == 2
    assert len(get_class_image_paths("Open_Palm", dataset_dir=ds_dir)) == 1

    summary = get_dataset_summary(dataset_dir=ds_dir, target_per_class=200)
    assert summary["total_images"] == 3
    assert summary["non_empty_classes"] == 2

    assert delete_dataset_image(p1, dataset_dir=ds_dir) is True
    assert not os.path.exists(p1)
    assert len(get_class_image_paths("Fist", dataset_dir=ds_dir)) == 1

    # Guard against path traversal deletion
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("keep")
    with pytest.raises(ValueError):
        delete_dataset_image(str(outside_file), dataset_dir=ds_dir)

    removed = clear_class_images("Fist", dataset_dir=ds_dir)
    assert removed == 1
    assert len(get_class_image_paths("Fist", dataset_dir=ds_dir)) == 0


def test_feature_extractor_invariance():
    """Verify 82-feature extractor is translation- and scale-invariant."""
    lm = build_synthetic_hand("extended", "extended", "extended", "extended", "extended")
    f_base = extract_hand_features(lm)
    assert f_base is not None
    assert f_base.shape == (len(get_feature_names()),)
    assert f_base.shape == (82,)
    assert np.all(np.isfinite(f_base))

    # Translate & scale around wrist
    wx, wy, wz = lm[0]
    lm_transformed = [
        (wx + 0.18 + (x - wx) * 1.65, wy - 0.12 + (y - wy) * 1.65, wz + 0.05 + (z - wz) * 1.65)
        for (x, y, z) in lm
    ]
    f_trans = extract_hand_features(lm_transformed)
    assert f_trans is not None
    assert np.allclose(f_base, f_trans, atol=1e-4)

    assert extract_hand_features(None) is None
    assert extract_hand_features([(0.1, 0.2, 0.0)] * 10) is None


def test_real_ml_training_evaluation_and_prediction(tmp_path):
    """Train a real Random Forest model, persist to disk, verify metrics, and predict."""
    models_dir = str(tmp_path / "models")
    assert is_trained_model_available(models_dir) is False
    assert load_trained_model(models_dir) is None

    rng = np.random.default_rng(123)
    pose_specs = {
        "Fist": ("curled", "curled", "curled", "curled", "curled"),
        "Open_Palm": ("extended", "extended", "extended", "extended", "extended"),
        "Thumbs_Up": ("thumbs_up", "curled", "curled", "curled", "curled"),
        "Peace": ("curled", "extended", "extended", "curled", "curled"),
    }

    X_rows = []
    y_rows = []
    for folder_cls, spec in pose_specs.items():
        base_lm = build_synthetic_hand(*spec)
        for _ in range(15):
            noisy_lm = [
                (
                    x + float(rng.normal(0.0, 0.005)),
                    y + float(rng.normal(0.0, 0.005)),
                    z + float(rng.normal(0.0, 0.002)),
                )
                for (x, y, z) in base_lm
            ]
            feats = extract_hand_features(noisy_lm)
            assert feats is not None
            X_rows.append(feats)
            y_rows.append(folder_cls)

    X = np.vstack(X_rows)
    y = np.asarray(y_rows)

    result = train_and_save_model(
        X=X,
        y=y,
        models_dir=models_dir,
        algorithm="Random Forest",
        test_size=0.25,
        n_estimators=50,
        random_state=42,
    )

    assert is_trained_model_available(models_dir) is True
    assert os.path.isfile(result["model_path"])
    assert os.path.isfile(result["metadata_path"])

    meta = load_model_metadata(models_dir)
    assert meta is not None
    assert meta["algorithm"] == "Random Forest"
    assert meta["train_samples"] == 45
    assert meta["test_samples"] == 15
    assert meta["test_accuracy"] >= 0.90
    assert meta["f1_weighted"] >= 0.90
    assert len(meta["confusion_matrix"]) == 4
    assert len(meta["per_class_metrics"]) == 4
    assert len(meta["top_features"]) > 0

    bundle = load_trained_model(models_dir)
    assert bundle is not None

    pred_fist = predict_gesture_ml(
        build_synthetic_hand(*pose_specs["Fist"]), bundle
    )
    assert pred_fist["gesture"] == GESTURE_FIST
    assert 0.5 <= pred_fist["confidence"] <= 1.0

    pred_palm = predict_gesture_ml(
        build_synthetic_hand(*pose_specs["Open_Palm"]), bundle
    )
    assert pred_palm["gesture"] == GESTURE_OPEN_PALM

    pred_thumb = predict_gesture_ml(
        build_synthetic_hand(*pose_specs["Thumbs_Up"]), bundle
    )
    assert pred_thumb["gesture"] == GESTURE_THUMBS_UP

    pred_peace = predict_gesture_ml(
        build_synthetic_hand(*pose_specs["Peace"]), bundle
    )
    assert pred_peace["gesture"] == GESTURE_VICTORY

    assert delete_trained_model(models_dir) is True
    assert is_trained_model_available(models_dir) is False


def test_missing_dataset_and_missing_model_errors(tmp_path):
    """Verify explicit, graceful errors when dataset or trained model is missing."""
    empty_ds = str(tmp_path / "empty_dataset")
    with pytest.raises(FileNotFoundError):
        train_gesture_model_from_dataset(dataset_dir=empty_ds)

    ensure_dataset_dirs(dataset_dir=empty_ds)
    with pytest.raises(ValueError, match="No images found"):
        train_gesture_model_from_dataset(dataset_dir=empty_ds)

    # Blank images with no hands should fail cleanly with descriptive message
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    save_dataset_image(blank, "Fist", dataset_dir=empty_ds)
    save_dataset_image(blank, "Open_Palm", dataset_dir=empty_ds)
    with pytest.raises(ValueError, match="could not detect a hand"):
        train_gesture_model_from_dataset(dataset_dir=empty_ds)

    # Predicting without a model must raise ValueError rather than faking results
    with pytest.raises(ValueError, match="not loaded"):
        predict_gesture_ml(build_synthetic_hand(), None)


def test_folder_to_canonical_mapping():
    """Verify standard folder names map cleanly to existing dashboard canonical gesture labels."""
    assert folder_to_canonical_label("Fist") == GESTURE_FIST
    assert folder_to_canonical_label("Open_Palm") == GESTURE_OPEN_PALM
    assert folder_to_canonical_label("Thumbs_Up") == GESTURE_THUMBS_UP
    assert folder_to_canonical_label("Peace") == GESTURE_VICTORY
    assert folder_to_canonical_label("Custom_Wave") == "CUSTOM WAVE"
