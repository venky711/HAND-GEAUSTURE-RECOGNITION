"""Streamlit UI pages for Dataset Collection, Dataset Explorer, ML Model Training,
Model Evaluation, and Trained Model Status.

Reuses the existing GESTURE AI Studio 3D dark glassmorphism design system,
metric cards, empty states, and Plotly dark charts without altering existing pages.
"""

from __future__ import annotations

from datetime import datetime
import os
import time
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.camera import CameraManager
from src.dataset_manager import (
    clear_class_images,
    DEFAULT_DATASET_DIR,
    DEFAULT_GESTURE_CLASSES,
    DEFAULT_TARGET_IMAGES_PER_CLASS,
    delete_dataset_image,
    ensure_dataset_dirs,
    folder_to_display_name,
    get_class_image_paths,
    get_dataset_summary,
    list_dataset_classes,
    sanitize_class_folder_name,
    save_dataset_image,
    save_uploaded_image_bytes,
)
from src.hand_detector import HandDetector
from src.ml_pipeline import (
    DEFAULT_MODELS_DIR,
    delete_trained_model,
    is_trained_model_available,
    load_model_metadata,
    load_trained_model,
    predict_gesture_ml,
    SUPPORTED_ML_ALGORITHMS,
    train_gesture_model_from_dataset,
)
from src.ui_components import render_empty_state, render_metric_card_dark
from src.visualization import draw_corner_bounding_box, draw_styled_landmarks


def _release_shared_camera() -> None:
    """Safely release any active camera handle stored in session state."""
    st.session_state.camera_running = False
    st.session_state.dataset_cam_running = False
    if st.session_state.get("camera") is not None:
        try:
            st.session_state.camera.release()
        except Exception:
            pass
        st.session_state.camera = None


def render_trained_model_status_banner(models_dir: str = DEFAULT_MODELS_DIR) -> None:
    """Render a compact Trained Model Status KPI row matching studio dark glassmorphism."""
    model_exists = is_trained_model_available(models_dir)
    meta = load_model_metadata(models_dir) if model_exists else None

    if model_exists and meta:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                render_metric_card_dark("Trained Model Status", "READY", color="#22C55E"),
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                render_metric_card_dark(
                    "Test Accuracy",
                    f"{meta.get('test_accuracy', 0.0) * 100:.1f}%",
                    color="#00E5FF",
                ),
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                render_metric_card_dark(
                    "Weighted F1 Score",
                    f"{meta.get('f1_weighted', 0.0) * 100:.1f}%",
                    color="#6366F1",
                ),
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                render_metric_card_dark(
                    "Trained Classes",
                    len(meta.get("class_labels", [])),
                    color="#F59E0B",
                ),
                unsafe_allow_html=True,
            )
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                render_metric_card_dark("Trained Model Status", "NOT TRAINED", color="#F59E0B"),
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                render_metric_card_dark("Test Accuracy", "—", color="#9AAAC0"),
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                render_metric_card_dark("Weighted F1 Score", "—", color="#9AAAC0"),
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                render_metric_card_dark("Trained Classes", "0", color="#9AAAC0"),
                unsafe_allow_html=True,
            )


# ===================== DATASET STUDIO PAGE =====================

def render_dataset_studio_page(
    dataset_dir: str = DEFAULT_DATASET_DIR,
) -> None:
    """Render the Dataset Collection & Dataset Explorer studio page."""
    st.markdown("### 📸 Dataset Collection & Explorer Studio")
    st.caption(
        "Capture labeled hand gesture images from your webcam, organize them into `dataset/<Class>/` folders, "
        "inspect collected samples, and prune unwanted images."
    )

    ensure_dataset_dirs(dataset_dir=dataset_dir)

    tab_collect, tab_explore = st.tabs(["🎥 Dataset Collection", "🗂️ Dataset Explorer"])

    # -------------------- TAB 1: DATASET COLLECTION --------------------
    with tab_collect:
        all_classes = list_dataset_classes(dataset_dir=dataset_dir, include_defaults=True)

        col_ctrl, col_prog = st.columns([1.45, 1.0], gap="large")

        with col_ctrl:
            st.markdown("#### 1️⃣ Select Gesture Class & Capture Mode")

            sel_col1, sel_col2 = st.columns([1.4, 1.0])
            with sel_col1:
                selected_class = st.selectbox(
                    "Target Gesture Label",
                    all_classes,
                    format_func=lambda c: f"{folder_to_display_name(c)}  ({c}/)",
                    key="ds_selected_class",
                )
            with sel_col2:
                target_count = st.number_input(
                    "Target Images / Class",
                    min_value=10,
                    max_value=2000,
                    value=int(st.session_state.get("ds_target_per_class", DEFAULT_TARGET_IMAGES_PER_CLASS)),
                    step=25,
                    key="ds_target_per_class",
                    help="Recommended: 200–300 images per class, though fewer or more are supported.",
                )

            with st.expander("➕ Add Custom Gesture Class Folder", expanded=False):
                new_cls_col1, new_cls_col2 = st.columns([2, 1])
                with new_cls_col1:
                    new_cls_raw = st.text_input(
                        "New Gesture Name",
                        placeholder="e.g. Rock_On or OK_Sign",
                        key="ds_new_class_input",
                    )
                with new_cls_col2:
                    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                    if st.button("Create Folder", use_container_width=True, key="ds_create_class_btn"):
                        safe_new = sanitize_class_folder_name(new_cls_raw)
                        if not safe_new:
                            st.warning("Enter a valid alphanumeric gesture name.")
                        else:
                            ensure_dataset_dirs(dataset_dir=dataset_dir, class_names=[safe_new])
                            st.toast(f"Created class folder: dataset/{safe_new}/")
                            st.rerun()

            st.markdown("---")
            st.markdown("#### 2️⃣ Webcam Image Collector")

            btn_c1, btn_c2, btn_c3 = st.columns(3)
            with btn_c1:
                if not st.session_state.get("dataset_cam_running", False):
                    if st.button(
                        "⚡ START COLLECTOR CAM",
                        type="primary",
                        use_container_width=True,
                        key="ds_start_cam_btn",
                    ):
                        # Release live recognition camera if it was open
                        if st.session_state.get("camera_running", False) or st.session_state.get("camera") is not None:
                            _release_shared_camera()
                        st.session_state.dataset_cam_running = True
                        st.session_state.dataset_cam_error = None
                        st.rerun()
                else:
                    if st.button(
                        "🛑 STOP COLLECTOR CAM",
                        type="primary",
                        use_container_width=True,
                        key="ds_stop_cam_btn",
                    ):
                        _release_shared_camera()
                        st.rerun()

            with btn_c2:
                capture_single_clicked = st.button(
                    "📸 Capture 1 Image",
                    use_container_width=True,
                    key="ds_capture_single_btn",
                )

            with btn_c3:
                capture_batch_clicked = st.button(
                    "🚀 Start Batch Capture",
                    use_container_width=True,
                    key="ds_capture_batch_btn",
                )

            opt_c1, opt_c2, opt_c3 = st.columns(3)
            with opt_c1:
                batch_count = st.number_input(
                    "Batch Size (images)",
                    min_value=5,
                    max_value=300,
                    value=50,
                    step=10,
                    key="ds_batch_size",
                )
            with opt_c2:
                capture_delay_ms = st.slider(
                    "Interval (ms)",
                    min_value=30,
                    max_value=500,
                    value=80,
                    step=10,
                    key="ds_capture_delay_ms",
                )
            with opt_c3:
                require_hand = st.checkbox(
                    "Require Hand Detected",
                    value=True,
                    key="ds_require_hand",
                    help="Skip frames where MediaPipe detects no hand so dataset stays clean.",
                )

            if capture_single_clicked:
                raw_frame = st.session_state.get("dataset_last_raw_frame")
                hand_ok = st.session_state.get("dataset_last_hand_detected", False)
                if raw_frame is None:
                    st.warning("Start the Collector Camera first before capturing images.")
                elif require_hand and not hand_ok:
                    st.warning("No hand detected in the latest frame. Place your hand in view or uncheck 'Require Hand Detected'.")
                else:
                    saved_path = save_dataset_image(raw_frame, selected_class, dataset_dir=dataset_dir)
                    st.session_state.dataset_last_saved_path = saved_path
                    st.toast(f"Saved {os.path.basename(saved_path)} to {selected_class}/")
                    st.rerun()

            if capture_batch_clicked:
                if not st.session_state.get("dataset_cam_running", False):
                    st.warning("Click '⚡ START COLLECTOR CAM' first to begin batch capture.")
                else:
                    st.session_state.dataset_batch_requested = int(batch_count)
                    st.rerun()

            ds_video_placeholder = st.empty()
            ds_batch_status = st.empty()

            # Upload Images Option (works offline even without webcam)
            with st.expander("📤 Upload Existing Images to Dataset Class", expanded=False):
                uploaded_imgs = st.file_uploader(
                    f"Add images directly to `dataset/{selected_class}/`",
                    type=["jpg", "jpeg", "png", "bmp", "webp"],
                    accept_multiple_files=True,
                    key="ds_file_uploader",
                )
                if uploaded_imgs and st.button(
                    f"💾 Save {len(uploaded_imgs)} Uploaded Image(s) to {selected_class}/",
                    type="primary",
                    key="ds_save_uploads_btn",
                ):
                    saved_cnt = 0
                    for uf in uploaded_imgs:
                        try:
                            save_uploaded_image_bytes(
                                uf.read(),
                                class_name=selected_class,
                                dataset_dir=dataset_dir,
                            )
                            saved_cnt += 1
                        except Exception as up_err:
                            st.warning(f"Skipped {uf.name}: {up_err}")
                    st.toast(f"Saved {saved_cnt} image(s) to dataset/{selected_class}/")
                    st.rerun()

        # -------------------- RIGHT COLUMN: PROGRESS & RECENT PREVIEWS --------------------
        with col_prog:
            st.markdown("#### 📊 Collection Progress")
            summary = get_dataset_summary(
                dataset_dir=dataset_dir,
                target_per_class=int(target_count),
                include_defaults=True,
            )

            kpi1, kpi2 = st.columns(2)
            with kpi1:
                st.markdown(
                    render_metric_card_dark("Total Images", summary["total_images"], color="#00E5FF"),
                    unsafe_allow_html=True,
                )
            with kpi2:
                st.markdown(
                    render_metric_card_dark(
                        "Active Classes",
                        f"{summary['non_empty_classes']} / {summary['total_classes']}",
                        color="#22C55E",
                    ),
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='margin-bottom: 14px;'></div>", unsafe_allow_html=True)

            for item in summary["classes"]:
                is_cur = item["folder"] == selected_class
                prefix_marker = "▶ " if is_cur else ""
                st.markdown(
                    f"**{prefix_marker}{item['display_name']}** (`{item['folder']}/`) — "
                    f"**{item['count']}** / {item['target']} images"
                )
                st.progress(item["progress"])

            st.markdown("---")
            st.markdown(f"##### 🖼️ Latest Captures in `{selected_class}/`")
            recent_imgs = get_class_image_paths(selected_class, dataset_dir=dataset_dir)[:4]
            if recent_imgs:
                thumb_cols = st.columns(2)
                for i, img_path in enumerate(recent_imgs):
                    with thumb_cols[i % 2]:
                        st.image(img_path, caption=os.path.basename(img_path), use_column_width=True)
                        if st.button("🗑️ Remove", key=f"ds_quick_del_{os.path.basename(img_path)}", use_container_width=True):
                            delete_dataset_image(img_path, dataset_dir=dataset_dir)
                            st.toast(f"Deleted {os.path.basename(img_path)}")
                            st.rerun()
            else:
                st.info(f"No images saved in `dataset/{selected_class}/` yet.")

        # -------------------- LIVE DATASET CAMERA LOOP --------------------
        if st.session_state.get("dataset_cam_running", False):
            cam_idx = st.session_state.get("settings_cam_index", 0)
            res_w, res_h = (
                (640, 480)
                if "640" in st.session_state.get("settings_resolution_label", "640")
                else (1280, 720)
            )
            mirror = st.session_state.get("settings_mirror", True)

            if st.session_state.get("camera") is None or not st.session_state.camera.is_opened():
                cam = CameraManager(camera_index=cam_idx, width=res_w, height=res_h, mirror=mirror)
                if not cam.open():
                    st.session_state.dataset_cam_running = False
                    st.session_state.dataset_cam_error = cam.last_error or "Unable to open webcam."
                    st.error(f"⚠️ Dataset Camera Error: {st.session_state.dataset_cam_error}")
                else:
                    st.session_state.camera = cam
            else:
                cam = st.session_state.camera
                cam.mirror = mirror

            if st.session_state.get("camera") is not None and st.session_state.camera.is_opened():
                detector = HandDetector(
                    static_image_mode=False,
                    max_num_hands=1,
                    min_detection_confidence=float(st.session_state.get("settings_det_conf", 0.7)),
                    min_tracking_confidence=float(st.session_state.get("settings_track_conf", 0.5)),
                )
                batch_remaining = int(st.session_state.pop("dataset_batch_requested", 0))
                batch_total = batch_remaining
                batch_saved = 0
                batch_bar = ds_batch_status.progress(0.0) if batch_total > 0 else None

                try:
                    while st.session_state.get("dataset_cam_running", False):
                        ret, frame, err = cam.read_frame()
                        if not ret or frame is None:
                            st.warning(f"Collector camera interrupted: {err}")
                            break

                        # Keep clean raw frame for disk saving (no HUD/skeleton drawn on training images)
                        raw_clean = frame.copy()
                        hands = detector.process_frame(raw_clean)
                        hand_detected = len(hands) > 0

                        st.session_state.dataset_last_raw_frame = raw_clean
                        st.session_state.dataset_last_hand_detected = hand_detected

                        preview = raw_clean.copy()
                        if hand_detected:
                            px_lm = hands[0]["pixel_landmarks"]
                            bbox = hands[0].get("bbox")
                            if len(px_lm) == 21:
                                preview = draw_styled_landmarks(preview, px_lm)
                            if bbox:
                                preview = draw_corner_bounding_box(preview, bbox, color=(0, 229, 255))

                        status_color = (0, 230, 120) if hand_detected else (0, 165, 255)
                        hand_msg = "HAND DETECTED" if hand_detected else "NO HAND IN FRAME"
                        cv2.rectangle(preview, (0, 0), (preview.shape[1], 48), (16, 24, 39), -1)
                        cv2.putText(
                            preview,
                            f"TARGET: {folder_to_display_name(selected_class)}  |  {hand_msg}",
                            (14, 31),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.62,
                            status_color,
                            2,
                            cv2.LINE_AA,
                        )

                        if batch_remaining > 0:
                            if (not require_hand) or hand_detected:
                                save_dataset_image(raw_clean, selected_class, dataset_dir=dataset_dir)
                                batch_saved += 1
                                batch_remaining -= 1
                                if batch_bar is not None and batch_total > 0:
                                    batch_bar.progress(
                                        min(1.0, batch_saved / float(batch_total)),
                                        text=f"Capturing {selected_class}: {batch_saved}/{batch_total} saved...",
                                    )
                            else:
                                if batch_bar is not None:
                                    batch_bar.progress(
                                        min(1.0, batch_saved / float(max(1, batch_total))),
                                        text=f"Waiting for hand ({batch_saved}/{batch_total} saved)...",
                                    )

                        rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                        ds_video_placeholder.image(rgb, channels="RGB", use_column_width=True)

                        if batch_total > 0 and batch_remaining == 0:
                            st.toast(f"✅ Batch complete: Saved {batch_saved} images to {selected_class}/!")
                            st.rerun()

                        time.sleep(max(0.02, capture_delay_ms / 1000.0 if batch_total > 0 else 0.02))
                finally:
                    detector.close()
        else:
            ds_video_placeholder.markdown(
                """
                <div style="background: #101827; border: 2px dashed rgba(0, 229, 255, 0.25); border-radius: 18px; padding: 48px 20px; text-align: center;">
                    <div style="font-size: 2.6rem; margin-bottom: 10px;">📸</div>
                    <div style="font-family: 'Outfit', sans-serif; font-size: 1.25rem; font-weight: 800; color: #F4F7FB;">Dataset Collector Ready</div>
                    <div style="font-size: 0.85rem; color: #9AAAC0; margin-top: 6px;">
                        Choose a gesture label above and click <b style="color: #00E5FF;">'⚡ START COLLECTOR CAM'</b> to capture real training images to disk.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # -------------------- TAB 2: DATASET EXPLORER --------------------
    with tab_explore:
        summary = get_dataset_summary(
            dataset_dir=dataset_dir,
            target_per_class=DEFAULT_TARGET_IMAGES_PER_CLASS,
            include_defaults=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                render_metric_card_dark("Total Dataset Images", summary["total_images"], color="#00E5FF"),
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                render_metric_card_dark("Populated Classes", summary["non_empty_classes"], color="#22C55E"),
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                render_metric_card_dark("Total Classes", summary["total_classes"], color="#6366F1"),
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                render_metric_card_dark("Disk Storage", f"{summary['total_size_mb']:.2f} MB", color="#F59E0B"),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='margin-bottom: 18px;'></div>", unsafe_allow_html=True)

        if summary["total_images"] == 0:
            render_empty_state(
                "🗂️",
                "No Dataset Images Collected Yet",
                "Use the 'Dataset Collection' tab to capture webcam images or upload existing photos into gesture folders.",
            )
        else:
            df_counts = pd.DataFrame(summary["classes"])
            fig_ds = px.bar(
                df_counts,
                x="display_name",
                y="count",
                color="display_name",
                labels={"display_name": "Gesture Class", "count": "Images on Disk"},
                color_discrete_sequence=["#00E5FF", "#6366F1", "#22C55E", "#F59E0B", "#EC4899", "#8B5CF6", "#14B8A6"],
            )
            fig_ds.update_layout(
                paper_bgcolor="#101827",
                plot_bgcolor="#080D18",
                font=dict(color="#F4F7FB", family="Inter, sans-serif"),
                margin=dict(l=20, r=20, t=20, b=20),
                height=300,
                showlegend=False,
                xaxis=dict(gridcolor="#1E293B"),
                yaxis=dict(gridcolor="#1E293B"),
            )
            st.plotly_chart(fig_ds, use_container_width=True)

            st.markdown("---")
            st.markdown("#### 🔍 Inspect & Prune Class Images")

            exp_c1, exp_c2, exp_c3 = st.columns([1.4, 1.0, 1.0])
            class_options = [c["folder"] for c in summary["classes"]]
            with exp_c1:
                explore_class = st.selectbox(
                    "Browse Gesture Class",
                    class_options,
                    format_func=lambda c: f"{folder_to_display_name(c)} ({len(get_class_image_paths(c, dataset_dir))} images)",
                    key="ds_explore_class_sb",
                )

            class_imgs = get_class_image_paths(explore_class, dataset_dir=dataset_dir)
            per_page = 12
            total_pages = max(1, (len(class_imgs) + per_page - 1) // per_page)
            with exp_c2:
                page_num = st.number_input(
                    f"Page (1–{total_pages})",
                    min_value=1,
                    max_value=total_pages,
                    value=1,
                    step=1,
                    key="ds_explore_page",
                )
            with exp_c3:
                confirm_clear_cls = st.checkbox(
                    f"Confirm delete all in {explore_class}/",
                    key="ds_confirm_clear_cls",
                )
                if st.button(
                    "🗑️ Clear Class Folder",
                    disabled=not (confirm_clear_cls and len(class_imgs) > 0),
                    use_container_width=True,
                    key="ds_clear_class_btn",
                ):
                    removed = clear_class_images(explore_class, dataset_dir=dataset_dir)
                    st.toast(f"Removed {removed} image(s) from dataset/{explore_class}/")
                    st.rerun()

            if not class_imgs:
                st.info(f"No images found inside `dataset/{explore_class}/`.")
            else:
                start_idx = (int(page_num) - 1) * per_page
                page_imgs = class_imgs[start_idx : start_idx + per_page]
                grid_cols = st.columns(4)
                for idx, img_path in enumerate(page_imgs):
                    with grid_cols[idx % 4]:
                        st.image(img_path, use_column_width=True)
                        fname = os.path.basename(img_path)
                        size_kb = os.path.getsize(img_path) // 1024 if os.path.exists(img_path) else 0
                        st.caption(f"{fname[:22]}… ({size_kb} KB)" if len(fname) > 22 else f"{fname} ({size_kb} KB)")
                        if st.button("🗑️ Delete", key=f"exp_del_{fname}", use_container_width=True):
                            delete_dataset_image(img_path, dataset_dir=dataset_dir)
                            st.toast(f"Deleted {fname}")
                            st.rerun()


# ===================== ML TRAINING, EVALUATION & STATUS PAGE =====================

def render_ml_training_page(
    dataset_dir: str = DEFAULT_DATASET_DIR,
    models_dir: str = DEFAULT_MODELS_DIR,
    on_model_updated: Optional[Callable[[], None]] = None,
) -> None:
    """Render ML Model Training, Model Evaluation, and Trained Model Status page."""
    st.markdown("### 🤖 Machine Learning Training & Evaluation Lab")
    st.caption(
        "Extract 82 scale-invariant MediaPipe hand landmark features from your saved dataset images, "
        "train a real scikit-learn classifier, inspect confusion matrices & F1 metrics, and deploy to live webcam recognition."
    )

    render_trained_model_status_banner(models_dir=models_dir)
    st.markdown("<div style='margin-bottom: 18px;'></div>", unsafe_allow_html=True)

    tab_train, tab_eval, tab_status = st.tabs(
        ["🧠 ML Model Training", "📊 Model Evaluation", "📦 Trained Model Status"]
    )

    # -------------------- TAB 1: ML MODEL TRAINING --------------------
    with tab_train:
        summary = get_dataset_summary(dataset_dir=dataset_dir, include_defaults=False)
        populated = [c for c in summary["classes"] if c["count"] > 0]

        col_cfg, col_data = st.columns([1.15, 1.0], gap="large")

        with col_cfg:
            st.markdown("#### ⚙️ Training Configuration")
            algorithm = st.selectbox(
                "Machine Learning Classifier",
                SUPPORTED_ML_ALGORITHMS,
                index=0,
                key="ml_train_algo",
                help="Random Forest is recommended for fast, accurate non-linear gesture boundaries.",
            )

            hp1, hp2 = st.columns(2)
            with hp1:
                test_size_pct = st.slider(
                    "Validation / Test Split (%)",
                    min_value=10,
                    max_value=40,
                    value=20,
                    step=5,
                    key="ml_train_test_split",
                )
            with hp2:
                n_estimators = st.slider(
                    "Ensemble Trees (RF / ET)",
                    min_value=50,
                    max_value=300,
                    value=150,
                    step=25,
                    disabled=(algorithm == "SVM (RBF Kernel)"),
                    key="ml_train_estimators",
                )

            hp3, hp4 = st.columns(2)
            with hp3:
                det_conf = st.slider(
                    "MediaPipe Detection Confidence",
                    min_value=0.3,
                    max_value=0.9,
                    value=0.5,
                    step=0.05,
                    key="ml_train_det_conf",
                )
            with hp4:
                random_seed = st.number_input(
                    "Random Seed",
                    min_value=0,
                    max_value=9999,
                    value=42,
                    step=1,
                    key="ml_train_seed",
                )

            can_train = len(populated) >= 2 and all(c["count"] >= 2 for c in populated)
            if not populated:
                st.warning(
                    "No gesture images found in `dataset/`. Go to **📸 Dataset Studio** first to collect images."
                )
            elif len(populated) < 2:
                st.warning(
                    f"Only {len(populated)} gesture class has images. Collect images for at least **2 classes** to train."
                )
            elif any(c["count"] < 15 for c in populated):
                st.info(
                    "Tip: For strong generalization, aim for 50–300 images per class. "
                    "Training will still run with smaller datasets (>= 2 valid hand images per class)."
                )

            train_clicked = st.button(
                "🚀 Train / Retrain ML Model on Dataset",
                type="primary",
                use_container_width=True,
                disabled=not can_train,
                key="ml_start_train_btn",
            )

        with col_data:
            st.markdown("#### 📂 Available Training Dataset")
            if populated:
                df_avail = pd.DataFrame(
                    [
                        {
                            "Class Folder": c["folder"],
                            "Gesture Label": c["display_name"],
                            "Images on Disk": c["count"],
                            "Size (MB)": c["size_mb"],
                        }
                        for c in populated
                    ]
                )
                st.dataframe(df_avail, use_container_width=True, height=260)
                st.caption(
                    f"Total: **{summary['total_images']} images** across **{len(populated)} classes** "
                    f"in `{summary['dataset_dir']}`"
                )
            else:
                render_empty_state(
                    "📂",
                    "Dataset Empty",
                    "Collect images in '📸 Dataset Studio' before launching ML training.",
                )

        if train_clicked:
            st.markdown("---")
            st.markdown("#### 🔄 Live Training Progress & Logs")
            progress_bar = st.progress(0.0, text="Initializing ML training pipeline...")
            log_placeholder = st.empty()
            logs: List[str] = []

            def _on_progress(pct: float, msg: str) -> None:
                progress_bar.progress(float(np.clip(pct, 0.0, 1.0)), text=msg)

            def _on_log(msg: str) -> None:
                ts = datetime.now().strftime("%H:%M:%S")
                logs.append(f"[{ts}] {msg}")
                log_placeholder.code("\n".join(logs), language="text")

            try:
                _on_log(f"Starting {algorithm} training pipeline from '{dataset_dir}'...")
                result = train_gesture_model_from_dataset(
                    dataset_dir=dataset_dir,
                    models_dir=models_dir,
                    algorithm=algorithm,
                    test_size=test_size_pct / 100.0,
                    n_estimators=int(n_estimators),
                    random_state=int(random_seed),
                    min_detection_confidence=float(det_conf),
                    progress_callback=_on_progress,
                    log_callback=_on_log,
                )
                if on_model_updated is not None:
                    on_model_updated()
                st.session_state.ml_last_training_logs = logs
                meta = result["metadata"]
                st.success(
                    f"✅ Model trained and saved to `{result['model_path']}`! "
                    f"Train Accuracy: **{meta['train_accuracy'] * 100:.2f}%** | "
                    f"Test Accuracy: **{meta['test_accuracy'] * 100:.2f}%** | "
                    f"Weighted F1: **{meta['f1_weighted'] * 100:.2f}%**"
                )
                st.toast("🎉 ML Model trained & ready for Live Recognition!")
            except Exception as train_err:
                progress_bar.empty()
                _on_log(f"ERROR: {train_err}")
                st.error(f"Training failed: {train_err}")

        elif st.session_state.get("ml_last_training_logs"):
            with st.expander("📝 Last Training Run Logs", expanded=False):
                st.code("\n".join(st.session_state.ml_last_training_logs), language="text")

    # -------------------- TAB 2: MODEL EVALUATION --------------------
    with tab_eval:
        meta = load_model_metadata(models_dir=models_dir)
        model_bundle = load_trained_model(models_dir=models_dir)

        if not meta or not model_bundle:
            render_empty_state(
                "📊",
                "No Trained ML Model Found",
                "Train a model in the 'ML Model Training' tab to inspect real accuracy, precision, recall, F1 score, and confusion matrix.",
            )
        else:
            st.markdown("#### 📈 Real Model Evaluation Metrics (Held-Out Test Split)")
            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                st.markdown(
                    render_metric_card_dark("Train Accuracy", f"{meta['train_accuracy'] * 100:.1f}%", color="#22C55E"),
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    render_metric_card_dark("Test Accuracy", f"{meta['test_accuracy'] * 100:.1f}%", color="#00E5FF"),
                    unsafe_allow_html=True,
                )
            with k3:
                st.markdown(
                    render_metric_card_dark("Precision (W)", f"{meta['precision_weighted'] * 100:.1f}%", color="#6366F1"),
                    unsafe_allow_html=True,
                )
            with k4:
                st.markdown(
                    render_metric_card_dark("Recall (W)", f"{meta['recall_weighted'] * 100:.1f}%", color="#F59E0B"),
                    unsafe_allow_html=True,
                )
            with k5:
                st.markdown(
                    render_metric_card_dark("F1 Score (W)", f"{meta['f1_weighted'] * 100:.1f}%", color="#EC4899"),
                    unsafe_allow_html=True,
                )

            st.markdown("<div style='margin-bottom: 18px;'></div>", unsafe_allow_html=True)

            cm_col, cls_col = st.columns([1.1, 1.0], gap="large")

            with cm_col:
                st.markdown("#### 🧩 Confusion Matrix (Test Set)")
                cm = np.array(meta["confusion_matrix"])
                display_labels = meta.get("class_display_names", meta["class_labels"])
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=cm,
                        x=display_labels,
                        y=display_labels,
                        text=cm,
                        texttemplate="%{text}",
                        colorscale="Teal",
                        showscale=True,
                    )
                )
                fig_cm.update_layout(
                    xaxis_title="Predicted Gesture",
                    yaxis_title="True Gesture",
                    yaxis=dict(autorange="reversed"),
                    paper_bgcolor="#101827",
                    plot_bgcolor="#080D18",
                    font=dict(color="#F4F7FB", family="Inter, sans-serif"),
                    height=400,
                    margin=dict(l=20, r=20, t=20, b=20),
                )
                st.plotly_chart(fig_cm, use_container_width=True)

            with cls_col:
                st.markdown("#### 📋 Per-Class Classification Report")
                df_cls = pd.DataFrame(meta["per_class_metrics"])
                df_cls_view = df_cls[
                    ["display_name", "precision", "recall", "f1_score", "test_support", "total_valid_samples"]
                ].rename(
                    columns={
                        "display_name": "Gesture",
                        "precision": "Precision",
                        "recall": "Recall",
                        "f1_score": "F1 Score",
                        "test_support": "Test Samples",
                        "total_valid_samples": "Total Valid",
                    }
                )
                st.dataframe(df_cls_view, use_container_width=True, height=260)

                if meta.get("top_features"):
                    st.markdown("##### 🌟 Top Predictive Landmark Features")
                    df_feat = pd.DataFrame(meta["top_features"][:8]).iloc[::-1]
                    fig_feat = px.bar(
                        df_feat,
                        x="importance",
                        y="feature",
                        orientation="h",
                        color_discrete_sequence=["#00E5FF"],
                    )
                    fig_feat.update_layout(
                        paper_bgcolor="#101827",
                        plot_bgcolor="#080D18",
                        font=dict(color="#F4F7FB", family="Inter, sans-serif"),
                        height=230,
                        margin=dict(l=10, r=10, t=10, b=10),
                        xaxis=dict(gridcolor="#1E293B", title="Importance"),
                        yaxis=dict(gridcolor="#1E293B", title=""),
                    )
                    st.plotly_chart(fig_feat, use_container_width=True)

            st.markdown("---")
            st.markdown("#### 🧪 Test Trained Model on an Image")
            test_upload = st.file_uploader(
                "Upload a hand gesture photo to verify live ML inference",
                type=["jpg", "jpeg", "png"],
                key="ml_eval_test_img",
            )
            if test_upload is not None:
                file_bytes = np.asarray(bytearray(test_upload.read()), dtype=np.uint8)
                img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                if img_bgr is None:
                    st.error("Unable to decode uploaded image.")
                else:
                    det = HandDetector(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
                    try:
                        hands = det.process_frame(img_bgr)
                    finally:
                        det.close()

                    if not hands:
                        st.warning("No hand detected in the uploaded test image.")
                        st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), use_column_width=True)
                    else:
                        hand = hands[0]
                        pred = predict_gesture_ml(hand["landmarks"], model_bundle)
                        annotated = draw_styled_landmarks(img_bgr, hand["pixel_landmarks"])
                        annotated = draw_corner_bounding_box(annotated, hand["bbox"])

                        tc1, tc2 = st.columns([1.0, 1.2], gap="large")
                        with tc1:
                            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_column_width=True)
                        with tc2:
                            st.markdown(
                                render_metric_card_dark(
                                    f"ML Prediction ({pred['display_name']})",
                                    f"{pred['gesture']} • {pred['confidence'] * 100:.1f}%",
                                    color="#00E5FF",
                                ),
                                unsafe_allow_html=True,
                            )
                            probs_df = pd.DataFrame(
                                [
                                    {"Gesture": folder_to_display_name(k), "Probability": v}
                                    for k, v in sorted(pred["probabilities"].items(), key=lambda x: x[1], reverse=True)
                                ]
                            )
                            fig_p = px.bar(
                                probs_df,
                                x="Gesture",
                                y="Probability",
                                color_discrete_sequence=["#6366F1"],
                            )
                            fig_p.update_layout(
                                paper_bgcolor="#101827",
                                plot_bgcolor="#080D18",
                                font=dict(color="#F4F7FB"),
                                height=260,
                                margin=dict(l=15, r=15, t=15, b=15),
                                yaxis=dict(range=[0, 1], gridcolor="#1E293B"),
                                xaxis=dict(gridcolor="#1E293B"),
                            )
                            st.plotly_chart(fig_p, use_container_width=True)

    # -------------------- TAB 3: TRAINED MODEL STATUS --------------------
    with tab_status:
        meta = load_model_metadata(models_dir=models_dir)
        model_exists = is_trained_model_available(models_dir=models_dir)

        if not model_exists or not meta:
            render_empty_state(
                "📦",
                "Trained Model Not Available",
                "No saved model exists in `models/`. Collect labeled gesture images in '📸 Dataset Studio' and train a model in '🧠 ML Model Training'.",
            )
        else:
            ext_stats = meta.get("extraction_stats", {})
            st.markdown(
                f"""
                <div class="guide-card-3d" style="border-left: 6px solid #22C55E;">
                    <div style="font-family: 'Outfit', sans-serif; font-size: 1.35rem; font-weight: 800; color: #F4F7FB; margin-bottom: 10px;">
                        ✅ Active Trained ML Model: {meta.get('algorithm')}
                    </div>
                    <div style="color: #9AAAC0; font-size: 0.9rem; line-height: 1.8;">
                        • <b>Model File:</b> <code>{meta.get('model_path')}</code> ({meta.get('model_size_kb')} KB)<br>
                        • <b>Trained Timestamp:</b> {meta.get('trained_at')}<br>
                        • <b>Feature Pipeline:</b> {meta.get('feature_schema')} ({meta.get('n_features')} features)<br>
                        • <b>Dataset Split:</b> {meta.get('train_samples')} train / {meta.get('test_samples')} test (out of {meta.get('total_valid_samples')} valid hand samples)<br>
                        • <b>Skipped Images:</b> {ext_stats.get('skipped_no_hand', 0)} no-hand, {ext_stats.get('skipped_unreadable', 0)} unreadable<br>
                        • <b>Classes ({len(meta.get('class_labels', []))}):</b> {", ".join(meta.get('class_display_names', []))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            confirm_del_model = st.checkbox(
                "Confirm permanent deletion of saved ML model and metadata",
                key="ml_confirm_delete_model",
            )
            if st.button(
                "🗑️ Delete Saved ML Model",
                disabled=not confirm_del_model,
                key="ml_delete_model_btn",
            ):
                delete_trained_model(models_dir=models_dir)
                if on_model_updated is not None:
                    on_model_updated()
                st.toast("Saved ML model deleted.")
                st.rerun()
