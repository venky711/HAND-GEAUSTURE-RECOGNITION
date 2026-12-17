"""GESTURE AI — Intelligent Hand Recognition Studio.

A state-of-the-art Computer Vision & 3D Spatial Telemetry Command Center powered by
Python, OpenCV, Google MediaPipe, and Streamlit.
"""

from __future__ import annotations
from datetime import datetime
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

logger = logging.getLogger(__name__)

# Ensure project root is available in module path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.camera import CameraManager
from src.gesture_classifier import (
    CANONICAL_GESTURES,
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
from src.gesture_statistics import GestureStatistics
from src.hand_detector import HandDetector
from src.styles import MAIN_3D_DARK_CSS
from src.ui_components import (
    create_3d_hand_mesh_figure,
    GESTURE_EMOJI_MAP,
    GESTURE_GUIDE_DATA,
    NAV_PAGES,
    render_3d_navigation_deck,
    render_active_gesture_card,
    render_empty_state,
    render_metric_card_dark,
    render_top_header,
)
from src.visualization import (
    draw_corner_bounding_box,
    draw_hud,
    draw_styled_landmarks,
    get_gesture_color,
)
from src.ml_pipeline import (
    DEFAULT_MODELS_DIR,
    get_model_mtime,
    is_trained_model_available,
    load_model_metadata,
    load_trained_model,
    predict_gesture_ml,
)
from src.ml_pages import render_dataset_studio_page, render_ml_training_page
from tests.test_gesture_classifier import build_synthetic_hand

# ===================== STREAMLIT CONFIGURATION =====================

st.set_page_config(
    page_title="GESTURE AI | Intelligent Hand Recognition Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject Master Dark Glassmorphic 3D CSS
st.markdown(MAIN_3D_DARK_CSS, unsafe_allow_html=True)


# ===================== SESSION STATE INITIALIZATION =====================

def initialize_session_state() -> None:
    """Initialize persistent session variables with validated defaults."""
    if "statistics" not in st.session_state:
        st.session_state.statistics = GestureStatistics(min_stable_frames_for_event=3)
    if "smoother" not in st.session_state:
        st.session_state.smoother = TemporalSmoother(window_size=5, min_consensus=3)
    if "camera_running" not in st.session_state:
        st.session_state.camera_running = False
    if "camera" not in st.session_state:
        st.session_state.camera = None
    if "last_annotated_frame" not in st.session_state:
        st.session_state.last_annotated_frame = None
    if "latest_snapshot_path" not in st.session_state:
        st.session_state.latest_snapshot_path = None
    if "active_cam_index" not in st.session_state:
        st.session_state.active_cam_index = 0
    if "active_resolution" not in st.session_state:
        st.session_state.active_resolution = (640, 480)
    if "camera_error" not in st.session_state:
        st.session_state.camera_error = None
    if "app_mode" not in st.session_state:
        st.session_state.app_mode = "📹 Live Recognition"

    # Persistent telemetry state
    if "last_gesture" not in st.session_state:
        st.session_state.last_gesture = GESTURE_NO_HAND
    if "last_confidence" not in st.session_state:
        st.session_state.last_confidence = 0.0
    if "last_hand_count" not in st.session_state:
        st.session_state.last_hand_count = 0
    if "last_z_depth" not in st.session_state:
        st.session_state.last_z_depth = 0.0

    # User configurable settings
    if "settings_cam_index" not in st.session_state:
        st.session_state.settings_cam_index = 0
    if "settings_resolution_label" not in st.session_state:
        st.session_state.settings_resolution_label = "640 x 480 (Recommended for 8GB RAM)"
    if "settings_mirror" not in st.session_state:
        st.session_state.settings_mirror = True
    if "settings_max_hands" not in st.session_state:
        st.session_state.settings_max_hands = 1
    if "settings_det_conf" not in st.session_state:
        st.session_state.settings_det_conf = 0.70
    if "settings_track_conf" not in st.session_state:
        st.session_state.settings_track_conf = 0.50
    if "settings_show_skeleton" not in st.session_state:
        st.session_state.settings_show_skeleton = True
    if "settings_show_bbox" not in st.session_state:
        st.session_state.settings_show_bbox = True
    if "settings_show_joint_ids" not in st.session_state:
        st.session_state.settings_show_joint_ids = False
    if "settings_show_fps_hud" not in st.session_state:
        st.session_state.settings_show_fps_hud = True
    if "settings_smoothing_window" not in st.session_state:
        st.session_state.settings_smoothing_window = 5

    # Dataset collection & ML recognition state
    if "dataset_cam_running" not in st.session_state:
        st.session_state.dataset_cam_running = False
    if "dataset_cam_error" not in st.session_state:
        st.session_state.dataset_cam_error = None
    if "dataset_last_raw_frame" not in st.session_state:
        st.session_state.dataset_last_raw_frame = None
    if "dataset_last_hand_detected" not in st.session_state:
        st.session_state.dataset_last_hand_detected = False
    if "ml_recognition_mode" not in st.session_state:
        st.session_state.ml_recognition_mode = (
            "🤖 Trained ML Model" if is_trained_model_available() else "📐 Geometric Rule-Based"
        )


initialize_session_state()


@st.cache_resource
def get_live_detector(max_hands: int, detection_conf: float, tracking_conf: float) -> HandDetector:
    """Instantiate and cache a singleton HandDetector across script reruns."""
    return HandDetector(
        static_image_mode=False,
        max_num_hands=max_hands,
        min_detection_confidence=detection_conf,
        min_tracking_confidence=tracking_conf,
    )


@st.cache_resource
def get_cached_ml_model(model_mtime: float) -> Optional[Dict[str, Any]]:
    """Load and cache the trained ML model bundle, auto-invalidating when file mtime changes."""
    if model_mtime <= 0.0:
        return None
    return load_trained_model(DEFAULT_MODELS_DIR)


def get_captured_photos() -> List[str]:
    """Retrieve list of saved photos from outputs/ directory sorted newest first."""
    if not os.path.exists("outputs"):
        return []
    files = [
        os.path.join("outputs", f)
        for f in os.listdir("outputs")
        if f.lower().endswith((".jpg", ".jpeg", ".png")) and f.startswith("snapshot_")
    ]
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return files


def process_single_frame(
    frame: np.ndarray,
    detector: HandDetector,
    smoother: TemporalSmoother,
    stats: GestureStatistics,
    draw_skel: bool = True,
    draw_box: bool = True,
    draw_nums: bool = False,
    show_fps: bool = True,
    proc_time: float = 0.0,
    recognition_mode: str = "rules",
    ml_model_bundle: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, str, float, int, bool, float]:
    """Execute complete CV pipeline on a single frame and update session statistics."""
    hands = detector.process_frame(frame)
    hand_count = len(hands)

    if hand_count > 0:
        primary_hand = hands[0]
        landmarks = primary_hand["landmarks"]
        pixel_landmarks = primary_hand["pixel_landmarks"]
        bbox = primary_hand.get("bbox")
        z_depth = float(landmarks[0][2]) if len(landmarks) > 0 else 0.0

        if recognition_mode == "ml":
            if ml_model_bundle is None:
                raw_label = "ML MODEL MISSING"
                confidence = 0.0
            else:
                raw_result = predict_gesture_ml(landmarks, ml_model_bundle)
                raw_label = raw_result["gesture"]
                confidence = raw_result["confidence"]
        else:
            raw_result = classify_gesture(landmarks, handedness=primary_hand.get("handedness"))
            raw_label = raw_result["gesture"]
            confidence = raw_result["confidence"]

        # Temporal smoothing
        stable_label, is_stable = smoother.update(raw_label)

        # Drawing annotations
        out_frame = frame.copy()
        if draw_skel and len(pixel_landmarks) == 21:
            out_frame = draw_styled_landmarks(out_frame, pixel_landmarks, show_numbers=draw_nums)
        if draw_box and bbox:
            out_frame = draw_corner_bounding_box(out_frame, bbox)

        out_frame = draw_hud(
            frame=out_frame,
            gesture=stable_label,
            confidence=confidence,
            fps=stats.get_current_fps(),
            hand_count=hand_count,
            is_stable=is_stable,
            show_fps=show_fps,
        )

        stats.record_frame(
            gesture=stable_label,
            is_stable=is_stable,
            hand_count=hand_count,
            confidence=confidence,
            frame_proc_time=proc_time,
        )

        return out_frame, stable_label, confidence, hand_count, is_stable, z_depth

    else:
        stable_label, is_stable = smoother.update(GESTURE_NO_HAND)
        out_frame = draw_hud(
            frame=frame,
            gesture=GESTURE_NO_HAND,
            confidence=0.0,
            fps=stats.get_current_fps(),
            hand_count=0,
            is_stable=True,
            show_fps=show_fps,
        )
        stats.record_frame(
            gesture=GESTURE_NO_HAND,
            is_stable=True,
            hand_count=0,
            confidence=0.0,
            frame_proc_time=proc_time,
        )
        return out_frame, GESTURE_NO_HAND, 0.0, 0, True, 0.0


# ===================== SIDEBAR NAVIGATION =====================

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 6px 0 14px 0; border-bottom: 1px solid rgba(0, 229, 255, 0.15); margin-bottom: 14px;">
            <div style="font-family: 'Outfit', sans-serif; font-size: 1.55rem; font-weight: 900; background: linear-gradient(135deg, #00E5FF 0%, #818cf8 60%, #c084fc 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                ⚡ GESTURE AI
            </div>
            <div style="font-size: 0.74rem; color: #9AAAC0; font-weight: 700; letter-spacing: 0.8px; text-transform: uppercase; margin-top: 2px;">
                Intelligent Recognition Studio
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Master Live Camera Button at top of sidebar
    if not st.session_state.camera_running:
        if st.button("⚡ ENABLE LIVE CAMERA", type="primary", use_container_width=True, key="sidebar_top_enable_cam_btn"):
            st.session_state.camera_running = True
            st.session_state.app_mode = "📹 Live Recognition"
            st.rerun()
    else:
        if st.button("🛑 STOP LIVE CAMERA", type="primary", use_container_width=True, key="sidebar_top_stop_cam_btn"):
            st.session_state.camera_running = False
            if st.session_state.camera is not None:
                st.session_state.camera.release()
                st.session_state.camera = None
            st.rerun()

    st.markdown("<div style='margin-bottom: 12px;'></div>", unsafe_allow_html=True)

    page_names = [p[0] for p in NAV_PAGES]
    current_idx = page_names.index(st.session_state.app_mode) if st.session_state.app_mode in page_names else 1

    st.markdown("<div style='font-size: 0.78rem; font-weight: 800; color: #9AAAC0; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 8px;'>STUDIO NAVIGATION</div>", unsafe_allow_html=True)
    selected_page = st.radio(
        "Navigation",
        page_names,
        index=current_idx,
        key="main_sidebar_navigation_radio",
        label_visibility="collapsed",
    )

    if selected_page != st.session_state.app_mode:
        st.session_state.app_mode = selected_page
        st.rerun()

    st.markdown("---")

    if st.button("🔄 Reset Session Data", use_container_width=True, key="sidebar_reset_btn"):
        st.session_state.statistics.reset()
        st.session_state.smoother.reset()
        st.session_state.last_gesture = GESTURE_NO_HAND
        st.session_state.last_hand_count = 0
        st.session_state.last_confidence = 0.0
        st.session_state.last_z_depth = 0.0
        st.toast("Session statistics and counters reset!")
        st.rerun()

    st.markdown("---")
    st.markdown(
        """
        <div style="font-size: 0.72rem; color: #9AAAC0; line-height: 1.55;">
            <b style="color: #F4F7FB;">Runtime Environment:</b><br>
            • Windows 64-bit DirectShow<br>
            • MediaPipe 0.10.14 BlazePalm<br>
            • 21 3D Spatial Landmarks<br>
            • TFLite Local Inference
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===================== TOP HEADER BAR =====================

is_cam_open = bool(st.session_state.camera is not None and st.session_state.camera.is_opened())
ml_ready = is_trained_model_available(DEFAULT_MODELS_DIR)
render_top_header(
    current_page=st.session_state.app_mode,
    camera_running=st.session_state.camera_running,
    camera_opened=is_cam_open,
    fps=st.session_state.statistics.get_current_fps(),
    has_camera_error=bool(st.session_state.camera_error),
    ml_model_ready=ml_ready,
)


# ===================== GLOBAL 3D NAVIGATION & MASTER CAMERA CONTROL =====================

nav_bar_col, cam_bar_col = st.columns([3.8, 1.4], gap="medium")

with nav_bar_col:
    top_nav_cols = st.columns(7)
    nav_specs = [
        ("📊", "Overview", "📊 Overview"),
        ("📹", "Live Camera", "📹 Live Recognition"),
        ("📈", "Analytics", "📈 Gesture Analytics"),
        ("📜", "History", "📜 Gesture History"),
        ("📖", "Guide", "📖 Gesture Guide"),
        ("⚙️", "Settings", "⚙️ Settings"),
        ("ℹ️", "About", "ℹ️ About Project"),
    ]
    for idx, (icon, short_label, full_name) in enumerate(nav_specs):
        is_cur = (st.session_state.app_mode == full_name)
        with top_nav_cols[idx]:
            if st.button(
                f"{icon} {short_label}",
                key=f"top_nav_btn_{idx}",
                type="primary" if is_cur else "secondary",
                use_container_width=True,
            ):
                if not is_cur:
                    st.session_state.app_mode = full_name
                    st.rerun()

    ml_nav_cols = st.columns([1.2, 1.2, 2.2])
    ml_nav_specs = [
        ("📸", "Dataset Studio", "📸 Dataset Studio"),
        ("🤖", "ML Training", "🤖 ML Training"),
    ]
    for m_idx, (m_icon, m_short, m_full) in enumerate(ml_nav_specs):
        is_m_cur = (st.session_state.app_mode == m_full)
        with ml_nav_cols[m_idx]:
            if st.button(
                f"{m_icon} {m_short}",
                key=f"top_ml_nav_btn_{m_idx}",
                type="primary" if is_m_cur else "secondary",
                use_container_width=True,
            ):
                if not is_m_cur:
                    st.session_state.app_mode = m_full
                    st.rerun()
    with ml_nav_cols[2]:
        ml_meta_brief = load_model_metadata(DEFAULT_MODELS_DIR) if ml_ready else None
        if ml_ready and ml_meta_brief:
            st.markdown(
                f"<div style='padding: 8px 12px; border-radius: 10px; background: rgba(34, 197, 94, 0.1); "
                f"border: 1px solid rgba(34, 197, 94, 0.3); font-size: 0.78rem; color: #4ade80; font-weight: 700;'>"
                f"🤖 ML Model Ready • {ml_meta_brief.get('algorithm')} ({ml_meta_brief.get('test_accuracy', 0)*100:.1f}% Acc)"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div style='padding: 8px 12px; border-radius: 10px; background: rgba(245, 158, 11, 0.1); "
                "border: 1px solid rgba(245, 158, 11, 0.3); font-size: 0.78rem; color: #fbbf24; font-weight: 700;'>"
                "🤖 ML Model Not Trained Yet — Collect Dataset & Train"
                "</div>",
                unsafe_allow_html=True,
            )

with cam_bar_col:
    if not st.session_state.camera_running:
        if st.button("⚡ ENABLE LIVE CAMERA", type="primary", use_container_width=True, key="top_enable_camera_btn"):
            st.session_state.camera_running = True
            st.session_state.app_mode = "📹 Live Recognition"
            st.session_state.camera_error = None
            st.rerun()
    else:
        if st.button("🛑 STOP LIVE CAMERA", type="primary", use_container_width=True, key="top_disable_camera_btn"):
            st.session_state.camera_running = False
            if st.session_state.camera is not None:
                st.session_state.camera.release()
                st.session_state.camera = None
            st.rerun()

st.markdown("<div style='margin-bottom: 18px;'></div>", unsafe_allow_html=True)


# ===================== PAGE 1: 📊 OVERVIEW DASHBOARD =====================

if st.session_state.app_mode == "📊 Overview":
    st.markdown("### 📊 Studio Overview & Real-Time Telemetry")
    st.caption("Live monitoring of camera pipeline, interaction event tracking, and recognition activity.")

    if not st.session_state.camera_running:
        if st.button("🚀 LAUNCH LIVE CAMERA RECOGNITION (CLICK HERE TO ENABLE WEBCAM)", type="primary", use_container_width=True, key="overview_hero_launch_cam"):
            st.session_state.camera_running = True
            st.session_state.app_mode = "📹 Live Recognition"
            st.session_state.camera_error = None
            st.rerun()
        st.markdown("<div style='margin-bottom: 14px;'></div>", unsafe_allow_html=True)

    # 4 Real Application State Metric Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            render_metric_card_dark("Total Gesture Events", st.session_state.statistics.get_total_events(), color="#00E5FF"),
            unsafe_allow_html=True,
        )
    with c2:
        gest_label = st.session_state.last_gesture
        bgr = get_gesture_color(gest_label)
        hex_color = f"#{bgr[2]:02x}{bgr[1]:02x}{bgr[0]:02x}"
        st.markdown(
            render_metric_card_dark("Active Detected Gesture", gest_label, color=hex_color),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_metric_card_dark("Hands Detected", st.session_state.last_hand_count, color="#6366F1"),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_metric_card_dark("Processing FPS", f"{st.session_state.statistics.get_current_fps():.1f}", color="#22C55E"),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='margin-bottom: 22px;'></div>", unsafe_allow_html=True)

    # 3D Quick-Jump Deck
    render_3d_navigation_deck(st.session_state.app_mode)

    # Activity Visualizer & Recent Events
    col_chart, col_events = st.columns([1.3, 1.0], gap="large")

    with col_chart:
        st.markdown("#### 📈 Session Recognition Activity")
        counts_dict = st.session_state.statistics.event_counts
        total_evs = sum(counts_dict.values())

        if total_evs > 0:
            df_bar = pd.DataFrame(
                list(counts_dict.items()), columns=["Gesture", "Event Count"]
            )
            fig_bar = px.bar(
                df_bar,
                x="Gesture",
                y="Event Count",
                color="Gesture",
                color_discrete_sequence=["#00E5FF", "#6366F1", "#22C55E", "#F59E0B", "#EC4899", "#8B5CF6", "#14B8A6"],
            )
            fig_bar.update_layout(
                paper_bgcolor="#101827",
                plot_bgcolor="#080D18",
                font=dict(color="#F4F7FB", family="Inter, sans-serif"),
                margin=dict(l=20, r=20, t=20, b=20),
                height=340,
                showlegend=False,
                xaxis=dict(gridcolor="#1E293B"),
                yaxis=dict(gridcolor="#1E293B"),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            render_empty_state(
                "📊",
                "No Gesture Events Recorded Yet",
                "Switch to 'Live Recognition' to stream your webcam or visit the 'Gesture Guide' to test gestures.",
            )

    with col_events:
        st.markdown("#### 🕒 Recent Events Stream")
        df_history = st.session_state.statistics.to_dataframe()

        if len(df_history) > 0:
            st.dataframe(
                df_history.tail(8)[["timestamp", "gesture", "hand_count", "confidence"]].rename(
                    columns={
                        "timestamp": "Timestamp",
                        "gesture": "Gesture",
                        "hand_count": "Hands",
                        "confidence": "Score",
                    }
                ),
                use_container_width=True,
                height=300,
            )
            csv_bytes = df_history.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Export Full History (CSV)",
                data=csv_bytes,
                file_name=f"gesture_events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                key="btn_export_overview",
                use_container_width=True,
            )
        else:
            render_empty_state(
                "🕒",
                "History Log Empty",
                "Detected stable gestures will appear here automatically with timestamp and confidence metrics.",
            )


# ===================== PAGE 2: 📹 LIVE RECOGNITION =====================

elif st.session_state.app_mode == "📹 Live Recognition":
    if st.session_state.get("dataset_cam_running", False):
        st.session_state.dataset_cam_running = False
        if st.session_state.camera is not None:
            st.session_state.camera.release()
            st.session_state.camera = None

    st.markdown("### 📹 Live Recognition Workstation")
    st.caption("Real-time camera feed with MediaPipe 3D skeletal tracking, ML / geometric classification HUD, and instant capture.")

    ml_model_exists = is_trained_model_available(DEFAULT_MODELS_DIR)
    ml_mtime = get_model_mtime(DEFAULT_MODELS_DIR)
    ml_bundle = get_cached_ml_model(ml_mtime) if ml_model_exists else None
    ml_meta = load_model_metadata(DEFAULT_MODELS_DIR) if ml_model_exists else None

    eng_col1, eng_col2 = st.columns([1.2, 1.4], gap="medium")
    with eng_col1:
        engine_options = ["🤖 Trained ML Model", "📐 Geometric Rule-Based"]
        cur_eng_idx = 0 if st.session_state.get("ml_recognition_mode", "").startswith("🤖") else 1
        selected_engine = st.radio(
            "Recognition Engine",
            engine_options,
            index=cur_eng_idx,
            horizontal=True,
            key="live_recognition_engine_radio",
        )
        if selected_engine != st.session_state.ml_recognition_mode:
            st.session_state.ml_recognition_mode = selected_engine
            st.session_state.smoother.reset()

    active_rec_mode = "ml" if selected_engine.startswith("🤖") else "rules"

    with eng_col2:
        if ml_bundle is not None and ml_meta is not None:
            st.success(
                f"✅ Trained ML Model Loaded: **{ml_meta.get('algorithm')}** "
                f"(Test Acc: **{ml_meta.get('test_accuracy', 0)*100:.1f}%**, "
                f"Classes: **{len(ml_meta.get('class_labels', []))}**)"
            )
        else:
            st.warning(
                "⚠️ **Trained ML Model Not Found (`models/`).** "
                "Collect gesture images in **📸 Dataset Studio** and train a classifier in **🤖 ML Training** first. "
                "Do not expect ML predictions until a model is trained (or switch to **📐 Geometric Rule-Based**)."
            )

    if active_rec_mode == "ml" and ml_bundle is None:
        st.error(
            "🚫 **Trained ML Model Mode Selected, but No Model Exists Yet!** "
            "Please collect a dataset in **📸 Dataset Studio** and train your model in **🤖 ML Training** first, "
            "or select **📐 Geometric Rule-Based** above."
        )

    col_stream, col_telemetry = st.columns([1.6, 1.0], gap="large")

    with col_stream:
        # Ultra-Prominent 3D Camera Master Action Bar
        act_col1, act_col2, act_col3 = st.columns([1.4, 1.1, 1])

        with act_col1:
            if not st.session_state.camera_running:
                if st.button("⚡ START LIVE CAMERA", type="primary", use_container_width=True, key="live_cam_start_btn"):
                    st.session_state.camera_running = True
                    st.session_state.camera_error = None
                    st.rerun()
            else:
                if st.button("🛑 STOP CAMERA", type="primary", use_container_width=True, key="live_cam_stop_btn"):
                    st.session_state.camera_running = False
                    if st.session_state.camera is not None:
                        st.session_state.camera.release()
                        st.session_state.camera = None
                    st.rerun()

        with act_col2:
            if st.button("📸 Capture Photo", use_container_width=True, key="btn_capture_live"):
                if st.session_state.last_annotated_frame is not None:
                    os.makedirs("outputs", exist_ok=True)
                    snap_name = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                    snap_path = os.path.join("outputs", snap_name)
                    cv2.imwrite(snap_path, st.session_state.last_annotated_frame)
                    st.session_state.latest_snapshot_path = snap_path
                    st.toast(f"📸 Snapshot saved: {snap_name}")
                else:
                    st.warning("Start the camera first to capture a frame!")

        with act_col3:
            if st.button("🔄 Reset Stats", use_container_width=True, key="btn_clear_live_stats"):
                st.session_state.statistics.reset()
                st.session_state.smoother.reset()
                st.toast("Session statistics reset!")

        video_placeholder = st.empty()

        # Captured Photos Management Section
        captured_photos = get_captured_photos()
        if captured_photos:
            with st.expander(f"📁 Captured Images & Storage Manager ({len(captured_photos)})", expanded=bool(st.session_state.latest_snapshot_path)):
                if st.session_state.latest_snapshot_path and os.path.exists(st.session_state.latest_snapshot_path):
                    st.markdown("##### 📸 Most Recent Capture")
                    st.image(
                        st.session_state.latest_snapshot_path,
                        caption=os.path.basename(st.session_state.latest_snapshot_path),
                        use_column_width=True,
                    )
                    c_dl, c_del = st.columns(2)
                    with c_dl:
                        with open(st.session_state.latest_snapshot_path, "rb") as f:
                            st.download_button(
                                "⬇️ Download This Photo",
                                data=f.read(),
                                file_name=os.path.basename(st.session_state.latest_snapshot_path),
                                mime="image/jpeg",
                                key="dl_recent_photo",
                                use_container_width=True,
                            )
                    with c_del:
                        if st.button("🗑️ Delete This Photo", type="secondary", use_container_width=True, key="del_recent_photo_btn"):
                            try:
                                if os.path.exists(st.session_state.latest_snapshot_path):
                                    os.remove(st.session_state.latest_snapshot_path)
                                st.session_state.latest_snapshot_path = None
                                st.toast("🗑️ Captured photo deleted successfully!")
                                st.rerun()
                            except Exception as del_err:
                                st.error(f"Failed to delete photo: {del_err}")

                    st.markdown("---")

                st.markdown("##### 🖼️ Saved Photos Library")
                sel_photo = st.selectbox(
                    "Choose photo to view or delete",
                    captured_photos,
                    format_func=lambda x: f"{os.path.basename(x)}  •  {datetime.fromtimestamp(os.path.getmtime(x)).strftime('%Y-%m-%d %H:%M:%S')}  •  {os.path.getsize(x) // 1024} KB",
                    key="gallery_selector_live",
                )

                if sel_photo and os.path.exists(sel_photo):
                    st.image(sel_photo, caption=os.path.basename(sel_photo), use_column_width=True)
                    b1, b2, b3 = st.columns([1, 1, 1.2])
                    with b1:
                        with open(sel_photo, "rb") as f:
                            st.download_button(
                                "⬇️ Download",
                                data=f.read(),
                                file_name=os.path.basename(sel_photo),
                                mime="image/jpeg",
                                key=f"dl_gal_{os.path.basename(sel_photo)}",
                                use_container_width=True,
                            )
                    with b2:
                        if st.button("🗑️ Delete Selected", use_container_width=True, key=f"del_gal_btn_{os.path.basename(sel_photo)}"):
                            try:
                                os.remove(sel_photo)
                                if st.session_state.latest_snapshot_path == sel_photo:
                                    st.session_state.latest_snapshot_path = None
                                st.toast(f"🗑️ Deleted {os.path.basename(sel_photo)}")
                                st.rerun()
                            except Exception as del_err:
                                st.error(f"Failed to delete file: {del_err}")
                    with b3:
                        if st.button("⚠️ Delete All Images", use_container_width=True, key="del_all_photos_live"):
                            del_count = 0
                            for p in captured_photos:
                                try:
                                    if os.path.exists(p):
                                        os.remove(p)
                                        del_count += 1
                                except Exception:
                                    pass
                            st.session_state.latest_snapshot_path = None
                            st.toast(f"🗑️ Deleted all {del_count} photos!")
                            st.rerun()

    with col_telemetry:
        st.markdown("#### 📊 Live Recognition Telemetry")

        m1, m2 = st.columns(2)
        ph_hands = m1.empty()
        ph_fps = m2.empty()

        m3, m4 = st.columns(2)
        ph_events = m3.empty()
        ph_conf = m4.empty()

        ph_status_card = st.empty()

        def update_live_telemetry_ui(h_cnt: int, fps_v: float, ev_cnt: int, conf_v: float, gest_lbl: str, z_dpth: float):
            ph_hands.markdown(render_metric_card_dark("Hands Detected", h_cnt, color="#00E5FF"), unsafe_allow_html=True)
            ph_fps.markdown(render_metric_card_dark("Processing FPS", f"{fps_v:.1f}", color="#22C55E"), unsafe_allow_html=True)
            ph_events.markdown(render_metric_card_dark("Events Logged", ev_cnt, color="#6366F1"), unsafe_allow_html=True)
            ph_conf.markdown(render_metric_card_dark("Confidence", f"{int(conf_v * 100)}%", color="#F59E0B"), unsafe_allow_html=True)
            ph_status_card.markdown(
                render_active_gesture_card(gest_lbl, conf_v, h_cnt, z_dpth),
                unsafe_allow_html=True,
            )

        # Initial resting telemetry
        update_live_telemetry_ui(
            st.session_state.last_hand_count,
            st.session_state.statistics.get_current_fps(),
            st.session_state.statistics.get_total_events(),
            st.session_state.last_confidence,
            st.session_state.last_gesture,
            st.session_state.last_z_depth,
        )

        st.markdown("---")
        st.markdown("##### 🖐️ Positioning & Lighting Guide")
        st.markdown(
            """
            <div style="font-size: 0.8rem; color: #9AAAC0; line-height: 1.55; background: #131E30; border: 1px solid rgba(0, 229, 255, 0.15); border-radius: 12px; padding: 14px 16px;">
                • <b>Distance:</b> Hold hand 0.5 – 1.2 meters from camera.<br>
                • <b>Orientation:</b> Keep palm facing directly toward sensor.<br>
                • <b>Lighting:</b> Use balanced frontal light; avoid strong backlighting.<br>
                • <b>Occlusion:</b> Keep all 5 fingers inside frame for highest confidence.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ACTIVE CAMERA PROCESSING LOOP
    if st.session_state.camera_running:
        cam_idx = st.session_state.settings_cam_index
        res_w, res_h = (640, 480) if "640" in st.session_state.settings_resolution_label else (1280, 720)
        mirror = st.session_state.settings_mirror

        if (
            st.session_state.camera is not None
            and (
                st.session_state.active_cam_index != cam_idx
                or st.session_state.active_resolution != (res_w, res_h)
            )
        ):
            st.session_state.camera.release()
            st.session_state.camera = None

        if st.session_state.camera is None or not st.session_state.camera.is_opened():
            camera = CameraManager(
                camera_index=cam_idx,
                width=res_w,
                height=res_h,
                mirror=mirror,
            )
            if not camera.open():
                st.session_state.camera_error = camera.last_error or "Unable to open webcam."
                st.session_state.camera_running = False
                st.session_state.camera = None
                st.error(
                    f"⚠️ Camera Connection Error: {st.session_state.camera_error}\n\n"
                    "• Ensure no other software (Zoom, Teams, Discord) is locking the webcam.\n"
                    "• Check Windows Settings → Privacy & Security → Camera Access.\n"
                    "• Try selecting Camera 1 or Camera 2 in the Settings page."
                )
            else:
                st.session_state.camera = camera
                st.session_state.camera_error = None
                st.session_state.active_cam_index = cam_idx
                st.session_state.active_resolution = (res_w, res_h)
        else:
            camera = st.session_state.camera
            camera.mirror = mirror

        if st.session_state.camera is not None and st.session_state.camera.is_opened():
            detector = get_live_detector(
                st.session_state.settings_max_hands,
                st.session_state.settings_det_conf,
                st.session_state.settings_track_conf,
            )
            frame_counter = 0
            try:
                while st.session_state.camera_running:
                    t_start = time.perf_counter()
                    ret, frame, err = camera.read_frame()

                    if not ret or frame is None:
                        st.warning(f"Video frame stream interrupted: {err}")
                        break

                    t_proc = time.perf_counter() - t_start
                    (
                        annotated_frame,
                        cur_gest,
                        cur_conf,
                        cur_hands,
                        is_stable,
                        cur_z,
                    ) = process_single_frame(
                        frame=frame,
                        detector=detector,
                        smoother=st.session_state.smoother,
                        stats=st.session_state.statistics,
                        draw_skel=st.session_state.settings_show_skeleton,
                        draw_box=st.session_state.settings_show_bbox,
                        draw_nums=st.session_state.settings_show_joint_ids,
                        show_fps=st.session_state.settings_show_fps_hud,
                        proc_time=t_proc,
                        recognition_mode=active_rec_mode,
                        ml_model_bundle=ml_bundle,
                    )

                    st.session_state.last_annotated_frame = annotated_frame
                    st.session_state.last_gesture = cur_gest
                    st.session_state.last_confidence = cur_conf
                    st.session_state.last_hand_count = cur_hands
                    st.session_state.last_z_depth = cur_z

                    rgb_display = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(rgb_display, channels="RGB", use_column_width=True)

                    frame_counter += 1
                    if frame_counter % 5 == 0:
                        update_live_telemetry_ui(
                            cur_hands,
                            st.session_state.statistics.get_current_fps(),
                            st.session_state.statistics.get_total_events(),
                            cur_conf,
                            cur_gest,
                            cur_z,
                        )

                    time.sleep(0.015)

            except Exception as loop_ex:
                logger.warning("Stream loop terminated: %s", loop_ex)
            finally:
                if not st.session_state.camera_running:
                    if st.session_state.camera is not None:
                        st.session_state.camera.release()
                        st.session_state.camera = None
                    video_placeholder.info("Webcam paused. Click '⚡ START LIVE CAMERA' above to resume recognition.")

    elif not st.session_state.camera_running:
        if st.session_state.camera is not None:
            st.session_state.camera.release()
            st.session_state.camera = None
        video_placeholder.markdown(
            """
            <div style="background: #101827; border: 2px dashed rgba(0, 229, 255, 0.25); border-radius: 18px; padding: 60px 24px; text-align: center;">
                <div style="font-size: 3.2rem; margin-bottom: 14px;">🎥</div>
                <div style="font-family: 'Outfit', sans-serif; font-size: 1.4rem; font-weight: 800; color: #F4F7FB;">Live Camera Recognition Ready</div>
                <div style="font-size: 0.9rem; color: #9AAAC0; margin-top: 8px; max-width: 500px; margin-left: auto; margin-right: auto; line-height: 1.6;">
                    Click the prominent <b style="color: #00E5FF;">'⚡ START LIVE CAMERA'</b> button above or in the left sidebar to initialize real-time MediaPipe hand tracking and gesture recognition.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===================== PAGE 3: 📈 GESTURE ANALYTICS =====================

elif st.session_state.app_mode == "📈 Gesture Analytics":
    st.markdown("### 📈 Interaction Analytics & Distribution")
    st.caption("Deep-dive telemetry across session durations, event frequency ratios, and stability metrics.")

    summary = st.session_state.statistics.get_summary()
    total_events = summary["total_events"]

    # Metrics Row
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.markdown(render_metric_card_dark("Total Events", total_events, color="#00E5FF"), unsafe_allow_html=True)
    with m_col2:
        st.markdown(render_metric_card_dark("Total Frames", summary["total_frames"], color="#6366F1"), unsafe_allow_html=True)
    with m_col3:
        st.markdown(render_metric_card_dark("Session Uptime", f"{summary['elapsed_seconds']}s", color="#F59E0B"), unsafe_allow_html=True)
    with m_col4:
        st.markdown(render_metric_card_dark("Mean Frame Rate", f"{summary['average_fps']:.1f} FPS", color="#22C55E"), unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom: 24px;'></div>", unsafe_allow_html=True)

    if total_events > 0:
        c_left, c_right = st.columns([1.2, 1.0], gap="large")

        counts_dict = summary["event_counts"]
        df_stats = pd.DataFrame(list(counts_dict.items()), columns=["Gesture", "Count"])
        df_stats_nonzero = df_stats[df_stats["Count"] > 0]

        most_frequent = df_stats.sort_values(by="Count", ascending=False).iloc[0]

        with c_left:
            st.markdown("#### 📊 Gesture Event Frequency Breakdown")
            fig_bar = px.bar(
                df_stats,
                x="Gesture",
                y="Count",
                color="Gesture",
                color_discrete_sequence=["#00E5FF", "#6366F1", "#22C55E", "#F59E0B", "#EC4899", "#8B5CF6", "#14B8A6"],
            )
            fig_bar.update_layout(
                paper_bgcolor="#101827",
                plot_bgcolor="#080D18",
                font=dict(color="#F4F7FB", family="Inter, sans-serif"),
                margin=dict(l=20, r=20, t=20, b=20),
                height=350,
                showlegend=False,
                xaxis=dict(gridcolor="#1E293B"),
                yaxis=dict(gridcolor="#1E293B"),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with c_right:
            st.markdown("#### 🎯 Distribution Share")
            if len(df_stats_nonzero) > 0:
                fig_pie = px.pie(
                    df_stats_nonzero,
                    names="Gesture",
                    values="Count",
                    hole=0.45,
                    color_discrete_sequence=["#00E5FF", "#6366F1", "#22C55E", "#F59E0B", "#EC4899"],
                )
                fig_pie.update_layout(
                    paper_bgcolor="#101827",
                    font=dict(color="#F4F7FB", family="Inter, sans-serif"),
                    margin=dict(l=10, r=10, t=10, b=10),
                    height=350,
                )
                st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("---")
        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, rgba(0, 229, 255, 0.1) 0%, rgba(99, 102, 241, 0.15) 100%); border: 1px solid rgba(0, 229, 255, 0.3); border-radius: 16px; padding: 20px 24px; display: flex; align-items: center; justify-content: space-between;">
                <div>
                    <div style="font-size: 0.76rem; font-weight: 800; text-transform: uppercase; letter-spacing: 1.2px; color: #00E5FF;">MOST FREQUENT GESTURE</div>
                    <div style="font-family: 'Outfit', sans-serif; font-size: 1.8rem; font-weight: 900; color: #F4F7FB; margin-top: 2px;">
                        {most_frequent['Gesture']} ({most_frequent['Count']} events)
                    </div>
                </div>
                <div style="font-size: 2.8rem;">{GESTURE_EMOJI_MAP.get(most_frequent['Gesture'], '🏆')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:
        render_empty_state(
            "📈",
            "No Session Telemetry Available Yet",
            "Perform gestures in 'Live Recognition' or log events in the 'Gesture Guide' to populate analytics charts.",
        )


# ===================== PAGE 4: 📜 GESTURE HISTORY =====================

elif st.session_state.app_mode == "📜 Gesture History":
    st.markdown("### 📜 Gesture Event History & Audit Log")
    st.caption("Search, filter, inspect, and export time-stamped recognition records.")

    df_hist = st.session_state.statistics.to_dataframe()

    if len(df_hist) > 0:
        # Search and Filter Toolbar
        f_col1, f_col2, f_col3 = st.columns([1.5, 1.2, 1.0])
        with f_col1:
            search_query = st.text_input("🔍 Search Gesture Name", placeholder="e.g. THUMBS UP, VICTORY, FIST...")
        with f_col2:
            all_gestures_opt = ["All Gestures"] + list(CANONICAL_GESTURES)
            sel_filter = st.selectbox("Filter by Category", all_gestures_opt)
        with f_col3:
            sort_order = st.selectbox("Sort by Timestamp", ["Newest First", "Oldest First"])

        # Apply filtering
        filtered_df = df_hist.copy()
        if search_query.strip():
            filtered_df = filtered_df[
                filtered_df["gesture"].str.contains(search_query.strip(), case=False, na=False)
            ]
        if sel_filter != "All Gestures":
            filtered_df = filtered_df[filtered_df["gesture"] == sel_filter]

        if sort_order == "Newest First":
            filtered_df = filtered_df.iloc[::-1]

        # Reset index and show ID
        filtered_df = filtered_df.reset_index(drop=True)
        filtered_df.index.name = "Event ID"

        st.markdown(f"**Showing {len(filtered_df)} of {len(df_hist)} events**")
        st.dataframe(
            filtered_df,
            use_container_width=True,
            height=380,
        )

        st.markdown("<div style='margin-bottom: 16px;'></div>", unsafe_allow_html=True)

        col_act1, col_act2 = st.columns([1.2, 1.2])
        with col_act1:
            csv_export_bytes = filtered_df.to_csv(index=True).encode("utf-8")
            st.download_button(
                "📥 Export Filtered History (CSV)",
                data=csv_export_bytes,
                file_name=f"gesture_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )
        with col_act2:
            confirm_clear = st.checkbox("Confirm permanent deletion of session history")
            if st.button("🗑️ Clear History Log", disabled=not confirm_clear, use_container_width=True):
                st.session_state.statistics.reset()
                st.session_state.smoother.reset()
                st.toast("History log cleared successfully!")
                st.rerun()

    else:
        render_empty_state(
            "📜",
            "History Log is Currently Empty",
            "Events are captured automatically when gestures are detected and held steadily for at least 3 frames.",
        )


# ===================== PAGE 5: 📖 GESTURE GUIDE & 3D LAB =====================

elif st.session_state.app_mode == "📖 Gesture Guide":
    st.markdown("### 📖 Canonical Gesture Guide & 3D Spatial Lab")
    st.caption("Complete reference gallery of all gestures supported by the geometric classifier and 360° WebGL skeleton.")

    tab_guide_cards, tab_3d_sandbox = st.tabs(["📚 Gesture Reference Cards", "🪐 Interactive 3D WebGL Skeleton"])

    with tab_guide_cards:
        st.markdown("#### 🖐️ Supported Canonical Gesture Gallery")

        for g_key, g_info in GESTURE_GUIDE_DATA.items():
            bgr = get_gesture_color(g_key)
            hex_c = f"#{bgr[2]:02x}{bgr[1]:02x}{bgr[0]:02x}"
            st.markdown(
                f"""
                <div class="guide-card-3d" style="border-left: 6px solid {hex_c};">
                    <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px;">
                        <div style="display: flex; align-items: center; gap: 14px;">
                            <span style="font-size: 2.2rem;">{g_info['icon']}</span>
                            <div>
                                <span style="font-family: 'Outfit', sans-serif; font-size: 1.35rem; font-weight: 800; color: #F4F7FB;">
                                    {g_info['name']}
                                </span>
                                <span style="margin-left: 10px; font-size: 0.72rem; font-weight: 800; color: {hex_c}; background: rgba(0, 229, 255, 0.1); border: 1px solid rgba(0, 229, 255, 0.25); padding: 2px 8px; border-radius: 6px;">
                                    {g_key}
                                </span>
                            </div>
                        </div>
                    </div>
                    <div style="color: #F4F7FB; font-size: 0.9rem; margin-bottom: 8px;"><b>Description:</b> {g_info['description']}</div>
                    <div style="color: #9AAAC0; font-size: 0.85rem; margin-bottom: 6px;"><b>How to Perform:</b> {g_info['instructions']}</div>
                    <div style="color: #00E5FF; font-size: 0.82rem; margin-bottom: 6px;"><b>Geometric Rule:</b> {g_info['geometric_rule']}</div>
                    <div style="color: #F59E0B; font-size: 0.82rem;"><b>Common Pitfalls:</b> {g_info['common_issues']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_3d_sandbox:
        st.markdown("#### 🧪 Interactive 360° Hand Pose Simulator")
        st.caption("Rotate, tilt, and zoom in full 3D coordinate space $(X, Y, Z)$ to inspect anatomical landmarks without a physical webcam.")

        col_cfg, col_vis = st.columns([1.1, 1.3], gap="large")

        with col_cfg:
            preset = st.selectbox(
                "Select Gesture Pose Preset",
                [
                    "Custom Joint Angles",
                    GESTURE_OPEN_PALM,
                    GESTURE_FIST,
                    GESTURE_THUMBS_UP,
                    GESTURE_VICTORY,
                    GESTURE_POINTING,
                    GESTURE_THREE_FINGERS,
                    GESTURE_FOUR_FINGERS,
                ],
                key="guide_preset_selector",
            )

            if preset == GESTURE_OPEN_PALM:
                t_mode, i_mode, m_mode, r_mode, p_mode = "extended", "extended", "extended", "extended", "extended"
            elif preset == GESTURE_FIST:
                t_mode, i_mode, m_mode, r_mode, p_mode = "curled", "curled", "curled", "curled", "curled"
            elif preset == GESTURE_THUMBS_UP:
                t_mode, i_mode, m_mode, r_mode, p_mode = "thumbs_up", "curled", "curled", "curled", "curled"
            elif preset == GESTURE_VICTORY:
                t_mode, i_mode, m_mode, r_mode, p_mode = "curled", "extended", "extended", "curled", "curled"
            elif preset == GESTURE_POINTING:
                t_mode, i_mode, m_mode, r_mode, p_mode = "curled", "extended", "curled", "curled", "curled"
            elif preset == GESTURE_THREE_FINGERS:
                t_mode, i_mode, m_mode, r_mode, p_mode = "curled", "extended", "extended", "extended", "curled"
            elif preset == GESTURE_FOUR_FINGERS:
                t_mode, i_mode, m_mode, r_mode, p_mode = "curled", "extended", "extended", "extended", "extended"
            else:
                t_mode = st.radio("Thumb State", ["curled", "extended", "thumbs_up"], horizontal=True)
                c_f1, c_f2 = st.columns(2)
                with c_f1:
                    i_mode = "extended" if st.checkbox("Index Extended", value=True) else "curled"
                    m_mode = "extended" if st.checkbox("Middle Extended", value=True) else "curled"
                with c_f2:
                    r_mode = "extended" if st.checkbox("Ring Extended", value=False) else "curled"
                    p_mode = "extended" if st.checkbox("Pinky Extended", value=False) else "curled"

            synthetic_landmarks = build_synthetic_hand(t_mode, i_mode, m_mode, r_mode, p_mode)
            classification = classify_gesture(synthetic_landmarks)

            st.markdown("---")
            st.markdown(
                f"""
                <div style="background: #131E30; border: 1px solid rgba(0, 229, 255, 0.25); border-radius: 12px; padding: 14px 18px;">
                    <div style="font-size: 0.74rem; text-transform: uppercase; font-weight: 800; color: #9AAAC0;">Classifier Output</div>
                    <div style="font-family: 'Outfit', sans-serif; font-size: 1.5rem; font-weight: 900; color: #00E5FF; margin-top: 2px;">
                        {classification['gesture']}
                    </div>
                    <div style="font-size: 0.8rem; color: #9AAAC0; margin-top: 4px;">
                        Confidence: <b style="color: #22C55E;">{int(classification['confidence'] * 100)}%</b><br>
                        Rule: {classification['explanation']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("➕ Log Synthetic Pose into Session Stats", type="primary", use_container_width=True):
                st.session_state.statistics.record_frame(
                    gesture=classification["gesture"],
                    is_stable=True,
                    hand_count=1,
                    confidence=classification["confidence"],
                    frame_proc_time=0.016,
                )
                st.session_state.last_gesture = classification["gesture"]
                st.session_state.last_confidence = classification["confidence"]
                st.session_state.last_hand_count = 1
                st.toast(f"Logged '{classification['gesture']}' into session statistics!")

        with col_vis:
            fig_3d_guide = create_3d_hand_mesh_figure(synthetic_landmarks, gesture_label=classification["gesture"])
            st.plotly_chart(fig_3d_guide, use_container_width=True)


# ===================== PAGE 6: ⚙️ SETTINGS =====================

elif st.session_state.app_mode == "⚙️ Settings":
    st.markdown("### ⚙️ Studio Settings & Parameter Tuning")
    st.caption("Configure camera capture backend, resolution, confidence thresholds, and visual HUD overlays.")

    col_s1, col_s2 = st.columns(2, gap="large")

    with col_s1:
        st.markdown("#### 📹 Camera & Hardware")

        cam_idx_opts = [0, 1, 2]
        cur_cam_idx = st.session_state.settings_cam_index if st.session_state.settings_cam_index in cam_idx_opts else 0
        new_cam_idx = st.selectbox(
            "Camera Device Index",
            cam_idx_opts,
            index=cur_cam_idx,
            format_func=lambda x: f"Camera {x} ({'Default Webcam' if x == 0 else 'External USB / Secondary'})",
            key="sett_cam_idx_sb",
        )

        res_opts = ["640 x 480 (Recommended for 8GB RAM)", "1280 x 720 (High Definition)"]
        cur_res_idx = 0 if "640" in st.session_state.settings_resolution_label else 1
        new_res_label = st.selectbox("Webcam Resolution", res_opts, index=cur_res_idx, key="sett_res_sb")

        new_mirror = st.toggle("Mirror Mode (Horizontal Video Flip)", value=st.session_state.settings_mirror, key="sett_mirror_tg")

        st.markdown("---")
        st.markdown("#### 🧠 Inference & Temporal Smoothing")

        new_max_hands = st.slider("Maximum Simultaneous Hands", min_value=1, max_value=2, value=st.session_state.settings_max_hands)
        new_det_conf = st.slider("Detection Confidence Threshold", min_value=0.4, max_value=1.0, value=float(st.session_state.settings_det_conf), step=0.05)
        new_track_conf = st.slider("Tracking Confidence Threshold", min_value=0.4, max_value=1.0, value=float(st.session_state.settings_track_conf), step=0.05)
        new_smooth = st.slider("Temporal Smoothing Window (Frames)", min_value=3, max_value=11, value=int(st.session_state.settings_smoothing_window), step=2)

    with col_s2:
        st.markdown("#### 🎨 HUD & Skeleton Overlays")

        new_skel = st.toggle("Render Hand Skeleton & Joints", value=st.session_state.settings_show_skeleton)
        new_bbox = st.toggle("Render Corner Bounding Box", value=st.session_state.settings_show_bbox)
        new_nums = st.toggle("Display Joint ID Numbers (0 – 20)", value=st.session_state.settings_show_joint_ids)
        new_fps_hud = st.toggle("Display FPS Meter in Video HUD", value=st.session_state.settings_show_fps_hud)

        st.markdown("---")
        st.markdown("#### ℹ️ Camera Hardware Re-initialization")
        st.info(
            "Changing the Camera Device Index or Resolution safely restarts the camera pipeline on the next live stream start. "
            "All settings are validated and persisted in memory."
        )

        st.markdown("<div style='margin-bottom: 20px;'></div>", unsafe_allow_html=True)
        btn_apply_c1, btn_apply_c2 = st.columns(2)

        with btn_apply_c1:
            if st.button("💾 Save Settings", type="primary", use_container_width=True):
                st.session_state.settings_cam_index = new_cam_idx
                st.session_state.settings_resolution_label = new_res_label
                st.session_state.settings_mirror = new_mirror
                st.session_state.settings_max_hands = new_max_hands
                st.session_state.settings_det_conf = new_det_conf
                st.session_state.settings_track_conf = new_track_conf
                st.session_state.settings_smoothing_window = new_smooth
                st.session_state.settings_show_skeleton = new_skel
                st.session_state.settings_show_bbox = new_bbox
                st.session_state.settings_show_joint_ids = new_nums
                st.session_state.settings_show_fps_hud = new_fps_hud

                st.session_state.smoother.window_size = new_smooth
                st.session_state.smoother.min_consensus = max(2, new_smooth // 2 + 1)

                st.toast("Settings saved successfully!")

        with btn_apply_c2:
            if st.button("🔄 Reset to Defaults", use_container_width=True):
                st.session_state.settings_cam_index = 0
                st.session_state.settings_resolution_label = "640 x 480 (Recommended for 8GB RAM)"
                st.session_state.settings_mirror = True
                st.session_state.settings_max_hands = 1
                st.session_state.settings_det_conf = 0.70
                st.session_state.settings_track_conf = 0.50
                st.session_state.settings_smoothing_window = 5
                st.session_state.settings_show_skeleton = True
                st.session_state.settings_show_bbox = True
                st.session_state.settings_show_joint_ids = False
                st.session_state.settings_show_fps_hud = True
                st.toast("Settings restored to recommended defaults!")
                st.rerun()


# ===================== PAGE 7: ℹ️ ABOUT PROJECT =====================

elif st.session_state.app_mode == "ℹ️ About Project":
    st.markdown("### ℹ️ About GESTURE AI Studio")
    st.caption("System architecture, engineering benchmarks, and static image inspection tools.")

    st.markdown(
        """
        <div style="background: linear-gradient(150deg, #131E30 0%, #101827 100%); border: 1px solid rgba(0, 229, 255, 0.2); border-radius: 18px; padding: 26px; margin-bottom: 24px;">
            <div style="font-family: 'Outfit', sans-serif; font-size: 1.6rem; font-weight: 900; background: linear-gradient(135deg, #00E5FF 0%, #818cf8 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                GESTURE AI — Intelligent Hand Recognition Studio
            </div>
            <div style="font-size: 0.95rem; color: #F4F7FB; line-height: 1.6; margin-top: 10px;">
                A production-quality Computer Vision Command Center engineering real-time 3D spatial hand gesture classification. 
                Built on Google MediaPipe's single-shot palm detection and 21-point 3D landmark regression, our pipeline computes 
                scale-invariant geometric angle and distance ratios to distinguish complex hand signs deterministically without 
                black-box neural network lag.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_arch, col_specs = st.columns([1.2, 1.0], gap="large")

    with col_arch:
        st.markdown("#### 📐 Computer Vision Architecture Pipeline")
        st.markdown(
            """
            ```mermaid
            graph TD
                A[Camera Input - DirectShow] --> B[OpenCV Frame Capture & Mirror]
                B --> C[MediaPipe 21 3D Landmark Regression]
                C --> D[Geometric Scale-Invariant Classifier]
                D --> E[Temporal Consensus Smoother]
                E --> F[Augmented HUD & 3D WebGL Mesh]
                F --> G[Session Telemetry & CSV Audit Log]
            ```
            """,
            unsafe_allow_html=False,
        )

        st.markdown(
            """
            <div style="font-size: 0.82rem; color: #9AAAC0; line-height: 1.6;">
                <b>1. Hardware Acceleration:</b> VideoCapture utilizes OpenCV's native DirectShow backend on Windows.<br>
                <b>2. 3D Spatial Normalization:</b> 21 anatomical landmarks are normalized by palm bounding box scale.<br>
                <b>3. Deterministic Decision Tree:</b> Strict geometric rules classify open fingers, curled knuckles, and thumb vectors.<br>
                <b>4. Double-Free Memory Safety:</b> MediaPipe graph deallocation is safely guarded across Streamlit reruns.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_specs:
        st.markdown("#### ⚡ Performance Specifications")
        st.markdown(
            """
            <div style="background: #131E30; border: 1px solid rgba(0, 229, 255, 0.15); border-radius: 14px; padding: 18px 20px; font-size: 0.85rem; color: #F4F7FB; line-height: 1.8;">
                • <b>Operating System:</b> Windows 10 / 11 64-bit<br>
                • <b>Python Runtime:</b> 3.10.10<br>
                • <b>OpenCV Version:</b> 4.11.0 with DirectShow API<br>
                • <b>MediaPipe Version:</b> 0.10.14 BlazePalm<br>
                • <b>Processing Latency:</b> ~15 – 25 ms per frame on CPU<br>
                • <b>Memory Footprint:</b> ~160 MB (Optimized for 8GB RAM laptops)<br>
                • <b>Target Frame Rate:</b> 30 – 60 FPS
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("#### 🖼️ Static Image Pose Inspector Tool")
    st.caption("Analyze static photos or illustrations to inspect 3D joint landmarks offline.")

    uploaded_file = st.file_uploader("Upload Image File (PNG, JPG, JPEG)", type=["jpg", "jpeg", "png"], key="about_img_uploader")
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        det_static = HandDetector(static_image_mode=True, max_num_hands=2)
        hands_found = det_static.process_frame(img_bgr)
        det_static.close()

        if not hands_found:
            st.warning("No hand landmarks identified in this image. Ensure hand is visible and unobstructed.")
            st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), use_column_width=True)
        else:
            annotated_img = img_bgr.copy()
            for idx, hand in enumerate(hands_found):
                lm = hand["landmarks"]
                px_lm = hand["pixel_landmarks"]
                bbox = hand["bbox"]
                hand_cls = classify_gesture(lm, handedness=hand.get("handedness"))

                annotated_img = draw_styled_landmarks(annotated_img, px_lm)
                annotated_img = draw_corner_bounding_box(annotated_img, bbox)

                st.markdown(
                    f"**Hand #{idx + 1} ({hand.get('handedness', 'Right')}):** "
                    f"Classified **{hand_cls['gesture']}** ({int(hand_cls['confidence'] * 100)}% Confidence)  \n"
                    f"*Reasoning:* {hand_cls['explanation']}"
                )

            tab_img_2d, tab_img_3d = st.tabs(["🖼️ Annotated Image", "🪐 3D Joint Reconstruction"])
            with tab_img_2d:
                st.image(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB), use_column_width=True)
            with tab_img_3d:
                fig_img_3d = create_3d_hand_mesh_figure(
                    hands_found[0]["landmarks"],
                    gesture_label=hand_cls["gesture"],
                    handedness=hands_found[0].get("handedness", "Right"),
                )
                st.plotly_chart(fig_img_3d, use_container_width=True)


# ===================== PAGE 8: 📸 DATASET STUDIO =====================

elif st.session_state.app_mode == "📸 Dataset Studio":
    if st.session_state.camera_running:
        st.session_state.camera_running = False
        if st.session_state.camera is not None:
            st.session_state.camera.release()
            st.session_state.camera = None
    render_dataset_studio_page()


# ===================== PAGE 9: 🤖 ML TRAINING & EVALUATION =====================

elif st.session_state.app_mode == "🤖 ML Training":
    def _on_ml_model_updated() -> None:
        get_cached_ml_model.clear()
        if is_trained_model_available(DEFAULT_MODELS_DIR):
            st.session_state.ml_recognition_mode = "🤖 Trained ML Model"

    render_ml_training_page(on_model_updated=_on_ml_model_updated)
