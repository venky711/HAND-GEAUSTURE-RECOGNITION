"""Reusable UI components for GESTURE AI Studio.

Separates view presentation from core computer vision pipelines and business logic.
Provides:
- Top Header Bar with live camera connection & engine status telemetry.
- 3D Navigation Deck with tactile press-down states.
- Dark glassmorphism metric cards.
- Floating 3D Gesture Status plaque with dynamic Z-depth index.
- Interactive 360-degree WebGL 3D Hand Skeleton (Plotly).
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from src.visualization import get_gesture_color

GESTURE_EMOJI_MAP: Dict[str, str] = {
    "OPEN PALM": "✋",
    "FIST": "✊",
    "THUMBS UP": "👍",
    "VICTORY": "✌️",
    "POINTING": "👉",
    "THREE FINGERS": "🤟",
    "FOUR FINGERS": "🖖",
    "NO HAND DETECTED": "🔍",
    "UNKNOWN GESTURE": "❓",
    "ML MODEL MISSING": "⚠️",
}

NAV_PAGES = [
    ("📊 Overview", "Central studio telemetry & recent activity log"),
    ("📹 Live Recognition", "Real-time webcam tracking & gesture HUD"),
    ("📈 Gesture Analytics", "Frequency distributions & session metrics"),
    ("📜 Gesture History", "Searchable events table & CSV export"),
    ("📖 Gesture Guide", "3D WebGL anatomical reference & rules"),
    ("⚙️ Settings", "Camera backend, resolution & tracking thresholds"),
    ("ℹ️ About Project", "System architecture & technical benchmarks"),
    ("📸 Dataset Studio", "Collect webcam gesture images & explore dataset"),
    ("🤖 ML Training", "Train ML model, inspect confusion matrix & status"),
]


GESTURE_GUIDE_DATA: Dict[str, Dict[str, str]] = {
    "OPEN PALM": {
        "icon": "✋",
        "name": "Open Palm",
        "description": "All five fingers fully extended and spread outward facing the camera.",
        "instructions": "Hold your hand upright with palm facing forward. Keep all fingers straight and naturally spaced.",
        "tips": "Ensure the wrist is inside the video frame and fingers are not tilted away from camera depth.",
        "common_issues": "If fingers are curled inward or hand is turned sideways, landmarks may register as pointing or unknown.",
        "geometric_rule": "Thumb, Index, Middle, Ring, and Pinky all have tip-to-MCP distance greater than extension threshold.",
    },
    "FIST": {
        "icon": "✊",
        "name": "Closed Fist",
        "description": "All four fingers curled tightly into the palm with the thumb folded over.",
        "instructions": "Clench your hand into a solid ball facing the camera with knuckles visible.",
        "tips": "Keep knuckles facing front-to-upwards for clear joint occlusion boundaries.",
        "common_issues": "A loose thumb sticking outward can trigger Unknown or Thumbs Up.",
        "geometric_rule": "All 4 fingertips positioned closer to wrist than their respective PIP joints, thumb curled.",
    },
    "THUMBS UP": {
        "icon": "👍",
        "name": "Thumbs Up",
        "description": "Thumb pointing straight up vertically while all four fingers remain closed into a fist.",
        "instructions": "Make a fist and extend your thumb vertically toward the ceiling.",
        "tips": "Keep thumb angled at least 45 degrees upward relative to wrist.",
        "common_issues": "Holding thumb sideways or partially curling fingers will degrade confidence.",
        "geometric_rule": "Thumb tip Y is significantly higher than Thumb IP/MCP and Index/Middle/Ring/Pinky are curled.",
    },
    "VICTORY": {
        "icon": "✌️",
        "name": "Victory / Peace",
        "description": "Index and middle fingers extended in a 'V' shape; thumb, ring, and pinky curled.",
        "instructions": "Extend your index and middle fingers upward in a 'V' shape while tucking thumb, ring, and pinky into your palm.",
        "tips": "Spread index and middle fingers slightly apart for crisp separation.",
        "common_issues": "Accidentally releasing the ring finger triggers Three Fingers.",
        "geometric_rule": "Index and Middle extended, Ring and Pinky curled, Thumb curled against palm.",
    },
    "POINTING": {
        "icon": "👉",
        "name": "Pointing",
        "description": "Index finger extended outward while thumb, middle, ring, and pinky remain folded.",
        "instructions": "Extend your index finger forward or upward. Tuck all other fingers and thumb into the palm.",
        "tips": "Point clearly in 2D plane perpendicular to the camera sightline.",
        "common_issues": "Partially open thumb can cause ambiguity with L-shape or victory.",
        "geometric_rule": "Index extended, Middle, Ring, Pinky curled; Thumb curled.",
    },
    "THREE FINGERS": {
        "icon": "🤟",
        "name": "Three Fingers",
        "description": "Index, middle, and ring fingers extended upward; thumb and pinky curled.",
        "instructions": "Raise your index, middle, and ring fingers together while holding your pinky down with your thumb.",
        "tips": "Ensure ring finger is fully extended along with index and middle.",
        "common_issues": "Curling the ring finger will trigger Victory instead.",
        "geometric_rule": "Index, Middle, and Ring extended, Pinky curled, Thumb curled.",
    },
    "FOUR FINGERS": {
        "icon": "🖖",
        "name": "Four Fingers",
        "description": "All four fingers (Index, Middle, Ring, Pinky) extended upward; thumb tucked inward across palm.",
        "instructions": "Hold all 4 fingers straight up while tucking your thumb horizontally into your palm.",
        "tips": "Keep thumb flat against the palm so it is not detected as extended.",
        "common_issues": "Releasing the thumb turns this pose into Open Palm.",
        "geometric_rule": "Index, Middle, Ring, Pinky extended; Thumb tip tucked toward pinky base.",
    },
}


def render_top_header(
    current_page: str,
    camera_running: bool,
    camera_opened: bool,
    fps: float = 0.0,
    has_camera_error: bool = False,
    ml_model_ready: Optional[bool] = None,
) -> None:
    """Render the top glassmorphic header bar with brand and accurate camera/system status telemetry."""
    # Determine accurate status based on physical camera state
    if has_camera_error:
        cam_status_html = '<span class="status-pill status-pill-disconnected">⚠️ CAMERA ERROR</span>'
    elif camera_running and camera_opened:
        cam_status_html = f'<span class="status-pill status-pill-connected">● RECOGNITION ACTIVE ({fps:.1f} FPS)</span>'
    elif camera_opened and not camera_running:
        cam_status_html = '<span class="status-pill" style="background: rgba(245, 158, 11, 0.15); border: 1px solid rgba(245, 158, 11, 0.4); color: #fbbf24;">⏸ RECOGNITION PAUSED</span>'
    else:
        cam_status_html = '<span class="status-pill status-pill-disconnected">○ CAMERA DISCONNECTED</span>'

    ml_status_html = ""
    if ml_model_ready is True:
        ml_status_html = '<span class="status-pill status-pill-connected">● ML MODEL READY</span>'
    elif ml_model_ready is False:
        ml_status_html = '<span class="status-pill" style="background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.35); color: #fbbf24;">○ ML NOT TRAINED</span>'

    st.markdown(
        f"""<div class="header-glass">
            <div style="display: flex; align-items: center; gap: 16px;">
                <div class="brand-badge">⚡ GESTURE AI</div>
                <div style="height: 24px; width: 1px; background: rgba(0, 229, 255, 0.25);"></div>
                <div style="font-family: 'Outfit', sans-serif; font-size: 1.12rem; font-weight: 700; color: #F4F7FB;">
                    {current_page}
                </div>
            </div>
            <div class="status-pill-group">
                {cam_status_html}
                {ml_status_html}
                <span class="status-pill status-pill-engine">● TFLite CPU</span>
                <span style="font-size: 0.8rem; color: #9AAAC0; font-weight: 600;">v2.5 Pro</span>
            </div>
        </div>""",
        unsafe_allow_html=True,
    )


def render_empty_state(icon: str, title: str, subtitle: str) -> None:
    """Render a standardized glassmorphic empty state card."""
    st.markdown(
        f"""<div class="empty-state-card">
            <div class="empty-state-icon">{icon}</div>
            <div class="empty-state-title">{title}</div>
            <div class="empty-state-subtitle">{subtitle}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def render_3d_navigation_deck(current_page: str) -> None:
    """Render the 3D tactile navigation cards on the primary dashboard canvas."""
    st.markdown("##### 🧭 Studio Navigation Deck")

    # Render in clean rows preserving original 4 + 3 layout and adding ML studio cards below
    cols_row1 = st.columns(4)
    cols_row2 = st.columns(3)
    extra_count = max(0, len(NAV_PAGES) - 7)
    cols_row3 = st.columns(extra_count) if extra_count > 0 else []
    all_cols = cols_row1 + cols_row2 + cols_row3

    for idx, (page_name, page_desc) in enumerate(NAV_PAGES):
        col = all_cols[idx]
        with col:
            is_active = (current_page == page_name)
            card_cls = "nav-card-3d-active" if is_active else "nav-card-3d"
            icon = page_name.split()[0]
            short_name = " ".join(page_name.split()[1:])

            st.markdown(
                f"""<div class="{card_cls}">
                    <div style="font-size: 1.6rem; margin-bottom: 6px;">{icon}</div>
                    <div style="font-family: 'Outfit', sans-serif; font-weight: 800; font-size: 0.95rem; color: #F4F7FB;">
                        {short_name}
                    </div>
                    <div style="font-size: 0.7rem; color: #9AAAC0; margin-top: 3px; line-height: 1.25;">
                        {page_desc}
                    </div>
                    {"<span class='nav-pill-active'>ACTIVE</span>" if is_active else ""}
                </div>""",
                unsafe_allow_html=True,
            )

            btn_label = "● Viewing" if is_active else f"Go to {short_name}"
            if st.button(
                btn_label,
                key=f"deck_btn_{idx}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                if not is_active:
                    st.session_state.app_mode = page_name
                    st.rerun()

    st.markdown("<div style='margin-bottom: 24px;'></div>", unsafe_allow_html=True)


def render_metric_card_dark(label: str, value: Any, color: str = "#00E5FF") -> str:
    """Generate HTML for a 3D dark glassmorphism metric telemetry card."""
    return f"""<div class="metric-card-dark">
        <div class="metric-label-dark">{label}</div>
        <div class="metric-value-dark" style="color: {color};">{value}</div>
    </div>"""


def render_active_gesture_card(
    gesture_label: str,
    confidence: float,
    hand_count: int,
    z_depth: float = 0.0,
) -> str:
    """Generate HTML for the 3D Recognition status card with Z-depth indicator."""
    bgr = get_gesture_color(gesture_label)
    hex_color = f"#{bgr[2]:02x}{bgr[1]:02x}{bgr[0]:02x}"
    emoji_icon = GESTURE_EMOJI_MAP.get(gesture_label, "✋")

    depth_pct = int(np.clip((z_depth + 0.15) / 0.3 * 100, 5, 95)) if hand_count > 0 else 50
    depth_status = "In Focus" if hand_count > 0 else "Idle Search"

    return f"""<div class="status-panel-dark" style="border-left: 8px solid {hex_color};">
        <div>
            <div class="metric-label-dark">Real-Time Gesture Recognition</div>
            <div style="color: {hex_color}; font-size: 1.9rem; font-weight: 900; font-family: 'Outfit', sans-serif;">
                {gesture_label}
            </div>
            <div style="font-size: 0.78rem; color: #9AAAC0; margin-top: 4px;">
                Confidence: <b style="color: #00E5FF;">{int(confidence * 100)}%</b> &nbsp;•&nbsp; 
                Hands Tracked: <b style="color: #F4F7FB;">{hand_count}</b>
            </div>
        </div>
        <div class="status-badge-dark">{emoji_icon}</div>
    </div>
    <div class="metric-card-dark" style="margin-top: 14px; text-align: left; padding: 16px 20px;">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span class="metric-label-dark">📐 3D Spatial Joint Depth Index</span>
            <span style="font-size: 0.75rem; font-weight: 700; color: #00E5FF; background: rgba(0, 229, 255, 0.12); padding: 2px 8px; border-radius: 6px;">{depth_status}</span>
        </div>
        <div class="depth-bar-container-dark">
            <div class="depth-bar-fill-cyan" style="width: {depth_pct}%;"></div>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.72rem; color: #9AAAC0; margin-top: 4px; font-weight: 600;">
            <span>Near Sensor</span>
            <span>{f"Z-coord: {z_depth:+.3f}" if hand_count > 0 else "Awaiting Hand"}</span>
            <span>Far Distance</span>
        </div>
    </div>"""


def create_3d_hand_mesh_figure(
    landmarks: List[Tuple[float, float, float]],
    gesture_label: str = "Gesture",
    handedness: str = "Right",
) -> go.Figure:
    """Create an interactive 360-degree rotating 3D hand skeleton using Plotly."""
    xs = [p[0] for p in landmarks]
    ys = [p[1] for p in landmarks]
    zs = [p[2] for p in landmarks]

    # Invert Y so up is up in standard 3D cartesian space
    plot_x = xs
    plot_y = [-y for y in ys]
    plot_z = zs

    fig = go.Figure()

    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),        # Index
        (0, 9), (9, 10), (10, 11), (11, 12),    # Middle
        (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
        (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
        (5, 9), (9, 13), (13, 17),              # Palm cross-links
    ]

    bone_x, bone_y, bone_z = [], [], []
    for s, e in connections:
        bone_x.extend([plot_x[s], plot_x[e], None])
        bone_y.extend([plot_y[s], plot_y[e], None])
        bone_z.extend([plot_z[s], plot_z[e], None])

    fig.add_trace(go.Scatter3d(
        x=bone_x,
        y=bone_y,
        z=bone_z,
        mode="lines",
        line=dict(color="#6366F1", width=7),
        hoverinfo="none",
        name="3D Skeletal Bones",
    ))

    joint_names = [
        "Wrist (0)",
        "Thumb CMC (1)", "Thumb MCP (2)", "Thumb IP (3)", "Thumb Tip (4)",
        "Index MCP (5)", "Index PIP (6)", "Index DIP (7)", "Index Tip (8)",
        "Middle MCP (9)", "Middle PIP (10)", "Middle DIP (11)", "Middle Tip (12)",
        "Ring MCP (13)", "Ring PIP (14)", "Ring DIP (15)", "Ring Tip (16)",
        "Pinky MCP (17)", "Pinky PIP (18)", "Pinky DIP (19)", "Pinky Tip (20)",
    ]

    colors = [
        "#00E5FF",  # Wrist
        "#f59e0b", "#f59e0b", "#f59e0b", "#d97706",  # Thumb
        "#00E5FF", "#00E5FF", "#00E5FF", "#0284c7",  # Index
        "#22c55e", "#22c55e", "#22c55e", "#16a34a",  # Middle
        "#a855f7", "#a855f7", "#a855f7", "#9333ea",  # Ring
        "#ec4899", "#ec4899", "#ec4899", "#db2777",  # Pinky
    ]

    fig.add_trace(go.Scatter3d(
        x=plot_x,
        y=plot_y,
        z=plot_z,
        mode="markers",
        marker=dict(
            size=7,
            color=colors,
            opacity=0.95,
            symbol="circle",
        ),
        text=joint_names,
        hoverinfo="text",
        name="21 3D Anatomical Joints",
    ))

    fig.update_layout(
        title=dict(
            text=f"🪐 3D Spatial Skeleton: <b>{gesture_label}</b> ({handedness} Hand)",
            font=dict(family="Outfit, sans-serif", size=15, color="#F4F7FB"),
        ),
        scene=dict(
            xaxis=dict(showgrid=True, gridcolor="#1E293B", backgroundcolor="#080D18", title="X Axis"),
            yaxis=dict(showgrid=True, gridcolor="#1E293B", backgroundcolor="#080D18", title="Y Axis"),
            zaxis=dict(showgrid=True, gridcolor="#1E293B", backgroundcolor="#080D18", title="Z Depth"),
            camera=dict(eye=dict(x=1.4, y=-1.8, z=1.2)),
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, b=0, t=35),
        height=480,
        paper_bgcolor="#080D18",
    )

    return fig
