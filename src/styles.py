"""Design System & 3D CSS Stylesheet for GESTURE AI Studio.

Features:
- Premium futuristic AI workstation dark glassmorphism.
- Refined color palette: #080D18 (bg), #101827 (card-bg), #131E30 (surface), #00E5FF (cyan), #6366F1 (indigo).
- Tactile 3D buttons with mechanical elevation, hover lift, active depression.
- Top Header Bar with real-time status telemetry indicators.
- 3D Glassmorphic Metric Cards with spatial lighting.
"""

from __future__ import annotations

MAIN_3D_DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800;900&display=swap');

/* Global Font & Canvas */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #F4F7FB;
}

h1, h2, h3, h4, h5, h6, .brand-font {
    font-family: 'Outfit', sans-serif !important;
    letter-spacing: -0.4px;
    color: #F4F7FB !important;
}

/* App Background: Deep Obsidian / Cosmic Void */
.stApp {
    background: radial-gradient(circle at 10% 10%, #101827 0%, #080D18 55%, #050810 100%);
    color: #F4F7FB;
}

/* Top Header Bar */
.header-glass {
    background: linear-gradient(135deg, rgba(19, 30, 48, 0.85) 0%, rgba(16, 24, 39, 0.95) 100%);
    border: 1px solid rgba(0, 229, 255, 0.2);
    border-radius: 18px;
    padding: 18px 26px;
    margin-bottom: 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 
        0 4px 0 #050912,
        0 12px 28px rgba(0, 0, 0, 0.5),
        inset 0 1px 0 rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(16px);
}

.brand-badge {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-family: 'Outfit', sans-serif;
    font-size: 1.55rem;
    font-weight: 900;
    letter-spacing: 0.5px;
    background: linear-gradient(135deg, #00E5FF 0%, #818cf8 50%, #c084fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-shadow: 0 0 25px rgba(0, 229, 255, 0.35);
}

.status-pill-group {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 13px;
    border-radius: 20px;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.3);
}

.status-pill-connected {
    background: rgba(34, 197, 94, 0.12);
    border: 1px solid rgba(34, 197, 94, 0.4);
    color: #4ade80;
}

.status-pill-disconnected {
    background: rgba(148, 163, 184, 0.1);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: #94a3b8;
}

.status-pill-engine {
    background: rgba(0, 229, 255, 0.1);
    border: 1px solid rgba(0, 229, 255, 0.35);
    color: #00E5FF;
}

/* 3D Elevated Metric Cards */
.metric-card-dark {
    background: linear-gradient(150deg, #131E30 0%, #101827 100%);
    border: 1px solid rgba(0, 229, 255, 0.15);
    border-radius: 16px;
    padding: 18px 22px;
    text-align: center;
    box-shadow: 
        0 4px 0 #050810,
        0 10px 24px rgba(0, 0, 0, 0.45),
        inset 0 1px 0 rgba(255, 255, 255, 0.08);
    transition: transform 0.25s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.25s ease, border-color 0.25s ease;
    position: relative;
    overflow: hidden;
}

.metric-card-dark:hover {
    transform: translateY(-5px) scale(1.02);
    border-color: rgba(0, 229, 255, 0.5);
    box-shadow: 
        0 8px 0 #050810,
        0 18px 36px rgba(0, 229, 255, 0.15),
        inset 0 1px 0 rgba(255, 255, 255, 0.2);
}

.metric-label-dark {
    font-size: 0.74rem;
    color: #9AAAC0;
    text-transform: uppercase;
    letter-spacing: 1.4px;
    font-weight: 700;
}

.metric-value-dark {
    font-size: 2.2rem;
    font-weight: 900;
    font-family: 'Outfit', sans-serif;
    margin-top: 4px;
    letter-spacing: -0.5px;
}

/* 3D Video Screen Bezel */
.video-bezel-dark {
    border: 3px solid rgba(0, 229, 255, 0.25);
    border-radius: 20px;
    box-shadow: 
        0 4px 0 #050810,
        0 16px 36px rgba(0, 0, 0, 0.6),
        0 0 25px rgba(0, 229, 255, 0.12),
        inset 0 2px 6px rgba(0, 0, 0, 0.8);
    overflow: hidden;
    background: #060911;
}

/* 3D Tactile Buttons */
.stButton>button {
    background: linear-gradient(180deg, #1A263D 0%, #101827 100%) !important;
    border: 1px solid rgba(0, 229, 255, 0.25) !important;
    border-radius: 12px !important;
    color: #F4F7FB !important;
    font-weight: 700 !important;
    font-family: 'Outfit', sans-serif !important;
    letter-spacing: 0.3px !important;
    padding: 8px 18px !important;
    box-shadow: 
        0 3px 0 #050810,
        0 6px 14px rgba(0, 0, 0, 0.4),
        inset 0 1px 0 rgba(255, 255, 255, 0.12) !important;
    transition: all 0.18s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
}

.stButton>button:hover {
    transform: translateY(-2px) !important;
    border-color: #00E5FF !important;
    color: #ffffff !important;
    box-shadow: 
        0 5px 0 #050810,
        0 10px 22px rgba(0, 229, 255, 0.25),
        inset 0 1px 0 rgba(255, 255, 255, 0.25) !important;
}

.stButton>button:active {
    transform: translateY(2px) !important;
    box-shadow: 
        0 1px 0 #050810,
        0 2px 4px rgba(0, 0, 0, 0.5),
        inset 0 2px 4px rgba(0, 0, 0, 0.6) !important;
}

/* 3D Primary Button */
.stButton>button[kind="primary"] {
    background: linear-gradient(135deg, #00E5FF 0%, #0284c7 100%) !important;
    border: 1px solid #38bdf8 !important;
    color: #080D18 !important;
    font-weight: 800 !important;
    box-shadow: 
        0 3px 0 #0369a1,
        0 8px 20px rgba(0, 229, 255, 0.35),
        inset 0 1px 0 rgba(255, 255, 255, 0.6) !important;
}

.stButton>button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 
        0 5px 0 #075985,
        0 14px 28px rgba(0, 229, 255, 0.5),
        inset 0 1px 0 rgba(255, 255, 255, 0.8) !important;
}

.stButton>button[kind="primary"]:active {
    transform: translateY(2px) !important;
    box-shadow: 
        0 1px 0 #0369a1,
        0 3px 6px rgba(0, 0, 0, 0.5),
        inset 0 2px 4px rgba(0, 0, 0, 0.4) !important;
}

/* 3D Sidebar Styling */
div[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1424 0%, #080D18 100%) !important;
    border-right: 1px solid rgba(0, 229, 255, 0.15) !important;
    box-shadow: 6px 0 30px rgba(0, 0, 0, 0.5) !important;
}

/* 3D Sidebar Radio Push-Cards */
div[data-testid="stSidebar"] div[role="radiogroup"] {
    display: flex;
    flex-direction: column;
    gap: 9px;
}

div[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: linear-gradient(150deg, #131E30 0%, #0d1522 100%) !important;
    border: 1px solid rgba(0, 229, 255, 0.12) !important;
    border-radius: 14px !important;
    padding: 12px 16px !important;
    box-shadow: 
        0 3px 0 #050810,
        0 6px 14px rgba(0, 0, 0, 0.3),
        inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
    transition: all 0.2s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
    cursor: pointer !important;
    display: flex !important;
    align-items: center !important;
}

div[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    transform: translateY(-2px) !important;
    border-color: rgba(0, 229, 255, 0.4) !important;
    box-shadow: 
        0 5px 0 #050810,
        0 10px 20px rgba(0, 229, 255, 0.15),
        inset 0 1px 0 rgba(255, 255, 255, 0.12) !important;
}

div[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(135deg, rgba(0, 229, 255, 0.2) 0%, rgba(99, 102, 241, 0.25) 100%) !important;
    border: 1px solid #00E5FF !important;
    box-shadow: 
        0 3px 0 #005f73,
        0 10px 24px rgba(0, 229, 255, 0.3),
        inset 0 1px 0 rgba(255, 255, 255, 0.25) !important;
    transform: translateY(-1px) !important;
}

div[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p,
div[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) span {
    color: #00E5FF !important;
    font-weight: 800 !important;
    text-shadow: 0 0 12px rgba(0, 229, 255, 0.4);
}

/* 3D Navigation Bar Cards (Main Dashboard) */
.nav-deck-container {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 14px;
    margin-bottom: 24px;
}

.nav-card-3d {
    background: linear-gradient(150deg, #131E30 0%, #101827 100%);
    border: 1px solid rgba(0, 229, 255, 0.15);
    border-radius: 16px;
    padding: 16px 18px;
    box-shadow: 
        0 4px 0 #050810,
        0 8px 18px rgba(0, 0, 0, 0.4),
        inset 0 1px 0 rgba(255, 255, 255, 0.08);
    transition: transform 0.22s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.22s ease, border-color 0.22s ease;
    cursor: pointer;
    position: relative;
}

.nav-card-3d:hover {
    transform: translateY(-4px) scale(1.02);
    border-color: #00E5FF;
    box-shadow: 
        0 7px 0 #050810,
        0 16px 30px rgba(0, 229, 255, 0.2),
        inset 0 1px 0 rgba(255, 255, 255, 0.2);
}

.nav-card-3d-active {
    background: linear-gradient(135deg, rgba(0, 229, 255, 0.18) 0%, rgba(99, 102, 241, 0.22) 100%);
    border: 2px solid #00E5FF;
    border-radius: 16px;
    padding: 15px 17px;
    box-shadow: 
        0 4px 0 #005f73,
        0 12px 28px rgba(0, 229, 255, 0.28),
        inset 0 1px 0 rgba(255, 255, 255, 0.3);
    position: relative;
    transform: translateY(-2px);
}

.nav-pill-active {
    position: absolute;
    top: 10px;
    right: 12px;
    background: linear-gradient(90deg, #00E5FF, #6366F1);
    color: #080D18;
    font-size: 0.62rem;
    font-weight: 900;
    padding: 2px 8px;
    border-radius: 10px;
    letter-spacing: 0.8px;
}

/* 3D Active Recognition Panel */
.status-panel-dark {
    background: linear-gradient(150deg, #131E30 0%, #101827 100%);
    border-radius: 18px;
    padding: 20px 26px;
    margin-top: 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border: 1px solid rgba(0, 229, 255, 0.2);
    box-shadow: 
        0 4px 0 #050810,
        0 12px 28px rgba(0, 0, 0, 0.45),
        inset 0 1px 0 rgba(255, 255, 255, 0.1);
}

.status-badge-dark {
    width: 66px;
    height: 66px;
    border-radius: 18px;
    background: linear-gradient(145deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid rgba(0, 229, 255, 0.3);
    box-shadow: 
        0 3px 0 #050810,
        0 8px 18px rgba(0, 0, 0, 0.5),
        inset 0 1px 0 rgba(255, 255, 255, 0.15);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 2.3rem;
    transform: perspective(500px) rotateY(-8deg);
    transition: transform 0.3s ease;
}

.status-panel-dark:hover .status-badge-dark {
    transform: perspective(500px) rotateY(0deg) scale(1.1);
}

/* 3D Spatial Depth Index Bar */
.depth-bar-container-dark {
    background: #080D18;
    border-radius: 8px;
    height: 10px;
    overflow: hidden;
    box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.7);
    margin-top: 8px;
    border: 1px solid rgba(255, 255, 255, 0.05);
}

.depth-bar-fill-cyan {
    height: 100%;
    background: linear-gradient(90deg, #00E5FF, #6366F1);
    border-radius: 8px;
    transition: width 0.3s ease;
    box-shadow: 0 0 10px rgba(0, 229, 255, 0.6);
}

/* Gesture Guide Cards */
.guide-card-3d {
    background: linear-gradient(150deg, #131E30 0%, #101827 100%);
    border: 1px solid rgba(0, 229, 255, 0.15);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: 
        0 4px 0 #050810,
        0 10px 22px rgba(0, 0, 0, 0.4),
        inset 0 1px 0 rgba(255, 255, 255, 0.08);
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
}

.guide-card-3d:hover {
    transform: translateY(-4px);
    border-color: #00E5FF;
    box-shadow: 
        0 7px 0 #050810,
        0 16px 30px rgba(0, 229, 255, 0.15),
        inset 0 1px 0 rgba(255, 255, 255, 0.15);
}

/* 3D Expander Containers */
div[data-testid="stExpander"] {
    background: linear-gradient(160deg, #131E30 0%, #101827 100%) !important;
    border: 1px solid rgba(0, 229, 255, 0.15) !important;
    border-radius: 16px !important;
    box-shadow: 
        0 3px 0 #050810,
        0 8px 18px rgba(0, 0, 0, 0.4),
        inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
}

/* Tables & DataFrames */
div[data-testid="stDataFrame"] {
    border: 1px solid rgba(0, 229, 255, 0.15) !important;
    border-radius: 14px !important;
    overflow: hidden !important;
    box-shadow: 0 4px 16px rgba(0,0,0,0.3) !important;
}

/* Empty States */
.empty-state-card {
    background: linear-gradient(150deg, rgba(19, 30, 48, 0.6) 0%, rgba(16, 24, 39, 0.8) 100%);
    border: 1px dashed rgba(0, 229, 255, 0.25);
    border-radius: 18px;
    padding: 36px 28px;
    text-align: center;
    margin: 18px 0;
}

.empty-state-icon {
    font-size: 2.8rem;
    margin-bottom: 12px;
    opacity: 0.85;
}

.empty-state-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    color: #F4F7FB;
    margin-bottom: 6px;
}

.empty-state-subtitle {
    font-size: 0.85rem;
    color: #9AAAC0;
    max-width: 500px;
    margin: 0 auto;
    line-height: 1.5;
}

/* Accessibility & Keyboard Focus */
button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible {
    outline: 2px solid #00E5FF !important;
    outline-offset: 3px !important;
}

/* Custom Sleek Dark Scrollbars */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: #080D18;
}
::-webkit-scrollbar-thumb {
    background: #1A263D;
    border-radius: 4px;
    border: 1px solid rgba(0, 229, 255, 0.1);
}
::-webkit-scrollbar-thumb:hover {
    background: #2A3C60;
}

/* Respect Reduced Motion Preferences */
@media (prefers-reduced-motion: reduce) {
    *, ::before, ::after {
        animation-delay: -1ms !important;
        animation-duration: 1ms !important;
        animation-iteration-count: 1 !important;
        background-attachment: initial !important;
        scroll-behavior: auto !important;
        transition-delay: 0s !important;
        transition-duration: 0s !important;
        transform: none !important;
    }
}
</style>
"""
