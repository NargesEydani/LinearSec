"""LinearSec: Interactive Linear Algebra Platform for Information Security."""

from __future__ import annotations

import numpy as np
import streamlit as st

from core.validation import sanitize_hill_text
from core.visualization import (
    matrix_to_latex,
    plot_degree_comparison,
    plot_matrix_heatmap,
    plot_network_graph,
    plot_syndrome_comparison,
    vector_to_latex,
)
from modules.encryption import analyze_hill_key, hill_decrypt, hill_encrypt
from modules.error_detection import HAMMING_7_4_G, HAMMING_7_4_H, run_linear_block_code
from modules.network_analysis import analyze_network_anomaly, get_preset_scenarios

st.set_page_config(
    page_title="LinearSec | جبر خطی در امنیت اطلاعات",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "صفحه اصلی",
    "شبیه‌ساز 1 · رمزنگاری هیل",
    "شبیه‌ساز 2 · تشخیص خطا",
    "شبیه‌ساز 3 · تحلیل شبکه",
]

_SVG_OPEN = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" '
    'aria-hidden="true">'
)
ICON_KEY = (
    _SVG_OPEN
    + '<circle cx="7.5" cy="15.5" r="5.5"/><path d="m21 2-9.6 9.6"/>'
    + '<path d="m15.5 7.5 3 3L22 7l-3-3"/></svg>'
)
ICON_SIGNAL = (
    _SVG_OPEN
    + '<path d="M4.9 19.1C1 15.2 1 8.8 4.9 4.9"/>'
    + '<path d="M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5"/>'
    + '<circle cx="12" cy="12" r="2"/>'
    + '<path d="M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5"/>'
    + '<path d="M19.1 4.9C23 8.8 23 15.1 19.1 19"/></svg>'
)
ICON_NETWORK = (
    _SVG_OPEN
    + '<circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/>'
    + '<circle cx="18" cy="19" r="3"/>'
    + '<line x1="8.59" x2="15.42" y1="13.51" y2="17.49"/>'
    + '<line x1="15.41" x2="8.59" y1="6.51" y2="10.49"/></svg>'
)
ICON_SHIELD = (
    _SVG_OPEN
    + '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 '
    + '4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 '
    + '1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>'
    + '<path d="M12 8v4"/><path d="M12 16h.01"/></svg>'
)

HILL_MODES = ("رمزگذاری", "رمزگشایی")
HILL_DEFAULT_KEYS = {
    2: [[3, 3], [2, 5]],
    3: [[6, 24, 1], [13, 16, 10], [20, 17, 15]],
}

NET_MODE_PRESET = "سناریوهای آماده"
NET_MODE_MANUAL = "ویرایش دستی یال‌ها"
NET_SCENARIO_LABELS = {
    "normal": "وضعیت عادی (خط پایه)",
    "port_scan": "پویش پورت توسط Workstation-1",
}

PLOTLY_CONFIG = {"displaylogo": False, "responsive": True}


def is_dark_theme() -> bool:
    """Detect whether the active Streamlit theme is dark."""
    try:
        theme = st.context.theme
        return getattr(theme, "type", None) == "dark"
    except Exception:
        return False


def ensure_state(key: str, default) -> None:
    """Initialize a session-state key if it has not been set yet."""
    if key not in st.session_state:
        st.session_state[key] = default


def inject_global_css(dark_mode: bool) -> None:
    """Load Vazirmatn font via <link> and inject theme-aware RTL styling."""
    if dark_mode:
        palette = {
            "ACCENT": "#60A5FA",
            "ACCENT_STRONG": "#2563EB",
            "ACCENT_CYAN": "#22D3EE",
            "ACCENT_SOFT": "rgba(96, 165, 250, 0.13)",
            "GUIDE_BG": "rgba(15, 23, 42, 0.72)",
            "SURFACE": "rgba(15, 23, 42, 0.76)",
            "SURFACE_2": "rgba(30, 41, 59, 0.58)",
            "SIDEBAR_BG": "#090E1A",
            "APP_BG": "#060A14",
            "GLOW_1": "rgba(37, 99, 235, 0.18)",
            "GLOW_2": "rgba(6, 182, 212, 0.10)",
            "GRID": "rgba(148, 163, 184, 0.04)",
            "HIGHLIGHT": "rgba(255, 255, 255, 0.045)",
            "INPUT_BG": "rgba(15, 23, 42, 0.90)",
            "METRIC_BG": "rgba(30, 41, 59, 0.65)",
            "SHADOW": "0 14px 36px -22px rgba(0, 0, 0, 0.65)",
            "SHADOW_HOVER": "0 20px 44px -20px rgba(2, 8, 23, 0.80)",
            "BORDER": "rgba(148, 163, 184, 0.16)",
            "BORDER_STRONG": "rgba(96, 165, 250, 0.42)",
            "TEXT": "#F1F5F9",
            "MUTED": "#94A3B8",
            "DANGER": "#F87171",
            "DANGER_BG": "rgba(248, 113, 113, 0.12)",
            "SUCCESS": "#34D399",
            "SUCCESS_BG": "rgba(52, 211, 153, 0.12)",
            "WARNING": "#FBBF24",
            "WARNING_BG": "rgba(251, 191, 36, 0.11)",
            "INFO_BG": "rgba(96, 165, 250, 0.10)",
            "CODE_BG": "rgba(148, 163, 184, 0.13)",
        }
    else:
        palette = {
            "ACCENT": "#2563EB",
            "ACCENT_STRONG": "#1D4ED8",
            "ACCENT_CYAN": "#0891B2",
            "ACCENT_SOFT": "rgba(37, 99, 235, 0.08)",
            "GUIDE_BG": "rgba(255, 255, 255, 0.85)",
            "SURFACE": "rgba(255, 255, 255, 0.88)",
            "SURFACE_2": "rgba(248, 250, 252, 0.92)",
            "SIDEBAR_BG": "#FFFFFF",
            "APP_BG": "#F4F7FB",
            "GLOW_1": "rgba(37, 99, 235, 0.07)",
            "GLOW_2": "rgba(6, 182, 212, 0.05)",
            "GRID": "rgba(15, 23, 42, 0.03)",
            "HIGHLIGHT": "rgba(255, 255, 255, 0.90)",
            "INPUT_BG": "#FFFFFF",
            "METRIC_BG": "rgba(248, 250, 252, 0.96)",
            "SHADOW": "0 12px 32px -20px rgba(15, 23, 42, 0.18)",
            "SHADOW_HOVER": "0 18px 42px -18px rgba(37, 99, 235, 0.18)",
            "BORDER": "rgba(15, 23, 42, 0.09)",
            "BORDER_STRONG": "rgba(37, 99, 235, 0.35)",
            "TEXT": "#0F172A",
            "MUTED": "#64748B",
            "DANGER": "#DC2626",
            "DANGER_BG": "rgba(220, 38, 38, 0.07)",
            "SUCCESS": "#059669",
            "SUCCESS_BG": "rgba(5, 150, 105, 0.08)",
            "WARNING": "#B45309",
            "WARNING_BG": "rgba(217, 119, 6, 0.09)",
            "INFO_BG": "rgba(37, 99, 235, 0.06)",
            "CODE_BG": "rgba(15, 23, 42, 0.05)",
        }

    st.markdown(
        """
        <link rel="preconnect" href="https://cdn.jsdelivr.net" crossorigin>
        <link href="https://cdn.jsdelivr.net/gh/rastikerdar/vazirmatn@v33.003/Vazirmatn-font-face.css" rel="stylesheet" />
        <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet" />
        """,
        unsafe_allow_html=True,
    )

    css_template = """
    :root {
        --ls-accent: __ACCENT__;
        --ls-accent-strong: __ACCENT_STRONG__;
        --ls-accent-cyan: __ACCENT_CYAN__;
        --ls-accent-soft: __ACCENT_SOFT__;
        --ls-guide-bg: __GUIDE_BG__;
        --ls-surface: __SURFACE__;
        --ls-surface-2: __SURFACE_2__;
        --ls-sidebar-bg: __SIDEBAR_BG__;
        --ls-border: __BORDER__;
        --ls-border-strong: __BORDER_STRONG__;
        --ls-text: __TEXT__;
        --ls-muted: __MUTED__;
        --ls-danger: __DANGER__;
        --ls-danger-bg: __DANGER_BG__;
        --ls-success: __SUCCESS__;
        --ls-success-bg: __SUCCESS_BG__;
        --ls-warning: __WARNING__;
        --ls-warning-bg: __WARNING_BG__;
        --ls-info-bg: __INFO_BG__;
        --ls-code-bg: __CODE_BG__;
        --ls-input-bg: __INPUT_BG__;
        --ls-metric-bg: __METRIC_BG__;
        --ls-shadow: __SHADOW__;
        --ls-shadow-hover: __SHADOW_HOVER__;
        --ls-grid: __GRID__;
        --ls-highlight: __HIGHLIGHT__;
    }

    html, body, .stApp, [class*="css"],
    [data-testid="stAppViewContainer"], [data-testid="stSidebar"], [data-testid="stMain"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] table,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMetricLabel"] p,
    [data-testid="stTab"] p,
    button, input, textarea, select {
        font-family: 'Vazirmatn', system-ui, -apple-system, sans-serif !important;
    }

    code, pre, kbd, samp,
    [data-testid="stMarkdownContainer"] code,
    [data-testid="stMarkdownContainer"] pre {
        font-family: 'JetBrains Mono', 'Consolas', monospace !important;
    }

    /* Hide Streamlit header anchor link icons that overlap RTL headings */
    [data-testid="stHeaderActionElements"] {
        display: none !important;
    }

    /* Background */
    [data-testid="stApp"] {
        background:
            radial-gradient(960px 480px at 85% -6%, __GLOW_1__, transparent 60%),
            radial-gradient(720px 380px at 4% 106%, __GLOW_2__, transparent 60%),
            linear-gradient(var(--ls-grid) 1px, transparent 1px),
            linear-gradient(90deg, var(--ls-grid) 1px, transparent 1px),
            __APP_BG__;
        background-size: auto, auto, 44px 44px, 44px 44px, auto;
        background-attachment: fixed;
    }

    [data-testid="stMainBlockContainer"] {
        padding: 2.8rem clamp(1rem, 2.5vw, 2.2rem) 2.5rem !important;
        max-width: 1220px;
    }

    [data-testid="stMain"], [data-testid="stSidebar"], [data-testid="stMainBlockContainer"] {
        direction: rtl;
    }
    [data-testid="stMarkdownContainer"], .stMarkdown, [data-testid="stCaptionContainer"] {
        direction: rtl;
        text-align: right;
    }
    [data-testid="stMarkdownContainer"] ol,
    [data-testid="stMarkdownContainer"] ul {
        direction: rtl !important;
        text-align: right !important;
        padding-right: 1.5rem !important;
        padding-left: 0 !important;
        margin: 0.4rem 0 !important;
    }
    [data-testid="stMarkdownContainer"] li {
        text-align: right !important;
    }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p {
        font-size: 0.92rem;
        line-height: 1.9;
    }
    [data-testid="stCaptionContainer"], .stCaption {
        font-size: 0.8rem !important;
        line-height: 1.8;
        color: var(--ls-muted);
    }

    /* Keep formulas, code, inputs, and charts strictly LTR */
    .katex, .katex-display, [data-testid="stLatex"], code, pre,
    [data-testid="stCode"], .js-plotly-plot {
        direction: ltr !important;
        unicode-bidi: isolate;
    }
    [data-testid="stLatex"], .katex-display {
        text-align: center !important;
        overflow-x: auto;
        overflow-y: hidden;
    }
    input[type="text"], input[type="number"], textarea {
        direction: ltr !important;
        text-align: left !important;
    }
    [data-testid="stSelectbox"] input[type="text"] {
        direction: rtl !important;
        text-align: right !important;
    }

    /* Hide default Streamlit top chrome */
    [data-testid="stBaseButton-header"], [data-testid="stMainMenuButton"],
    [data-testid="stAppDeployButton"] {
        display: none !important;
    }
    [data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        width: 260px !important;
        min-width: 260px !important;
        background: var(--ls-sidebar-bg) !important;
        border-left: 1px solid var(--ls-border);
    }
    .ls-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        direction: rtl;
        padding: 0.3rem 0.15rem;
    }
    .ls-brand-mark {
        flex: 0 0 42px;
        width: 42px;
        height: 42px;
        border-radius: 12px;
        display: grid;
        place-items: center;
        background: linear-gradient(135deg, #2563EB 0%, #0891B2 100%);
        color: #FFFFFF;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.4rem;
        font-weight: 700;
        box-shadow: 0 10px 24px -8px rgba(37, 99, 235, 0.55);
    }
    .ls-brand-name {
        direction: ltr;
        text-align: right;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.15rem;
        font-weight: 700;
        color: var(--ls-text);
        line-height: 1.2;
    }
    .ls-brand-sub {
        color: var(--ls-muted);
        font-size: 0.72rem;
        margin-top: 0.15rem;
    }
    .ls-side-rule {
        height: 1px;
        margin: 0.8rem 0;
        background: linear-gradient(90deg, transparent, var(--ls-border), transparent);
    }
    .ls-side-tip {
        direction: rtl;
        padding: 0.8rem 0.85rem;
        border-radius: 14px;
        border: 1px solid var(--ls-border);
        background: var(--ls-surface);
    }
    .ls-side-tip-label {
        color: var(--ls-accent);
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .ls-side-tip p {
        margin: 0;
        color: var(--ls-muted);
        font-size: 0.76rem !important;
        line-height: 1.75 !important;
    }
    .ls-theme-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        margin-top: 0.7rem;
        padding: 0.32rem 0.65rem;
        border-radius: 999px;
        border: 1px solid var(--ls-border);
        background: var(--ls-surface);
        color: var(--ls-muted);
        font-size: 0.72rem;
    }
    .ls-theme-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: var(--ls-accent-cyan);
    }

    /* Sidebar radio nav */
    [data-testid="stSidebar"] [data-testid="stRadioOption"] {
        width: 100%;
        padding: 0.58rem 0.75rem;
        border-radius: 11px;
        border: 1px solid transparent;
        color: var(--ls-muted) !important;
        transition: all 0.15s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"] > div:first-of-type > div:first-of-type {
        display: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {
        background: var(--ls-accent-soft);
        color: var(--ls-text) !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
        background: var(--ls-accent-soft);
        border-color: var(--ls-border-strong);
        color: var(--ls-text) !important;
        font-weight: 700;
        box-shadow: inset -3px 0 0 0 var(--ls-accent);
    }

    /* Containers, buttons, tabs, metrics */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 16px !important;
        border: 1px solid var(--ls-border) !important;
        background: var(--ls-surface) !important;
        box-shadow: var(--ls-shadow) !important;
        padding: 1.05rem 1.15rem !important;
    }
    [data-testid="stBaseButton-primary"] {
        border-radius: 11px !important;
        font-weight: 700 !important;
        font-size: 0.86rem !important;
        color: #FFFFFF !important;
        border: none !important;
        background: linear-gradient(120deg, #2563EB 0%, #0891B2 100%) !important;
        box-shadow: 0 10px 22px -10px rgba(37, 99, 235, 0.65) !important;
    }
    [data-testid="stBaseButton-secondary"], .stButton > button {
        border-radius: 11px !important;
        font-weight: 600 !important;
        font-size: 0.83rem !important;
        background: var(--ls-surface) !important;
        border: 1px solid var(--ls-border) !important;
        color: var(--ls-text) !important;
    }
    [data-testid="stBaseButton-secondary"]:hover, .stButton > button:hover {
        border-color: var(--ls-border-strong) !important;
        background: var(--ls-accent-soft) !important;
        color: var(--ls-accent) !important;
    }
    .stTabs [role="tablist"] {
        display: inline-flex;
        gap: 0.25rem;
        padding: 0.28rem !important;
        border: 1px solid var(--ls-border) !important;
        border-radius: 13px !important;
        background: var(--ls-surface) !important;
    }
    [data-testid="stTab"] {
        border-radius: 9px !important;
        padding: 0.45rem 0.9rem !important;
        color: var(--ls-muted) !important;
    }
    [data-testid="stTab"][aria-selected="true"] {
        color: #FFFFFF !important;
        background: linear-gradient(135deg, #2563EB 0%, #0891B2 100%) !important;
    }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }
    [data-testid="stMetric"] {
        background: var(--ls-metric-bg) !important;
        border: 1px solid var(--ls-border) !important;
        border-radius: 13px !important;
        padding: 0.7rem 0.85rem !important;
    }
    [data-testid="stMetricValue"] {
        direction: rtl;
        text-align: right;
        font-size: 1.4rem !important;
        font-weight: 700 !important;
        color: var(--ls-text);
    }

    /* Hero section */
    .st-key-home_hero {
        position: relative;
        overflow: hidden;
        padding: 2rem 2.1rem !important;
        border-radius: 22px !important;
        border: 1px solid rgba(147, 197, 253, 0.20) !important;
        background: linear-gradient(135deg, #070D1D 0%, #0F2347 55%, #0B3554 100%) !important;
        box-shadow: 0 26px 64px -28px rgba(2, 8, 23, 0.75) !important;
    }
    .ls-hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        direction: ltr;
        margin-bottom: 0.9rem;
        padding: 0.3rem 0.7rem;
        border-radius: 999px;
        border: 1px solid rgba(147, 197, 253, 0.25);
        background: rgba(37, 99, 235, 0.18);
        color: #BFDBFE;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.65rem;
        font-weight: 600;
        letter-spacing: 0.11em;
    }
    .ls-pulse {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #22D3EE;
        display: inline-block;
    }
    h1.ls-hero-title {
        margin: 0 0 0.75rem !important;
        color: #F8FAFC !important;
        font-size: clamp(1.55rem, 2.3vw, 2.25rem) !important;
        font-weight: 800 !important;
        line-height: 1.5 !important;
    }
    .ls-swoosh {
        color: #7DD3FC;
    }
    .ls-hero-desc {
        max-width: 600px;
        margin: 0 0 1.15rem !important;
        color: #CBD5E1 !important;
        font-size: 0.94rem !important;
        line-height: 1.95 !important;
    }
    .ls-orbit-visual {
        position: relative;
        width: 100%;
        max-width: 210px;
        aspect-ratio: 1 / 1;
        margin-inline: auto;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .ls-orbit-ring {
        position: absolute;
        border-radius: 50%;
    }
    .ls-orbit-ring.ring-1 {
        width: 76%;
        height: 76%;
        border: 1px dashed rgba(147, 197, 253, 0.35);
    }
    .ls-orbit-ring.ring-2 {
        width: 100%;
        height: 100%;
        border: 1px solid rgba(147, 197, 253, 0.14);
    }
    .ls-orbit-core {
        position: relative;
        z-index: 2;
        width: 48%;
        height: 48%;
        border-radius: 50%;
        padding: 2px;
        background: linear-gradient(135deg, #3B82F6, #22D3EE);
    }
    .ls-orbit-core-inner {
        width: 100%;
        height: 100%;
        border-radius: 50%;
        background: #060C1B;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
    }
    .ls-orbit-core .glyph {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.8rem;
        font-weight: 700;
        color: #93C5FD;
        line-height: 1;
    }
    .ls-orbit-core .sub {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.48rem;
        letter-spacing: 0.1em;
        color: #94A3B8;
        margin-top: 0.15rem;
    }
    .ls-chip {
        position: absolute;
        z-index: 3;
        direction: ltr;
        padding: 0.25rem 0.5rem;
        border-radius: 8px;
        border: 1px solid rgba(147, 197, 253, 0.22);
        background: rgba(6, 12, 27, 0.88);
        color: #DBEAFE;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.6rem;
    }
    .ls-chip.c1 { top: 2%; left: -6%; }
    .ls-chip.c2 { bottom: 2%; right: -6%; }

    /* Headers, guides, cards, notes */
    .ls-page-head {
        display: flex;
        align-items: center;
        gap: 0.85rem;
        direction: rtl;
        margin-bottom: 0.35rem;
    }
    .ls-page-icon {
        flex: 0 0 46px;
        width: 46px;
        height: 46px;
        border-radius: 13px;
        display: grid;
        place-items: center;
        color: var(--ls-accent);
        background: var(--ls-accent-soft);
        border: 1px solid var(--ls-border-strong);
    }
    .ls-page-icon svg { width: 22px; height: 22px; }
    .ls-page-kicker {
        direction: ltr;
        text-align: right;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        color: var(--ls-accent);
    }
    h1.ls-page-title {
        margin: 0 !important;
        font-size: 1.55rem !important;
        font-weight: 800 !important;
        color: var(--ls-text);
    }
    .ls-section-head {
        margin: 1.4rem 0 0.7rem;
    }
    .ls-eyebrow {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        color: var(--ls-accent);
    }
    .ls-section-head h2 {
        margin: 0.1rem 0 0 !important;
        font-size: 1.28rem !important;
        font-weight: 800 !important;
        color: var(--ls-text);
    }
    .ls-guide {
        background: var(--ls-guide-bg);
        border: 1px solid var(--ls-border);
        border-right: 3px solid var(--ls-accent);
        border-radius: 14px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.6rem;
        font-size: 0.88rem;
        line-height: 1.85;
        color: var(--ls-text);
    }
    .ls-guide-title {
        font-weight: 800;
        font-size: 0.85rem;
        color: var(--ls-accent);
        margin-bottom: 0.25rem;
    }
    .ls-guide-steps {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.4rem 1rem;
        margin-top: 0.55rem;
    }
    .ls-guide-step {
        display: flex;
        align-items: flex-start;
        gap: 0.5rem;
    }
    .ls-guide-step-num {
        flex: 0 0 1.4rem;
        width: 1.4rem;
        height: 1.4rem;
        margin-top: 0.15rem;
        border-radius: 7px;
        background: var(--ls-accent-soft);
        color: var(--ls-accent);
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.72rem;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        justify-content: center;
    }
    .ls-note {
        border-radius: 13px;
        padding: 0.8rem 0.95rem;
        margin: 0.45rem 0;
        border: 1px solid var(--ls-border);
        border-right: 3px solid var(--ls-accent);
        background: var(--ls-info-bg);
        line-height: 1.85;
        font-size: 0.86rem;
        color: var(--ls-text);
    }
    .ls-note-title { font-weight: 800; margin-bottom: 0.15rem; }
    .ls-note.warning { border-right-color: var(--ls-warning); background: var(--ls-warning-bg); }
    .ls-note.warning .ls-note-title { color: var(--ls-warning); }
    .ls-note.danger { border-right-color: var(--ls-danger); background: var(--ls-danger-bg); }
    .ls-note.danger .ls-note-title { color: var(--ls-danger); }
    .ls-note.success { border-right-color: var(--ls-success); background: var(--ls-success-bg); }
    .ls-note.success .ls-note-title { color: var(--ls-success); }

    /* Home simulator cards & honesty */
    .st-key-home_lab_card_1, .st-key-home_lab_card_2, .st-key-home_lab_card_3 {
        padding: 1.15rem !important;
        border-radius: 18px !important;
        border: 1px solid var(--ls-border) !important;
        background: var(--ls-surface) !important;
        box-shadow: var(--ls-shadow) !important;
    }
    .ls-lab-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.7rem;
    }
    .ls-lab-index {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.7rem;
        font-weight: 700;
        color: var(--ls-accent);
    }
    .ls-lab-tag {
        direction: ltr;
        padding: 0.2rem 0.5rem;
        border-radius: 999px;
        background: var(--ls-code-bg);
        color: var(--ls-muted);
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.62rem;
    }
    .ls-lab-icon {
        width: 42px;
        height: 42px;
        margin-bottom: 0.7rem;
        border-radius: 12px;
        display: grid;
        place-items: center;
        color: var(--ls-accent);
        background: var(--ls-accent-soft);
        border: 1px solid var(--ls-border-strong);
    }
    .ls-lab-icon svg { width: 20px; height: 20px; }
    h3.ls-lab-card-title {
        margin: 0 0 0.35rem !important;
        font-size: 1.05rem !important;
        font-weight: 800 !important;
        color: var(--ls-text);
    }
    p.ls-lab-card-desc {
        margin: 0 0 0.7rem !important;
        color: var(--ls-muted) !important;
        font-size: 0.84rem !important;
        line-height: 1.85 !important;
    }
    .ls-tags {
        display: flex;
        flex-wrap: wrap;
        justify-content: flex-end;
        gap: 0.35rem;
        margin: 0 0 0.7rem;
        padding: 0;
        list-style: none;
        direction: ltr;
    }
    .ls-tags li {
        padding: 0.22rem 0.5rem;
        border-radius: 6px;
        background: var(--ls-accent-soft);
        color: var(--ls-accent);
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.65rem;
        font-weight: 600;
    }
    .ls-honesty {
        margin-top: 1.4rem;
        padding: 1.1rem 1.2rem;
        border-radius: 18px;
        border: 1px solid var(--ls-border);
        border-right: 3px solid var(--ls-warning);
        background: var(--ls-surface);
    }
    .ls-honesty-head {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.85rem;
    }
    .ls-honesty-icon {
        width: 38px;
        height: 38px;
        border-radius: 11px;
        display: grid;
        place-items: center;
        color: var(--ls-warning);
        background: var(--ls-warning-bg);
    }
    .ls-honesty-icon svg { width: 20px; height: 20px; }
    .ls-honesty-head h3 {
        margin: 0.1rem 0 0 !important;
        font-size: 0.98rem !important;
        font-weight: 800 !important;
        color: var(--ls-text);
    }
    .ls-honesty-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.7rem;
    }
    .ls-honesty-item {
        padding: 0.7rem 0.8rem;
        border-radius: 12px;
        border: 1px solid var(--ls-border);
        background: var(--ls-surface-2);
    }
    .ls-honesty-tag {
        display: inline-block;
        margin-bottom: 0.3rem;
        direction: ltr;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.62rem;
        font-weight: 600;
        color: var(--ls-warning);
    }
    .ls-honesty-item p {
        margin: 0 !important;
        color: var(--ls-muted);
        font-size: 0.8rem;
        line-height: 1.8;
    }
    .ls-footer {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 1.8rem;
        padding-top: 0.9rem;
        border-top: 1px solid var(--ls-border);
        color: var(--ls-muted);
        font-size: 0.75rem;
    }
    .ls-footer-brand { font-family: 'Space Grotesk', sans-serif; font-weight: 700; color: var(--ls-text); }
    .ls-footer-right { direction: ltr; font-family: 'Space Grotesk', sans-serif; font-size: 0.7rem; }

    /* Bit grid & RTL tables */
    .ls-bitgrid {
        display: grid;
        grid-template-columns: repeat(7, minmax(0, 1fr));
        gap: 0.45rem;
        direction: ltr;
        margin: 0.5rem 0 0.35rem;
    }
    .ls-bit-cell {
        border: 1px solid var(--ls-border);
        border-radius: 12px;
        padding: 0.45rem 0.2rem;
        text-align: center;
        background: var(--ls-metric-bg);
    }
    .ls-bit-cell.is-error { border-color: var(--ls-danger); background: var(--ls-danger-bg); }
    .ls-bit-cell.is-corrected { outline: 2px solid var(--ls-success); outline-offset: -2px; }
    .ls-bit-index { font-size: 0.68rem; color: var(--ls-muted); font-family: 'JetBrains Mono', monospace; }
    .ls-bit-value { font-size: 1.3rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; color: var(--ls-text); }
    .ls-bit-meta { font-size: 0.6rem; color: var(--ls-muted); font-family: 'JetBrains Mono', monospace; }
    .ls-table-wrap {
        max-height: 320px;
        overflow-y: auto;
        border: 1px solid var(--ls-border);
        border-radius: 12px;
        background: var(--ls-surface-2);
    }
    .ls-table { width: 100%; border-collapse: collapse; direction: rtl; font-size: 0.86rem; }
    .ls-table th {
        text-align: right;
        font-weight: 700;
        font-size: 0.76rem;
        color: var(--ls-muted);
        background: var(--ls-code-bg);
        border-bottom: 1px solid var(--ls-border);
        padding: 0.58rem 0.65rem;
    }
    .ls-table td { padding: 0.52rem 0.65rem; border-bottom: 1px solid var(--ls-border); }
    .ls-table .ltr { direction: ltr; text-align: right; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
    .ls-ltr { direction: ltr; unicode-bidi: isolate; white-space: nowrap; }

    @media (max-width: 900px) {
        .ls-honesty-grid, .ls-guide-steps { grid-template-columns: 1fr; }
    }
    @media (max-width: 768px) {
        .ls-bitgrid { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    }
    """

    css = css_template
    for key, value in palette.items():
        css = css.replace(f"__{key}__", value)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_lab_header(icon: str, kicker: str, title: str) -> None:
    """Render the page header shared by all simulators."""
    st.markdown(
        '<div class="ls-page-head">'
        f'<div class="ls-page-icon">{icon}</div>'
        '<div class="ls-page-head-text">'
        f'<div class="ls-page-kicker">{kicker}</div>'
        f'<h1 class="ls-page-title">{title}</h1>'
        "</div></div>",
        unsafe_allow_html=True,
    )


def render_guide(what: str, steps: list[str]) -> None:
    """Render an onboarding box explaining how to use a simulator."""
    steps_html = "".join(
        '<div class="ls-guide-step">'
        f'<span class="ls-guide-step-num">{index}</span>'
        f'<span class="ls-guide-step-text">{step}</span>'
        "</div>"
        for index, step in enumerate(steps, start=1)
    )
    st.markdown(
        '<div class="ls-guide">'
        '<div class="ls-guide-title">راهنمای سریع</div>'
        f"<div>{what}</div>"
        f'<div class="ls-guide-steps">{steps_html}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_note(kind: str, title: str, body: str) -> None:
    """Render a styled semantic note box."""
    css_class = "" if kind == "info" else f" {kind}"
    st.markdown(
        f'<div class="ls-note{css_class}">'
        f'<div class="ls-note-title">{title}</div>'
        f"<div>{body}</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render a minimal page footer."""
    st.markdown(
        '<div class="ls-footer">'
        '<span><span class="ls-footer-brand">LinearSec</span> · '
        "پلتفرم تعاملی جبر خطی در امنیت اطلاعات</span>"
        '<span class="ls-footer-right">ACADEMIC SANDBOX · 2026</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def go_to_page(page_name: str) -> None:
    """Switch the active page through session state."""
    st.session_state["current_page"] = page_name


# ---------------------------------------------------------
# Preset callbacks
# ---------------------------------------------------------
def apply_hill_preset(size: int, key: list[list[int]], text: str, mode: str) -> None:
    """Load a Hill Cipher preset into session state."""
    st.session_state["hill_size"] = size
    st.session_state["hill_mode"] = mode
    st.session_state["hill_text"] = text
    for r, row in enumerate(key):
        for c, value in enumerate(row):
            st.session_state[f"hill_k_{size}_{r}_{c}"] = int(value)


def apply_hamming_preset(message: str, error_positions: list[int]) -> None:
    """Load a Hamming(7,4) channel-error preset into session state."""
    st.session_state["ham_msg"] = message
    st.session_state["ham_err"] = list(error_positions)


def sync_network_edges(scenario_key: str) -> None:
    """Synchronize manual edge checkbox keys with a preset scenario."""
    scenarios = get_preset_scenarios()
    matrix = (
        scenarios["anomalous_port_scan"]
        if scenario_key == "port_scan"
        else scenarios["baseline"]
    )
    n = matrix.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            st.session_state[f"net_edge_{i}_{j}"] = bool(matrix[i, j])


def on_network_scenario_change() -> None:
    """React to preset scenario selection changes."""
    sync_network_edges(st.session_state.get("net_scenario", "normal"))


def on_network_mode_change() -> None:
    """React to switching between preset and manual edge-editing modes."""
    sync_network_edges(st.session_state.get("net_scenario", "normal"))


def load_network_scenario(scenario_key: str) -> None:
    """Load a named preset scenario into the manual edge editor."""
    st.session_state["net_scenario"] = scenario_key
    sync_network_edges(scenario_key)


# ---------------------------------------------------------
# Home page
# ---------------------------------------------------------
def _home_lab_card_html(
    index: str,
    tag: str,
    icon: str,
    title: str,
    description: str,
    tags: list[str],
) -> str:
    """Build the inner markup for a home-page simulator card."""
    tags_html = "".join(f"<li>{item}</li>" for item in tags)
    return (
        '<div class="ls-lab-head">'
        f'<span class="ls-lab-index">{index}</span>'
        f'<span class="ls-lab-tag">{tag}</span>'
        "</div>"
        f'<div class="ls-lab-icon">{icon}</div>'
        f'<h3 class="ls-lab-card-title">{title}</h3>'
        f'<p class="ls-lab-card-desc">{description}</p>'
        f'<ul class="ls-tags">{tags_html}</ul>'
    )


def render_home() -> None:
    """Render a clean, academic landing page for LinearSec."""
    hero_copy = (
        '<div class="ls-hero-copy">'
        '<div class="ls-hero-eyebrow"><span class="ls-pulse"></span>'
        "LINEAR ALGEBRA × INFORMATION SECURITY</div>"
        '<h1 class="ls-hero-title">پلتفرم تعاملی '
        '<span class="ls-swoosh">جبر خطی</span> در امنیت اطلاعات</h1>'
        '<p class="ls-hero-desc">'
        "LinearSec یک محیط شبیه‌سازی تعاملی برای بررسی کاربرد عملی ماتریس‌ها، حساب پیمانه‌ای، "
        "میدان متناهی GF(2) و نظریه گراف در مسائل رمزنگاری، تشخیص خطا و تحلیل شبکه است."
        "</p>"
        "</div>"
    )
    orbit_visual = (
        '<div class="ls-orbit-visual" aria-hidden="true">'
        '<div class="ls-orbit-ring ring-1"></div>'
        '<div class="ls-orbit-ring ring-2"></div>'
        '<div class="ls-orbit-core"><div class="ls-orbit-core-inner">'
        '<span class="glyph">λ</span><span class="sub">LinearSec</span>'
        "</div></div>"
        '<span class="ls-chip c1">C ≡ K·P (mod 26)</span>'
        '<span class="ls-chip c2">s = H·rᵀ (mod 2)</span>'
        "</div>"
    )

    with st.container(border=False, key="home_hero"):
        hero_copy_col, hero_visual_col = st.columns([1.6, 0.75], gap="medium")
        with hero_copy_col:
            st.markdown(hero_copy, unsafe_allow_html=True)
            st.button(
                "ورود به شبیه‌ساز 1 ←",
                key="home_hero_cta",
                type="primary",
                on_click=go_to_page,
                args=(PAGES[1],),
            )
        with hero_visual_col:
            st.markdown(orbit_visual, unsafe_allow_html=True)

    st.markdown(
        '<div class="ls-section-head">'
        '<span class="ls-eyebrow">SIMULATORS</span>'
        "<h2>شبیه‌سازهای تعاملی</h2>"
        "</div>",
        unsafe_allow_html=True,
    )

    sim_cards = [
        (
            "home_lab_card_1",
            "home_go_lab1",
            "SIM 01",
            "Z26 · Modular Arithmetic",
            ICON_KEY,
            "رمزنگاری ماتریسی (Hill Cipher)",
            "رمزگذاری و رمزگشایی بلوکی با ماتریس کلید 2×2 و 3×3، بررسی معکوس‌پذیری "
            "در پیمانه 26 و نمایش گام‌به‌گام ضرب ماتریسی.",
            ["Hill Cipher", "Modular Inverse"],
            "باز کردن شبیه‌ساز 1 ←",
            PAGES[1],
        ),
        (
            "home_lab_card_2",
            "home_go_lab2",
            "SIM 02",
            "GF(2) · Linear Block Codes",
            ICON_SIGNAL,
            "تشخیص و تصحیح خطا (Hamming 7,4)",
            "کدگذاری پیام‌های 4 بیتی در میدان GF(2)، شبیه‌سازی خطای کانال "
            "و مکان‌یابی خطای تک‌بیتی با محاسبه سندروم.",
            ["Hamming(7,4)", "Syndrome"],
            "باز کردن شبیه‌ساز 2 ←",
            PAGES[2],
        ),
        (
            "home_lab_card_3",
            "home_go_lab3",
            "SIM 03",
            "Graph Theory · Laplacian",
            ICON_NETWORK,
            "تحلیل ناهنجاری شبکه",
            "مدل‌سازی ارتباطات شبکه با ماتریس مجاورت و لاپلاسی، ویرایش دستی یال‌ها "
            "و شناسایی گره‌های دارای تغییر ساختار غیرمعمول.",
            ["Adjacency", "Laplacian"],
            "باز کردن شبیه‌ساز 3 ←",
            PAGES[3],
        ),
    ]

    columns = st.columns(3)
    for column, (
        card_key,
        button_key,
        index,
        tag,
        icon,
        title,
        description,
        tags,
        button_label,
        target_page,
    ) in zip(columns, sim_cards):
        with column:
            with st.container(border=False, key=card_key):
                st.markdown(
                    _home_lab_card_html(index, tag, icon, title, description, tags),
                    unsafe_allow_html=True,
                )
                st.button(
                    button_label,
                    key=button_key,
                    width="stretch",
                    type="primary",
                    on_click=go_to_page,
                    args=(target_page,),
                )

    st.markdown(
        '<div class="ls-honesty">'
        '<div class="ls-honesty-head">'
        f'<div class="ls-honesty-icon">{ICON_SHIELD}</div>'
        "<div>"
        '<span class="ls-eyebrow">ACADEMIC SCOPE</span>'
        "<h3>محدوده علمی و آموزشی پروژه</h3>"
        "</div></div>"
        '<div class="ls-honesty-grid">'
        '<div class="ls-honesty-item">'
        '<span class="ls-honesty-tag">HILL CIPHER</span>'
        "<p>الگوریتم هیل کلاسیک و خطی است و در برابر حمله متن آشکار معلوم "
        '(<span class="ls-ltr">Known-Plaintext Attack</span>) آسیب‌پذیر است؛ کاربرد آن صرفاً آموزشی است.</p>'
        "</div>"
        '<div class="ls-honesty-item">'
        '<span class="ls-honesty-tag">HAMMING(7,4)</span>'
        "<p>برای تصحیح خطای تک‌بیتی کانال طراحی شده و جایگزین مکانیزم‌های احراز اصالت "
        "رمزنگاری مانند HMAC نیست.</p>"
        "</div>"
        '<div class="ls-honesty-item">'
        '<span class="ls-honesty-tag">NETWORK ANALYSIS</span>'
        "<p>تحلیل‌ها روی گراف‌های مصنوعی انجام می‌شوند و ناهنجاری ساختاری به‌تنهایی اثبات "
        "وقوع حمله سایبری نیست.</p>"
        "</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# Simulator 1: Hill Cipher
# ---------------------------------------------------------
def _hill_invalid_key_reason(gcd_value: int) -> str:
    """Return a Persian explanation for an invalid Hill key."""
    if gcd_value == 13:
        return "دترمینان مضرب 13 است؛ بنابراین با 26 متباین نیست."
    if gcd_value == 26:
        return "دترمینان بر 26 بخش‌پذیر است؛ بنابراین با 26 متباین نیست."
    return "دترمینان زوج است؛ بنابراین با 26 متباین نیست."


def render_lab_hill_cipher(dark_mode: bool) -> None:
    """Render Simulator 1 (Hill Cipher) with live presets and step-by-step math."""
    render_lab_header(ICON_KEY, "SIM 01 · HILL CIPHER", "رمزنگاری ماتریسی هیل")
    render_guide(
        "متن انگلیسی به بردارهای عددی تبدیل شده، در ماتریس کلید ضرب می‌شود و با ماتریس معکوس <code>K⁻¹</code> رمزگشایی می‌گردد. تمام محاسبات با اعداد صحیح دقیق انجام می‌شوند.",
        [
            "برای شروع سریع یکی از <b>مثال‌های آماده</b> را انتخاب کنید.",
            "اندازه ماتریس، درایه‌های کلید و متن ورودی را در بخش تنظیمات تغییر دهید.",
            "اعتبار کلید، دترمینان و ماتریس معکوس <code>K⁻¹</code> را بررسی کنید.",
            "جزئیات ضرب ماتریسی هر بلوک را در بخش نمایش گام‌به‌گام مشاهده کنید.",
        ],
    )

    ensure_state("hill_size", 2)
    ensure_state("hill_mode", HILL_MODES[0])
    ensure_state("hill_text", "HI")
    for size, defaults in HILL_DEFAULT_KEYS.items():
        for r in range(size):
            for c in range(size):
                ensure_state(f"hill_k_{size}_{r}_{c}", defaults[r][c])

    tab_lab, tab_theory = st.tabs(["محیط شبیه‌سازی", "مبانی و فرمول‌های ریاضی"])

    with tab_lab:
        st.markdown("#### مثال‌های آماده")
        p1, p2, p3, p4 = st.columns(4)
        p1.button(
            "معتبر 2×2 (HI)",
            key="hill_preset_2x2",
            width="stretch",
            on_click=apply_hill_preset,
            args=(2, HILL_DEFAULT_KEYS[2], "HI", HILL_MODES[0]),
        )
        p2.button(
            "معتبر 3×3 (ACT)",
            key="hill_preset_3x3",
            width="stretch",
            on_click=apply_hill_preset,
            args=(3, HILL_DEFAULT_KEYS[3], "ACT", HILL_MODES[0]),
        )
        p3.button(
            "نمونه Padding (HELLO)",
            key="hill_preset_pad",
            width="stretch",
            on_click=apply_hill_preset,
            args=(2, HILL_DEFAULT_KEYS[2], "HELLO", HILL_MODES[0]),
        )
        p4.button(
            "تست کلید نامعتبر",
            key="hill_preset_invalid",
            width="stretch",
            on_click=apply_hill_preset,
            args=(2, [[2, 4], [1, 3]], "HELLO", HILL_MODES[0]),
        )

        st.divider()
        col_cfg, col_res = st.columns([1, 1.4], gap="large")

        with col_cfg:
            with st.container(border=True):
                st.subheader("تنظیمات ورودی")
                mode_label = st.radio(
                    "حالت عملیات",
                    HILL_MODES,
                    horizontal=True,
                    key="hill_mode",
                )
                is_encrypt = mode_label == HILL_MODES[0]

                size = st.selectbox(
                    "اندازه ماتریس کلید",
                    [2, 3],
                    format_func=lambda x: f"ماتریس {x}×{x}",
                    key="hill_size",
                )

                st.markdown("**درایه‌های ماتریس کلید $K$ (اعداد صحیح):**")
                key_values: list[list[int]] = []
                for r in range(size):
                    row_cols = st.columns(size)
                    row: list[int] = []
                    for c in range(size):
                        value = row_cols[size - 1 - c].number_input(
                            f"K[{r + 1},{c + 1}]",
                            step=1,
                            key=f"hill_k_{size}_{r}_{c}",
                        )
                        row.append(int(value))
                    key_values.append(row)

                K = np.array(key_values, dtype=np.int64)
                text_input = st.text_input(
                    "متن ورودی (حروف انگلیسی A-Z)",
                    key="hill_text",
                    help="حروف کوچک به بزرگ تبدیل شده و کاراکترهای غیرانگلیسی حذف می‌شوند.",
                )
                try:
                    cleaned_preview = sanitize_hill_text(text_input)
                    preview = cleaned_preview[:46] + ("..." if len(cleaned_preview) > 46 else "")
                    st.caption(f"متن پاک‌سازی‌شده: `{preview}` — طول: {len(cleaned_preview)} حرف")
                except (ValueError, TypeError):
                    st.caption("متن باید حداقل شامل یک حرف انگلیسی (A-Z) باشد.")

        report = analyze_hill_key(K)

        with col_res:
            with st.container(border=True):
                st.subheader("بررسی اعتبار کلید در $\\mathbb{Z}_{26}$")
                m1, m2 = st.columns(2)
                m1.metric("دترمینان det(K)", report.determinant)
                m2.metric("det(K) mod 26", report.det_mod_26)
                m3, m4 = st.columns(2)
                m3.metric("gcd(det, 26)", report.gcd_with_26)
                m4.metric("det⁻¹ mod 26", report.det_inv if report.det_inv is not None else "—")

                if report.is_valid and report.inverse_key is not None:
                    render_note(
                        "success",
                        "کلید معتبر است",
                        "دترمینان با 26 متباین است؛ بنابراین ماتریس معکوس پیمانه‌ای وجود دارد.",
                    )
                    kc1, kc2 = st.columns(2)
                    with kc1:
                        st.latex(matrix_to_latex(K % 26, name=r"K \bmod 26"))
                    with kc2:
                        st.latex(matrix_to_latex(report.inverse_key, name=r"K^{-1} \bmod 26"))
                else:
                    render_note(
                        "danger",
                        "کلید نامعتبر است",
                        f"چون <code>gcd(det(K) mod 26, 26) = {report.gcd_with_26} ≠ 1</code>، "
                        f"کلید معکوس‌پذیر نیست. {_hill_invalid_key_reason(report.gcd_with_26)}",
                    )

            with st.container(border=True):
                st.subheader(f"نتیجه {'رمزگذاری' if is_encrypt else 'رمزگشایی'}")
                result: dict | None = None
                error_message: str | None = None

                if report.is_valid:
                    try:
                        result = (
                            hill_encrypt(text_input, K)
                            if is_encrypt
                            else hill_decrypt(text_input, K)
                        )
                    except (ValueError, TypeError) as exc:
                        err_str = str(exc)
                        if "at least one English letter" in err_str:
                            error_message = "متن ورودی باید حداقل یک حرف انگلیسی A-Z داشته باشد."
                        elif "multiple of block size" in err_str:
                            error_message = "طول متن رمزشده باید مضربی از اندازه بلوک باشد."
                        else:
                            error_message = f"خطای ورودی: {err_str}"
                else:
                    error_message = "تا زمانی که کلید معتبر نباشد، عملیات انجام نمی‌شود."

                if error_message:
                    render_note("danger", "امکان اجرا وجود ندارد", error_message)
                elif result is not None:
                    st.code(result["output_text"], language="text")
                    if is_encrypt and result["pad_count"] > 0:
                        st.caption(
                            f"متن به `{result['padded_input']}` تبدیل شد ({result['pad_count']} حرف X به‌عنوان Padding اضافه شد)."
                        )

                    M = (K % 26) if is_encrypt else report.inverse_key
                    steps = result["steps"]
                    with st.expander(f"نمایش گام‌به‌گام ضرب ماتریسی ({len(steps)} بلوک)", expanded=True):
                        for step in steps[:15]:
                            st.markdown(
                                f"**بلوک {step['block_index']}:** `{step['input_chars']}` ⟶ `{step['output_chars']}`"
                            )
                            if M is not None:
                                st.latex(
                                    f"{matrix_to_latex(M)} "
                                    f"{vector_to_latex(step['input_vector'])} = "
                                    f"{vector_to_latex(step['raw_product'])} "
                                    f"\\equiv {vector_to_latex(step['output_vector'])} \\pmod{{26}}"
                                )

                    render_note(
                        "warning",
                        "نکته علمی و امنیتی",
                        'الگوریتم Hill Cipher کاملاً خطی است و در برابر حمله متن آشکار معلوم '
                        '(<span class="ls-ltr">Known-Plaintext Attack</span>) آسیب‌پذیر است؛ بنابراین فقط کاربرد آموزشی دارد.',
                    )

    with tab_theory:
        with st.container(border=True):
            st.subheader("مبانی ریاضی الگوریتم هیل (Hill Cipher)")
            st.markdown(
                "**1. نگاشت حروف:** حروف انگلیسی `A` تا `Z` به اعداد `0` تا `25` نگاشت می‌شوند."
            )
            st.divider()
            st.markdown(
                "**2. شرط معکوس‌پذیری کلید در $\\mathbb{Z}_{26}$:** دترمینان ماتریس کلید باید با 26 متباین باشد:"
            )
            st.latex(r"\gcd(\det(K) \bmod 26,\; 26) = 1")
            st.divider()
            st.markdown("**3. فرمول‌های رمزگذاری، رمزگشایی و معکوس پیمانه‌ای:**")
            st.latex(r"C \equiv K \cdot P \pmod{26} \qquad , \qquad P \equiv K^{-1} \cdot C \pmod{26}")
            st.latex(r"K^{-1} \equiv \det(K)^{-1} \cdot \operatorname{adj}(K) \pmod{26}")


# ---------------------------------------------------------
# Simulator 2: Hamming(7,4)
# ---------------------------------------------------------
def _render_bit_grid(result: dict) -> None:
    """Render the 7-bit codeword, error, and received-bit strip."""
    cells = []
    located = result.get("located_bit_position")
    for idx in range(result["n"]):
        is_error = int(result["error_vector"][idx]) == 1
        is_corrected = located == idx + 1
        classes = ["ls-bit-cell"]
        if is_error:
            classes.append("is-error")
        if is_corrected:
            classes.append("is-corrected")
        cells.append(
            f'<div class="{" ".join(classes)}">'
            f'<div class="ls-bit-index">#{idx + 1}</div>'
            f'<div class="ls-bit-value">{int(result["received"][idx])}</div>'
            f'<div class="ls-bit-meta">c={int(result["codeword"][idx])} e={int(result["error_vector"][idx])}</div>'
            "</div>"
        )
    st.markdown(f'<div class="ls-bitgrid" dir="ltr">{"".join(cells)}</div>', unsafe_allow_html=True)
    st.caption("خانه قرمز = بیت تغییریافته در کانال | حاشیه سبز = بیتی که الگوریتم اصلاح کرده است.")


def render_lab_error_detection(dark_mode: bool) -> None:
    """Render Simulator 2 (Hamming(7,4)) with live bit selection and syndrome plot."""
    render_lab_header(ICON_SIGNAL, "SIM 02 · ERROR CORRECTION", "تشخیص و تصحیح خطا — Hamming(7,4)")
    render_guide(
        "پیام 4 بیتی با ماتریس مولد <code>G</code> به کلمه کد 7 بیتی تبدیل می‌شود. با انتخاب بیت‌های خطا در کانال، نحوه تشخیص و تصحیح خطای تک‌بیتی با سندروم را مشاهده کنید.",
        [
            "یکی از <b>سناریوهای آماده</b> را انتخاب کنید.",
            "پیام 4 بیتی را تغییر دهید یا شماره بیت‌های خراب را انتخاب کنید.",
            "کلمه کد، بردار دریافتی و سندروم محاسبه‌شده در <code>GF(2)</code> را بررسی کنید.",
            "در نمودار، انطباق بردار سندروم با ستون‌های ماتریس <code>H</code> را ببینید.",
        ],
    )

    ensure_state("ham_msg", "1011")
    ensure_state("ham_err", [2])

    tab_lab, tab_theory = st.tabs(["محیط شبیه‌سازی", "مبانی و فرمول‌های ریاضی"])

    with tab_lab:
        st.markdown("#### سناریوهای آماده شبیه‌سازی کانال")
        b1, b2, b3, b4 = st.columns(4)
        b1.button("ارسال سالم", key="ham_preset_ok", width="stretch", on_click=apply_hamming_preset, args=("1011", []))
        b2.button("خطای تک‌بیتی", key="ham_preset_1bit", width="stretch", on_click=apply_hamming_preset, args=("1011", [2]))
        b3.button("خطای 2 بیتی", key="ham_preset_2bit", width="stretch", on_click=apply_hamming_preset, args=("1011", [2, 5]))
        b4.button("خطای 3 بیتی پنهان", key="ham_preset_3bit", width="stretch", on_click=apply_hamming_preset, args=("1011", [1, 2, 3]))

        st.divider()
        col_in, col_out = st.columns([1, 1.5], gap="large")

        with col_in:
            with st.container(border=True):
                st.subheader("تنظیمات پیام و نویز کانال")
                msg_bits = st.text_input("پیام باینری 4 بیتی (m)", max_chars=4, key="ham_msg")
                error_positions = st.pills(
                    "بیت‌های خراب‌شده در کانال انتقال:",
                    options=[1, 2, 3, 4, 5, 6, 7],
                    selection_mode="multi",
                    format_func=lambda bit: f"بیت {bit}",
                    key="ham_err",
                )
                active_positions = list(error_positions or [])

        with col_out:
            with st.container(border=True):
                st.subheader("تحلیل زنده در $GF(2)$")
                try:
                    res = run_linear_block_code(msg_bits, error_positions=active_positions)
                    _render_bit_grid(res)

                    st.latex(rf"c = mG \bmod 2 = {vector_to_latex(res['codeword'], column=False)}")
                    st.latex(rf"r = (c + e) \bmod 2 = {vector_to_latex(res['received'], column=False)}")
                    st.latex(rf"s = H r^T \bmod 2 = {vector_to_latex(res['syndrome'])}")

                    st.plotly_chart(
                        plot_syndrome_comparison(
                            HAMMING_7_4_H,
                            res["syndrome"],
                            located_bit=res["located_bit_position"],
                            dark_mode=dark_mode,
                        ),
                        width="stretch",
                        theme=None,
                        config=PLOTLY_CONFIG,
                    )

                    located = res["located_bit_position"]
                    active_error_count = int(np.sum(res["error_vector"]))
                    recovered_text = "".join(map(str, res["recovered_message"]))

                    if not res["error_detected"]:
                        if active_error_count > 0:
                            render_note(
                                "warning",
                                "خطا پنهان ماند (سندروم صفر)",
                                f"بردار خطای انتخاب‌شده خود یک کلمه کد معتبر است؛ بنابراین سندروم صفر شده و "
                                f"پیام بازیابی‌شده (<code>{recovered_text}</code>) با پیام اصلی (<code>{msg_bits}</code>) متفاوت است.",
                            )
                        else:
                            render_note("success", "بدون خطا", "سندروم برابر صفر است و پیام به‌درستی دریافت شد.")
                    else:
                        if active_error_count == 1 and located is not None:
                            render_note(
                                "success",
                                f"خطای تک‌بیتی در بیت {located} شناسایی و اصلاح شد",
                                f"سندروم برابر ستون {located} ماتریس H است. پیام بازیابی‌شده: <code>{recovered_text}</code>",
                            )
                        else:
                            render_note(
                                "warning",
                                "محدودیت کد در خطای چندبیتی",
                                f"تعداد {active_error_count} بیت تغییر کرده است؛ کد Hamming(7,4) فقط خطای تک‌بیتی را به‌طور قطعی اصلاح می‌کند. "
                                f"پیام بازیابی‌شده: <code>{recovered_text}</code>",
                            )

                    render_note(
                        "info",
                        "نکته علمی",
                        "سندروم صفر تضمین قطعی نبود خطا نیست؛ همچنین کدهای بلوکی خطی برای مقابله با نویز کانال هستند "
                        "و جایگزین احراز اصالت رمزنگاری (مانند HMAC) نمی‌شوند.",
                    )
                except ValueError as exc:
                    render_note("danger", "ورودی نامعتبر", f"پیام باید دقیقاً 4 بیت (0 و 1) باشد. ({exc})")

    with tab_theory:
        with st.container(border=True):
            st.subheader("ماتریس‌های استاندارد Hamming(7,4) روی میدان $GF(2)$")
            c1, c2 = st.columns(2)
            with c1:
                st.latex(matrix_to_latex(HAMMING_7_4_G, name="G"))
            with c2:
                st.latex(matrix_to_latex(HAMMING_7_4_H, name="H"))
            st.divider()
            st.latex(r"c = mG \bmod 2 \qquad , \qquad G \cdot H^T \equiv \mathbf{0} \pmod 2 \qquad , \qquad s = H r^T \bmod 2")


# ---------------------------------------------------------
# Simulator 3: Network anomaly analysis
# ---------------------------------------------------------
def _flagged_nodes_table(flagged_nodes: list[dict]) -> str:
    """Build an RTL HTML table for flagged network nodes."""
    rows = [
        (
            "<tr>"
            f'<td class="ltr">{item["node"]}</td>'
            f"<td>{item['baseline_degree']}</td>"
            f"<td>{item['current_degree']}</td>"
            f'<td><span dir="ltr">{item["delta_degree"]:+d}</span></td>'
            f'<td><span dir="ltr">{item["z_score"]:.3f}</span></td>'
            "</tr>"
        )
        for item in flagged_nodes
    ]
    return (
        '<div class="ls-table-wrap"><table class="ls-table">'
        "<thead><tr><th>گره</th><th>درجه پایه d0</th><th>درجه فعلی d1</th>"
        "<th>تغییر درجه Δd</th><th>Z-Score</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def render_lab_network_analysis(dark_mode: bool) -> None:
    """Render Simulator 3 with preset scenarios, manual edge editing, and charts."""
    render_lab_header(ICON_NETWORK, "SIM 03 · NETWORK ANALYSIS", "تحلیل ناهنجاری شبکه با ماتریس‌ها")
    render_guide(
        "ساختار ارتباطات شبکه پایه (<code>A0</code>) با شبکه فعلی (<code>A1</code>) مقایسه می‌شود و تغییرات غیرمعمول با ماتریس تفاضل و لاپلاسی تحلیل می‌گردند.",
        [
            "حالت <b>سناریوهای آماده</b> یا <b>ویرایش دستی یال‌ها</b> را انتخاب کنید.",
            "در حالت دستی می‌توانید اتصال میان هر دو دستگاه را فعال یا غیرفعال کنید.",
            "آستانه حساسیت <code>|Δd|</code> را تنظیم کنید.",
            "گراف شبکه، نمودار مقایسه درجات و ماتریس‌های عددی را بررسی کنید.",
        ],
    )

    scenarios = get_preset_scenarios()
    nodes: list[str] = scenarios["nodes"]
    A_base: np.ndarray = scenarios["baseline"]
    n = len(nodes)

    ensure_state("net_mode", NET_MODE_PRESET)
    ensure_state("net_scenario", "port_scan")
    ensure_state("net_threshold", 2)
    for i in range(n):
        for j in range(i + 1, n):
            ensure_state(f"net_edge_{i}_{j}", bool(scenarios["anomalous_port_scan"][i, j]))

    tab_lab, tab_theory = st.tabs(["محیط شبیه‌سازی", "مبانی و فرمول‌های ریاضی"])

    with tab_lab:
        with st.container(border=True):
            col_ctrl1, col_ctrl2 = st.columns([1.35, 1])
            with col_ctrl1:
                net_mode = st.radio(
                    "روش تنظیم شبکه فعلی (A1):",
                    [NET_MODE_PRESET, NET_MODE_MANUAL],
                    horizontal=True,
                    key="net_mode",
                    on_change=on_network_mode_change,
                )
                if net_mode == NET_MODE_PRESET:
                    st.selectbox(
                        "انتخاب سناریو:",
                        list(NET_SCENARIO_LABELS.keys()),
                        format_func=lambda key: NET_SCENARIO_LABELS[key],
                        key="net_scenario",
                        on_change=on_network_scenario_change,
                    )
                else:
                    btn1, btn2 = st.columns(2)
                    btn1.button("بارگذاری خط پایه", key="net_load_baseline", width="stretch", on_click=load_network_scenario, args=("normal",))
                    btn2.button("بارگذاری پویش پورت", key="net_load_port_scan", width="stretch", on_click=load_network_scenario, args=("port_scan",))
            with col_ctrl2:
                threshold = st.slider("آستانه هشدار تغییر درجه (|Δd|):", min_value=1, max_value=4, key="net_threshold")

        if net_mode == NET_MODE_MANUAL:
            with st.container(border=True):
                st.markdown("#### ویرایش دستی یال‌های شبکه فعلی (A1)")
                pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
                edge_cols = st.columns(2)
                for idx, (i, j) in enumerate(pairs):
                    with edge_cols[idx % 2]:
                        st.checkbox(f"اتصال `{nodes[i]}` ↔ `{nodes[j]}`", key=f"net_edge_{i}_{j}")

        if net_mode == NET_MODE_PRESET:
            A_curr = scenarios["anomalous_port_scan"].copy() if st.session_state["net_scenario"] == "port_scan" else A_base.copy()
        else:
            A_curr = np.zeros((n, n), dtype=np.int64)
            for i in range(n):
                for j in range(i + 1, n):
                    if st.session_state.get(f"net_edge_{i}_{j}", False):
                        A_curr[i, j] = A_curr[j, i] = 1

        res = analyze_network_anomaly(A_base, A_curr, node_names=nodes, degree_delta_threshold=int(threshold))
        flagged_set = {item["node"] for item in res["flagged_nodes"]}
        delta_A = res["delta_A"]
        changed_edges = int(np.sum(np.abs(delta_A)) // 2)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("نرم فروبنیوس ||ΔA||_F", f"{res['frobenius_norm_delta_A']:.4f}")
        m2.metric("یال‌های تغییرکرده", changed_edges)
        m3.metric("گره‌های علامت‌گذاری‌شده", len(res["flagged_nodes"]))
        m4.metric("وضعیت تحلیل", "ناهنجاری" if res["has_anomaly"] else "عادی")

        g1, g2 = st.columns(2)
        with g1:
            with st.container(border=True):
                st.plotly_chart(
                    plot_network_graph(A_base, nodes, title="شبکه پایه (A0)", dark_mode=dark_mode),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                )
        with g2:
            with st.container(border=True):
                st.plotly_chart(
                    plot_network_graph(A_curr, nodes, flagged_nodes=flagged_set, delta_A=delta_A, title="شبکه فعلی (A1)", dark_mode=dark_mode),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                )

        with st.container(border=True):
            st.plotly_chart(
                plot_degree_comparison(nodes, res["degree_baseline"], res["degree_current"], flagged_nodes=flagged_set, dark_mode=dark_mode),
                width="stretch",
                theme=None,
                config=PLOTLY_CONFIG,
            )

        if res["flagged_nodes"]:
            with st.container(border=True):
                st.subheader("گزارش گره‌های دارای الگوی ارتباطی غیرمعمول")
                st.markdown(_flagged_nodes_table(res["flagged_nodes"]), unsafe_allow_html=True)

        with st.expander("مشاهده ماتریس‌های عددی (A0، A1، ΔA و لاپلاسی L1)"):
            mc1, mc2 = st.columns(2)
            with mc1:
                st.plotly_chart(plot_matrix_heatmap(A_base, "ماتریس مجاورت پایه (A0)", nodes, nodes, dark_mode=dark_mode), width="stretch", theme=None, config=PLOTLY_CONFIG)
                st.plotly_chart(plot_matrix_heatmap(res["A_current"], "ماتریس مجاورت فعلی (A1)", nodes, nodes, dark_mode=dark_mode), width="stretch", theme=None, config=PLOTLY_CONFIG)
            with mc2:
                st.plotly_chart(plot_matrix_heatmap(delta_A, "ماتریس تفاضل (ΔA)", nodes, nodes, colorscale="RdBu", zmid=0, dark_mode=dark_mode), width="stretch", theme=None, config=PLOTLY_CONFIG)
                st.plotly_chart(plot_matrix_heatmap(res["L_current"], "ماتریس لاپلاسی (L1)", nodes, nodes, colorscale="RdBu", zmid=0, dark_mode=dark_mode), width="stretch", theme=None, config=PLOTLY_CONFIG)

        render_note(
            "warning",
            "توضیح علمی",
            "این بخش یک شبیه‌ساز آموزشی بر پایه داده‌های مصنوعی است و افزایش درجه یک گره به‌تنهایی اثبات قطعی وقوع حمله سایبری نیست.",
        )

    with tab_theory:
        with st.container(border=True):
            st.subheader("مبانی ریاضی تحلیل گراف شبکه")
            st.latex(r"d_i = \sum_{j=1}^{n} A_{ij} \qquad , \qquad L = D - A")
            st.divider()
            st.latex(r"\Delta A = A^{(1)} - A^{(0)} \qquad , \qquad \|\Delta A\|_F = \sqrt{\sum_{i,j} (A^{(1)}_{ij} - A^{(0)}_{ij})^2}")


# ---------------------------------------------------------
# Sidebar and routing
# ---------------------------------------------------------
def main() -> None:
    """Configure the sidebar and render the selected page."""
    dark_mode = is_dark_theme()
    inject_global_css(dark_mode)
    ensure_state("current_page", PAGES[0])

    st.sidebar.markdown(
        '<div class="ls-brand">'
        '<div class="ls-brand-mark">λ</div>'
        '<div class="ls-brand-text">'
        '<div class="ls-brand-name">LinearSec</div>'
        '<div class="ls-brand-sub">جبر خطی × امنیت اطلاعات</div>'
        "</div></div>"
        '<div class="ls-side-rule"></div>',
        unsafe_allow_html=True,
    )

    selected = st.sidebar.radio(
        "مسیر حرکت:",
        PAGES,
        key="current_page",
        label_visibility="collapsed",
    )

    theme_label = "تم تیره فعال" if dark_mode else "تم روشن فعال"
    st.sidebar.markdown(
        '<div class="ls-side-rule"></div>'
        '<div class="ls-side-tip">'
        '<div class="ls-side-tip-label">راهنمای سریع</div>'
        "<p>در هر شبیه‌ساز از مثال‌های آماده استفاده کنید و فرمول‌ها را در تب «مبانی و فرمول‌های ریاضی» ببینید.</p>"
        "</div>"
        f'<div class="ls-theme-chip"><span class="ls-theme-dot"></span>{theme_label}</div>',
        unsafe_allow_html=True,
    )

    if selected == PAGES[0]:
        render_home()
    elif selected == PAGES[1]:
        render_lab_hill_cipher(dark_mode)
    elif selected == PAGES[2]:
        render_lab_error_detection(dark_mode)
    elif selected == PAGES[3]:
        render_lab_network_analysis(dark_mode)

    render_footer()


if __name__ == "__main__":
    main()
