"""LinearSec: An interactive Persian-language platform for linear algebra in information security."""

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
    page_title="LinearSec | جبر خطی و امنیت اطلاعات",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "خانه",
    "آزمایشگاه 1 · رمزنگاری هیل",
    "آزمایشگاه 2 · تشخیص خطا",
    "آزمایشگاه 3 · تحلیل شبکه",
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
    """Detect whether the active Streamlit theme is dark.

    Returns:
        ``True`` when Streamlit reports a dark theme; otherwise ``False``.
    """
    try:
        theme = st.context.theme
        return getattr(theme, "type", None) == "dark"
    except Exception:
        return False


def ensure_state(key: str, default) -> None:
    """Initialize a session-state key if it has not been set yet.

    Args:
        key: Session-state key name.
        default: Default value assigned when ``key`` is missing.
    """
    if key not in st.session_state:
        st.session_state[key] = default


def inject_global_css(dark_mode: bool) -> None:
    """Inject theme-aware RTL styling and reusable UI component classes.

    Args:
        dark_mode: Whether to apply the dark color palette.
    """
    if dark_mode:
        palette = {
            "ACCENT": "#60A5FA",
            "ACCENT_STRONG": "#3B82F6",
            "ACCENT_CYAN": "#22D3EE",
            "ACCENT_SOFT": "rgba(96, 165, 250, 0.14)",
            "GUIDE_BG": "rgba(15, 23, 42, 0.55)",
            "SURFACE": "rgba(15, 23, 42, 0.66)",
            "SURFACE_2": "rgba(30, 41, 59, 0.55)",
            "SIDEBAR_BG": "rgba(7, 11, 22, 0.86)",
            "APP_BG": "#070B14",
            "GLOW_1": "rgba(37, 99, 235, 0.24)",
            "GLOW_2": "rgba(6, 182, 212, 0.12)",
            "GRID": "rgba(148, 163, 184, 0.055)",
            "HIGHLIGHT": "rgba(255, 255, 255, 0.05)",
            "INPUT_BG": "rgba(15, 23, 42, 0.82)",
            "METRIC_BG": "rgba(30, 41, 59, 0.64)",
            "SHADOW": "0 18px 48px -24px rgba(0, 0, 0, 0.55)",
            "SHADOW_HOVER": "0 24px 60px -24px rgba(2, 8, 23, 0.72)",
            "BORDER": "rgba(148, 163, 184, 0.16)",
            "BORDER_STRONG": "rgba(96, 165, 250, 0.42)",
            "TEXT": "#F1F5F9",
            "MUTED": "#94A3B8",
            "DANGER": "#F87171",
            "DANGER_BG": "rgba(248, 113, 113, 0.12)",
            "SUCCESS": "#34D399",
            "SUCCESS_BG": "rgba(52, 211, 153, 0.12)",
            "WARNING": "#FBBF24",
            "WARNING_BG": "rgba(251, 191, 36, 0.12)",
            "INFO_BG": "rgba(96, 165, 250, 0.10)",
            "CODE_BG": "rgba(148, 163, 184, 0.14)",
        }
    else:
        palette = {
            "ACCENT": "#2563EB",
            "ACCENT_STRONG": "#1D4ED8",
            "ACCENT_CYAN": "#0891B2",
            "ACCENT_SOFT": "rgba(37, 99, 235, 0.09)",
            "GUIDE_BG": "rgba(255, 255, 255, 0.72)",
            "SURFACE": "rgba(255, 255, 255, 0.80)",
            "SURFACE_2": "rgba(248, 250, 252, 0.90)",
            "SIDEBAR_BG": "rgba(255, 255, 255, 0.90)",
            "APP_BG": "#F5F7FB",
            "GLOW_1": "rgba(37, 99, 235, 0.09)",
            "GLOW_2": "rgba(6, 182, 212, 0.06)",
            "GRID": "rgba(15, 23, 42, 0.04)",
            "HIGHLIGHT": "rgba(255, 255, 255, 0.80)",
            "INPUT_BG": "#FFFFFF",
            "METRIC_BG": "rgba(248, 250, 252, 0.92)",
            "SHADOW": "0 16px 40px -22px rgba(15, 23, 42, 0.22)",
            "SHADOW_HOVER": "0 22px 52px -22px rgba(37, 99, 235, 0.22)",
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
            "INFO_BG": "rgba(37, 99, 235, 0.055)",
            "CODE_BG": "rgba(15, 23, 42, 0.055)",
        }

    css_template = """
    @import url('https://fonts.googleapis.com/css29family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&family=Vazirmatn:wght@300;400;500;600;700;800;900&display=swap');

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
    [data-testid="stAppViewContainer"], [data-testid="stSidebar"], [data-testid="stMain"] {
        font-family: 'Vazirmatn', 'Segoe UI', Tahoma, sans-serif !important;
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] table,
    [data-testid="stMarkdownContainer"] .ls-guide,
    [data-testid="stMarkdownContainer"] .ls-note,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMetricLabel"] p,
    [data-testid="stTab"] p,
    button, input, textarea, select {
        font-family: 'Vazirmatn', 'Segoe UI', Tahoma, sans-serif !important;
    }
    code, pre, kbd, samp,
    [data-testid="stMarkdownContainer"] code,
    [data-testid="stMarkdownContainer"] pre {
        font-family: 'JetBrains Mono', 'Consolas', 'Courier New', monospace !important;
    }
    ::selection {
        background: var(--ls-accent-soft);
        color: var(--ls-text);
    }

    /* Animated, layered app background (works in both light and dark themes). */
    [data-testid="stApp"] {
        background:
            radial-gradient(1000px 520px at 88% -8%, __GLOW_1__, transparent 62%),
            radial-gradient(760px 420px at 2% 108%, __GLOW_2__, transparent 62%),
            linear-gradient(var(--ls-grid) 1px, transparent 1px),
            linear-gradient(90deg, var(--ls-grid) 1px, transparent 1px),
            __APP_BG__;
        background-size: auto, auto, 48px 48px, 48px 48px, auto;
        background-attachment: fixed;
    }
    [data-testid="stMainBlockContainer"] {
        padding: 1.2rem clamp(1rem, 2.6vw, 2.2rem) 2.4rem !important;
        max-width: 1240px;
    }
    [data-testid="stMain"] [data-testid="stVerticalBlock"] {
        gap: 0.78rem;
    }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"] {
        gap: 0.85rem;
    }
    [data-testid="stMain"] hr {
        margin: 0.55rem 0 !important;
        border-color: var(--ls-border) !important;
    }
    [data-testid="stMain"] a {
        color: var(--ls-accent);
    }

    /* RTL layout for Persian UI */
    [data-testid="stMain"], [data-testid="stSidebar"], [data-testid="stMainBlockContainer"] {
        direction: rtl;
    }
    [data-testid="stMarkdownContainer"], .stMarkdown {
        direction: rtl;
        text-align: right;
    }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p {
        font-size: 0.9rem;
        line-height: 1.85;
    }
    [data-testid="stCaptionContainer"], .stCaption {
        direction: rtl;
        text-align: right;
        font-size: 0.78rem !important;
        line-height: 1.75;
        color: var(--ls-muted);
    }
    [data-testid="stMetricLabel"] {
        direction: rtl;
    }
    [data-testid="stMarkdownContainer"] ul,
    [data-testid="stMarkdownContainer"] ol {
        padding-right: 1.35rem;
        padding-left: 0;
    }
    [data-testid="stMarkdownContainer"] li::marker {
        color: var(--ls-accent);
    }

    /* Typographic hierarchy */
    [data-testid="stMain"] h1 {
        font-size: 1.55rem !important;
        line-height: 1.5 !important;
        font-weight: 800 !important;
        padding-bottom: 0.15rem !important;
    }
    [data-testid="stMain"] h2 {
        font-size: 1.22rem !important;
        font-weight: 800 !important;
        padding-top: 0.1rem !important;
    }
    [data-testid="stMain"] h3 {
        font-size: 1.06rem !important;
        font-weight: 700 !important;
    }
    [data-testid="stMain"] h4 {
        font-size: 0.95rem !important;
        font-weight: 700 !important;
        margin: 0.05rem 0 0.1rem !important;
        color: var(--ls-text);
    }

    /* Keep formulas, code, matrices, inputs, and charts strictly LTR */
    .katex, .katex-display, [data-testid="stLatex"], code, pre,
    [data-testid="stCode"], .js-plotly-plot {
        direction: ltr !important;
        unicode-bidi: isolate;
    }
    [data-testid="stLatex"] {
        text-align: center !important;
    }
    .katex-display {
        text-align: center;
        margin: 0.35rem 0 !important;
        overflow-x: auto;
        overflow-y: hidden;
    }
    [data-testid="stCode"] pre, [data-testid="stCode"] code {
        text-align: left !important;
    }
    input[type="text"], input[type="number"], textarea {
        direction: ltr !important;
        text-align: left !important;
    }
    [data-testid="stSelectbox"] input[type="text"] {
        direction: rtl !important;
        text-align: right !important;
    }

    /* Streamlit chrome */
    [data-testid="stBaseButton-header"], [data-testid="stMainMenuButton"],
    [data-testid="stAppDeployButton"] {
        display: none !important;
    }
    [data-testid="stHeader"] {
        background: transparent !important;
        pointer-events: none !important;
    }
    [data-testid="stHeader"] * {
        pointer-events: none !important;
    }
    [data-testid="stHeader"] [data-testid="stExpandSidebarButton"] {
        pointer-events: auto !important;
    }
    [data-testid="stHeader"] [data-testid="stExpandSidebarButton"] {
        width: 34px;
        height: 34px;
        border-radius: 11px;
        border: 1px solid var(--ls-border) !important;
        background: var(--ls-surface) !important;
        color: var(--ls-muted) !important;
        box-shadow: var(--ls-shadow);
        backdrop-filter: blur(12px);
        transition: color 0.15s ease, border-color 0.15s ease, background 0.15s ease;
    }
    [data-testid="stHeader"] [data-testid="stExpandSidebarButton"]:hover {
        color: var(--ls-accent) !important;
        border-color: var(--ls-border-strong) !important;
        background: var(--ls-accent-soft) !important;
    }
    [data-testid="stHeader"] [data-testid="stExpandSidebarButton"] span {
        color: inherit !important;
    }

    /* Sidebar shell + brand */
    [data-testid="stSidebar"] {
        width: 252px !important;
        min-width: 252px !important;
        background: var(--ls-sidebar-bg) !important;
        border-right: 1px solid var(--ls-border);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }
    [data-testid="stSidebarContent"] {
        width: 100% !important;
    }
    [data-testid="stSidebarHeader"] {
        height: 2.7rem !important;
        min-height: 2.7rem !important;
        padding: 0.35rem 0.5rem !important;
    }
    [data-testid="stSidebarCollapseButton"] {
        visibility: visible !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebarCollapseButton"] button {
        width: 32px;
        height: 32px;
        border-radius: 10px;
        border: 1px solid var(--ls-border) !important;
        background: var(--ls-surface) !important;
        color: var(--ls-muted) !important;
        transition: color 0.15s ease, border-color 0.15s ease, background 0.15s ease;
    }
    [data-testid="stSidebarCollapseButton"] button:hover {
        color: var(--ls-accent) !important;
        border-color: var(--ls-border-strong) !important;
        background: var(--ls-accent-soft) !important;
    }
    [data-testid="stSidebarCollapseButton"] button span {
        color: inherit !important;
    }
    [data-testid="stSidebarUserContent"] {
        padding: 0.05rem 0.78rem 0.9rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        font-size: 0.82rem;
    }
    .ls-brand {
        display: flex;
        align-items: center;
        gap: 0.68rem;
        direction: rtl;
        padding: 0.25rem 0.15rem 0.1rem;
    }
    .ls-brand-mark {
        flex: 0 0 42px;
        width: 42px;
        height: 42px;
        border-radius: 13px;
        display: grid;
        place-items: center;
        background: linear-gradient(135deg, #2563EB 0%, #0891B2 100%);
        color: #FFFFFF;
        font-family: 'Space Grotesk', 'Vazirmatn', sans-serif;
        font-size: 1.45rem;
        font-weight: 700;
        line-height: 1;
        box-shadow: 0 12px 26px -8px rgba(37, 99, 235, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.32);
    }
    .ls-brand-text {
        min-width: 0;
    }
    .ls-brand-name {
        direction: ltr;
        text-align: right;
        font-family: 'Space Grotesk', 'Vazirmatn', sans-serif;
        font-size: 1.16rem;
        font-weight: 700;
        line-height: 1.15;
        letter-spacing: -0.02em;
        color: var(--ls-text);
    }
    .ls-brand-sub {
        margin-top: 0.2rem;
        color: var(--ls-muted);
        font-size: 0.68rem;
        line-height: 1.5;
    }
    .ls-side-rule {
        height: 1px;
        margin: 0.75rem 0 0.65rem;
        background: linear-gradient(90deg, transparent, var(--ls-border), transparent);
    }
    .ls-side-tip {
        direction: rtl;
        margin-top: 0.7rem;
        padding: 0.72rem 0.78rem;
        border-radius: 14px;
        border: 1px solid var(--ls-border);
        background: linear-gradient(155deg, var(--ls-accent-soft), transparent 72%), var(--ls-surface);
        box-shadow: var(--ls-shadow);
    }
    .ls-side-tip-label {
        display: flex;
        align-items: center;
        gap: 0.4rem;
        margin-bottom: 0.25rem;
        color: var(--ls-accent);
        font-size: 0.74rem;
        font-weight: 800;
    }
    .ls-side-tip p {
        margin: 0;
        color: var(--ls-muted);
        font-size: 0.73rem !important;
        line-height: 1.75 !important;
    }
    .ls-theme-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        margin-top: 0.65rem;
        padding: 0.3rem 0.58rem;
        border-radius: 999px;
        border: 1px solid var(--ls-border);
        background: var(--ls-surface);
        color: var(--ls-muted);
        font-size: 0.68rem;
        line-height: 1.4;
        direction: rtl;
    }
    .ls-theme-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: var(--ls-accent-cyan);
        box-shadow: 0 0 0 3px var(--ls-accent-soft);
    }

    /* Sidebar navigation */
    [data-testid="stSidebar"] [data-testid="stRadioGroup"] {
        gap: 0.3rem;
        width: 100%;
    }
    [data-testid="stSidebar"] [data-testid="stRadioGroup"] > div {
        width: 100%;
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"] {
        display: flex;
        align-items: center;
        position: relative;
        width: 100%;
        box-sizing: border-box;
        margin: 0;
        padding: 0.54rem 0.68rem;
        border-radius: 11px;
        border: 1px solid transparent;
        background: transparent;
        color: var(--ls-muted) !important;
        font-size: 0.8rem;
        font-weight: 500;
        line-height: 1.45;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        cursor: pointer;
        transition: background 0.16s ease, border-color 0.16s ease, color 0.16s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"] > div:first-of-type > div:first-of-type {
        display: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {
        background: var(--ls-accent-soft);
        color: var(--ls-text) !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {
        background: linear-gradient(90deg, var(--ls-accent-soft), transparent 85%);
        border-color: var(--ls-border-strong);
        color: var(--ls-text) !important;
        font-weight: 700;
        box-shadow: inset -3px 0 0 0 var(--ls-accent);
    }
    [data-testid="stSidebar"] [data-testid="stRadioOption"] p {
        font-size: 0.8rem !important;
        margin: 0;
        color: inherit !important;
    }

    /* Native widget accents: use LinearSec blue instead of Streamlit red */
    [data-testid="stMain"] [data-testid="stRadioGroup"] {
        gap: 0.38rem;
        flex-wrap: wrap;
    }
    [data-testid="stMain"] [data-testid="stRadioOption"] {
        display: flex;
        align-items: center;
        margin: 0;
        padding: 0.4rem 0.82rem;
        border-radius: 999px;
        border: 1px solid var(--ls-border);
        background: var(--ls-surface);
        color: var(--ls-muted) !important;
        font-size: 0.81rem;
        font-weight: 600;
        cursor: pointer;
        transition: background 0.16s ease, border-color 0.16s ease, color 0.16s ease, box-shadow 0.16s ease;
    }
    [data-testid="stMain"] [data-testid="stRadioOption"] > div:first-of-type > div:first-of-type {
        display: none !important;
    }
    [data-testid="stMain"] [data-testid="stRadioOption"] p {
        color: inherit !important;
        font-size: 0.81rem !important;
        margin: 0;
    }
    [data-testid="stMain"] [data-testid="stRadioOption"]:hover {
        border-color: var(--ls-border-strong);
        color: var(--ls-accent) !important;
        background: var(--ls-accent-soft);
    }
    [data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"] {
        background: linear-gradient(135deg, #2563EB 0%, #0891B2 100%);
        border-color: transparent;
        color: #FFFFFF !important;
        box-shadow: 0 8px 18px -8px rgba(37, 99, 235, 0.65);
    }
    [data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"] p {
        color: #FFFFFF !important;
    }
    [data-testid="stCheckbox"] {
        margin: 0.12rem 0;
        padding: 0.42rem 0.55rem;
        border-radius: 10px;
        border: 1px solid var(--ls-border);
        background: var(--ls-surface);
        transition: border-color 0.15s ease, background 0.15s ease;
    }
    [data-testid="stCheckbox"]:hover {
        border-color: var(--ls-border-strong);
        background: var(--ls-accent-soft);
    }
    [data-testid="stCheckbox"] label > div:first-of-type {
        width: 17px !important;
        height: 17px !important;
        border-radius: 5px !important;
        border: 1.5px solid var(--ls-border-strong) !important;
        background: var(--ls-input-bg) !important;
    }
    [data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type {
        background: linear-gradient(135deg, #2563EB, #0891B2) !important;
        border-color: transparent !important;
    }
    [data-testid="stCheckbox"] label p {
        font-size: 0.79rem !important;
    }
    [data-testid="stSlider"] [role="group"] > div > div:first-child {
        filter: hue-rotate(223deg) saturate(0.85);
    }
    [data-testid="stSlider"] [role="group"] > div > div:has([data-testid="stSliderThumbValue"]) {
        background-color: var(--ls-accent) !important;
        box-shadow: 0 0 0 4px var(--ls-accent-soft) !important;
    }
    [data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
        color: var(--ls-accent) !important;
        font-family: 'Space Grotesk', 'Vazirmatn', sans-serif;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"] {
        color: var(--ls-muted) !important;
        font-size: 0.7rem !important;
    }
    .react-aria-SelectionIndicator {
        display: none !important;
    }

    /* Inputs and select boxes */
    [data-testid="stNumberInputContainer"] {
        direction: ltr !important;
    }
    [data-testid="stNumberInput"] [data-testid="stWidgetLabel"],
    [data-testid="stNumberInput"] [data-testid="stWidgetLabel"] [data-testid="stMarkdownContainer"],
    [data-testid="stNumberInput"] [data-testid="stWidgetLabel"] p {
        direction: ltr !important;
        text-align: left !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.72rem !important;
        color: var(--ls-muted) !important;
    }
    [data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"] {
        background: var(--ls-input-bg) !important;
        border: 1px solid var(--ls-border) !important;
        border-radius: 12px !important;
        box-shadow: inset 0 1px 0 var(--ls-highlight) !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
    }
    [data-testid="stTextInputRootElement"]:focus-within,
    [data-testid="stNumberInputContainer"]:focus-within {
        border-color: var(--ls-accent) !important;
        box-shadow: 0 0 0 3px var(--ls-accent-soft) !important;
    }
    [data-testid="stTextInputField"], [data-testid="stNumberInputField"] {
        color: var(--ls-text) !important;
        font-family: 'JetBrains Mono', 'Vazirmatn', monospace !important;
        font-size: 0.86rem !important;
    }
    [data-testid="stNumberInputContainer"] button {
        background: transparent !important;
        color: var(--ls-muted) !important;
        border-color: var(--ls-border) !important;
    }
    [data-testid="stNumberInputContainer"] button:hover {
        color: var(--ls-accent) !important;
        background: var(--ls-accent-soft) !important;
    }
    [data-testid="stSelectbox"] div[role="group"] {
        border-radius: 12px !important;
        border-color: var(--ls-border) !important;
        background: var(--ls-input-bg) !important;
        color: var(--ls-text) !important;
        box-shadow: inset 0 1px 0 var(--ls-highlight) !important;
    }
    [data-testid="stSelectbox"] div[role="group"]:focus-within {
        border-color: var(--ls-accent) !important;
        box-shadow: 0 0 0 3px var(--ls-accent-soft) !important;
    }
    [data-testid="stSelectbox"] input {
        color: var(--ls-text) !important;
        font-size: 0.84rem !important;
    }
    [data-testid="stWidgetLabel"] p {
        font-size: 0.82rem !important;
        font-weight: 600;
        color: var(--ls-text);
    }

    /* Buttons */
    [data-testid="stBaseButton-secondary"], .stButton > button {
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
        min-height: 2.35rem;
        background: var(--ls-surface) !important;
        border: 1px solid var(--ls-border) !important;
        color: var(--ls-text) !important;
        box-shadow: inset 0 1px 0 var(--ls-highlight), var(--ls-shadow) !important;
        transition: background 0.18s ease, border-color 0.18s ease, color 0.18s ease, transform 0.18s ease, box-shadow 0.18s ease;
    }
    [data-testid="stBaseButton-secondary"]:hover, .stButton > button:hover {
        border-color: var(--ls-border-strong) !important;
        background: var(--ls-accent-soft) !important;
        color: var(--ls-accent) !important;
        transform: translateY(-1px);
    }
    [data-testid="stBaseButton-primary"] {
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 0.84rem !important;
        min-height: 2.45rem;
        border: 1px solid rgba(147, 197, 253, 0.28) !important;
        color: #FFFFFF !important;
        background: linear-gradient(110deg, #2563EB 0%, #1D4ED8 46%, #0891B2 100%) !important;
        background-size: 190% 100% !important;
        box-shadow: 0 12px 26px -10px rgba(37, 99, 235, 0.70), inset 0 1px 0 rgba(255, 255, 255, 0.24) !important;
        transition: background-position 0.28s ease, transform 0.2s ease, box-shadow 0.2s ease, filter 0.2s ease;
    }
    [data-testid="stBaseButton-primary"]:hover {
        background-position: 100% 0 !important;
        transform: translateY(-1px);
        box-shadow: 0 16px 32px -10px rgba(37, 99, 235, 0.80), inset 0 1px 0 rgba(255, 255, 255, 0.28) !important;
    }
    [data-testid="stBaseButton-primary"]:focus-visible,
    [data-testid="stBaseButton-secondary"]:focus-visible,
    .stButton > button:focus-visible {
        outline: 2px solid var(--ls-accent-cyan) !important;
        outline-offset: 2px;
    }
    [class*="st-key-hill_preset_"] button,
    [class*="st-key-ham_preset_"] button {
        text-align: right !important;
        justify-content: flex-start !important;
        padding-inline: 0.8rem !important;
        font-size: 0.8rem !important;
        min-height: 2.55rem;
    }

    /* Cards / bordered containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 18px !important;
        border: 1px solid var(--ls-border) !important;
        background: var(--ls-surface) !important;
        box-shadow: inset 0 1px 0 var(--ls-highlight), var(--ls-shadow) !important;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        padding: 1.05rem 1.08rem !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: var(--ls-border-strong) !important;
    }

    /* Tabs as a segmented bar */
    .stTabs [role="tablist"] {
        display: inline-flex;
        flex-wrap: wrap;
        gap: 0.25rem;
        width: auto;
        max-width: 100%;
        padding: 0.28rem !important;
        border: 1px solid var(--ls-border) !important;
        border-radius: 14px !important;
        background: var(--ls-surface) !important;
        box-shadow: inset 0 1px 0 var(--ls-highlight), var(--ls-shadow);
        margin-bottom: 0.2rem;
    }
    [data-testid="stTab"] {
        border-radius: 10px !important;
        padding: 0.44rem 0.85rem !important;
        border: 1px solid transparent !important;
        background: transparent !important;
        color: var(--ls-muted) !important;
        font-weight: 600 !important;
        transition: background 0.16s ease, color 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
    }
    [data-testid="stTab"] p {
        font-size: 0.81rem !important;
        font-weight: 600 !important;
        margin: 0;
        color: inherit !important;
    }
    [data-testid="stTab"]:hover {
        color: var(--ls-accent) !important;
        background: var(--ls-accent-soft) !important;
    }
    [data-testid="stTab"][aria-selected="true"] {
        color: #FFFFFF !important;
        background: linear-gradient(135deg, #2563EB 0%, #0891B2 100%) !important;
        border-color: transparent !important;
        box-shadow: 0 8px 18px -8px rgba(37, 99, 235, 0.65);
    }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }
    [data-testid="stTabPanel"] {
        padding-top: 0.2rem;
    }

    /* Expanders, code blocks, metrics, notes, tables */
    [data-testid="stExpander"] {
        border: 1px solid var(--ls-border) !important;
        border-radius: 14px !important;
        background: var(--ls-surface) !important;
        box-shadow: inset 0 1px 0 var(--ls-highlight), var(--ls-shadow);
        overflow: hidden;
    }
    [data-testid="stExpander"] summary {
        padding: 0.62rem 0.85rem !important;
        font-weight: 600;
        font-size: 0.84rem;
        color: var(--ls-text);
        transition: background 0.15s ease;
    }
    [data-testid="stExpander"] summary:hover {
        background: var(--ls-accent-soft);
    }
    [data-testid="stExpanderDetails"] {
        padding: 0.35rem 0.85rem 0.8rem !important;
    }
    [data-testid="stCode"] {
        border-radius: 12px;
        border: 1px solid var(--ls-border);
        background: var(--ls-code-bg) !important;
        overflow: hidden;
    }
    [data-testid="stCode"] pre {
        padding: 0.7rem 0.85rem !important;
        font-size: 0.8rem !important;
        line-height: 1.7 !important;
        background: transparent !important;
    }
    [data-testid="stMetric"] {
        position: relative;
        background: linear-gradient(155deg, var(--ls-metric-bg), var(--ls-surface)) !important;
        border: 1px solid var(--ls-border) !important;
        border-radius: 14px !important;
        padding: 0.68rem 0.82rem !important;
        box-shadow: inset 0 1px 0 var(--ls-highlight), var(--ls-shadow);
        overflow: hidden;
    }
    [data-testid="stMetric"]::before {
        content: "";
        position: absolute;
        inset: 0 0 auto 0;
        height: 2px;
        background: linear-gradient(90deg, var(--ls-accent-strong), var(--ls-accent-cyan));
        opacity: 0.85;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 0.72rem !important;
        font-weight: 600;
        color: var(--ls-muted) !important;
        margin: 0;
    }
    [data-testid="stMetricValue"] {
        direction: rtl;
        text-align: right;
        font-family: 'Space Grotesk', 'Vazirmatn', sans-serif !important;
        font-size: 1.46rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.01em;
        line-height: 1.55;
        color: var(--ls-text);
        font-variant-numeric: tabular-nums;
    }
    [data-testid="stAlert"] {
        border-radius: 14px;
        border: 1px solid var(--ls-border);
    }
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
        font-size: 0.81rem;
        line-height: 1.75;
    }

    /* Plotly chart wrapper */
    [data-testid="stPlotlyChart"] {
        border-radius: 14px;
        overflow: hidden;
    }

    /* Reusable custom components */
    .ls-eyebrow {
        display: inline-block;
        font-family: 'Space Grotesk', 'Vazirmatn', sans-serif;
        font-size: 0.66rem;
        font-weight: 600;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: var(--ls-accent);
        direction: ltr;
    }
    .ls-page-head {
        display: flex;
        align-items: center;
        gap: 0.82rem;
        direction: rtl;
        margin: 0.1rem 0 0.05rem;
    }
    .ls-page-icon {
        flex: 0 0 46px;
        width: 46px;
        height: 46px;
        border-radius: 14px;
        display: grid;
        place-items: center;
        color: var(--ls-accent);
        background: linear-gradient(150deg, var(--ls-accent-soft), transparent 78%), var(--ls-surface);
        border: 1px solid var(--ls-border-strong);
        box-shadow: inset 0 1px 0 var(--ls-highlight), var(--ls-shadow);
    }
    .ls-page-icon svg {
        width: 23px;
        height: 23px;
    }
    .ls-page-head-text {
        min-width: 0;
    }
    .ls-page-kicker {
        direction: ltr;
        text-align: right;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.62rem;
        font-weight: 600;
        letter-spacing: 0.16em;
        color: var(--ls-accent);
        margin-bottom: 0.08rem;
    }
    h1.ls-page-title {
        margin: 0 !important;
        padding: 0 !important;
        font-size: clamp(1.32rem, 2.2vw, 1.72rem) !important;
        line-height: 1.45 !important;
        font-weight: 900 !important;
        color: var(--ls-text);
        letter-spacing: -0.01em;
    }
    .ls-section-head {
        direction: rtl;
        display: flex;
        flex-direction: column;
        gap: 0.1rem;
        margin: 1.3rem 0 0.65rem;
    }
    .ls-section-head h2 {
        margin: 0 !important;
        padding: 0 !important;
        font-size: 1.32rem !important;
        font-weight: 800 !important;
        color: var(--ls-text);
    }
    .ls-guide {
        direction: rtl;
        background: linear-gradient(135deg, var(--ls-guide-bg), transparent 75%), var(--ls-surface);
        border: 1px solid var(--ls-border);
        border-right: 3px solid var(--ls-accent);
        border-radius: 16px;
        padding: 0.82rem 0.98rem;
        margin: 0.2rem 0 0.35rem;
        line-height: 1.78;
        font-size: 0.85rem;
        color: var(--ls-text);
        box-shadow: inset 0 1px 0 var(--ls-highlight), var(--ls-shadow);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
    }
    .ls-guide-title {
        display: flex;
        align-items: center;
        gap: 0.4rem;
        font-weight: 800;
        font-size: 0.81rem;
        color: var(--ls-accent);
        margin-bottom: 0.22rem;
    }
    .ls-guide-title::before {
        content: "";
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: var(--ls-accent-cyan);
        box-shadow: 0 0 0 3px var(--ls-accent-soft);
    }
    .ls-guide-steps {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.32rem 0.9rem;
        margin: 0.5rem 0 0.05rem;
    }
    .ls-guide-step {
        display: flex;
        align-items: flex-start;
        gap: 0.45rem;
    }
    .ls-guide-step-num {
        flex: 0 0 1.3rem;
        width: 1.3rem;
        height: 1.3rem;
        margin-top: 0.16rem;
        border-radius: 7px;
        background: var(--ls-accent-soft);
        color: var(--ls-accent);
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.68rem;
        font-weight: 700;
        line-height: 1;
        display: inline-flex;
        align-items: center;
        justify-content: center;
    }
    .ls-guide-step-text {
        flex: 1;
        min-width: 0;
        line-height: 1.72;
        font-size: 0.82rem;
    }

    /* Semantic note boxes */
    .ls-note {
        direction: rtl;
        border-radius: 15px;
        padding: 0.78rem 0.92rem;
        margin: 0.35rem 0;
        border: 1px solid var(--ls-border);
        border-right: 3px solid var(--ls-accent);
        background: linear-gradient(90deg, var(--ls-info-bg), transparent 68%), var(--ls-surface);
        line-height: 1.78;
        font-size: 0.84rem;
        color: var(--ls-text);
        box-shadow: inset 0 1px 0 var(--ls-highlight), var(--ls-shadow);
    }
    .ls-note-title {
        font-weight: 800;
        font-size: 0.87rem;
        margin-bottom: 0.14rem;
        color: var(--ls-text);
    }
    .ls-note.warning {
        border-right-color: var(--ls-warning);
        background: linear-gradient(90deg, var(--ls-warning-bg), transparent 68%), var(--ls-surface);
    }
    .ls-note.warning .ls-note-title {
        color: var(--ls-warning);
    }
    .ls-note.danger {
        border-right-color: var(--ls-danger);
        background: linear-gradient(90deg, var(--ls-danger-bg), transparent 68%), var(--ls-surface);
    }
    .ls-note.danger .ls-note-title {
        color: var(--ls-danger);
    }
    .ls-note.success {
        border-right-color: var(--ls-success);
        background: linear-gradient(90deg, var(--ls-success-bg), transparent 68%), var(--ls-surface);
    }
    .ls-note.success .ls-note-title {
        color: var(--ls-success);
    }

    /* Hero (dark editorial panel, inspired by modern product landing pages) */
    .st-key-home_hero {
        position: relative;
        overflow: hidden;
        padding: clamp(1.35rem, 2.5vw, 2.35rem) clamp(1.1rem, 2.5vw, 2.35rem) !important;
        border-radius: 26px !important;
        border: 1px solid rgba(147, 197, 253, 0.18) !important;
        background: linear-gradient(135deg, #060B18 0%, #0B1A36 48%, #082942 100%) !important;
        box-shadow: 0 34px 80px -34px rgba(2, 8, 23, 0.85), inset 0 1px 0 rgba(255, 255, 255, 0.10) !important;
        gap: 0.95rem !important;
    }
    .st-key-home_hero::before {
        content: "";
        position: absolute;
        inset: 0;
        background:
            radial-gradient(520px 300px at 8% 6%, rgba(37, 99, 235, 0.42), transparent 64%),
            radial-gradient(420px 260px at 94% 102%, rgba(6, 182, 212, 0.25), transparent 70%);
        pointer-events: none;
    }
    .st-key-home_hero::after {
        content: "";
        position: absolute;
        inset: 0;
        background-image:
            linear-gradient(rgba(255, 255, 255, 0.045) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255, 255, 255, 0.045) 1px, transparent 1px);
        background-size: 42px 42px;
        -webkit-mask-image: linear-gradient(110deg, rgba(0, 0, 0, 0.72), transparent 72%);
        mask-image: linear-gradient(110deg, rgba(0, 0, 0, 0.72), transparent 72%);
        pointer-events: none;
    }
    .st-key-home_hero > * {
        position: relative;
        z-index: 1;
    }
    .st-key-home_hero [data-testid="stHorizontalBlock"] {
        align-items: center;
        gap: 1.1rem !important;
    }
    .ls-hero-copy {
        direction: rtl;
        text-align: right;
    }
    .ls-hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        direction: ltr;
        margin-bottom: 0.85rem;
        padding: 0.32rem 0.68rem;
        border-radius: 999px;
        border: 1px solid rgba(147, 197, 253, 0.24);
        background: rgba(37, 99, 235, 0.17);
        color: #BFDBFE;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.61rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        white-space: nowrap;
    }
    .ls-hero-eyebrow .ls-pulse {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #22D3EE;
        box-shadow: 0 0 0 4px rgba(34, 211, 238, 0.15);
        animation: ls-pulse 2.4s ease-in-out infinite;
    }
    h1.ls-hero-title {
        margin: 0 0 0.7rem !important;
        padding: 0 !important;
        direction: rtl;
        text-align: right;
        color: #F8FAFC !important;
        font-family: 'Vazirmatn', sans-serif !important;
        font-size: clamp(1.58rem, 2.35vw + 0.5rem, 2.55rem) !important;
        font-weight: 900 !important;
        line-height: 1.45 !important;
        letter-spacing: -0.01em;
    }
    .ls-swoosh {
        position: relative;
        display: inline-block;
        color: #7DD3FC;
        white-space: nowrap;
    }
    .ls-swoosh::after {
        content: "";
        position: absolute;
        right: 1%;
        left: 1%;
        bottom: -0.04em;
        height: 0.2em;
        border-radius: 999px;
        background: linear-gradient(90deg, #3B82F6, #22D3EE);
        opacity: 0.92;
        transform: rotate(-0.7deg);
    }
    .ls-hero-desc {
        max-width: 560px;
        margin: 0 0 1rem !important;
        color: #C7D5E8 !important;
        font-size: 0.88rem !important;
        line-height: 1.9 !important;
    }
    .ls-hero-stats {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.25rem;
    }
    .ls-stat {
        display: flex;
        align-items: baseline;
        gap: 0.38rem;
        direction: rtl;
        padding: 0.42rem 0.6rem;
        border-radius: 11px;
        border: 1px solid rgba(148, 163, 184, 0.16);
        background: rgba(255, 255, 255, 0.055);
        backdrop-filter: blur(8px);
    }
    .ls-stat-num {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1;
    }
    .ls-stat-label {
        font-size: 0.66rem;
        color: #9FB3CC;
        line-height: 1.4;
    }
    .st-key-home_hero .stButton {
        width: fit-content;
        margin-top: 0.15rem;
    }
    .st-key-home_hero .stButton button {
        padding-inline: 1.1rem !important;
    }
    .ls-orbit-visual {
        position: relative;
        width: 100%;
        max-width: 230px;
        aspect-ratio: 1 / 1;
        margin-inline: auto;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .ls-orbit-glow {
        position: absolute;
        width: 78%;
        height: 78%;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(37, 99, 235, 0.48), rgba(6, 182, 212, 0.14) 55%, transparent 72%);
        filter: blur(14px);
    }
    .ls-orbit-ring {
        position: absolute;
        border-radius: 50%;
    }
    .ls-orbit-ring.ring-1 {
        width: 76%;
        height: 76%;
        border: 1px dashed rgba(147, 197, 253, 0.36);
        animation: ls-spin 28s linear infinite;
    }
    .ls-orbit-ring.ring-1::before {
        content: "";
        position: absolute;
        top: -4px;
        left: 50%;
        width: 9px;
        height: 9px;
        margin-left: -4.5px;
        border-radius: 50%;
        background: #22D3EE;
        box-shadow: 0 0 14px #22D3EE;
    }
    .ls-orbit-ring.ring-2 {
        width: 100%;
        height: 100%;
        border: 1px solid rgba(147, 197, 253, 0.14);
        animation: ls-spin 46s linear infinite reverse;
    }
    .ls-orbit-ring.ring-2::after {
        content: "";
        position: absolute;
        bottom: 14%;
        right: 13%;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #60A5FA;
        box-shadow: 0 0 14px #60A5FA;
    }
    .ls-orbit-core {
        position: relative;
        z-index: 2;
        width: 47%;
        height: 47%;
        border-radius: 50%;
        padding: 2px;
        background: linear-gradient(135deg, #3B82F6, #22D3EE);
        box-shadow: 0 18px 44px rgba(37, 99, 235, 0.46);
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
        gap: 0.08rem;
    }
    .ls-orbit-core .glyph {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(1.4rem, 2.5vw, 2rem);
        font-weight: 700;
        line-height: 1;
        background: linear-gradient(135deg, #93C5FD, #22D3EE);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .ls-orbit-core .sub {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.42rem;
        letter-spacing: 0.12em;
        color: #94A3B8;
        text-transform: uppercase;
        white-space: nowrap;
    }
    .ls-chip {
        position: absolute;
        z-index: 3;
        direction: ltr;
        white-space: nowrap;
        padding: 0.25rem 0.42rem;
        border-radius: 8px;
        border: 1px solid rgba(147, 197, 253, 0.22);
        background: rgba(6, 12, 27, 0.86);
        color: #DBEAFE;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.53rem;
        line-height: 1.5;
        box-shadow: 0 8px 24px rgba(2, 8, 23, 0.35);
        backdrop-filter: blur(8px);
        animation: ls-float 5.5s ease-in-out infinite;
    }
    .ls-chip.c1 {
        top: 2%;
        left: -4%;
        transform: rotate(-3deg);
    }
    .ls-chip.c2 {
        bottom: 2%;
        right: -3%;
        transform: rotate(2deg);
        animation-delay: -2.6s;
    }

    /* Home: step cards + lab cards */
    .ls-steps {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(178px, 1fr));
        gap: 0.78rem;
        direction: rtl;
    }
    .ls-step-card {
        position: relative;
        overflow: hidden;
        padding: 0.92rem 0.95rem 0.9rem;
        border-radius: 17px;
        border: 1px solid var(--ls-border);
        background: var(--ls-surface);
        box-shadow: inset 0 1px 0 var(--ls-highlight), var(--ls-shadow);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    }
    .ls-step-card::before {
        content: "";
        position: absolute;
        inset: 0 0 auto 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, var(--ls-accent), transparent);
        opacity: 0.55;
    }
    .ls-step-card:hover {
        transform: translateY(-3px);
        border-color: var(--ls-border-strong);
        box-shadow: inset 0 1px 0 var(--ls-highlight), var(--ls-shadow-hover);
    }
    .ls-step-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.55rem;
    }
    .ls-step-num {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.2rem;
        font-weight: 700;
        line-height: 1;
        background: linear-gradient(135deg, var(--ls-accent), var(--ls-accent-cyan));
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .ls-step-mark {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: var(--ls-accent-soft);
        border: 1px solid var(--ls-border-strong);
    }
    .ls-step-card h3 {
        margin: 0 0 0.28rem !important;
        font-size: 0.93rem !important;
        font-weight: 800 !important;
        color: var(--ls-text);
    }
    .ls-step-card p {
        margin: 0 !important;
        color: var(--ls-muted) !important;
        font-size: 0.78rem !important;
        line-height: 1.8 !important;
    }
    .st-key-home_lab_card_1,
    .st-key-home_lab_card_2,
    .st-key-home_lab_card_3 {
        position: relative;
        overflow: hidden;
        padding: 1.05rem 1.05rem 0.95rem !important;
        border-radius: 20px !important;
        border: 1px solid var(--ls-border) !important;
        background: var(--ls-surface) !important;
        box-shadow: inset 0 1px 0 var(--ls-highlight), var(--ls-shadow) !important;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        transition: transform 0.24s ease, border-color 0.24s ease, box-shadow 0.24s ease;
        gap: 0.55rem !important;
    }
    .st-key-home_lab_card_1::before,
    .st-key-home_lab_card_2::before,
    .st-key-home_lab_card_3::before {
        content: "";
        position: absolute;
        inset: 0 0 auto 0;
        height: 2px;
        background: linear-gradient(90deg, var(--ls-accent-strong), var(--ls-accent-cyan), transparent);
        opacity: 0.65;
    }
    .st-key-home_lab_card_1:hover,
    .st-key-home_lab_card_2:hover,
    .st-key-home_lab_card_3:hover {
        transform: translateY(-4px);
        border-color: var(--ls-border-strong) !important;
        box-shadow: inset 0 1px 0 var(--ls-highlight), var(--ls-shadow-hover) !important;
    }
    .st-key-home_lab_card_1 > [data-testid="stElementContainer"]:last-child,
    .st-key-home_lab_card_2 > [data-testid="stElementContainer"]:last-child,
    .st-key-home_lab_card_3 > [data-testid="stElementContainer"]:last-child {
        margin-top: auto;
    }
    .ls-lab-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.45rem;
        margin-bottom: 0.7rem;
    }
    .ls-lab-index {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        color: var(--ls-accent);
        direction: ltr;
    }
    .ls-lab-tag {
        direction: ltr;
        padding: 0.2rem 0.48rem;
        border-radius: 999px;
        border: 1px solid var(--ls-border);
        background: var(--ls-code-bg);
        color: var(--ls-muted);
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.57rem;
        white-space: nowrap;
    }
    .ls-lab-icon {
        width: 44px;
        height: 44px;
        margin-bottom: 0.7rem;
        border-radius: 13px;
        display: grid;
        place-items: center;
        color: var(--ls-accent);
        background: linear-gradient(150deg, var(--ls-accent-soft), transparent 80%), var(--ls-metric-bg);
        border: 1px solid var(--ls-border-strong);
        box-shadow: inset 0 1px 0 var(--ls-highlight);
    }
    .ls-lab-icon svg {
        width: 21px;
        height: 21px;
    }
    h3.ls-lab-card-title {
        margin: 0 0 0.32rem !important;
        font-size: 1.05rem !important;
        font-weight: 800 !important;
        color: var(--ls-text);
    }
    p.ls-lab-card-desc {
        margin: 0 0 0.66rem !important;
        color: var(--ls-muted) !important;
        font-size: 0.78rem !important;
        line-height: 1.8 !important;
    }
    .ls-tags {
        display: flex;
        flex-wrap: wrap;
        justify-content: flex-end;
        gap: 0.32rem;
        margin: 0 0 0.55rem;
        padding: 0;
        list-style: none;
        direction: ltr;
    }
    .ls-tags li {
        padding: 0.22rem 0.46rem;
        border-radius: 6px;
        background: var(--ls-accent-soft);
        color: var(--ls-accent);
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.6rem;
        font-weight: 600;
        white-space: nowrap;
    }

    /* Scientific honesty panel */
    .ls-honesty {
        direction: rtl;
        margin-top: 1.25rem;
        padding: 1rem 1.05rem;
        border-radius: 20px;
        border: 1px solid var(--ls-border);
        border-right: 3px solid var(--ls-warning);
        background: linear-gradient(100deg, var(--ls-warning-bg), transparent 60%), var(--ls-surface);
        box-shadow: inset 0 1px 0 var(--ls-highlight), var(--ls-shadow);
        backdrop-filter: blur(14px);
    }
    .ls-honesty-head {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        margin-bottom: 0.78rem;
    }
    .ls-honesty-icon {
        flex: 0 0 39px;
        width: 39px;
        height: 39px;
        border-radius: 12px;
        display: grid;
        place-items: center;
        color: var(--ls-warning);
        background: var(--ls-warning-bg);
        border: 1px solid var(--ls-warning);
    }
    .ls-honesty-icon svg {
        width: 20px;
        height: 20px;
    }
    .ls-honesty-head h3 {
        margin: 0.08rem 0 0 !important;
        font-size: 0.95rem !important;
        font-weight: 800 !important;
        color: var(--ls-text);
    }
    .ls-honesty-head .ls-eyebrow {
        color: var(--ls-warning);
    }
    .ls-honesty-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.6rem;
    }
    .ls-honesty-item {
        padding: 0.62rem 0.68rem;
        border-radius: 13px;
        border: 1px solid var(--ls-border);
        background: var(--ls-surface-2);
    }
    .ls-honesty-tag {
        display: inline-block;
        margin-bottom: 0.26rem;
        direction: ltr;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.57rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        color: var(--ls-warning);
    }
    .ls-honesty-item p {
        margin: 0 !important;
        color: var(--ls-muted);
        font-size: 0.75rem;
        line-height: 1.75;
    }
    .ls-footer {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        direction: rtl;
        margin-top: 1.5rem;
        padding-top: 0.9rem;
        border-top: 1px solid var(--ls-border);
        color: var(--ls-muted);
        font-size: 0.7rem;
    }
    .ls-footer-brand {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        color: var(--ls-text);
        letter-spacing: -0.01em;
    }
    .ls-footer-right {
        direction: ltr;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.65rem;
        letter-spacing: 0.04em;
        color: var(--ls-muted);
    }

    /* Interactive bit cells (Hamming lab) */
    .ls-bitgrid {
        display: grid;
        grid-template-columns: repeat(7, minmax(0, 1fr));
        gap: 0.4rem;
        direction: ltr;
        margin: 0.45rem 0 0.25rem;
    }
    .ls-bit-cell {
        border: 1px solid var(--ls-border);
        border-radius: 12px;
        padding: 0.42rem 0.2rem;
        text-align: center;
        background: linear-gradient(180deg, var(--ls-metric-bg), var(--ls-surface));
        box-shadow: inset 0 1px 0 var(--ls-highlight);
        transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
    }
    .ls-bit-cell:hover {
        transform: translateY(-2px);
        border-color: var(--ls-border-strong);
    }
    .ls-bit-cell.is-error {
        border-color: var(--ls-danger);
        background: var(--ls-danger-bg);
        box-shadow: 0 0 0 1px var(--ls-danger) inset;
    }
    .ls-bit-cell.is-corrected {
        outline: 2px solid var(--ls-success);
        outline-offset: -2px;
    }
    .ls-bit-index {
        font-size: 0.64rem;
        color: var(--ls-muted);
        font-family: 'JetBrains Mono', monospace;
    }
    .ls-bit-value {
        font-size: 1.32rem;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
        line-height: 1.35;
        color: var(--ls-text);
    }
    .ls-bit-meta {
        font-size: 0.58rem;
        color: var(--ls-muted);
        direction: ltr;
        font-family: 'JetBrains Mono', monospace;
    }

    /* RTL data tables */
    .ls-table-wrap {
        max-height: 320px;
        overflow-y: auto;
        margin-top: 0.4rem;
        border: 1px solid var(--ls-border);
        border-radius: 13px;
        background: var(--ls-surface-2);
    }
    .ls-table {
        width: 100%;
        border-collapse: collapse;
        direction: rtl;
        margin-top: 0;
        font-size: 0.86rem;
    }
    .ls-table th {
        text-align: right;
        font-weight: 700;
        font-size: 0.74rem;
        color: var(--ls-muted);
        background: var(--ls-code-bg);
        border-bottom: 1px solid var(--ls-border);
        padding: 0.55rem 0.6rem;
        white-space: nowrap;
    }
    .ls-table td {
        padding: 0.5rem 0.6rem;
        border-bottom: 1px solid var(--ls-border);
    }
    .ls-table tbody tr:nth-child(even) {
        background: var(--ls-accent-soft);
    }
    .ls-table tr:last-child td {
        border-bottom: none;
    }
    .ls-table .ltr {
        direction: ltr;
        text-align: right;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
    }
    .ls-mono-note {
        direction: ltr;
        text-align: left;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        color: var(--ls-muted);
        margin: -0.2rem 0 0.2rem;
    }
    .ls-ltr {
        direction: ltr;
        unicode-bidi: isolate;
        white-space: nowrap;
    }

    @keyframes ls-spin {
        to { transform: rotate(360deg); }
    }
    @keyframes ls-pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.55; transform: scale(0.82); }
    }
    @keyframes ls-float {
        0%, 100% { translate: 0 0; }
        50% { translate: 0 -4px; }
    }

    /* Stack key two-column layouts on smaller viewports */
    @media (max-width: 1100px) {
        [data-testid="stHorizontalBlock"]:has(.st-key-hill_text),
        [data-testid="stHorizontalBlock"]:has(.st-key-ham_msg) {
            flex-direction: column !important;
        }
        [data-testid="stHorizontalBlock"]:has(.st-key-hill_text) > [data-testid="stColumn"],
        [data-testid="stHorizontalBlock"]:has(.st-key-ham_msg) > [data-testid="stColumn"] {
            flex: 1 1 auto !important;
            width: 100% !important;
            min-width: 0 !important;
        }
        [data-testid="stHorizontalBlock"]:has(.st-key-hill_preset_2x2),
        [data-testid="stHorizontalBlock"]:has(.st-key-ham_preset_ok) {
            flex-wrap: wrap !important;
        }
        [data-testid="stHorizontalBlock"]:has(.st-key-hill_preset_2x2) > [data-testid="stColumn"],
        [data-testid="stHorizontalBlock"]:has(.st-key-ham_preset_ok) > [data-testid="stColumn"] {
            flex: 1 1 calc(50% - 0.45rem) !important;
            width: calc(50% - 0.45rem) !important;
            min-width: 0 !important;
        }
    }
    @media (max-width: 900px) {
        .st-key-home_hero [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            align-items: stretch !important;
        }
        .st-key-home_hero [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 auto !important;
            width: 100% !important;
            min-width: 0 !important;
        }
        .ls-orbit-visual {
            max-width: 205px;
        }
        .ls-hero-copy {
            text-align: center;
        }
        h1.ls-hero-title,
        .ls-hero-desc {
            text-align: center;
            margin-inline: auto !important;
        }
        .ls-hero-stats {
            justify-content: center;
        }
        .st-key-home_hero .stButton {
            margin-inline: auto;
        }
        .ls-honesty-grid {
            grid-template-columns: 1fr;
        }
        [data-testid="stHorizontalBlock"]:has(.st-key-home_go_lab1) {
            flex-direction: column !important;
        }
        [data-testid="stHorizontalBlock"]:has(.st-key-home_go_lab1) > [data-testid="stColumn"] {
            flex: 1 1 auto !important;
            width: 100% !important;
            min-width: 0 !important;
        }
    }
    @media (max-width: 768px) {
        [data-testid="stMainBlockContainer"] {
            padding: 0.85rem 0.78rem 2rem !important;
        }
        [data-testid="stMain"] h1 {
            font-size: 1.32rem !important;
        }
        .st-key-home_hero {
            padding: 1.25rem 0.95rem 1.15rem !important;
            border-radius: 20px !important;
        }
        h1.ls-hero-title {
            font-size: 1.5rem !important;
        }
        .ls-hero-eyebrow {
            font-size: 0.55rem;
            white-space: normal;
            text-align: center;
        }
        .ls-hero-desc {
            font-size: 0.81rem !important;
        }
        .ls-guide-steps {
            grid-template-columns: 1fr;
        }
        .ls-steps {
            grid-template-columns: 1fr;
        }
        .ls-page-icon {
            flex: 0 0 40px;
            width: 40px;
            height: 40px;
            border-radius: 12px;
        }
        h1.ls-page-title {
            font-size: 1.26rem !important;
        }
        .ls-bitgrid {
            grid-template-columns: repeat(4, minmax(0, 1fr));
        }
        .ls-table {
            font-size: 0.8rem;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.22rem !important;
        }
        .ls-chip.c1 {
            left: 0;
        }
        .ls-chip.c2 {
            right: 0;
        }
    }
    @media (max-width: 520px) {
        [data-testid="stHorizontalBlock"]:has(.st-key-hill_preset_2x2) > [data-testid="stColumn"],
        [data-testid="stHorizontalBlock"]:has(.st-key-ham_preset_ok) > [data-testid="stColumn"] {
            flex-basis: 100% !important;
            width: 100% !important;
        }
        .ls-chip {
            display: none;
        }
        .ls-hero-stats {
            gap: 0.35rem;
        }
        .ls-stat {
            padding: 0.36rem 0.5rem;
        }
        .ls-page-head {
            align-items: flex-start;
        }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.001ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.001ms !important;
        }
    }
    """

    css = css_template
    for key, value in palette.items():
        css = css.replace(f"__{key}__", value)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_lab_header(icon: str, kicker: str, title: str) -> None:
    """Render the page header shared by all laboratories.

    Args:
        icon: Inline SVG markup for the laboratory icon.
        kicker: Short English eyebrow text, e.g. ``"LAB 01 · HILL CIPHER"``.
        title: Persian page title.
    """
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
    """Render a friendly onboarding box explaining a laboratory.

    Args:
        what: Short Persian description of what the laboratory does.
        steps: Ordered list of Persian instructions for the user.
    """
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


def render_footer() -> None:
    """Render a minimal page footer."""
    st.markdown(
        '<div class="ls-footer">'
        '<span><span class="ls-footer-brand">LinearSec</span> · '
        "آزمایشگاه تعاملی جبر خطی و امنیت اطلاعات</span>"
        '<span class="ls-footer-right">EDUCATIONAL SANDBOX · 2026</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_note(kind: str, title: str, body: str) -> None:
    """Render a styled semantic note box.

    Args:
        kind: One of ``"info"``, ``"warning"``, ``"danger"``, or ``"success"``.
        title: Bold note heading.
        body: HTML body text.
    """
    css_class = "" if kind == "info" else f" {kind}"
    st.markdown(
        f'<div class="ls-note{css_class}">'
        f'<div class="ls-note-title">{title}</div>'
        f"<div>{body}</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def go_to_page(page_name: str) -> None:
    """Switch the active page through session state.

    Args:
        page_name: Exact page label from ``PAGES``.
    """
    st.session_state["current_page"] = page_name


# ---------------------------------------------------------
# Preset callbacks (must update widget keys before rerun)
# ---------------------------------------------------------
def apply_hill_preset(size: int, key: list[list[int]], text: str, mode: str) -> None:
    """Load a Hill Cipher preset into session state.

    Args:
        size: Key matrix dimension (2 or 3).
        key: Square integer key matrix.
        text: Input plaintext or ciphertext.
        mode: One of ``HILL_MODES``.
    """
    st.session_state["hill_size"] = size
    st.session_state["hill_mode"] = mode
    st.session_state["hill_text"] = text
    for r, row in enumerate(key):
        for c, value in enumerate(row):
            st.session_state[f"hill_k_{size}_{r}_{c}"] = int(value)


def apply_hamming_preset(message: str, error_positions: list[int]) -> None:
    """Load a Hamming(7,4) channel-error preset into session state.

    Args:
        message: Four-bit binary message.
        error_positions: 1-based bit positions corrupted in the channel.
    """
    st.session_state["ham_msg"] = message
    st.session_state["ham_err"] = list(error_positions)


def sync_network_edges(scenario_key: str) -> None:
    """Synchronize manual edge checkbox keys with a preset scenario.

    Args:
        scenario_key: Either ``"normal"`` or ``"port_scan"``.
    """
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
    """Load a named preset scenario into the manual edge editor.

    Args:
        scenario_key: Either ``"normal"`` or ``"port_scan"``.
    """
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
    """Build the inner markup for a home-page laboratory card.

    Args:
        index: Short laboratory index label, e.g. ``"LAB 01"``.
        tag: Small technical tag displayed at the top of the card.
        icon: Inline SVG icon markup.
        title: Persian card heading.
        description: Persian card description.
        tags: Short English topic tags.

    Returns:
        An HTML fragment for the card body.
    """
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
    """Render the landing page with onboarding steps and laboratory cards."""
    hero_copy = (
        '<div class="ls-hero-copy">'
        '<div class="ls-hero-eyebrow"><span class="ls-pulse"></span>'
        "LINEAR ALGEBRA × INFORMATION SECURITY</div>"
        '<h1 class="ls-hero-title">جبر خطی را زنده در '
        '<span class="ls-swoosh">امنیت اطلاعات</span> اجرا کن.</h1>'
        '<p class="ls-hero-desc">LinearSec یک آزمایشگاه تعاملی است؛ ماتریس‌ها، '
        "میدان‌های متناهی و نظریه گراف را در رمزنگاری، کدهای تصحیح خطا و تحلیل شبکه "
        "به‌صورت زنده اجرا کن.</p>"
        '<div class="ls-hero-stats">'
        '<div class="ls-stat"><span class="ls-stat-num">3</span>'
        '<span class="ls-stat-label">آزمایشگاه تعاملی</span></div>'
        '<div class="ls-stat"><span class="ls-stat-num">26</span>'
        '<span class="ls-stat-label">پیمانه رمزنگاری هیل</span></div>'
        '<div class="ls-stat"><span class="ls-stat-num">7</span>'
        '<span class="ls-stat-label">بیت کد Hamming</span></div>'
        "</div></div>"
    )
    orbit_visual = (
        '<div class="ls-orbit-visual" aria-hidden="true">'
        '<div class="ls-orbit-glow"></div>'
        '<div class="ls-orbit-ring ring-1"></div>'
        '<div class="ls-orbit-ring ring-2"></div>'
        '<div class="ls-orbit-core"><div class="ls-orbit-core-inner">'
        '<span class="glyph">λ</span><span class="sub">Linear × Sec</span>'
        "</div></div>"
        '<span class="ls-chip c1">K = [[3,3],[2,5]]</span>'
        '<span class="ls-chip c2">s = H·rᵀ mod 2</span>'
        "</div>"
    )

    with st.container(border=False, key="home_hero"):
        hero_copy_col, hero_visual_col = st.columns([1.55, 0.75], gap="medium")
        with hero_copy_col:
            st.markdown(hero_copy, unsafe_allow_html=True)
            st.button(
                "شروع از آزمایشگاه 1 ←",
                key="home_hero_cta",
                type="primary",
                on_click=go_to_page,
                args=(PAGES[1],),
            )
        with hero_visual_col:
            st.markdown(orbit_visual, unsafe_allow_html=True)

    steps = [
        (
            "01",
            "آزمایشگاهت را انتخاب کن",
            "از منوی کناری یا کارت‌های پایین، یکی از سه آزمایشگاه را باز کن.",
        ),
        (
            "02",
            "یک مثال آماده را اجرا کن",
            "با یک کلیک نتیجه کامل را ببین، سپس ورودی‌ها را تغییر بده.",
        ),
        (
            "03",
            "ریاضیات را گام‌به‌گام ببین",
            "محاسبات، نمودارها و فرمول‌ها را در تب راهنما و فرمول‌های ریاضی بررسی کن.",
        ),
    ]
    steps_html = "".join(
        '<div class="ls-step-card">'
        '<div class="ls-step-top">'
        f'<span class="ls-step-num">{number}</span>'
        '<span class="ls-step-mark"></span>'
        "</div>"
        f"<h3>{title}</h3><p>{body}</p>"
        "</div>"
        for number, title, body in steps
    )
    st.markdown(
        '<div class="ls-section-head">'
        '<span class="ls-eyebrow">HOW IT WORKS</span>'
        "<h2>شروع در سه گام</h2>"
        "</div>"
        f'<div class="ls-steps">{steps_html}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="ls-section-head">'
        '<span class="ls-eyebrow">LABORATORIES</span>'
        "<h2>سه آزمایشگاه تعاملی</h2>"
        "</div>",
        unsafe_allow_html=True,
    )

    lab_cards = [
        (
            "home_lab_card_1",
            "home_go_lab1",
            "LAB 01",
            "Z_26 · Modular Arithmetic",
            ICON_KEY,
            "رمزنگاری هیل",
            "رمزگذاری و رمزگشایی متن با ماتریس 2×2 یا 3×3، بررسی معکوس‌پذیری و "
            "نمایش گام‌به‌گام ضرب ماتریسی.",
            ["Hill Cipher", "Matrix Inverse"],
            "ورود به آزمایشگاه 1 ←",
            PAGES[1],
        ),
        (
            "home_lab_card_2",
            "home_go_lab2",
            "LAB 02",
            "GF(2) · Linear Code",
            ICON_SIGNAL,
            "کد Hamming(7,4)",
            "کدگذاری پیام 4 بیتی، انتخاب تعاملی خطای کانال و مقایسه زنده سندروم با "
            "ستون‌های ماتریس H.",
            ["Hamming(7,4)", "Syndrome"],
            "ورود به آزمایشگاه 2 ←",
            PAGES[2],
        ),
        (
            "home_lab_card_3",
            "home_go_lab3",
            "LAB 03",
            "Graph · Laplacian",
            ICON_NETWORK,
            "تحلیل ناهنجاری شبکه",
            "مدل‌سازی شبکه با گراف، ویرایش دستی یال‌ها، مقایسه با خط پایه و "
            "برجسته‌سازی گره‌ها و یال‌های ناهنجار.",
            ["Graph Theory", "Anomaly Detection"],
            "ورود به آزمایشگاه 3 ←",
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
    ) in zip(columns, lab_cards):
        with column:
            with st.container(border=False, key=card_key):
                st.markdown(
                    _home_lab_card_html(
                        index, tag, icon, title, description, tags
                    ),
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
        '<span class="ls-eyebrow">SCIENTIFIC HONESTY</span>'
        "<h3>این پلتفرم آموزشی است، نه ابزار امنیتی تولیدی</h3>"
        "</div></div>"
        '<div class="ls-honesty-grid">'
        '<div class="ls-honesty-item">'
        '<span class="ls-honesty-tag">HILL CIPHER</span>'
        "<p>خطی است و با حمله متن آشکار معلوم "
        '(<span class="ls-ltr">Known-Plaintext Attack</span>) شکسته می‌شود.</p>'
        "</div>"
        '<div class="ls-honesty-item">'
        '<span class="ls-honesty-tag">HAMMING(7,4)</span>'
        "<p>فقط خطای تک‌بیتی کانال را تضمین می‌کند و جایگزین احراز اصالت "
        "رمزنگاری مانند HMAC نیست.</p>"
        "</div>"
        '<div class="ls-honesty-item">'
        '<span class="ls-honesty-tag">NETWORK</span>'
        "<p>روی داده‌های مصنوعی انجام می‌شود و افزایش درجه یک گره اثبات قطعی "
        "وقوع حمله نیست.</p>"
        "</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# Laboratory 1: Hill Cipher
# ---------------------------------------------------------
def _hill_invalid_key_reason(gcd_value: int) -> str:
    """Return a Persian explanation for an invalid Hill key.

    Args:
        gcd_value: ``gcd(det(K) mod 26, 26)``.

    Returns:
        A short Persian explanation string.
    """
    if gcd_value == 13:
        return "دترمینان مضرب 13 است؛ بنابراین با 26 متباین نیست."
    if gcd_value == 26:
        return "دترمینان بر 26 بخش‌پذیر است؛ بنابراین با 26 متباین نیست."
    return "دترمینان زوج است؛ بنابراین با 26 متباین نیست."


def render_lab_hill_cipher(dark_mode: bool) -> None:
    """Render Laboratory 1 (Hill Cipher) with live presets and step-by-step math.

    Args:
        dark_mode: Whether to render charts with a dark theme.
    """
    render_lab_header(
        ICON_KEY,
        "LAB 01 · HILL CIPHER",
        "رمزنگاری ماتریسی هیل",
    )
    render_guide(
        "متن انگلیسی را به بردار تبدیل می‌کنیم، در ماتریس کلید ضرب می‌کنیم و با <code>K⁻¹</code> رمزگشایی می‌کنیم؛ همه محاسبات دقیق و صحیح‌اند.",
        [
            "یک <b>مثال آماده</b> را انتخاب کنید.",
            "اندازه ماتریس، درایه‌های کلید و متن را در «تنظیمات ورودی» تغییر دهید.",
            "دترمینان، <code>gcd</code> و ماتریس <code>K⁻¹</code> را در «اعتبار کلید» ببینید.",
            "ضرب هر بلوک را در «نمایش گام‌به‌گام» بررسی کنید.",
        ],
    )

    ensure_state("hill_size", 2)
    ensure_state("hill_mode", HILL_MODES[0])
    ensure_state("hill_text", "HI")
    for size, defaults in HILL_DEFAULT_KEYS.items():
        for r in range(size):
            for c in range(size):
                ensure_state(f"hill_k_{size}_{r}_{c}", defaults[r][c])

    tab_lab, tab_theory = st.tabs(["محیط آزمایش تعاملی", "راهنما و فرمول‌های ریاضی"])

    with tab_lab:
        st.markdown("####  مثال‌های آماده (با یک کلیک)")
        p1, p2, p3, p4 = st.columns(4)
        p1.button(
            "معتبر 2×2 — HI",
            key="hill_preset_2x2",
            width="stretch",
            on_click=apply_hill_preset,
            args=(2, HILL_DEFAULT_KEYS[2], "HI", HILL_MODES[0]),
        )
        p2.button(
            "معتبر 3×3 — ACT",
            key="hill_preset_3x3",
            width="stretch",
            on_click=apply_hill_preset,
            args=(3, HILL_DEFAULT_KEYS[3], "ACT", HILL_MODES[0]),
        )
        p3.button(
            "نمونه HELLO (Padding)",
            key="hill_preset_pad",
            width="stretch",
            on_click=apply_hill_preset,
            args=(2, HILL_DEFAULT_KEYS[2], "HELLO", HILL_MODES[0]),
        )
        p4.button(
            "کلید نامعتبر",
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

                st.markdown("**درایه‌های ماتریس کلید $K$ (فقط عدد صحیح):**")
                key_values: list[list[int]] = []
                for r in range(size):
                    row_cols = st.columns(size)
                    row: list[int] = []
                    for c in range(size):
                        # Streamlit lays out columns right-to-left in RTL mode;
                        # reverse the column index so K[r,1] appears leftmost
                        # and the key grid reads like a standard LTR matrix.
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
                    help="حروف کوچک خودکار به بزرگ تبدیل می‌شوند و کاراکترهای غیرانگلیسی (فاصله، عدد، فارسی و ...) حذف می‌گردند.",
                )
                try:
                    cleaned_preview = sanitize_hill_text(text_input)
                    preview = cleaned_preview
                    if len(preview) > 46:
                        preview = preview[:46] + "..."
                    st.caption(
                        f"پیش‌نمایش پس از پاکسازی: `{preview}` — طول: {len(cleaned_preview)} حرف"
                    )
                except (ValueError, TypeError):
                    st.caption("متن باید حداقل یک حرف انگلیسی A-Z داشته باشد.")

                with st.expander("ℹ Padding چیست؟"):
                    st.write(
                        "اگر طول متن مضرب اندازه بلوک نباشد، حرف `X` به انتهای آن اضافه می‌شود "
                        "تا بلوک‌ها کامل شوند. چون رمزگشایی نمی‌داند کدام `X`ها Padding بوده‌اند، "
                        "در خروجی رمزگشایی باقی می‌مانند."
                    )

        report = analyze_hill_key(K)

        with col_res:
            with st.container(border=True):
                st.subheader("بررسی اعتبار کلید در $\\mathbb{Z}_{26}$")
                m1, m2 = st.columns(2)
                m1.metric("دترمینان det(K)", report.determinant)
                m2.metric("det(K) mod 26", report.det_mod_26)
                m3, m4 = st.columns(2)
                m3.metric("gcd(det, 26)", report.gcd_with_26)
                m4.metric(
                    "det⁻¹ mod 26",
                    report.det_inv if report.det_inv is not None else "—",
                )

                if report.is_valid and report.inverse_key is not None:
                    render_note(
                        "success",
                        "کلید معتبر است",
                        "دترمینان با 26 متباین است؛ بنابراین ماتریس کلید در <code>Z_26</code> معکوس‌پذیر است و "
                        "هم برای رمزگذاری و هم رمزگشایی قابل استفاده است.",
                    )
                    st.markdown("**ماتریس کلید پیمانه 26 و ماتریس معکوس پیمانه 26:**")
                    kc1, kc2 = st.columns(2)
                    with kc1:
                        st.latex(matrix_to_latex(K % 26, name=r"K \bmod 26"))
                    with kc2:
                        st.latex(matrix_to_latex(report.inverse_key, name=r"K^{-1} \bmod 26"))
                    st.latex(
                        rf"K^{{-1}} \equiv \det(K)^{{-1}} \cdot \operatorname{{adj}}(K) \pmod{{26}}"
                        rf" \qquad \det(K)^{{-1}} \equiv {report.det_inv} \pmod{{26}}"
                    )
                else:
                    reason = _hill_invalid_key_reason(report.gcd_with_26)
                    render_note(
                        "danger",
                        "کلید نامعتبر است",
                        f"چون <code>gcd(det(K) mod 26, 26) = {report.gcd_with_26} ≠ 1</code>، کلید معکوس ندارد. "
                        f"{reason} برای مثال یکی از درایه‌ها را تغییر دهید یا از مثال‌های آماده معتبر استفاده کنید.",
                    )

            with st.container(border=True):
                st.subheader(
                    f"نتیجه {'رمزگذاری' if is_encrypt else 'رمزگشایی'}"
                )
                result: dict | None = None
                error_message: str | None = None
                error_technical: str | None = None

                if report.is_valid:
                    try:
                        result = (
                            hill_encrypt(text_input, K)
                            if is_encrypt
                            else hill_decrypt(text_input, K)
                        )
                    except (ValueError, TypeError) as exc:
                        error_technical = str(exc)
                        if "at least one English letter" in error_technical:
                            error_message = (
                                "متن ورودی باید حداقل یک حرف انگلیسی A-Z داشته باشد."
                            )
                        elif "multiple of block size" in error_technical:
                            error_message = (
                                "طول متن رمزشده (پس از حذف کاراکترهای غیرانگلیسی) باید مضربی از اندازه بلوک باشد. "
                                "مثلاً برای ماتریس 2×2 طول متن باید زوج و برای 3×3 مضرب 3 باشد."
                            )
                        else:
                            error_message = (
                                "ورودی یا کلید برای اجرای الگوریتم معتبر نیست. جزئیات فنی را در پایین ببینید."
                            )
                else:
                    error_message = (
                        "تا زمانی که کلید معتبر نباشد، رمزگذاری یا رمزگشایی انجام نمی‌شود. "
                        "دترمینان کلید باید با 26 متباین باشد."
                    )

                if error_message:
                    render_note("danger", "امکان اجرای الگوریتم نیست", error_message)
                    if error_technical:
                        with st.expander("جزئیات فنی خطا (انگلیسی)"):
                            st.code(error_technical, language="text")
                elif result is not None:
                    st.markdown("**متن خروجی:**")
                    st.code(result["output_text"], language="text")

                    if is_encrypt:
                        if result["pad_count"] > 0:
                            st.caption(
                                f"متن ورودی برای هم‌اندازه شدن با بلوک به `{result['padded_input']}` تبدیل شد "
                                f"({result['pad_count']} حرف `X` به انتها اضافه شد)."
                            )
                        else:
                            st.caption(
                                f"طول متن ورودی مضرب اندازه بلوک بود؛ Padding لازم نشد. متن پاک‌شده: `{result['padded_input']}`"
                            )
                    else:
                        st.caption(
                            f"تعداد بلوک‌های رمزگشایی‌شده: {len(result['steps'])} — "
                            "توجه: Padding از حرف `X` ساخته شده و رمزگشایی آن را حذف نمی‌کند."
                        )

                    M = (K % 26) if is_encrypt else report.inverse_key
                    M_symbol = "K" if is_encrypt else "K⁻¹"
                    steps = result["steps"]

                    st.markdown("####  نمایش گام‌به‌گام ضرب ماتریسی")
                    if M is not None:
                        st.caption(
                            f"در هر بلوک، بردار ستونی ورودی در ماتریس {M_symbol} ضرب می‌شود و سپس باقی‌مانده هر درایه بر 26 گرفته می‌شود."
                        )

                    with st.expander(
                        f"مشاهده فرمول هر بلوک ({len(steps)} بلوک)",
                        expanded=True,
                    ):
                        max_visible_blocks = 15
                        for step in steps[:max_visible_blocks]:
                            with st.container(border=True):
                                st.markdown(
                                    f"**بلوک {step['block_index']}:** "
                                    f"`{step['input_chars']}` ⟶ `{step['output_chars']}`"
                                )
                                if M is not None:
                                    st.latex(
                                        f"{matrix_to_latex(M)} "
                                        f"{vector_to_latex(step['input_vector'])} = "
                                        f"{vector_to_latex(step['raw_product'])} "
                                        f"\\equiv {vector_to_latex(step['output_vector'])} \\pmod{{26}}"
                                    )
                                st.markdown(
                                    '<div class="ls-mono-note">'
                                    f"v = {step['input_vector']} | M·v = {step['raw_product']} "
                                    f"| (M·v) mod 26 = {step['output_vector']}"
                                    "</div>",
                                    unsafe_allow_html=True,
                                )
                        if len(steps) > max_visible_blocks:
                            st.caption(
                                f"برای جلوگیری از شلوغی صفحه، فقط {max_visible_blocks} بلوک اول از {len(steps)} بلوک نمایش داده شد."
                            )

                    render_note(
                        "warning",
                        "نکته امنیتی: Hill Cipher برای امنیت واقعی مناسب نیست",
                        "این الگوریتم کاملاً خطی است و با <b>حمله متن آشکار معلوم (<span class=\"ls-ltr\">Known-Plaintext Attack</span>)</b> "
                        "با داشتن تعداد کافی جفت بلوک متن آشکار/رمزشده به‌سادگی شکسته می‌شود. "
                        "کاربرد آن صرفاً آموزشی و نمایش کاربرد ماتریس‌ها در رمزنگاری کلاسیک است.",
                    )

    with tab_theory:
        st.markdown("###  مبانی ریاضی الگوریتم هیل (Hill Cipher)")
        st.markdown(
            "1. **نگاشت حروف:** حروف انگلیسی `A` تا `Z` به اعداد `0` تا `25` متناظر می‌شوند "
            "(`A=0, B=1, ..., Z=25`). متن به بلوک‌های ستونی به طول اندازه ماتریس تقسیم می‌شود."
        )
        st.markdown(
            "2. **شرط اعتبار کلید:** ماتریس کلید $K$ تنها زمانی در پیمانه 26 معکوس‌پذیر است که دترمینان آن با 26 متباین باشد "
            "(یعنی هم زوج نباشد و هم مضرب 13 نباشد):"
        )
        st.latex(r"\gcd(\det(K) \bmod 26,\; 26) = 1")
        st.markdown("3. **فرمول رمزگذاری و رمزگشایی:**")
        st.latex(r"C \equiv K \cdot P \pmod{26} \qquad , \qquad P \equiv K^{-1} \cdot C \pmod{26}")
        st.markdown("4. **ماتریس معکوس پیمانه‌ای:**")
        st.latex(r"K^{-1} \equiv \det(K)^{-1} \cdot \operatorname{adj}(K) \pmod{26}")
        st.markdown(
            "5. **چرا محاسبات دقیق با اعداد صحیح؟** در این پروژه دترمینان، ماتریس الحاقی و معکوس پیمانه‌ای کاملاً با اعداد صحیح "
            "(`int64` / Python `int`) محاسبه می‌شوند تا خطای گردکردن اعداد اعشاری (`float`) نتیجه را خراب نکند."
        )
        render_note(
            "warning",
            "محدودیت امنیتی",
            "الگوریتم هیل یک رمز کلاسیک و خطی است؛ در برابر تحلیل متن آشکار معلوم شکننده است و "
            "نباید برای حفاظت از داده‌های حساس واقعی استفاده شود.",
        )


# ---------------------------------------------------------
# Laboratory 2: Hamming(7,4)
# ---------------------------------------------------------
def _render_bit_grid(result: dict) -> None:
    """Render the 7-bit codeword, error, and received-bit strip.

    Args:
        result: Output dictionary returned by ``run_linear_block_code``.
    """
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
    st.markdown(
        f'<div class="ls-bitgrid" dir="ltr">{"".join(cells)}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "هر خانه بیت دریافتی (r) را نشان می‌دهد؛ زیر آن مقدار بیت کدواژه (c) و بیت خطا (e) آمده است. "
        "خانه قرمز = بیت خراب‌شده در کانال، حاشیه سبز = بیتی که الگوریتم به‌عنوان خطا اصلاح کرد."
    )


def render_lab_error_detection(dark_mode: bool) -> None:
    """Render Laboratory 2 (Hamming(7,4)) with live bit selection and syndrome plot.

    Args:
        dark_mode: Whether to render charts with a dark theme.
    """
    render_lab_header(
        ICON_SIGNAL,
        "LAB 02 · ERROR CORRECTION",
        "کد Hamming(7,4)",
    )
    render_guide(
        "پیام 4 بیتی با 3 بیت توازن به کلمه کد 7 بیتی تبدیل می‌شود. بیت‌های خراب کانال را انتخاب کنید و ببینید ماتریس <code>H</code> چگونه خطا را پیدا و اصلاح می‌کند.",
        [
            "یک <b>سناریوی آماده</b> را انتخاب کنید.",
            "پیام 4 بیتی را تغییر دهید یا بیت‌های خراب را از فهرست انتخاب کنید.",
            "کلمه کد، بردار خطا، دریافتی و سندروم را زنده ببینید.",
            "در نمودار، سندروم را با ستون‌های ماتریس <code>H</code> مقایسه کنید.",
        ],
    )

    ensure_state("ham_msg", "1011")
    ensure_state("ham_err", [])

    tab_lab, tab_theory = st.tabs(["محیط آزمایش تعاملی", "راهنما و فرمول‌های ریاضی"])

    with tab_lab:
        st.markdown("####  سناریوهای آماده شبیه‌سازی کانال")
        b1, b2, b3, b4 = st.columns(4)
        b1.button(
            "ارسال سالم",
            key="ham_preset_ok",
            width="stretch",
            on_click=apply_hamming_preset,
            args=("1011", []),
        )
        b2.button(
            "خطای تک‌بیتی",
            key="ham_preset_1bit",
            width="stretch",
            on_click=apply_hamming_preset,
            args=("1011", [2]),
        )
        b3.button(
            "خطای 2 بیتی",
            key="ham_preset_2bit",
            width="stretch",
            on_click=apply_hamming_preset,
            args=("1011", [2, 5]),
        )
        b4.button(
            "خطای 3 بیتی کدواژه",
            key="ham_preset_3bit",
            width="stretch",
            on_click=apply_hamming_preset,
            args=("1011", [1, 2, 3]),
        )

        st.divider()
        col_in, col_out = st.columns([1, 1.5], gap="large")

        with col_in:
            with st.container(border=True):
                st.subheader("تنظیمات پیام و نویز کانال")
                msg_bits = st.text_input(
                    "پیام باینری 4 بیتی (m)",
                    max_chars=4,
                    key="ham_msg",
                    help="دقیقاً 4 کاراکتر شامل 0 و 1 وارد کنید.",
                )
                error_positions = st.pills(
                    "بیت‌هایی که در مسیر انتقال خراب می‌شوند (کلیک = انتخاب/لغو):",
                    options=[1, 2, 3, 4, 5, 6, 7],
                    selection_mode="multi",
                    format_func=lambda bit: f"بیت {bit}",
                    key="ham_err",
                    help="می‌توانید چند بیت را هم‌زمان انتخاب کنید تا محدودیت کد را ببینید.",
                )
                active_positions = list(error_positions or [])
                if active_positions:
                    st.caption(
                        "بیت‌های خراب‌شده: "
                        + "، ".join(f"`{pos}`" for pos in active_positions)
                    )
                else:
                    st.caption("هیچ بیتی خراب نمی‌شود (کانال بی‌نویز).")

                with st.expander("ℹ چرا Hamming(7,4)؟"):
                    st.write(
                        "این کد خطی با فاصله کمینه 3، خطای تک‌بیتی را تضمینی اصلاح می‌کند، "
                        "خطای دوبیتی را تشخیص می‌دهد ولی اصلاح نمی‌کند و برخی خطاهای سه‌بیتی "
                        "اصلاً تشخیص داده نمی‌شوند."
                    )

        with col_out:
            with st.container(border=True):
                st.subheader("تحلیل زنده در $GF(2)$")
                res: dict | None = None
                input_error: str | None = None
                try:
                    res = run_linear_block_code(msg_bits, error_positions=active_positions)
                except ValueError as exc:
                    input_error = str(exc)

                if input_error:
                    if "expected 4 bits" in input_error:
                        persian_msg = "پیام باید دقیقاً 4 کاراکتر باشد."
                    elif "only '0' and '1'" in input_error:
                        persian_msg = "پیام باید فقط شامل کاراکترهای 0 و 1 باشد."
                    elif "non-empty" in input_error:
                        persian_msg = "پیام نمی‌تواند خالی باشد."
                    else:
                        persian_msg = "ورودی نامعتبر است."
                    render_note("danger", "پیام نامعتبر", persian_msg)
                    with st.expander("جزئیات فنی خطا (انگلیسی)"):
                        st.code(input_error, language="text")
                elif res is not None:
                    _render_bit_grid(res)

                    st.markdown("####  مراحل محاسبه")
                    st.markdown(f"**1. کدگذاری پیام اصلی:** `{msg_bits}`")
                    st.latex(r"c = mG \bmod 2")
                    st.markdown(
                        "**2. کلمه کد، بردار خطا، بردار دریافتی و سندروم:**"
                    )
                    st.latex(
                        rf"c = {vector_to_latex(res['codeword'], column=False)}"
                    )
                    st.latex(
                        rf"e = {vector_to_latex(res['error_vector'], column=False)}"
                    )
                    st.latex(
                        rf"r = (c + e) \bmod 2 = {vector_to_latex(res['received'], column=False)}"
                    )
                    st.latex(
                        rf"s = H r^T \bmod 2 = {vector_to_latex(res['syndrome'])}"
                    )

                    st.markdown("####  مقایسه زنده سندروم با ستون‌های ماتریس بررسی توازن")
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
                    st.caption(
                        "ستون نهایی (s) بردار سندروم است. اگر سندروم با ستون Cj برابر باشد، الگوریتم بیت j را "
                        "به‌عنوان بیت خطادار در نظر می‌گیرد و آن را برمی‌گرداند."
                    )

                    located = res["located_bit_position"]
                    active_error_count = int(np.sum(res["error_vector"]))
                    recovered_text = "".join(map(str, res["recovered_message"]))

                    if not res["error_detected"]:
                        if active_error_count > 0:
                            render_note(
                                "warning",
                                "خطا تشخیص داده نشد (سندروم صفر)",
                                "بردار خطای شما یک <b>کدواژه معتبر</b> است؛ بنابراین "
                                "<code>H e^T ≡ 0 (mod 2)</code> شده و سندروم صفر است. "
                                "کد Hamming(7,4) این نوع خطای چندبیتی را تشخیص نمی‌دهد. "
                                f"پیام بازیابی‌شده: <code>{recovered_text}</code> (متفاوت با پیام اصلی <code>{msg_bits}</code>).",
                            )
                        elif active_positions:
                            render_note(
                                "info",
                                "ℹ اثر خطاها خنثی شده است",
                                "هر بیت انتخابی دو بار برگشته و اثر خالص بردار خطا صفر شده است؛ "
                                "بنابراین سندروم صفر است و خطایی مشاهده نمی‌شود.",
                            )
                        else:
                            render_note(
                                "success",
                                "بدون خطای قابل تشخیص",
                                "سندروم برابر <code>0 0 0</code> است: هیچ خطایی در داده دریافتی تشخیص داده نشد "
                                "و پیام بازیابی‌شده با پیام اصلی یکسان است.",
                            )
                    else:
                        match_text = (
                            f"سندروم <code>{res['syndrome'].tolist()}</code> دقیقاً با "
                            f"<b>ستون {located}</b> ماتریس <code>H</code> برابر است؛ "
                            f"بنابراین الگوریتم بیت {located} را اصلاح می‌کند."
                        )
                        if active_error_count == 1 and located is not None:
                            corrected_bits = " ".join(map(str, res["corrected_codeword"]))
                            render_note(
                                "success",
                                "خطای تک‌بیتی شناسایی و اصلاح شد",
                                f"{match_text}<br>کلمه کد پس از اصلاح: <code>{corrected_bits}</code> — "
                                f"پیام بازیابی‌شده: <code>{recovered_text}</code> "
                                f"(برابر با پیام اصلی <code>{msg_bits}</code>).",
                            )
                        else:
                            corrected_bits = " ".join(map(str, res["corrected_codeword"]))
                            matches_original = recovered_text == msg_bits
                            outcome = (
                                "در این مورد خاص تصادفاً با پیام اصلی برابر شد"
                                if matches_original
                                else "با پیام اصلی برابر نیست"
                            )
                            render_note(
                                "warning",
                                "محدودیت کد: خطای چندبیتی قابل تصحیح تضمینی نیست",
                                f"{match_text}<br>شما <b>{active_error_count} بیت</b> را خراب کرده‌اید، اما "
                                "Hamming(7,4) فقط برای تصحیح خطای <b>تک‌بیتی</b> طراحی شده است. "
                                f"کلمه کد پس از اصلاح: <code>{corrected_bits}</code> — "
                                f"پیام بازیابی‌شده: <code>{recovered_text}</code> که {outcome}.",
                            )

                    st.markdown(
                        f"**پیام اصلی:** `{msg_bits}` | **پیام بازیابی‌شده:** `{recovered_text}`"
                    )

                    render_note(
                        "info",
                        "نکته علمی",
                        "سندروم صفر تضمین قطعی نبود خطا نیست؛ هر بردار خطایی که خودش یک کدواژه معتبر باشد "
                        "تشخیص داده نمی‌شود. همچنین این روش برای مقابله با نویز تصادفی کانال است و "
                        "جایگزین احراز اصالت رمزنگاری (مانند <b>HMAC</b>) نمی‌شود.",
                    )

    with tab_theory:
        st.markdown("###  ماتریس‌های استاندارد Hamming(7,4) روی میدان $GF(2)$")
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown("**ماتریس مولد $G$ (ابعاد 4×7):**")
                st.latex(matrix_to_latex(HAMMING_7_4_G, name="G"))
        with c2:
            with st.container(border=True):
                st.markdown("**ماتریس بررسی توازن $H$ (ابعاد 3×7):**")
                st.latex(matrix_to_latex(HAMMING_7_4_H, name="H"))
        st.markdown(
            """
            * **کدگذاری:** $c = mG \\bmod 2$ که در آن $m$ پیام 4 بیتی و $c$ کلمه کد 7 بیتی است.
            * **شرط سازگاری:** $G \\cdot H^T \\equiv \\mathbf{0} \\pmod 2$ (فضای سطری $G$ در فضای پوچ $H$ قرار دارد).
            * **سندروم:** برای بردار دریافتی $r = c + e$، سندروم $s = H r^T \\bmod 2 = H e^T \\bmod 2$ است.
            * **چرا خطای تک‌بیتی اصلاح می‌شود؟** تمام 7 ستون ماتریس $H$ غیرصفر و متمایزند؛ بنابراین
              برای خطای تک‌بیتی در بیت $j$، سندروم دقیقاً برابر ستون $j$ می‌شود و بیت خطادار را لو می‌دهد.
            * **فاصله کمینه:** $d_{\\min} = 3$؛ کد می‌تواند 1 خطا را تصحیح کند و 2 خطا را تشخیص دهد.
            * **محدودیت:** خطاهایی که بردار خطای آن‌ها خودش یک کدواژه معتبر باشد (مثلاً کدواژه وزن‌3
              `1110000`) سندروم صفر تولید می‌کنند و تشخیص داده نمی‌شوند.
            * **تفاوت با HMAC:** کدهای خطی برای تصحیح نویز تصادفی کانال هستند؛ در برابر دستکاری عمدی
              مهاجم محافظت نمی‌کنند و جایگزین توابع احراز اصالت رمزنگاری مانند HMAC نیستند.
            """
        )


# ---------------------------------------------------------
# Laboratory 3: Network anomaly analysis
# ---------------------------------------------------------
def _flagged_nodes_table(flagged_nodes: list[dict]) -> str:
    """Build an RTL HTML table for flagged network nodes.

    Args:
        flagged_nodes: List of flagged-node dictionaries from the analysis module.

    Returns:
        An HTML table string.
    """
    rows = []
    for item in flagged_nodes:
        rows.append(
            "<tr>"
            f'<td class="ltr">{item["node"]}</td>'
            f"<td>{item['baseline_degree']}</td>"
            f"<td>{item['current_degree']}</td>"
            f'<td><span dir="ltr">{item["delta_degree"]:+d}</span></td>'
            f'<td><span dir="ltr">{item["z_score"]:.3f}</span></td>'
            "</tr>"
        )
    return (
        '<div class="ls-table-wrap"><table class="ls-table">'
        "<thead><tr>"
        "<th>گره</th><th>درجه پایه d0</th><th>درجه فعلی d1</th>"
        "<th>تغییر درجه Δd</th><th>Z-Score</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


def render_lab_network_analysis(dark_mode: bool) -> None:
    """Render Laboratory 3 with preset scenarios, manual edge editing, and charts.

    Args:
        dark_mode: Whether to render charts with a dark theme.
    """
    render_lab_header(
        ICON_NETWORK,
        "LAB 03 · NETWORK ANALYSIS",
        "تحلیل ناهنجاری شبکه",
    )
    render_guide(
        "شبکه پایه <code>A0</code> وضعیت عادی است و شبکه فعلی <code>A1</code> را با سناریوی آماده یا ویرایش دستی یال‌ها تعیین می‌کنید. برنامه تفاضل ماتریس‌ها و گره‌های ناهنجار را پیدا و بصری می‌کند.",
        [
            "بین <b>سناریوهای آماده</b> و <b>ویرایش دستی یال‌ها</b> یکی را انتخاب کنید.",
            "در حالت دستی، اتصال هر جفت دستگاه را روشن یا خاموش کنید.",
            "آستانه حساسیت <code>|Δd|</code> را تنظیم کنید.",
            "گراف‌ها، نمودار درجات، جدول و ماتریس‌های عددی را بررسی کنید.",
        ],
    )

    scenarios = get_preset_scenarios()
    nodes: list[str] = scenarios["nodes"]
    A_base: np.ndarray = scenarios["baseline"]
    n = len(nodes)

    ensure_state("net_mode", NET_MODE_PRESET)
    ensure_state("net_scenario", "normal")
    ensure_state("net_threshold", 2)
    for i in range(n):
        for j in range(i + 1, n):
            ensure_state(f"net_edge_{i}_{j}", bool(A_base[i, j]))

    tab_lab, tab_theory = st.tabs(["محیط آزمایش تعاملی", "راهنما و فرمول‌های ریاضی"])

    with tab_lab:
        with st.container(border=True):
            col_ctrl1, col_ctrl2 = st.columns([1.35, 1])
            with col_ctrl1:
                net_mode = st.radio(
                    "روش تعیین یال‌های شبکه فعلی (A1):",
                    [NET_MODE_PRESET, NET_MODE_MANUAL],
                    horizontal=True,
                    key="net_mode",
                    on_change=on_network_mode_change,
                )
                if net_mode == NET_MODE_PRESET:
                    st.selectbox(
                        "سناریوی شبکه فعلی برای مقایسه با خط پایه:",
                        list(NET_SCENARIO_LABELS.keys()),
                        format_func=lambda key: NET_SCENARIO_LABELS[key],
                        key="net_scenario",
                        on_change=on_network_scenario_change,
                    )
                else:
                    st.caption(
                        "شبکه پایه (A0) ثابت است؛ کادرهای زیر یال‌های شبکه فعلی (A1) را تعیین می‌کنند."
                    )
                    btn1, btn2 = st.columns(2)
                    btn1.button(
                        "بارگذاری خط پایه",
                        key="net_load_baseline",
                        width="stretch",
                        on_click=load_network_scenario,
                        args=("normal",),
                    )
                    btn2.button(
                        "بارگذاری پویش پورت",
                        key="net_load_port_scan",
                        width="stretch",
                        on_click=load_network_scenario,
                        args=("port_scan",),
                    )
            with col_ctrl2:
                threshold = st.slider(
                    "آستانه حساسیت هشدار (حداقل تغییر درجه):",
                    min_value=1,
                    max_value=4,
                    key="net_threshold",
                    help="هر گره‌ای که اندازه تغییر درجه‌اش (|Δd|) حداقل به این مقدار برسد، علامت‌گذاری می‌شود.",
                )
                st.caption("با کاهش آستانه، گره‌های بیشتری علامت‌گذاری می‌شوند.")
                st.caption(
                    "Z-Score درجه هر گره نسبت به توزیع درجات همان شبکه فعلی محاسبه می‌شود."
                )

        if net_mode == NET_MODE_MANUAL:
            with st.container(border=True):
                st.markdown("####  ویرایش دستی یال‌های شبکه فعلی (A1)")
                st.caption(
                    "هر کادر را برای ایجاد یا حذف اتصال (یال) بین دو دستگاه روشن/خاموش کنید. "
                    "با تغییر سناریو یا بازگشت به حالت آماده، ویرایش‌های دستی با سناریوی انتخاب‌شده همگام می‌شوند."
                )
                pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
                edge_cols = st.columns(2)
                for idx, (i, j) in enumerate(pairs):
                    with edge_cols[idx % 2]:
                        st.checkbox(
                            f"اتصال `{nodes[i]}` ↔ `{nodes[j]}`",
                            key=f"net_edge_{i}_{j}",
                        )

        if net_mode == NET_MODE_PRESET:
            if st.session_state["net_scenario"] == "port_scan":
                A_curr = scenarios["anomalous_port_scan"].copy()
            else:
                A_curr = A_base.copy()
        else:
            A_curr = np.zeros((n, n), dtype=np.int64)
            for i in range(n):
                for j in range(i + 1, n):
                    if st.session_state.get(f"net_edge_{i}_{j}", False):
                        A_curr[i, j] = 1
                        A_curr[j, i] = 1

        res = analyze_network_anomaly(
            A_base,
            A_curr,
            node_names=nodes,
            degree_delta_threshold=int(threshold),
        )
        flagged_set = {item["node"] for item in res["flagged_nodes"]}
        delta_A = res["delta_A"]
        added_edges = [
            (nodes[i], nodes[j])
            for i in range(n)
            for j in range(i + 1, n)
            if delta_A[i, j] > 0
        ]
        removed_edges = [
            (nodes[i], nodes[j])
            for i in range(n)
            for j in range(i + 1, n)
            if delta_A[i, j] < 0
        ]

        st.markdown("####  شاخص‌های کلیدی تحلیل")
        m1, m2 = st.columns(2)
        m1.metric(
            "نرم فروبنیوس ΔA",
            f"{res['frobenius_norm_delta_A']:.4f}",
        )
        m2.metric("یال‌های تغییرکرده", len(added_edges) + len(removed_edges))
        m3, m4 = st.columns(2)
        m3.metric("گره‌های علامت‌گذاری‌شده", len(res["flagged_nodes"]))
        m4.metric(
            "وضعیت تحلیل",
            "ناهنجاری" if res["has_anomaly"] else "عادی",
        )

        with st.container(border=True):
            st.caption("اتصالات این شبکه، مبنای مقایسه با شبکه فعلی هستند.")
            st.plotly_chart(
                plot_network_graph(
                    A_base,
                    nodes,
                    title="شبکه پایه (مرجع)",
                    dark_mode=dark_mode,
                ),
                width="stretch",
                theme=None,
                config=PLOTLY_CONFIG,
            )

        with st.container(border=True):
            st.caption(
                "یال‌های جدید با خط‌چین قرمز، یال‌های حذف‌شده با نقطه‌چین نارنجی و گره‌های مشکوک با رنگ قرمز و اندازه بزرگ‌تر نمایش داده می‌شوند."
            )
            st.plotly_chart(
                plot_network_graph(
                    A_curr,
                    nodes,
                    flagged_nodes=flagged_set,
                    delta_A=delta_A,
                    title="شبکه فعلی",
                    dark_mode=dark_mode,
                ),
                width="stretch",
                theme=None,
                config=PLOTLY_CONFIG,
            )

        if added_edges or removed_edges:
            change_parts = []
            if added_edges:
                added_text = "، ".join(
                    f"<code>{u} ↔ {v}</code>" for u, v in added_edges
                )
                change_parts.append(f"<b>یال‌های افزوده‌شده (ΔA = +1):</b> {added_text}")
            if removed_edges:
                removed_text = "، ".join(
                    f"<code>{u} ↔ {v}</code>" for u, v in removed_edges
                )
                change_parts.append(f"<b>یال‌های حذف‌شده (ΔA = −1):</b> {removed_text}")
            render_note(
                "info",
                "تغییرات ساختاری شناسایی‌شده",
                "<br>".join(change_parts),
            )
        else:
            render_note(
                "success",
                "شبکه فعلی با خط پایه یکسان است",
                "هیچ یالی اضافه یا حذف نشده است؛ بنابراین ΔA صفر و ‖ΔA‖_F برابر 0 است.",
            )

        with st.container(border=True):
            st.plotly_chart(
                plot_degree_comparison(
                    nodes,
                    res["degree_baseline"],
                    res["degree_current"],
                    flagged_nodes=flagged_set,
                    dark_mode=dark_mode,
                ),
                width="stretch",
                theme=None,
                config=PLOTLY_CONFIG,
            )
            st.caption(
                "میل‌های آبی درجه شبکه پایه و میل‌های نارنجی/قرمز درجه شبکه فعلی‌اند؛ گره‌های علامت‌گذاری‌شده قرمزرنگ هستند. "
                "Δd = d1 − d0."
            )

        if res["flagged_nodes"]:
            with st.container(border=True):
                st.subheader("گزارش گره‌های دارای الگوی ارتباطی غیرمعمول")
                st.markdown(
                    _flagged_nodes_table(res["flagged_nodes"]),
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"معیار هشدار: |Δd| ≥ {int(threshold)}. تغییر درجه فقط یک نشانه ساختاری است و به‌تنهایی "
                    "نمی‌تواند وقوع حمله سایبری را اثبات کند."
                )
        elif res["frobenius_norm_delta_A"] > 0:
            render_note(
                "info",
                "ℹ تغییری ثبت شده اما هیچ گرهی از آستانه عبور نکرده است",
                f"شبکه تغییر کرده است، اما هیچ گرهی تغییر درجه‌ای مساوی یا بزرگ‌تر از آستانه {int(threshold)} ندارد. "
                "می‌توانید آستانه را پایین‌تر بیاورید تا حساس‌تر شود.",
            )

        with st.expander("مشاهده ماتریس‌های عددی (A0، A1، ΔA و لاپلاسی L1)"):
            mc1, mc2 = st.columns(2)
            with mc1:
                st.plotly_chart(
                    plot_matrix_heatmap(
                        A_base,
                        "ماتریس مجاورت پایه",
                        nodes,
                        nodes,
                        dark_mode=dark_mode,
                    ),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                )
                st.plotly_chart(
                    plot_matrix_heatmap(
                        res["A_current"],
                        "ماتریس مجاورت فعلی",
                        nodes,
                        nodes,
                        dark_mode=dark_mode,
                    ),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                )
            with mc2:
                st.plotly_chart(
                    plot_matrix_heatmap(
                        delta_A,
                        "ماتریس تفاضل شبکه",
                        nodes,
                        nodes,
                        colorscale="RdBu",
                        zmid=0,
                        dark_mode=dark_mode,
                    ),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                )
                st.plotly_chart(
                    plot_matrix_heatmap(
                        res["L_current"],
                        "ماتریس لاپلاسی شبکه فعلی",
                        nodes,
                        nodes,
                        colorscale="RdBu",
                        zmid=0,
                        dark_mode=dark_mode,
                    ),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                )

        render_note(
            "warning",
            "توضیح علمی و محدودیت داده",
            "این بخش یک شبیه‌ساز آموزشی بر پایه <b>داده‌های مصنوعی</b> است. "
            "افزایش درجه یک گره صرفاً نشان‌دهنده ناهنجاری ساختاری در گراف است و به‌تنهایی اثبات قطعی وقوع حمله سایبری نیست؛ "
            "در سامانه‌های واقعی باید با لاگ‌های چندمنبعی و تحلیل زمینه تفسیر شود.",
        )

    with tab_theory:
        st.markdown("###  مبانی ریاضی تحلیل گراف شبکه")
        st.markdown(
            """
            * **ماتریس مجاورت ($A$):** برای گراف ساده و بی‌جهت، اگر بین دستگاه $i$ و $j$ ارتباط باشد
              $A_{ij} = A_{ji} = 1$ و در غیر این صورت $0$ است؛ قطر اصلی صفر است (بدون خودحلقه).
            * **درجه گره ($d_i$):** تعداد اتصالات هر دستگاه:
            """
        )
        st.latex(r"d_i = \sum_{j=1}^{n} A_{ij} \qquad , \qquad D = \operatorname{diag}(d_1, \dots, d_n)")
        st.markdown("* **ماتریس لاپلاسی گراف ($L$):** ساختار همبندی گراف را توصیف می‌کند:")
        st.latex(r"L = D - A \qquad , \qquad \sum_{j=1}^{n} L_{ij} = 0")
        st.markdown("* **تفاضل شبکه فعلی و پایه، اندازه تغییر و Z-Score درجه:**")
        st.latex(
            r"\Delta A = A^{(1)} - A^{(0)} \qquad , \qquad "
            r"\|\Delta A\|_F = \sqrt{\sum_{i,j} \left(A^{(1)}_{ij} - A^{(0)}_{ij}\right)^2}"
        )
        st.latex(
            r"z_i = \frac{d_i^{(1)} - \mu(d^{(1)})}{\sigma(d^{(1)})}"
        )
        st.markdown(
            """
            * **تفسیر Z-Score:** مقدار مثبت بزرگ یعنی درجه گره از میانگین درجات شبکه فعلی فاصله زیادی دارد.
              چون تعداد گره‌ها در این آزمایش‌گاه کوچک است (5 گره)، Z-Score صرفاً یک شاخص کمکی است.
            * **معیار هشدار:** گره‌هایی که $|\\Delta d_i| \\ge \\tau$ باشند علامت‌گذاری می‌شوند؛ آستانه $\\tau$
              توسط کاربر تنظیم می‌شود و انتخاب آن به زمینه مسئله وابسته است.
            * **محدودیت:** داده‌ها مصنوعی و آموزشی‌اند؛ تغییر ساختاری گراف معادل اثبات حمله نیست و
              این تحلیل جایگزین سامانه‌های واقعی تشخیص نفوذ (IDS) و همبستگی لاگ‌ها نمی‌شود.
            """
        )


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
        '<div class="ls-side-tip-label"><span class="ls-pulse"></span>شروع سریع</div>'
        "<p>یک مثال آماده را بزنید، ورودی را تغییر دهید و تئوری را در تب راهنما ببینید.</p>"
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
