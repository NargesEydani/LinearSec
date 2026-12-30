"""LinearSec: Interactive Linear Algebra Platform for Information Security."""

from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import streamlit as st

from components.ui import (
    AlertPanel,
    DashboardCard,
    FormulaPanel,
    InformationCard,
    InputPanel,
    MatrixGrid,
    PageHeader,
    PrimaryButton,
    ResultPanel,
    SecondaryButton,
    SectionDivider,
    SectionHeading,
    SidebarNavigation,
    StatusBadge,
)
from core.validation import sanitize_hill_text
from core.visualization import (
    matrix_to_latex,
    plot_degree_comparison,
    plot_matrix_heatmap,
    plot_network_graph,
    plot_syndrome_comparison,
    vector_to_latex,
)
from modules.encryption import (
    analyze_hill_key,
    hill_decrypt,
    hill_encrypt,
    recover_hill_key,
)
from modules.error_detection import (
    HAMMING_7_4_G,
    HAMMING_7_4_H,
    compute_minimum_distance,
    run_linear_block_code,
)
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
    "db_exfil": "نشت داده از DB-Server به Workstation-2 و Gateway",
}
NET_SCENARIO_MATRIX_KEYS = {
    "normal": "baseline",
    "port_scan": "anomalous_port_scan",
    "db_exfil": "anomalous_db_exfil",
}
HAMMING_STATUS_LABELS = {
    "no_error": "بدون خطا",
    "corrected": "تصحیح‌شده",
    "undetected_error": "خطای پنهان",
    "uncorrectable": "غیرقابل‌تصحیح",
    "miscorrected": "تصحیح اشتباه",
}

PLOTLY_CONFIG = {"displaylogo": False, "responsive": True}


def ensure_state(key: str, default) -> None:
    """Initialize a session-state key if it has not been set yet."""
    if key not in st.session_state:
        st.session_state[key] = default


def inject_global_css() -> None:
    """Inject the centralized LinearSec stylesheet from styles/style.css."""
    css_path = Path(__file__).resolve().parent / "styles" / "style.css"
    css = css_path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_lab_header(
    icon: str,
    kicker: str,
    title: str,
    subtitle: str | None = None,
    badge: str | None = None,
    badge_tone: str = "info",
) -> None:
    """Render the shared page header for all simulators."""
    PageHeader(icon, kicker, title, subtitle, badge, badge_tone)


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
        '<aside class="ls-guide" aria-label="راهنمای سریع">'
        '<div class="ls-guide-title">راهنمای سریع</div>'
        f"<div>{what}</div>"
        f'<div class="ls-guide-steps">{steps_html}</div>'
        "</aside>",
        unsafe_allow_html=True,
    )


def render_note(kind: str, title: str, body: str) -> None:
    """Render a semantic alert panel (delegates to the shared component)."""
    AlertPanel(kind, title, body)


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
    kpa_plain = "HILLCIPHER" if size == 2 else "LINEARSECURE"
    st.session_state["hill_kpa_plain"] = kpa_plain
    try:
        st.session_state["hill_kpa_cipher"] = hill_encrypt(
            kpa_plain, np.array(key, dtype=np.int64)
        )["output_text"]
    except (ValueError, TypeError):
        st.session_state["hill_kpa_cipher"] = ""


def fill_hill_kpa_from_current_key(plain: str) -> None:
    """Encrypt the KPA sample plaintext with the current key inputs."""
    size = int(st.session_state.get("hill_size", 2))
    key = np.array(
        [
            [int(st.session_state.get(f"hill_k_{size}_{r}_{c}", 0)) for c in range(size)]
            for r in range(size)
        ],
        dtype=np.int64,
    )
    st.session_state["hill_kpa_plain"] = plain
    try:
        st.session_state["hill_kpa_cipher"] = hill_encrypt(plain, key)["output_text"]
    except (ValueError, TypeError):
        st.session_state["hill_kpa_cipher"] = ""


def apply_hamming_preset(message: str, error_positions: list[int]) -> None:
    """Load a Hamming(7,4) channel-error preset into session state."""
    st.session_state["ham_msg"] = message
    st.session_state["ham_err"] = list(error_positions)


def sync_network_edges(scenario_key: str) -> None:
    """Synchronize manual edge checkbox keys with a preset scenario."""
    scenarios = get_preset_scenarios()
    matrix_key = NET_SCENARIO_MATRIX_KEYS.get(scenario_key, "baseline")
    matrix = scenarios[matrix_key]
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
    """Render a balanced cybersecurity dashboard landing page for LinearSec."""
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
        '<div class="ls-hero-stats">'
        '<div class="ls-hero-stat"><span class="ls-hero-stat-value">3</span>'
        '<span class="ls-hero-stat-label">شبیه‌ساز تعاملی</span></div>'
        '<div class="ls-hero-stat"><span class="ls-hero-stat-value">Z_26</span>'
        '<span class="ls-hero-stat-label">حساب پیمانه‌ای</span></div>'
        '<div class="ls-hero-stat"><span class="ls-hero-stat-value">GF(2)</span>'
        '<span class="ls-hero-stat-label">کد خطی و سندرم</span></div>'
        "</div>"
        "</div>"
    )
    orbit_visual = (
        '<div class="ls-orbit-visual" aria-hidden="true">'
        '<div class="ls-orbit-ring ring-1"></div>'
        '<div class="ls-orbit-ring ring-2"></div>'
        '<div class="ls-orbit-dots">'
        '<span class="ls-orbit-dot d1"></span>'
        '<span class="ls-orbit-dot d2"></span>'
        '<span class="ls-orbit-dot d3"></span>'
        "</div>"
        '<div class="ls-orbit-core"><div class="ls-orbit-core-inner">'
        '<span class="glyph">λ</span><span class="sub">LinearSec</span>'
        "</div></div>"
        '<span class="ls-chip c1">C ≡ K·P (mod 26)</span>'
        '<span class="ls-chip c2">s = H·r^T (mod 2)</span>'
        "</div>"
    )

    with st.container(border=False, key="home_hero"):
        hero_copy_col, hero_visual_col = st.columns([1.6, 0.75], gap="medium")
        with hero_copy_col:
            st.markdown(hero_copy, unsafe_allow_html=True)
            PrimaryButton(
                "شروع با شبیه‌ساز 1 ←",
                key="home_hero_cta",
                on_click=go_to_page,
                args=(PAGES[1],),
            )
        with hero_visual_col:
            st.markdown(orbit_visual, unsafe_allow_html=True)

    SectionHeading(
        "SIMULATORS",
        "شبیه‌سازهای تعاملی",
        "سه محیط مستقل برای اتصال مفاهیم جبر خطی به مسائل رمزنگاری، تشخیص خطا و تحلیل شبکه.",
    )

    sim_cards = [
        (
            "home_lab_card_1",
            "home_go_lab1",
            "SIM 01",
            "Z_26 · Mod 26",
            ICON_KEY,
            "رمزنگاری ماتریسی هیل",
            "رمزگذاری و رمزگشایی بلوکی با ماتریس کلید 2×2 و 3×3، بررسی معکوس‌پذیری "
            "در پیمانه 26 و نمایش گام‌به‌گام ضرب ماتریسی.",
            ["Hill Cipher", "Modular Inverse"],
            "ورود به شبیه‌ساز 1 ←",
            PAGES[1],
        ),
        (
            "home_lab_card_2",
            "home_go_lab2",
            "SIM 02",
            "GF(2) · Hamming",
            ICON_SIGNAL,
            "تشخیص و تصحیح خطا (Hamming 7,4)",
            "کدگذاری پیام‌های 4 بیتی در میدان GF(2)، شبیه‌سازی خطای کانال "
            "و مکان‌یابی خطای تک‌بیتی با محاسبه سندروم.",
            ["Hamming(7,4)", "Syndrome"],
            "ورود به شبیه‌ساز 2 ←",
            PAGES[2],
        ),
        (
            "home_lab_card_3",
            "home_go_lab3",
            "SIM 03",
            "Graph Theory",
            ICON_NETWORK,
            "تحلیل ناهنجاری شبکه",
            "مدل‌سازی ارتباطات شبکه با ماتریس مجاورت و لاپلاسی، ویرایش دستی یال‌ها "
            "و شناسایی گره‌های دارای تغییر ساختار غیرمعمول.",
            ["Adjacency", "Laplacian"],
            "ورود به شبیه‌ساز 3 ←",
            PAGES[3],
        ),
    ]

    columns = st.columns(3, gap="medium")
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
                SecondaryButton(
                    button_label,
                    key=button_key,
                    on_click=go_to_page,
                    args=(target_page,),
                )

    SectionHeading(
        "HOW IT WORKS",
        "مسیر یادگیری در سه گام",
        "از یک سناریوی آماده شروع کنید، پارامترها را زنده تغییر دهید و سپس فرمول‌ها را بررسی کنید.",
    )
    flow_steps = [
        (
            "01",
            "سناریو را انتخاب کنید",
            "از مثال‌های آماده هر شبیه‌ساز شروع کنید تا رفتار ماتریس‌ها را سریع ببینید.",
        ),
        (
            "02",
            "پارامترها را تغییر دهید",
            "کلید، پیام یا یال‌های شبکه را ویرایش کنید و نتیجه را به‌صورت زنده در نمودارها و ماتریس‌ها دنبال کنید.",
        ),
        (
            "03",
            "ریاضیات را اتصال دهید",
            "در تب «مبانی و فرمول‌های ریاضی» هر شبیه‌ساز، فرمول‌ها و محدودیت‌های علمی را ببینید.",
        ),
    ]
    flow_columns = st.columns(3, gap="medium")
    for column, (number, step_title, step_body) in zip(flow_columns, flow_steps):
        with column:
            st.markdown(
                DashboardCard(
                    step_title,
                    f"<p>{step_body}</p>",
                    tag=number,
                    class_name="ls-step-card",
                ),
                unsafe_allow_html=True,
            )

    honesty_items = [
        (
            "HILL CIPHER",
            "رمزنگاری هیل",
            "الگوریتم هیل کلاسیک و خطی است و در برابر حمله متن آشکار معلوم "
            '(<span class="ls-ltr">Known-Plaintext Attack</span>) آسیب‌پذیر است؛ کاربرد آن صرفاً آموزشی است.',
        ),
        (
            "HAMMING(7,4)",
            "کد Hamming(7,4)",
            "برای تصحیح خطای تک‌بیتی کانال طراحی شده و جایگزین مکانیزم‌های احراز اصالت "
            "رمزنگاری مانند HMAC نیست.",
        ),
        (
            "NETWORK ANALYSIS",
            "تحلیل شبکه",
            "تحلیل‌ها روی گراف‌های مصنوعی انجام می‌شوند و ناهنجاری ساختاری به‌تنهایی اثبات "
            "وقوع حمله سایبری نیست.",
        ),
    ]
    honesty_cards = "".join(
        InformationCard(title, f"<p>{body}</p>", tag=tag, tone="warning")
        for tag, title, body in honesty_items
    )
    st.markdown(
        '<div class="ls-honesty">'
        '<div class="ls-honesty-head">'
        f'<div class="ls-honesty-icon" aria-hidden="true">{ICON_SHIELD}</div>'
        "<div>"
        '<span class="ls-eyebrow">ACADEMIC SCOPE</span>'
        "<h3>محدوده علمی و آموزشی پروژه</h3>"
        "</div></div>"
        f'<div class="ls-honesty-grid">{honesty_cards}</div>'
        "</div>",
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


def render_lab_hill_cipher(dark_mode: bool = True) -> None:
    """Render Simulator 1 (Hill Cipher) with live presets and step-by-step math."""
    render_lab_header(
        ICON_KEY,
        "SIM 01 · HILL CIPHER",
        "رمزنگاری ماتریسی هیل",
        "رمزگذاری و رمزگشایی بلوکی با ضرب ماتریس در حلقه Z_26 و بررسی معکوس‌پذیری کلید.",
        "آموزشی · Z_26",
        "info",
    )
    render_guide(
        "متن انگلیسی به بردارهای عددی تبدیل شده، در ماتریس کلید ضرب می‌شود و با ماتریس معکوس <code>K^-1</code> رمزگشایی می‌گردد. تمام محاسبات با اعداد صحیح دقیق انجام می‌شوند.",
        [
            "برای شروع سریع یکی از <b>مثال‌های آماده</b> را انتخاب کنید.",
            "اندازه ماتریس، درایه‌های کلید و متن ورودی را در بخش تنظیمات تغییر دهید.",
            "اعتبار کلید، دترمینان و ماتریس معکوس <code>K^-1</code> را بررسی کنید.",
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

    tab_lab, tab_theory = st.tabs(
        ["محیط شبیه‌سازی", "مبانی و فرمول‌های ریاضی"],
        key="hill_tabs",
        default="محیط شبیه‌سازی",
    )

    with tab_lab:
        st.markdown(
            '<div class="ls-block-label">مثال‌های آماده</div>',
            unsafe_allow_html=True,
        )
        p1, p2, p3, p4 = st.columns(4, gap="small")
        with p1:
            SecondaryButton(
                "معتبر 2×2",
                key="hill_preset_2x2",
                on_click=apply_hill_preset,
                args=(2, HILL_DEFAULT_KEYS[2], "HI", HILL_MODES[0]),
            )
        with p2:
            SecondaryButton(
                "معتبر 3×3",
                key="hill_preset_3x3",
                on_click=apply_hill_preset,
                args=(3, HILL_DEFAULT_KEYS[3], "ACT", HILL_MODES[0]),
            )
        with p3:
            SecondaryButton(
                "پدینگ HELLO",
                key="hill_preset_pad",
                on_click=apply_hill_preset,
                args=(2, HILL_DEFAULT_KEYS[2], "HELLO", HILL_MODES[0]),
            )
        with p4:
            SecondaryButton(
                "کلید نامعتبر",
                key="hill_preset_invalid",
                on_click=apply_hill_preset,
                args=(2, [[2, 4], [1, 3]], "HELLO", HILL_MODES[0]),
            )

        SectionDivider()
        col_cfg, col_res = st.columns([1, 1.4], gap="large")

        with col_cfg:
            with InputPanel(
                "تنظیمات ورودی",
                subtitle="حالت عملیات، اندازه و درایه‌های ماتریس کلید و متن ورودی",
                badge="ورودی کاربر",
            ):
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

                st.markdown("**درایه‌های ماتریس کلید $K$:**")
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
                st.markdown(
                    MatrixGrid("پیش‌نمایش زنده ماتریس کلید K", K),
                    unsafe_allow_html=True,
                )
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
            with ResultPanel(
                "بررسی اعتبار کلید در Z_26",
                subtitle="شرط لازم و کافی برای وجود ماتریس معکوس پیمانه‌ای",
                badge="اعتبارسنجی",
            ):
                m1, m2 = st.columns(2)
                m1.metric("دترمینان det(K)", report.determinant)
                m2.metric("det(K) mod 26", report.det_mod_26)
                m3, m4 = st.columns(2)
                m3.metric("gcd(det, 26)", report.gcd_with_26)
                m4.metric("det^-1 mod 26", report.det_inv if report.det_inv is not None else "—")

                if report.is_valid and report.inverse_key is not None:
                    render_note(
                        "success",
                        "کلید معتبر است",
                        "دترمینان با 26 متباین است؛ بنابراین ماتریس معکوس پیمانه‌ای وجود دارد.",
                    )
                    st.latex(matrix_to_latex(K % 26, name=r"K \bmod 26"))
                    st.latex(matrix_to_latex(report.inverse_key, name=r"K^{-1} \bmod 26"))
                else:
                    render_note(
                        "danger",
                        "کلید نامعتبر است",
                        f"چون <code>gcd(det(K) mod 26, 26) = {report.gcd_with_26} ≠ 1</code>، "
                        f"کلید معکوس‌پذیر نیست. {_hill_invalid_key_reason(report.gcd_with_26)}",
                    )

            with ResultPanel(
                f"نتیجه {'رمزگذاری' if is_encrypt else 'رمزگشایی'}",
                subtitle="خروجی نهایی و نمایش گام‌به‌گام ضرب ماتریسی",
                badge="خروجی",
                badge_tone="accent",
            ):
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
                    with st.expander("نمایش گام‌به‌گام ضرب ماتریسی", expanded=True):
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

        with ResultPanel(
            "بازیابی کلید با حمله متن آشکار معلوم (KPA)",
            subtitle="آزمون آسیب‌پذیری الگوریتم خطی هیل در برابر Known-Plaintext Attack",
            badge="آزمون امنیتی",
            badge_tone="warning",
        ):
            st.markdown(
                "چون رمز هیل خطی است، با n بلوک مستقل خطی از متن آشکار و متن رمز متناظر، "
                "کلید به‌صورت زیر بازیابی می‌شود:"
            )
            st.latex(r"K \equiv C\,P^{-1} \pmod{26}")
            st.caption(
                "این آزمایش نشان می‌دهد چرا Hill Cipher برای حفاظت واقعی از داده امن نیست."
            )
            sample_plain = "HILLCIPHER" if size == 2 else "LINEARSECURE"
            sample_cipher = ""
            if report.is_valid:
                try:
                    sample_cipher = hill_encrypt(sample_plain, K)["output_text"]
                except (ValueError, TypeError):
                    sample_cipher = ""
            if "hill_kpa_plain" not in st.session_state:
                st.session_state["hill_kpa_plain"] = sample_plain
            if "hill_kpa_cipher" not in st.session_state:
                st.session_state["hill_kpa_cipher"] = sample_cipher

            kp1, kp2 = st.columns(2, gap="medium")
            with kp1:
                known_plain = st.text_input(
                    "متن آشکار معلوم (A-Z)",
                    key="hill_kpa_plain",
                    help="برای بازیابی کلید n×n به دست‌کم n بلوک با طول n حرف نیاز است.",
                )
            with kp2:
                known_cipher = st.text_input(
                    "متن رمز متناظر (A-Z)",
                    key="hill_kpa_cipher",
                )
            SecondaryButton(
                "پرکردن خودکار متن رمز از کلید فعلی",
                key="hill_kpa_fill",
                on_click=fill_hill_kpa_from_current_key,
                args=(sample_plain,),
            )

            if not report.is_valid:
                st.caption("برای اجرای این آزمون، ابتدا یک کلید معتبر در بخش تنظیمات وارد کنید.")
            else:
                try:
                    recovered = recover_hill_key(known_plain, known_cipher, key_size=size)
                except (ValueError, TypeError) as exc:
                    recovered = None
                    err_text = str(exc)
                    if "lengths differ" in err_text:
                        reason = "طول متن آشکار و متن رمز پس از پاک‌سازی یکسان نیست."
                    elif "multiple of key size" in err_text:
                        reason = f"طول متن‌ها باید مضربی از اندازه کلید ({size}) باشد."
                    elif "At least" in err_text:
                        reason = f"برای کلید {size}×{size} به دست‌کم {size * size} حرف (چند بلوک) نیاز است."
                    elif "Could not recover" in err_text:
                        reason = "بلوک‌های متن آشکار مستقل خطی نیستند یا متن رمز با این کلید مطابقت ندارد."
                    else:
                        reason = "ورودی‌ها باید شامل حروف انگلیسی A-Z باشند."
                    render_note(
                        "info",
                        "کلید بازیابی نشد",
                        f"{reason} می‌توانید با دکمه «پرکردن از کلید فعلی» یک جفت متن سازگار بسازید.",
                    )

                if recovered is not None:
                    recovered_key = recovered["key"]
                    matches_current = bool(np.array_equal(recovered_key, K % 26))
                    rk1, rk2 = st.columns([1.1, 1.25], gap="large")
                    with rk1:
                        st.latex(matrix_to_latex(recovered_key, name=r"K_{\mathrm{KPA}}"))
                    with rk2:
                        q1, q2 = st.columns(2)
                        q1.metric(
                            "بلوک‌های استفاده‌شده",
                            " و ".join(str(b) for b in recovered["blocks_used"]),
                        )
                        q2.metric("بلوک‌های تأییدشده", recovered["verified_blocks"])
                        if matches_current:
                            render_note(
                                "danger",
                                "کلید اصلی با موفقیت بازیابی شد",
                                "کلید بازیابی‌شده دقیقاً با کلید فعلی یکسان است؛ این یعنی حمله KPA عملاً "
                                "امنیت Hill Cipher را از بین می‌برد.",
                            )
                        else:
                            render_note(
                                "warning",
                                "کلید بازیابی‌شده با کلید فعلی متفاوت است",
                                "متن آشکار و رمز واردشده با کلید فعلی هماهنگ نیستند، اما یک کلید سازگار با "
                                "همه بلوک‌های داده‌شده پیدا شد.",
                            )

    with tab_theory:
        with FormulaPanel(
            "مبانی ریاضی الگوریتم هیل (Hill Cipher)",
            subtitle="نگاشت حروف، شرط معکوس‌پذیری کلید و فرمول‌های رمزگذاری و رمزگشایی",
            badge="Z_26",
        ):
            st.markdown(
                "**1. نگاشت حروف:** حروف انگلیسی `A` تا `Z` به اعداد `0` تا `25` نگاشت می‌شوند."
            )
            SectionDivider()
            st.markdown(
                "**2. شرط معکوس‌پذیری کلید در $\\mathbb{Z}_{26}$:** دترمینان ماتریس کلید باید با 26 متباین باشد:"
            )
            st.latex(r"\gcd(\det(K) \bmod 26,\; 26) = 1")
            SectionDivider()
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
        state_parts = [f"بیت {idx + 1}", f"دریافتی {int(result['received'][idx])}"]
        if is_error:
            state_parts.append("دارای خطا")
        if is_corrected:
            state_parts.append("تصحیح‌شده")
        cells.append(
            f'<div class="{" ".join(classes)}" role="group" '
            f'aria-label="{escape(", ".join(state_parts))}">'
            f'<div class="ls-bit-index">#{idx + 1}</div>'
            f'<div class="ls-bit-value">{int(result["received"][idx])}</div>'
            f'<div class="ls-bit-meta">c={int(result["codeword"][idx])} e={int(result["error_vector"][idx])}</div>'
            "</div>"
        )
    st.markdown(f'<div class="ls-bitgrid" dir="ltr">{"".join(cells)}</div>', unsafe_allow_html=True)
    st.caption("خانه قرمز = بیت تغییریافته در کانال | حاشیه سبز = بیتی که الگوریتم اصلاح کرده است.")


def _render_hamming_stats(result: dict) -> None:
    """Render a compact status strip for the current Hamming decoding result."""
    status_key = result["correction_status"]
    status_label = HAMMING_STATUS_LABELS.get(status_key, status_key)
    if status_key in ("no_error", "corrected"):
        badge_tone = "success"
    elif status_key == "uncorrectable":
        badge_tone = "warning"
    else:
        badge_tone = "danger"
    badge = StatusBadge(status_label, badge_tone)
    st.markdown(
        '<div class="ls-mini-stats" dir="rtl">'
        '<div class="ls-mini-stat">'
        '<span class="ls-mini-stat-label">فاصله حداقل</span>'
        f'<span class="ls-mini-stat-value">{result["minimum_distance"]}</span>'
        "</div>"
        '<div class="ls-mini-stat">'
        '<span class="ls-mini-stat-label">وزن خطا</span>'
        f'<span class="ls-mini-stat-value">{result["error_weight"]}</span>'
        "</div>"
        '<div class="ls-mini-stat">'
        '<span class="ls-mini-stat-label">وضعیت تصحیح</span>'
        f'<span class="ls-mini-stat-value ls-mini-stat-status">{badge}</span>'
        "</div></div>",
        unsafe_allow_html=True,
    )


def render_lab_error_detection(dark_mode: bool = True) -> None:
    """Render Simulator 2 (Hamming(7,4)) with live bit selection and syndrome plot."""
    render_lab_header(
        ICON_SIGNAL,
        "SIM 02 · ERROR CORRECTION",
        "تشخیص و تصحیح خطا — Hamming(7,4)",
        "کدگذاری بلوک 4 بیتی، شبیه‌سازی خطای کانال و مکان‌یابی خطای تک‌بیتی با سندروم در میدان GF(2).",
        "کد خطی · GF(2)",
        "info",
    )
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

    tab_lab, tab_theory = st.tabs(
        ["محیط شبیه‌سازی", "مبانی و فرمول‌های ریاضی"],
        key="ham_tabs",
        default="محیط شبیه‌سازی",
    )

    with tab_lab:
        st.markdown(
            '<div class="ls-block-label">سناریوهای آماده شبیه‌سازی کانال</div>',
            unsafe_allow_html=True,
        )
        b1, b2, b3, b4 = st.columns(4, gap="small")
        with b1:
            SecondaryButton(
                "ارسال سالم",
                key="ham_preset_ok",
                on_click=apply_hamming_preset,
                args=("1011", []),
            )
        with b2:
            SecondaryButton(
                "خطای تک‌بیتی",
                key="ham_preset_1bit",
                on_click=apply_hamming_preset,
                args=("1011", [2]),
            )
        with b3:
            SecondaryButton(
                "خطای 2 بیتی",
                key="ham_preset_2bit",
                on_click=apply_hamming_preset,
                args=("1011", [2, 5]),
            )
        with b4:
            SecondaryButton(
                "خطای 3 بیتی",
                key="ham_preset_3bit",
                on_click=apply_hamming_preset,
                args=("1011", [1, 2, 3]),
            )

        SectionDivider()
        col_in, col_out = st.columns([1, 1.5], gap="large")

        with col_in:
            with InputPanel(
                "تنظیمات پیام و نویز کانال",
                subtitle="پیام 4 بیتی و بیت‌های خراب‌شده در مسیر انتقال",
                badge="ورودی کانال",
            ):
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
            with ResultPanel(
                "تحلیل زنده در GF(2)",
                subtitle="کلمه کد، بردار دریافتی، سندروم و مقایسه با ستون‌های ماتریس H",
                badge="تحلیل",
                badge_tone="accent",
            ):
                try:
                    res = run_linear_block_code(msg_bits, error_positions=active_positions)
                    _render_bit_grid(res)
                    _render_hamming_stats(res)

                    status_key = res["correction_status"]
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

                    if status_key == "no_error":
                        render_note("success", "بدون خطا", "سندروم برابر صفر است و پیام به‌درستی دریافت شد.")
                    elif status_key == "corrected" and located is not None:
                        render_note(
                            "success",
                            f"خطای تک‌بیتی در بیت {located} شناسایی و اصلاح شد",
                            f"سندروم برابر ستون {located} ماتریس H است. پیام بازیابی‌شده: <code>{recovered_text}</code>",
                        )
                    elif status_key == "undetected_error":
                        render_note(
                            "warning",
                            "خطا پنهان ماند (سندروم صفر)",
                            f"بردار خطای انتخاب‌شده خود یک کلمه کد معتبر است؛ بنابراین سندروم صفر شده و "
                            f"پیام بازیابی‌شده (<code>{recovered_text}</code>) با پیام اصلی (<code>{msg_bits}</code>) متفاوت است.",
                        )
                    elif status_key == "uncorrectable":
                        render_note(
                            "warning",
                            "خطا شناسایی شد اما قابل تصحیح نیست",
                            f"سندروم با هیچ ستونی از ماتریس H تطابق ندارد. پیام بازیابی‌شده: <code>{recovered_text}</code>",
                        )
                    else:
                        render_note(
                            "warning",
                            "محدودیت کد در خطای چندبیتی (تصحیح اشتباه)",
                            f"تعداد {active_error_count} بیت تغییر کرده است؛ کد Hamming(7,4) فقط خطای تک‌بیتی را به‌طور قطعی اصلاح می‌کند "
                            f"و الگوریتم ممکن است بیت نادرستی را تغییر دهد. "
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
        with FormulaPanel(
            "ماتریس‌های استاندارد Hamming(7,4) روی میدان GF(2)",
            subtitle="ماتریس مولد G، ماتریس بررسی توازن H و معادله سندروم",
            badge="GF(2)",
        ):
            c1, c2 = st.columns(2)
            with c1:
                st.latex(matrix_to_latex(HAMMING_7_4_G, name="G"))
            with c2:
                st.latex(matrix_to_latex(HAMMING_7_4_H, name="H"))
            SectionDivider()
            st.latex(r"c = mG \bmod 2 \qquad , \qquad G \cdot H^T \equiv \mathbf{0} \pmod 2 \qquad , \qquad s = H r^T \bmod 2")
            SectionDivider()
            d_min = compute_minimum_distance(HAMMING_7_4_G)
            st.markdown(
                f"**فاصله حداقل کد:** `d_min = {d_min}`. چون همه ستون‌های ماتریس `H` ناصفر و pairwise متمایزند، "
                "هر خطای تک‌بیتی یک سندروم یکتا تولید می‌کند و تصحیح قطعی ممکن است؛ در مقابل، برای خطای چندبیتی "
                "کد تضمینی ندارد."
            )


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


def _edge_changes_table(edge_changes: list[dict]) -> str:
    """Build an RTL HTML table for added and removed edges."""
    type_labels = {"added": "افزوده‌شده", "removed": "حذف‌شده"}
    rows = [
        (
            "<tr>"
            f'<td><span class="ls-change-tag ls-change-{item["type"]}">'
            f'{type_labels.get(item["type"], item["type"])}</span></td>'
            f'<td class="ltr">{item["source"]}</td>'
            f'<td class="ltr">{item["target"]}</td>'
            "</tr>"
        )
        for item in edge_changes
    ]
    return (
        '<div class="ls-table-wrap"><table class="ls-table">'
        "<thead><tr><th>نوع تغییر</th><th>دستگاه اول</th><th>دستگاه دوم</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def render_lab_network_analysis(dark_mode: bool = True) -> None:
    """Render Simulator 3 with preset scenarios, manual edge editing, and charts."""
    render_lab_header(
        ICON_NETWORK,
        "SIM 03 · NETWORK ANALYSIS",
        "تحلیل ناهنجاری شبکه با ماتریس‌ها",
        "مقایسه شبکه پایه و شبکه فعلی با ماتریس مجاورت، تفاضل، لاپلاسی و شاخص‌های ساختاری.",
        "نظریه گراف",
        "info",
    )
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

    tab_lab, tab_theory = st.tabs(
        ["محیط شبیه‌سازی", "مبانی و فرمول‌های ریاضی"],
        key="net_tabs",
        default="محیط شبیه‌سازی",
    )

    with tab_lab:
        with InputPanel(
            "پیکربندی شبکه فعلی (A1)",
            subtitle="روش تعیین ساختار شبکه فعلی و آستانه حساسیت تغییر درجه",
            badge="تنظیمات شبکه",
        ):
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
            with col_ctrl2:
                threshold = st.slider(
                    "آستانه هشدار تغییر درجه (|Δd|):",
                    min_value=1,
                    max_value=4,
                    key="net_threshold",
                )

            if net_mode == NET_MODE_MANUAL:
                st.markdown(
                    '<div class="ls-block-label">بارگذاری سریع ساختار از سناریوهای آماده</div>',
                    unsafe_allow_html=True,
                )
                btn1, btn2, btn3 = st.columns(3, gap="small")
                with btn1:
                    SecondaryButton(
                        "خط پایه",
                        key="net_load_baseline",
                        on_click=load_network_scenario,
                        args=("normal",),
                    )
                with btn2:
                    SecondaryButton(
                        "پویش پورت",
                        key="net_load_port_scan",
                        on_click=load_network_scenario,
                        args=("port_scan",),
                    )
                with btn3:
                    SecondaryButton(
                        "نشت داده DB",
                        key="net_load_db_exfil",
                        on_click=load_network_scenario,
                        args=("db_exfil",),
                    )

        if net_mode == NET_MODE_MANUAL:
            with InputPanel(
                "ویرایش دستی یال‌های شبکه فعلی (A1)",
                subtitle="فعال یا غیرفعال کردن اتصال میان هر جفت دستگاه",
                badge="۱۰ یال ممکن",
            ):
                pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
                edge_cols = st.columns(2)
                for idx, (i, j) in enumerate(pairs):
                    with edge_cols[idx % 2]:
                        st.checkbox(f"اتصال `{nodes[i]}` ↔ `{nodes[j]}`", key=f"net_edge_{i}_{j}")

        if net_mode == NET_MODE_PRESET:
            scenario_key = st.session_state.get("net_scenario", "normal")
            matrix_key = NET_SCENARIO_MATRIX_KEYS.get(scenario_key, "baseline")
            A_curr = scenarios[matrix_key].copy()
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
        m1.metric("نرم فروبنیوس", f"{res['frobenius_norm_delta_A']:.4f}")
        m2.metric("یال‌های تغییرکرده", res["changed_edges"])
        m3.metric("گره‌های هشدار", len(res["flagged_nodes"]))
        m4.metric("وضعیت تحلیل", "ناهنجاری" if res["has_anomaly"] else "عادی")

        m5, m6, m7, m8 = st.columns(4)
        m5.metric("شباهت Jaccard", f"{res['jaccard_similarity']:.4f}")
        m6.metric("چگالی گراف", f"{res['density_current']:.4f}")
        m7.metric("تغییر طیفی", f"{res['laplacian_spectral_shift']:.4f}")
        m8.metric(
            "مؤلفه‌های همبند",
            f"{res['connected_components_current']} / {res['connected_components_baseline']}",
        )

        g1, g2 = st.columns(2, gap="medium")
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
            with ResultPanel(
                "گزارش گره‌های دارای الگوی ارتباطی غیرمعمول",
                subtitle="گره‌هایی که تغییر درجه آن‌ها از آستانه تعیین‌شده بیشتر است",
                badge=str(len(res["flagged_nodes"])),
                badge_tone="warning",
            ):
                st.markdown(_flagged_nodes_table(res["flagged_nodes"]), unsafe_allow_html=True)

        if res["edge_changes"]:
            with ResultPanel(
                "یال‌های تغییرکرده نسبت به شبکه پایه",
                subtitle="تفاضل ساختار فعلی با ساختار خط پایه",
                badge=str(len(res["edge_changes"])),
                badge_tone="info",
            ):
                st.markdown(_edge_changes_table(res["edge_changes"]), unsafe_allow_html=True)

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
        with FormulaPanel(
            "مبانی ریاضی تحلیل گراف شبکه",
            subtitle="درجه گره، ماتریس لاپلاسی، تفاضل شبکه و شاخص‌های ساختاری",
            badge="گراف",
        ):
            st.latex(r"d_i = \sum_{j=1}^{n} A_{ij} \qquad , \qquad L = D - A")
            SectionDivider()
            st.latex(r"\Delta A = A^{(1)} - A^{(0)} \qquad , \qquad \|\Delta A\|_F = \sqrt{\sum_{i,j} (A^{(1)}_{ij} - A^{(0)}_{ij})^2}")
            SectionDivider()
            st.markdown(
                "**شاخص‌های ساختاری تکمیلی:** شباهت Jaccard مجموعه یال‌ها، چگالی گراف، تعداد مؤلفه‌های همبند "
                "و تغییر طیفی لاپلاسین (بیشترین اختلاف قدرمطلق مقادیر ویژه) برای سنجش میزان دورشدن شبکه فعلی از خط پایه."
            )
            st.latex(r"J(E_0, E_1) = \frac{|E_0 \cap E_1|}{|E_0 \cup E_1|} \qquad , \qquad \rho = \frac{2|E|}{n(n-1)}")


# ---------------------------------------------------------
# Sidebar and routing
# ---------------------------------------------------------
def main() -> None:
    """Configure the sidebar and render the selected page."""
    inject_global_css()
    ensure_state("current_page", PAGES[0])

    selected = SidebarNavigation(PAGES, key="current_page")
    dark_mode = True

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
