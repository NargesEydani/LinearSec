"""Reusable UI components for the LinearSec dark cybersecurity design system.

The visual styling lives in ``styles/style.css``; this module only produces
consistent, accessible markup and thin Streamlit wrappers so each simulator
shares the same building blocks.
"""

from __future__ import annotations

from contextlib import contextmanager
from html import escape
from typing import Iterable, Sequence

import numpy as np
import streamlit as st

_VALID_TONES = {"info", "success", "warning", "danger", "neutral", "accent"}

_ALERT_ICONS = {
    "info": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8h.01"/></svg>'
    ),
    "success": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="9"/><path d="m8.5 12.5 2.4 2.4 4.6-5.3"/></svg>'
    ),
    "warning": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M10.3 4.3 2.6 17.5A1.8 1.8 0 0 0 4.2 20h15.6a1.8 1.8 0 0 0 1.6-2.5L13.7 4.3a2 2 0 0 0-3.4 0Z"/>'
        '<path d="M12 9v4.5"/><path d="M12 16.8h.01"/></svg>'
    ),
    "danger": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="9"/><path d="m9 9 6 6"/><path d="m15 9-6 6"/></svg>'
    ),
}

_SIDEBAR_BRAND = (
    '<div class="ls-brand">'
    '<div class="ls-brand-mark" aria-hidden="true">λ</div>'
    '<div class="ls-brand-text">'
    '<div class="ls-brand-name">LinearSec</div>'
    '<div class="ls-brand-sub">جبر خطی × امنیت اطلاعات</div>'
    "</div></div>"
)


def _tone(tone: str) -> str:
    """Normalize a semantic tone name."""
    return tone if tone in _VALID_TONES else "info"


def StatusBadge(label: str, tone: str = "info", icon: str | None = None) -> str:
    """Return accessible inline status badge markup (icon + text, not color-only)."""
    tone = _tone(tone)
    icon_html = f'<span class="ls-badge-icon" aria-hidden="true">{icon}</span>' if icon else ""
    return (
        f'<span class="ls-badge ls-badge--{tone}">'
        f"{icon_html}<span>{escape(str(label))}</span></span>"
    )


def PageHeader(
    icon: str,
    kicker: str,
    title: str,
    subtitle: str | None = None,
    badge: str | None = None,
    badge_tone: str = "info",
) -> None:
    """Render the shared page header for every simulator page."""
    subtitle_html = (
        f'<p class="ls-page-subtitle">{escape(subtitle)}</p>' if subtitle else ""
    )
    badge_html = (
        f'<div class="ls-page-badge">{StatusBadge(badge, badge_tone)}</div>'
        if badge
        else ""
    )
    st.markdown(
        '<header class="ls-page-head">'
        f'<div class="ls-page-icon" aria-hidden="true">{icon}</div>'
        '<div class="ls-page-head-text">'
        f'<div class="ls-page-kicker">{escape(kicker)}</div>'
        f'<h1 class="ls-page-title">{escape(title)}</h1>'
        f"{subtitle_html}"
        "</div>"
        f"{badge_html}"
        "</header>",
        unsafe_allow_html=True,
    )


def SectionHeading(
    eyebrow: str, title: str, description: str | None = None
) -> None:
    """Render a section heading with a small Latin eyebrow."""
    desc_html = (
        f'<p class="ls-section-desc">{escape(description)}</p>' if description else ""
    )
    st.markdown(
        '<div class="ls-section-head">'
        f'<span class="ls-eyebrow">{escape(eyebrow)}</span>'
        f"<h2>{escape(title)}</h2>"
        f"{desc_html}"
        "</div>",
        unsafe_allow_html=True,
    )


def SectionDivider(label: str | None = None) -> None:
    """Render a slim semantic divider, optionally with a centered label."""
    label_html = (
        f'<span class="ls-divider-label">{escape(label)}</span>' if label else ""
    )
    cls = "ls-divider ls-divider--labeled" if label else "ls-divider"
    st.markdown(
        f'<div class="{cls}" role="separator">{label_html}</div>',
        unsafe_allow_html=True,
    )


def DashboardCard(
    title: str,
    body_html: str,
    *,
    icon: str | None = None,
    tag: str | None = None,
    tone: str = "neutral",
    footer_html: str = "",
    class_name: str = "",
) -> str:
    """Return markup for a self-contained dashboard card.

    Used for static content cards (workflow steps, summaries) while cards that
    host live Streamlit widgets use ``st.container(border=True)``, which shares
    the same card surface styling in the stylesheet.
    """
    tone = _tone(tone)
    tag_html = f'<span class="ls-card-tag">{escape(tag)}</span>' if tag else ""
    icon_html = f'<div class="ls-card-icon" aria-hidden="true">{icon}</div>' if icon else ""
    head_html = (
        f'<div class="ls-card-head">{icon_html}{tag_html}</div>'
        if (icon or tag)
        else ""
    )
    footer = f'<div class="ls-card-footer">{footer_html}</div>' if footer_html else ""
    extra_class = f" {class_name}" if class_name else ""
    return (
        f'<article class="ls-card ls-card--{tone}{extra_class}" dir="rtl">'
        f"{head_html}"
        f'<h3 class="ls-card-title">{escape(title)}</h3>'
        f'<div class="ls-card-body">{body_html}</div>'
        f"{footer}"
        "</article>"
    )


def InformationCard(
    title: str,
    body_html: str,
    *,
    tag: str | None = None,
    icon: str | None = None,
    tone: str = "info",
) -> str:
    """Return markup for a compact informational card (e.g. honesty notes)."""
    tone = _tone(tone)
    tag_html = f'<span class="ls-info-tag">{escape(tag)}</span>' if tag else ""
    icon_html = f'<div class="ls-info-icon" aria-hidden="true">{icon}</div>' if icon else ""
    heading = (
        f'<div class="ls-info-head">{icon_html}{tag_html}</div>'
        if (icon or tag)
        else ""
    )
    return (
        f'<div class="ls-info-card ls-info-card--{tone}">'
        f"{heading}"
        f'<h4 class="ls-info-title">{escape(title)}</h4>'
        f'<div class="ls-info-body">{body_html}</div>'
        "</div>"
    )


def AlertPanel(kind: str, title: str, body_html: str, icon: str | None = None) -> None:
    """Render a semantic alert panel with icon, title, and body text."""
    tone = _tone(kind)
    if tone in {"neutral", "accent"}:
        tone = "info"
    role = "alert" if tone in {"danger", "warning"} else "status"
    icon_html = icon or _ALERT_ICONS.get(tone, _ALERT_ICONS["info"])
    st.markdown(
        f'<div class="ls-alert ls-alert--{tone}" role="{role}">'
        f'<div class="ls-alert-icon" aria-hidden="true">{icon_html}</div>'
        '<div class="ls-alert-content">'
        f'<div class="ls-alert-title">{escape(title)}</div>'
        f'<div class="ls-alert-body">{body_html}</div>'
        "</div></div>",
        unsafe_allow_html=True,
    )


def PrimaryButton(
    label: str,
    key: str,
    *,
    on_click=None,
    args: Sequence = (),
    width: str = "stretch",
    help: str | None = None,
    disabled: bool = False,
) -> bool:
    """Render a primary action button using the shared design system."""
    return st.button(
        label,
        key=key,
        type="primary",
        width=width,
        on_click=on_click,
        args=tuple(args),
        help=help,
        disabled=disabled,
    )


def SecondaryButton(
    label: str,
    key: str,
    *,
    on_click=None,
    args: Sequence = (),
    width: str = "stretch",
    help: str | None = None,
    disabled: bool = False,
) -> bool:
    """Render a secondary action button using the shared design system."""
    return st.button(
        label,
        key=key,
        type="secondary",
        width=width,
        on_click=on_click,
        args=tuple(args),
        help=help,
        disabled=disabled,
    )


@contextmanager
def _panel(
    kind: str,
    kicker: str,
    title: str,
    subtitle: str | None,
    badge: str | None,
    badge_tone: str,
):
    """Shared bordered panel with a compact header."""
    with st.container(border=True):
        subtitle_html = (
            f'<p class="ls-panel-subtitle">{escape(subtitle)}</p>' if subtitle else ""
        )
        badge_html = (
            f'<div class="ls-panel-badge">{StatusBadge(badge, badge_tone)}</div>'
            if badge
            else ""
        )
        st.markdown(
            f'<div class="ls-panel-head ls-panel-head--{kind}">'
            '<div class="ls-panel-head-text">'
            f'<span class="ls-panel-kicker">{escape(kicker)}</span>'
            f'<h3 class="ls-panel-title">{escape(title)}</h3>'
            f"{subtitle_html}"
            "</div>"
            f"{badge_html}"
            "</div>",
            unsafe_allow_html=True,
        )
        yield


@contextmanager
def InputPanel(
    title: str,
    subtitle: str | None = None,
    badge: str | None = None,
    badge_tone: str = "info",
):
    """Bordered input/settings panel with consistent header and spacing."""
    with _panel("input", "ورودی", title, subtitle, badge, badge_tone):
        yield


@contextmanager
def ResultPanel(
    title: str,
    subtitle: str | None = None,
    badge: str | None = None,
    badge_tone: str = "info",
):
    """Bordered result/analysis panel with consistent header and spacing."""
    with _panel("result", "نتیجه", title, subtitle, badge, badge_tone):
        yield


@contextmanager
def FormulaPanel(
    title: str,
    subtitle: str | None = None,
    badge: str | None = None,
    badge_tone: str = "info",
):
    """Bordered panel for mathematical foundations and formulas."""
    with _panel("formula", "مبانی ریاضی", title, subtitle, badge, badge_tone):
        yield


def MatrixGrid(
    title: str,
    matrix,
    *,
    row_labels: Sequence[str] | None = None,
    col_labels: Sequence[str] | None = None,
    highlight: Iterable[tuple[int, int]] | None = None,
    tone: str = "accent",
) -> str:
    """Return accessible HTML markup for a compact numeric matrix preview."""
    arr = np.asarray(matrix)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)
    highlight_set = set(highlight or [])
    tone = _tone(tone)

    def _fmt(value) -> str:
        if isinstance(value, (float, np.floating)):
            return f"{float(value):g}"
        return str(int(value))

    header_cells = ""
    if col_labels:
        header_cells = "".join(
            f'<th scope="col">{escape(str(label))}</th>' for label in col_labels
        )
        if row_labels:
            header_cells = '<th scope="col"></th>' + header_cells
        header_row = f"<thead><tr>{header_cells}</tr></thead>"
    else:
        header_row = ""

    body_rows = []
    for r, row in enumerate(arr):
        cells = []
        if row_labels and r < len(row_labels):
            cells.append(f'<th scope="row">{escape(str(row_labels[r]))}</th>')
        for c, value in enumerate(row):
            cls = " is-highlight" if (r, c) in highlight_set else ""
            cells.append(f'<td class="{cls.strip()}">{escape(_fmt(value))}</td>')
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    return (
        f'<div class="ls-matrix-panel ls-matrix-panel--{tone}">'
        f'<div class="ls-matrix-title">{escape(title)}</div>'
        '<div class="ls-matrix-scroll">'
        f'<table class="ls-matrix">{header_row}<tbody>{"".join(body_rows)}</tbody></table>'
        "</div></div>"
    )


def SidebarNavigation(
    pages: Sequence[str],
    *,
    key: str = "current_page",
    tip: str | None = None,
) -> str:
    """Render the branded sidebar navigation and system status footer."""
    tip_text = tip or (
        "از مثال‌های آماده هر بخش شروع کنید و فرمول‌ها را در تب "
        "«مبانی و فرمول‌های ریاضی» ببینید."
    )
    with st.sidebar:
        st.markdown(_SIDEBAR_BRAND, unsafe_allow_html=True)
        st.markdown(
            '<div class="ls-nav-label">فضای کاری</div>', unsafe_allow_html=True
        )
        selected = st.radio(
            "مسیر حرکت:",
            pages,
            key=key,
            label_visibility="collapsed",
        )
        with st.container(key="sidebar_footer"):
            st.markdown(
                '<div class="ls-side-rule" role="presentation"></div>'
                '<div class="ls-sidebar-tip">'
                '<div class="ls-sidebar-tip-title">راهنمای سریع</div>'
                f"<p>{escape(tip_text)}</p>"
                "</div>"
                '<div class="ls-sidebar-status" role="status">'
                '<span class="ls-status-dot" aria-hidden="true"></span>'
                '<div class="ls-sidebar-status-text">'
                "<strong>سیستم آماده</strong>"
                "<span>۳ شبیه‌ساز فعال · محیط آموزشی</span>"
                "</div>"
                '<span class="ls-sidebar-version" dir="ltr">v1.0</span>'
                "</div>",
                unsafe_allow_html=True,
            )
    return selected
