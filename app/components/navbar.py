"""Sticky light-theme navigation bar shared by all views."""

from __future__ import annotations

from html import escape

import streamlit as st

from app.branding import APP_NAME, APP_TAGLINE, load_logo_bytes
from app.cache import get_cached_categories, get_cached_health
from app.state import (
    get_active_view,
    get_search_category,
    get_search_query,
    get_selected_asin,
    set_active_view,
    set_search_category,
    set_search_offset,
    set_search_query,
    set_selected_asin,
    set_workspace_tab,
)

HEADER_KEY = "mk_header"
SEARCH_FORM_KEY = "mk_navbar_search_form"
SEARCH_INPUT_KEY = "mk_navbar_search_query"
SEARCH_CATEGORY_KEY = "mk_navbar_search_category"
LOGO_WIDTH = 136


def _render_brand() -> None:
    """Render the local logo on light background (fallback to text) + tagline."""
    data = load_logo_bytes()
    if data is not None:
        st.image(data, width=LOGO_WIDTH, alt=APP_NAME)
        st.markdown(
            f'<div class="mk-tagline">{escape(APP_TAGLINE)}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="mk-wordmark">{escape(APP_NAME)}</div>'
            f'<div class="mk-tagline">{escape(APP_TAGLINE)}</div>',
            unsafe_allow_html=True,
        )
    if st.button("🏠 Storefront", key="mk_nav_brand_reset", help="Return to Catalog"):
        set_selected_asin(None)
        set_active_view("storefront")
        st.rerun()


def _render_search_bar() -> None:
    """Render search input, category prefix dropdown, and emerald Search button."""
    cat_options: list[str] = [""]
    cat_labels: dict[str, str] = {"": "All categories"}
    try:
        cat_resp = get_cached_categories()
        for item in cat_resp.items:
            cat_options.append(item.prefix)
            cat_labels[item.prefix] = f"{item.label} ({item.count:,})"
    except Exception:
        pass

    current_cat = get_search_category() or ""
    if current_cat and current_cat not in cat_labels:
        cat_options.append(current_cat)
        cat_labels[current_cat] = current_cat.split(" > ")[-1]

    with st.form(SEARCH_FORM_KEY, border=False):
        col_q, col_cat, col_btn = st.columns([2.2, 1.8, 0.9], vertical_alignment="center")
        with col_q:
            query = st.text_input(
                "Search products",
                value=get_search_query(),
                key=SEARCH_INPUT_KEY,
                placeholder="Search products by title or brand…",
                label_visibility="collapsed",
            )
        with col_cat:
            selected_cat = st.selectbox(
                "Category",
                options=cat_options,
                index=cat_options.index(current_cat) if current_cat in cat_options else 0,
                format_func=lambda p: cat_labels.get(p, p),
                key=SEARCH_CATEGORY_KEY,
                label_visibility="collapsed",
            )
        with col_btn:
            submitted = st.form_submit_button("Search", type="primary", use_container_width=True)

    if submitted:
        set_search_query(query)
        set_search_category(selected_cat or None)
        set_search_offset(0)
        set_active_view("storefront")
        st.rerun()


def _render_nav_links() -> str | None:
    """Render navigation buttons and DB status pill. Returns analysis_mode if online."""
    active_view = get_active_view()
    selected_asin = get_selected_asin()

    analysis_mode: str | None = None
    status_html = '<span class="mk-status-offline">● API Offline</span>'
    try:
        health = get_cached_health()
        analysis_mode = health.analysis_mode
        if health.database == "reachable":
            status_html = (
                f'<span class="mk-status-online">● DB Ready v{escape(health.version)}</span>'
            )
        else:
            status_html = (
                f'<span class="mk-status-offline">● DB Unavailable v{escape(health.version)}</span>'
            )
    except Exception:
        pass

    col_cat, col_dash, col_alt, col_about, col_status = st.columns(
        [1, 1.35, 1.45, 1.05, 1.15], vertical_alignment="center"
    )
    with col_cat:
        if st.button(
            "Catalog",
            key="mk_nav_catalog",
            type="primary" if active_view == "storefront" else "secondary",
            use_container_width=True,
        ):
            set_active_view("storefront")
            st.rerun()
    with col_dash:
        if st.button(
            "Decision Dashboard",
            key="mk_nav_workspace",
            type="primary" if active_view == "workspace" else "secondary",
            disabled=not selected_asin,
            use_container_width=True,
        ):
            set_workspace_tab("Verdict & Overview")
            set_active_view("workspace")
            st.rerun()
    with col_alt:
        if st.button(
            "Compare Alternatives",
            key="mk_nav_alternatives",
            disabled=not selected_asin,
            use_container_width=True,
        ):
            set_workspace_tab("Alternatives Comparison")
            set_active_view("workspace")
            st.rerun()
    with col_about:
        if st.button(
            "About Project",
            key="mk_nav_about",
            type="primary" if active_view == "about" else "secondary",
            use_container_width=True,
        ):
            set_active_view("about")
            st.rerun()
    with col_status:
        st.markdown(status_html, unsafe_allow_html=True)

    return analysis_mode


def render_navbar() -> str | None:
    """Render the sticky light header across all views and return analysis_mode."""
    with st.container(key=HEADER_KEY):
        col_brand, col_search, col_links = st.columns(
            [1.4, 2.8, 3.2], vertical_alignment="center"
        )
        with col_brand:
            _render_brand()
        with col_search:
            _render_search_bar()
        with col_links:
            analysis_mode = _render_nav_links()
    return analysis_mode
