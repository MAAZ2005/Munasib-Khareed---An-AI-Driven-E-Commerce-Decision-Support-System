"""Storefront catalog view: hero, category pills, sort bar, and responsive product grid."""

from __future__ import annotations

from html import escape

import streamlit as st

from app.cache import (
    get_cached_categories,
    get_cached_category_meta,
    get_cached_search_products,
)
from app.components import (
    card_brand_html,
    card_pills_html,
    card_price_html,
    card_rating_html,
    card_title_html,
    product_image,
)
from app.components.product_card import IMAGE_BOX_HEIGHT, IMAGE_WIDTH
from app.errors import render_api_error
from app.state import (
    get_search_category,
    get_search_offset,
    get_search_query,
    get_search_sort,
    set_active_view,
    set_search_category,
    set_search_offset,
    set_search_query,
    set_search_sort,
    set_selected_asin,
    set_workspace_tab,
)
from app.theme import IMAGE_ATTRIBUTION
from munasib.api.schemas import ProductSummary

PAGE_SIZE = 12
TOP_CATEGORY_PILLS = 8

SORT_OPTIONS: dict[str, str] = {
    "relevance": "Relevance",
    "rating_desc": "Highest Rating",
    "reviews_desc": "Most Reviews",
    "quality_desc": "Highest Quality",
    "evidence_desc": "Strongest Evidence",
}


def _render_hero() -> None:
    """Render the compact storefront hero with real dataset stats and FYP-II chips."""
    stats_html = ""
    try:
        meta = get_cached_category_meta()
        stats_html = (
            f'<div class="mk-chip-row">'
            f'<span class="mk-chip mk-chip-good">📦 {meta.n_products:,} {escape(meta.category)} Products</span>'
            f'<span class="mk-chip mk-chip-good">💬 {meta.n_reviews:,} Stored Reviews</span>'
            f'<span class="mk-chip mk-chip-muted">📅 {meta.date_range_start.strftime("%Y")}–{meta.date_range_end.strftime("%Y")}</span>'
            f'<span class="mk-chip mk-chip-fyp2" title="Scheduled for FYP-II">FYP-II: Fuzzy Risk</span>'
            f'<span class="mk-chip mk-chip-fyp2" title="Scheduled for FYP-II">FYP-II: TOPSIS Ranking</span>'
            f'<span class="mk-chip mk-chip-fyp2" title="Scheduled for FYP-II">FYP-II: SHAP XAI</span>'
            f"</div>"
        )
    except Exception:
        stats_html = (
            '<div class="mk-chip-row">'
            '<span class="mk-chip mk-chip-fyp2">FYP-II: Fuzzy Risk</span>'
            '<span class="mk-chip mk-chip-fyp2">FYP-II: TOPSIS Ranking</span>'
            '<span class="mk-chip mk-chip-fyp2">FYP-II: SHAP XAI</span>'
            "</div>"
        )

    st.markdown(
        '<div class="mk-hero">'
        '<div class="mk-hero-title">Shop Smarter with Evidence-Backed Decisions</div>'
        '<div class="mk-hero-subtitle">'
        "Inspect real review sentiment, aspect pain points, verified-purchase depth, and "
        "stored quality indicators before you buy."
        "</div>"
        f"{stats_html}"
        "</div>",
        unsafe_allow_html=True,
    )
    if st.button("Start Evaluating Products ↓", type="primary", key="mk_hero_cta"):
        set_search_query("")
        set_search_category(None)
        set_search_offset(0)
        st.rerun()


def _render_category_pills() -> None:
    """Render 'All products' plus the 8 largest category prefixes as pills with tooltips."""
    categories = []
    try:
        categories = get_cached_categories().items[:TOP_CATEGORY_PILLS]
    except Exception:
        return

    if not categories:
        return

    current_cat = get_search_category()
    cols = st.columns(len(categories) + 1)
    with cols[0]:
        if st.button(
            "All products",
            key="mk_cat_pill_all",
            type="primary" if not current_cat else "secondary",
            use_container_width=True,
        ):
            set_search_category(None)
            set_search_offset(0)
            st.rerun()

    for idx, cat in enumerate(categories, start=1):
        with cols[idx]:
            is_active = current_cat == cat.prefix
            if st.button(
                f"{cat.label} ({cat.count:,})",
                key=f"mk_cat_pill_{idx}",
                type="primary" if is_active else "secondary",
                help=cat.prefix,
                use_container_width=True,
            ):
                set_search_category(cat.prefix)
                set_search_offset(0)
                st.rerun()


def _render_card(item: ProductSummary, analysis_mode: str | None) -> None:
    """Render one product card in the responsive storefront grid."""
    with st.container(border=True):
        with st.container(height=IMAGE_BOX_HEIGHT, horizontal_alignment="center"):
            product_image(
                item.asin,
                item.has_image,
                width=IMAGE_WIDTH,
                title=item.title,
                show_attribution=False,
            )
        st.markdown(card_brand_html(item.brand), unsafe_allow_html=True)
        st.markdown(card_title_html(item.title), unsafe_allow_html=True)
        st.markdown(card_rating_html(item.mean_rating, item.n_reviews), unsafe_allow_html=True)
        st.markdown(card_price_html(item.price), unsafe_allow_html=True)
        st.markdown(
            card_pills_html(
                item.quality,
                item.evidence_strength,
                risk_score=item.risk_score,
                analysis_mode=analysis_mode,
            ),
            unsafe_allow_html=True,
        )
        if st.button(
            "Analyze Risk",
            key=f"analyze_{item.asin}",
            type="primary",
            use_container_width=True,
        ):
            set_selected_asin(item.asin)
            set_workspace_tab("Verdict & Overview")
            set_active_view("workspace")
            st.rerun()


def render_storefront_view(analysis_mode: str | None = None) -> None:
    """Render the storefront catalog view."""
    _render_hero()
    _render_category_pills()

    query = get_search_query()
    category = get_search_category()
    current_sort = get_search_sort()
    if current_sort not in SORT_OPTIONS:
        current_sort = "relevance"

    col_filter, col_sort, col_clear = st.columns([3.5, 1.5, 1.0], vertical_alignment="center")
    with col_filter:
        parts = []
        if query:
            parts.append(f'query **"{escape(query)}"**')
        if category:
            parts.append(f"category **{escape(category)}**")
        if parts:
            st.caption("Filtering by " + " and ".join(parts) + ".")
        else:
            st.caption("Showing all products in the serving cache.")
    with col_sort:
        chosen_sort = st.selectbox(
            "Sort by",
            options=list(SORT_OPTIONS.keys()),
            index=list(SORT_OPTIONS.keys()).index(current_sort),
            format_func=lambda k: SORT_OPTIONS[k],
            key="mk_storefront_sort",
            label_visibility="collapsed",
        )
        if chosen_sort != current_sort:
            set_search_sort(chosen_sort)
            set_search_offset(0)
            st.rerun()
    with col_clear:
        if query or category:
            if st.button("Clear filters", key="mk_clear_filters", use_container_width=True):
                set_search_query("")
                set_search_category(None)
                set_search_offset(0)
                st.rerun()

    offset = get_search_offset()
    try:
        page = get_cached_search_products(
            query=query,
            limit=PAGE_SIZE,
            offset=offset,
            category=category,
            sort=chosen_sort,
        )
    except Exception as exc:
        render_api_error(exc)
        return

    if page.total == 0:
        st.info("No matching products found. Try clearing or broadening your search filters.")
        return

    shown_from = offset + 1
    shown_to = min(offset + PAGE_SIZE, page.total)
    st.caption(
        f"Displaying **{shown_from}**–**{shown_to}** of **{page.total:,}** matching products"
    )

    with st.container(key="mk_product_grid"):
        for item in page.items:
            _render_card(item, analysis_mode)

    st.caption(IMAGE_ATTRIBUTION)

    col_prev, col_pages, col_next = st.columns([1, 4, 1])
    with col_prev:
        if st.button(
            "⬅️ Previous",
            key="mk_page_prev",
            disabled=(offset == 0),
            use_container_width=True,
        ):
            set_search_offset(max(0, offset - PAGE_SIZE))
            st.rerun()
    with col_pages:
        total_pages = max(1, (page.total + PAGE_SIZE - 1) // PAGE_SIZE)
        current_page_num = (offset // PAGE_SIZE) + 1
        st.markdown(
            "<div style='text-align: center; padding-top: 8px;'>"
            f"Page <b>{current_page_num}</b> of <b>{total_pages}</b>"
            "</div>",
            unsafe_allow_html=True,
        )
    with col_next:
        if st.button(
            "Next ➡️",
            key="mk_page_next",
            disabled=(offset + PAGE_SIZE >= page.total),
            use_container_width=True,
        ):
            set_search_offset(offset + PAGE_SIZE)
            st.rerun()
