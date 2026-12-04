"""Single-page Product Workspace view: summary strip, 2-column hero, and 5 pill tabs."""

from __future__ import annotations

from html import escape
from typing import Literal

import streamlit as st

from app.cache import get_cached_product, get_cached_reviews
from app.components import (
    alternatives_table,
    card_pills_html,
    card_price_html,
    card_rating_html,
    card_title_html,
    concern_list,
    is_hybrid_analysis,
    is_stub_analysis,
    metric_card,
    placeholder_chip_html,
    product_image,
    render_aspect_bar_chart,
    render_evidence_indicator_radar,
    render_fuzzy_membership_chart,
    render_placeholder_notice,
    render_rating_distribution_chart,
    render_risk_gauge,
    render_sentiment_breakdown_chart,
    render_sentiment_over_time_chart,
    render_shap_waterfall_chart,
    render_topsis_ranking_chart,
    verdict_badge,
)
from app.components.alternatives_table import RELATION_ICONS
from app.errors import render_api_error
from app.formatting import (
    BRAND_NOT_LISTED,
    INDICATOR_COLUMNS,
    NOT_AVAILABLE,
    analysis_json,
    analysis_json_filename,
    build_indicator_rows,
    build_review_rows,
    build_summary_csv,
    format_count,
    format_date,
    format_price,
    format_rank,
    format_rating,
    format_signed,
    format_unit,
    summary_csv_filename,
)
from app.state import (
    get_or_load_analysis,
    get_workspace_tab,
    require_product,
    set_active_view,
    set_selected_asin,
    set_workspace_tab,
)
from app.theme import IMAGE_ATTRIBUTION, render_verdict_card
from munasib.api.schemas import AlternativeProduct, AnalysisResponse, ProductDetail

WORKSPACE_TABS: tuple[str, ...] = (
    "Verdict & Overview",
    "Review & Aspect Intelligence",
    "Risk, Fuzzy & TOPSIS",
    "SHAP Explanations",
    "Alternatives Comparison",
)

REVIEW_PAGE_SIZE = 15
LABEL_OPTIONS = ("all", "negative", "neutral", "positive")
VERIFIED_OPTIONS = ("all", "verified only", "unverified only")


def _quality_from_analysis(analysis: AnalysisResponse) -> float | None:
    """Extract real product_quality (0-1) from stored risk_indicators."""
    for ind in analysis.risk_indicators:
        if ind.name == "product_quality":
            return ind.value
    return None


def _render_summary_strip(
    product: ProductDetail,
    analysis: AnalysisResponse,
    *,
    is_placeholder: bool,
    analysis_mode: str | None,
) -> None:
    """Render the sticky Active Product Summary Strip."""
    quality = _quality_from_analysis(analysis)
    with st.container(key="mk_workspace_strip"):
        col_img, col_info, col_chips, col_back = st.columns(
            [0.8, 3.2, 2.2, 1.1], vertical_alignment="center"
        )
        with col_img:
            product_image(
                product.asin,
                product.has_image,
                width=64,
                title=product.title,
                show_attribution=False,
            )
        with col_info:
            st.markdown(
                f'<div style="font-weight:700;font-size:1.02rem;color:#0F172A;">'
                f"{escape(product.title or NOT_AVAILABLE)}</div>"
                f'<div style="font-size:0.84rem;color:#475569;">'
                f"{escape(product.brand or BRAND_NOT_LISTED)} · "
                f"<b>{escape(format_price(product.price, product.price_max, product.price_status))}</b>"
                f" · {escape(format_rating(product.mean_rating))} ({format_count(product.n_reviews)} reviews)"
                "</div>",
                unsafe_allow_html=True,
            )
        with col_chips:
            st.markdown(
                card_pills_html(
                    quality,
                    analysis.evidence_strength,
                    risk_score=analysis.risk_score,
                    analysis_mode=analysis_mode,
                ),
                unsafe_allow_html=True,
            )
            if analysis.verdict is not None:
                chip = f" {placeholder_chip_html()}" if is_placeholder else ""
                st.markdown(
                    f'<span style="font-size:0.82rem;font-weight:700;">'
                    f"{escape(analysis.verdict.label.value)}</span>{chip}",
                    unsafe_allow_html=True,
                )
        with col_back:
            if st.button("← Back to Catalog", key="mk_ws_back", use_container_width=True):
                set_selected_asin(None)
                set_active_view("storefront")
                st.rerun()


def _render_workspace_hero(
    analysis: AnalysisResponse,
    *,
    is_placeholder: bool,
) -> None:
    """Render the balanced 2-column above-the-fold hero (verdict+gauge | real risk_factors)."""
    col_left, col_right = st.columns([1.1, 1.0], gap="large")
    with col_left:
        with st.container(border=True):
            if is_placeholder:
                st.markdown(
                    f"**Decision Summary** {placeholder_chip_html()}",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown("**Decision Summary**")

            verdict_badge(analysis.verdict.label if analysis.verdict is not None else None)
            col_g, col_e = st.columns([1.4, 1.0], vertical_alignment="center")
            with col_g:
                if is_placeholder:
                    st.markdown(
                        f'<div style="margin-bottom:4px;">{placeholder_chip_html("PLACEHOLDER RISK SCORE")}</div>',
                        unsafe_allow_html=True,
                    )
                render_risk_gauge(analysis.risk_score)
            with col_e:
                metric_card(
                    "Evidence strength (real)",
                    format_unit(analysis.evidence_strength),
                    help="Weighted composite of stored evidence indicators (0-1).",
                )
                metric_card(
                    "Risk score" + (" (placeholder)" if is_placeholder else ""),
                    format_unit(analysis.risk_score, 1),
                    help="Consumer risk on 0-100 scale; higher is riskier.",
                )

    with col_right:
        with st.container(border=True):
            st.markdown("**Key Concerns (Real Stored Risk Factors)**")
            st.caption("Computed from `product_risk_indicators.risk_factors` (Prompt 15).")
            if analysis.risk_factors:
                concern_list(analysis.risk_factors[:3])
            else:
                st.info("No triggered rule-based risk factors were recorded for this product.")


def _render_tab_overview(
    product: ProductDetail,
    analysis: AnalysisResponse,
    *,
    is_placeholder: bool,
) -> None:
    """Tab 1: Verdict & Overview."""
    verdict = analysis.verdict
    if verdict is not None:
        if is_placeholder:
            st.markdown(
                f"#### Verdict Summary {placeholder_chip_html()}",
                unsafe_allow_html=True,
            )
        render_verdict_card(
            verdict.label,
            risk_score=verdict.risk_score,
            evidence_strength=verdict.evidence_strength,
            rationale=verdict.rationale,
        )

    col_specs, col_prov = st.columns([1.4, 1.0], gap="large")
    with col_specs:
        st.markdown("#### Product Profile")
        st.markdown(f"**Brand:** {escape(product.brand or BRAND_NOT_LISTED)}")
        st.markdown(
            f"**Category:** {escape(product.category_path or NOT_AVAILABLE)}"
        )
        st.markdown(
            f"**Sales rank:** "
            f"{escape(format_rank(product.rank_missing, product.rank_value, product.rank_category))}"
        )
        st.markdown("**About this item**")
        if product.features:
            st.markdown("\n".join(f"- {escape(feature)}" for feature in product.features))
        else:
            st.info("No feature bullets were published for this product.")

        with st.expander("Full product description"):
            st.write(product.description or "No description was published for this product.")

    with col_prov:
        st.markdown("#### Data Basis & Export")
        basis = analysis.data_basis
        st.markdown(
            f"- **Category:** `{basis.category}`\n"
            f"- **Reviews in subset:** {format_count(basis.n_reviews)}\n"
            f"- **Review date range:** {format_date(basis.date_range_start)} to "
            f"{format_date(basis.date_range_end)}\n"
            f"- **Reference date:** {format_date(basis.reference_date)}\n"
            f"- **Pipeline version:** `{analysis.pipeline_version}`"
        )
        if analysis.warnings:
            with st.expander("Warnings reported with this analysis"):
                for warning in analysis.warnings:
                    st.markdown(f"- {escape(warning)}")

        st.download_button(
            "⬇️ Full analysis (JSON)",
            data=analysis_json(analysis),
            file_name=analysis_json_filename(analysis.asin),
            mime="application/json",
            use_container_width=True,
            key="mk_dl_json",
        )
        st.download_button(
            "⬇️ Flat summary (CSV)",
            data=build_summary_csv(analysis),
            file_name=summary_csv_filename(analysis.asin),
            mime="text/csv",
            use_container_width=True,
            key="mk_dl_csv",
        )
    st.caption(IMAGE_ATTRIBUTION)


def _render_tab_reviews(asin: str, analysis: AnalysisResponse) -> None:
    """Tab 2: Review & Aspect Intelligence."""
    st.caption("Computed from stored data (sentiment predictions, aspects, reviews).")
    review_analysis = analysis.review_analysis
    sentiment_source: Literal["weak", "predicted"] = (
        "predicted" if is_hybrid_analysis(analysis) else "weak"
    )
    col_rating, col_sentiment = st.columns(2)
    with col_rating:
        render_rating_distribution_chart(review_analysis.rating_distribution)
    with col_sentiment:
        render_sentiment_breakdown_chart(review_analysis.sentiment, source=sentiment_source)

    render_sentiment_over_time_chart(review_analysis.temporal_trend)
    render_aspect_bar_chart(review_analysis.aspects)

    col_verified, col_helpful = st.columns(2)
    with col_verified:
        ind = analysis.evidence.verified_purchase
        metric_card("Verified-purchase share", format_unit(ind.value), help=ind.description)
    with col_helpful:
        ind = analysis.evidence.helpfulness
        metric_card("Helpfulness ratio", format_unit(ind.value), help=ind.description)

    st.divider()
    st.subheader("Review sample")
    col_l, col_v = st.columns(2)
    label_choice = col_l.selectbox(
        "Sentiment label (weak, from stars)", LABEL_OPTIONS, key="ws_rev_label"
    )
    verified_choice = col_v.selectbox(
        "Verified purchase", VERIFIED_OPTIONS, key="ws_rev_verified"
    )
    sig = (asin, label_choice, verified_choice)
    if st.session_state.get("ws_rev_sig") != sig:
        st.session_state["ws_rev_sig"] = sig
        st.session_state["ws_rev_offset"] = 0

    offset = int(st.session_state.get("ws_rev_offset", 0))
    label = None if label_choice == "all" else label_choice
    verified = None if verified_choice == "all" else verified_choice == "verified only"
    try:
        reviews = get_cached_reviews(
            asin=asin,
            limit=REVIEW_PAGE_SIZE,
            offset=offset,
            label=label,
            verified=verified,
        )
    except Exception as exc:
        render_api_error(exc)
        return

    st.caption(f"**{reviews.total:,}** reviews match the current filters.")
    if reviews.total == 0:
        st.info("No reviews match the current filters.")
        return

    st.dataframe(build_review_rows(reviews.items), use_container_width=True, hide_index=True)

    col_p, col_mid, col_n = st.columns([1, 4, 1])
    with col_p:
        if st.button("⬅️ Newer", key="ws_rev_prev", disabled=(offset == 0), use_container_width=True):
            st.session_state["ws_rev_offset"] = max(0, offset - REVIEW_PAGE_SIZE)
            st.rerun()
    with col_mid:
        total_pages = max(1, (reviews.total + REVIEW_PAGE_SIZE - 1) // REVIEW_PAGE_SIZE)
        st.markdown(
            f"<div style='text-align:center;padding-top:8px;'>Page <b>{offset // REVIEW_PAGE_SIZE + 1}</b> of <b>{total_pages}</b></div>",
            unsafe_allow_html=True,
        )
    with col_n:
        if st.button(
            "Older ➡️",
            key="ws_rev_next",
            disabled=(offset + REVIEW_PAGE_SIZE >= reviews.total),
            use_container_width=True,
        ):
            st.session_state["ws_rev_offset"] = offset + REVIEW_PAGE_SIZE
            st.rerun()


def _render_tab_risk_and_evidence(
    analysis: AnalysisResponse, *, is_placeholder: bool
) -> None:
    """Tab 3: Risk, Fuzzy & TOPSIS."""
    st.subheader("Evidence and risk indicators")
    st.caption("Computed from stored data")
    st.dataframe(
        build_indicator_rows(analysis.evidence, analysis.risk_indicators),
        column_order=list(INDICATOR_COLUMNS),
        use_container_width=True,
        hide_index=True,
    )
    render_evidence_indicator_radar(analysis.evidence, analysis.risk_indicators)

    st.divider()
    decision = analysis.decision
    if is_placeholder:
        st.markdown(
            f"#### Fuzzy Logic & TOPSIS Ranking {placeholder_chip_html()}",
            unsafe_allow_html=True,
        )
    render_fuzzy_membership_chart(decision.fuzzy if decision is not None else None)
    render_topsis_ranking_chart(decision.topsis if decision is not None else None)


def _render_tab_shap(analysis: AnalysisResponse, *, is_placeholder: bool) -> None:
    """Tab 4: SHAP Explanations."""
    if is_placeholder:
        st.markdown(
            f"#### Surrogate SHAP Explanation {placeholder_chip_html()}",
            unsafe_allow_html=True,
        )
    explanation = analysis.explanation
    if explanation is not None:
        fidelity = explanation.surrogate_fidelity
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Surrogate R²", f"{fidelity.r2:.3f}")
        with c2:
            metric_card("Surrogate MAE", f"{fidelity.mae:.2f}")
        with c3:
            metric_card(
                "Meets configured minimum",
                "yes" if fidelity.meets_minimum else "no",
            )
    render_shap_waterfall_chart(explanation)


def _render_alt_card(
    alternative: AlternativeProduct, *, is_placeholder: bool
) -> None:
    """Render one alternative card in Tab 5."""
    summary = alternative.summary
    relation = alternative.relation.value
    icon = RELATION_ICONS.get(relation, "ℹ️")
    with st.container(border=True):
        with st.container(height=160, horizontal_alignment="center"):
            product_image(
                summary.asin,
                summary.has_image,
                width=120,
                title=summary.title,
                show_attribution=False,
            )
        st.markdown(card_title_html(summary.title), unsafe_allow_html=True)
        st.markdown(card_rating_html(summary.mean_rating, summary.n_reviews), unsafe_allow_html=True)
        st.markdown(card_price_html(summary.price), unsafe_allow_html=True)
        st.markdown(
            card_pills_html(summary.quality, summary.evidence_strength),
            unsafe_allow_html=True,
        )
        if is_placeholder:
            st.markdown(
                f'<div class="mk-review-count">'
                f"Δ Evidence: <b>{escape(format_signed(alternative.deltas.evidence_strength_delta))}</b> · "
                f"Δ Rating: <b>{escape(format_signed(alternative.deltas.mean_rating_delta))}</b> "
                f"{placeholder_chip_html('RISK PLACEHOLDER')}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="mk-review-count">{escape(icon)} {escape(relation)} · '
                f"Risk {alternative.risk_score:.1f} / 100 "
                f"(Δ {escape(format_signed(alternative.deltas.risk_score_delta))})</div>",
                unsafe_allow_html=True,
            )
        if st.button(
            "Switch to this product",
            key=f"ws_switch_{summary.asin}",
            type="primary",
            use_container_width=True,
        ):
            set_selected_asin(summary.asin)
            set_workspace_tab("Verdict & Overview")
            st.rerun()


def _render_tab_alternatives(
    analysis: AnalysisResponse, *, is_placeholder: bool
) -> None:
    """Tab 5: Alternatives Comparison."""
    alternatives = analysis.alternatives
    st.markdown("#### Related Products Comparison")
    st.caption(
        f"**{format_count(alternatives.usable)}** of "
        f"**{format_count(alternatives.total_related)}** related products are usable in this subset."
    )
    if is_placeholder:
        st.markdown(
            f'<div class="mk-slim-notice">{placeholder_chip_html()}'
            "<span>Risk scores and verdicts on alternatives are placeholders. "
            "Compare real Evidence and Rating differences below until the risk engine lands.</span>"
            "</div>",
            unsafe_allow_html=True,
        )

    if not alternatives.items:
        reason = alternatives.empty_reason or "no usable related products in subset"
        st.info(f"No usable alternatives for this product: {reason}.")
        return

    with st.container(key="mk_product_grid"):
        for alt in alternatives.items:
            _render_alt_card(alt, is_placeholder=is_placeholder)

    st.caption(IMAGE_ATTRIBUTION)
    if not is_placeholder:
        st.divider()
        alternatives_table(alternatives)


def render_workspace_view(analysis_mode: str | None = None) -> None:
    """Render the single-page Product Workspace view."""
    asin = require_product()

    try:
        product = get_cached_product(asin)
        analysis = get_or_load_analysis(asin)
    except Exception as exc:
        render_api_error(exc)
        return

    is_placeholder = is_stub_analysis(analysis) or is_hybrid_analysis(analysis)
    if analysis_mode == "real" and not is_placeholder:
        is_placeholder = False

    _render_summary_strip(
        product,
        analysis,
        is_placeholder=is_placeholder,
        analysis_mode=analysis_mode,
    )
    if is_placeholder:
        render_placeholder_notice(analysis)

    _render_workspace_hero(analysis, is_placeholder=is_placeholder)

    st.divider()
    current_tab = get_workspace_tab()
    if current_tab not in WORKSPACE_TABS:
        current_tab = WORKSPACE_TABS[0]

    tab_cols = st.columns(len(WORKSPACE_TABS))
    for idx, tab_name in enumerate(WORKSPACE_TABS):
        with tab_cols[idx]:
            if st.button(
                tab_name,
                key=f"mk_ws_tab_{idx}",
                type="primary" if current_tab == tab_name else "secondary",
                use_container_width=True,
            ):
                set_workspace_tab(tab_name)
                st.rerun()

    if current_tab == "Verdict & Overview":
        _render_tab_overview(product, analysis, is_placeholder=is_placeholder)
    elif current_tab == "Review & Aspect Intelligence":
        _render_tab_reviews(asin, analysis)
    elif current_tab == "Risk, Fuzzy & TOPSIS":
        _render_tab_risk_and_evidence(analysis, is_placeholder=is_placeholder)
    elif current_tab == "SHAP Explanations":
        _render_tab_shap(analysis, is_placeholder=is_placeholder)
    elif current_tab == "Alternatives Comparison":
        _render_tab_alternatives(analysis, is_placeholder=is_placeholder)
