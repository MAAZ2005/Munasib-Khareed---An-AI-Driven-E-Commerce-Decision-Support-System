"""Theming and verdict styling for the Munasib Khareed Streamlit frontend.

Applies offline-safe CSS (system typography, accessible borders, card containers)
and defines colorblind-safe styling for the locked three verdict labels:
- CONSIDER
- CONSIDER WITH CAUTION
- CONSUMER RISK

Rules:
    - Must work 100% offline (no external CDNs, fonts, or tracking scripts).
    - Color is never the sole signal: every verdict presentation couples an
      accessible color with an icon and unambiguous text token.
"""

from __future__ import annotations

import streamlit as st

from app.branding import logo_path
from munasib.api.schemas import VerdictLabel
from munasib.core.constants import IMAGE_ATTRIBUTION

__all__ = [
    "ACCENT_COLOR",
    "CHART_PALETTE",
    "CUSTOM_CSS",
    "DATASET_CITATION",
    "FONT_FAMILY",
    "FOOTER_CREDIT",
    "HEADER_BACKGROUND",
    "HEADER_TEXT",
    "IMAGE_ATTRIBUTION",
    "VERDICT_CONFIGS",
    "apply_theme",
    "get_verdict_style",
    "render_verdict_badge",
    "render_verdict_card",
]

#: Attribution shown as a caption wherever a cached product image is displayed.
#:
#: Re-exported from :mod:`munasib.core.constants` (the single definition) so the
#: dashboard never retypes the string and cannot drift from ``docs/images.md``.
#: The images belong to Amazon and the individual sellers and are shown only for
#: the academic demo, from the local cache, offline.
IMAGE_ATTRIBUTION = IMAGE_ATTRIBUTION

#: Marketplace header band: a dark navy background with light text. Kept here (not
#: in a page) so every page shares one definition of the app chrome.
HEADER_BACKGROUND = "#0f172a"
HEADER_TEXT = "#f8fafc"

#: The single accent color used for primary actions (the header search submit and
#: any primary button). Documented rule: the accent is deliberately *outside* every
#: verdict and risk color, so an action can never be mistaken for a verdict.
#:
#: The verdict palette is green/amber/red (:data:`VERDICT_CONFIGS`) and the risk
#: bands plus chart hues are the Okabe-Ito palette (:data:`CHART_PALETTE`); the
#: accent is indigo (``#4338ca``), which collides with none of them. It is mirrored
#: by ``primaryColor`` in ``.streamlit/config.toml`` so native buttons match.
ACCENT_COLOR = "#4338ca"

#: Dataset citation shown in the footer (repeated on the About page from config).
DATASET_CITATION = (
    'Dataset: Ni, Li & McAuley, "Justifying recommendations using '
    'distantly-labeled reviews and fine-grained aspects", EMNLP 2019 '
    "(UCSD Amazon Review Data 2018)."
)

#: Footer credit line shown on every page.
FOOTER_CREDIT = "Final Year Project, FAST NU Karachi"

#: Colorblind-safe styling dictionary for each valid verdict label.
VERDICT_CONFIGS: dict[str, dict[str, str]] = {
    VerdictLabel.CONSIDER.value: {
        "icon": "✅",
        "text": "CONSIDER",
        "color": "#14532d",
        "background": "#dcfce7",
        "border": "#22c55e",
        "description": "Low assessed risk backed by sufficient review evidence.",
    },
    VerdictLabel.CONSIDER_WITH_CAUTION.value: {
        "icon": "⚠️",
        "text": "CONSIDER WITH CAUTION",
        "color": "#78350f",
        "background": "#fef3c7",
        "border": "#f59e0b",
        "description": "Moderate risk or limited evidence base; review flagged concerns.",
    },
    VerdictLabel.CONSUMER_RISK.value: {
        "icon": "🛑",
        "text": "CONSUMER RISK",
        "color": "#7f1d1d",
        "background": "#fee2e2",
        "border": "#ef4444",
        "description": "Elevated consumer risk or significant negative sentiment patterns.",
    },
}

#: System font stack used by every Plotly figure. Offline only: no web font is
#: downloaded, the chart simply names fonts the OS already ships.
FONT_FAMILY = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

#: Colorblind-safe chart palette shared by every chart component.
#:
#: Components take their colors from this mapping and never from a literal hex
#: code in a component module, so the dashboard stays readable under the common
#: forms of color-vision deficiency. The hues are the Okabe-Ito palette; the
#: keys are semantic (``positive``, ``cost``, ``caution``, ...) rather than hue
#: names so a component can express meaning instead of picking a shade.
#:
#: Color is never the only channel: every series is also labeled in text
#: (axis tick labels, legend entries, hover text or captions), which is what
#: makes the palette safe rather than merely colorblind-friendly.
CHART_PALETTE: dict[str, str] = {
    # Okabe-Ito hues, available when a chart needs a distinct hue with no
    # semantic weight.
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "yellow": "#F0E442",
    "sky": "#56B4E9",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#999999",
    # Review sentiment (weak supervision from star ratings: 1-2 negative,
    # 3 neutral, 4-5 positive).
    "positive": "#009E73",
    "negative": "#D55E00",
    "neutral": "#56B4E9",
     "mixed": "#E69F00",
    "unlabelled": "#999999",
    # TOPSIS / criterion direction: blue = the more of this the better,
    # orange = the more of this the worse.
    "benefit": "#0072B2",
    "cost": "#E69F00",
    # Alternative relation, concern severity and fuzzy rules.
    "better": "#009E73",
    "comparable": "#56B4E9",
    "worse": "#D55E00",
    "severity_high": "#D55E00",
    "severity_medium": "#E69F00",
    "severity_low": "#56B4E9",
    # The three verdict bands of configs/verdict_thresholds.yaml.
    "band_consider": "#009E73",
    "band_caution": "#E69F00",
    "band_risk": "#D55E00",
    # Documented tints of the band hues above, used as gauge step fills so the
    # darker band boundary and needle stay legible on top of them.
    "band_consider_fill": "#d8efe7",
    "band_caution_fill": "#fdeecd",
    "band_risk_fill": "#f7d6cb",
}

#: Minimal offline-safe CSS injected into every page ("Indigo Aurora").
CUSTOM_CSS = """
<style>
/* Munasib Khareed Offline Styling — Indigo Aurora */
html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1E293B;
}

/* 1. Page layered gradient background & transparent top toolbar */
[data-testid="stApp"] {
    background:
        radial-gradient(1100px 500px at 8% -10%, rgba(99, 102, 241, 0.14), transparent 60%),
        radial-gradient(900px 480px at 100% 0%, rgba(124, 58, 237, 0.10), transparent 55%),
        #F3F4FB;
    background-attachment: fixed;
}
[data-testid="stHeader"] {
    background: transparent;
}

/* 2. Header band (.st-key-mk_header) */
.st-key-mk_header {
    background:
        radial-gradient(420px 180px at 95% 0%, rgba(255, 255, 255, 0.10), transparent 70%),
        linear-gradient(120deg, #0F172A 0%, #312E81 55%, #5B21B6 100%);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 16px;
    padding: 10px 18px;
    margin-bottom: 20px;
    box-shadow: 0 10px 30px rgba(49, 46, 129, 0.30);
}
.st-key-mk_header [data-testid="stImage"] img {
    background-color: #FFFFFF;
    border-radius: 10px;
    padding: 6px 10px;
    display: block;
}
.mk-wordmark {
    color: #F8FAFC;
    font-weight: 800;
    font-size: 1.2rem;
    letter-spacing: -0.01em;
    line-height: 1.2;
}
.mk-tagline {
    color: #C7D2FE;
    font-size: 0.74rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.st-key-mk_header a {
    color: #C7D2FE;
    font-weight: 600;
    text-decoration: none;
}
.st-key-mk_header a:hover {
    color: #FFFFFF;
    text-decoration: underline;
}
.st-key-mk_header label,
.st-key-mk_header p {
    color: #E2E8F0;
}
.st-key-mk_header [data-testid="stBaseButton-primary"],
.st-key-mk_header [data-testid="stBaseButton-primaryFormSubmit"],
.st-key-mk_header button[kind="primary"] {
    border: 1px solid rgba(255, 255, 255, 0.25);
}

/* 3. Bordered containers & product cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05), 0 10px 28px rgba(49, 46, 129, 0.10);
}
[data-testid="stVerticalBlockBorderWrapper"]:has(.mk-card-title) {
    position: relative;
    overflow: hidden;
}
[data-testid="stVerticalBlockBorderWrapper"]:has(.mk-card-title)::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #4F46E5, #7C3AED);
    z-index: 1;
}
[data-testid="stVerticalBlockBorderWrapper"]:has(.mk-card-title):hover {
    border-color: #C7D2FE;
    box-shadow: 0 16px 40px rgba(79, 70, 229, 0.22);
}
/* Nested image/scroll containers stay clean with a faint stage background */
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #F8FAFF;
    border: none;
    border-radius: 10px;
    box-shadow: none;
}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlockBorderWrapper"]:hover {
    border: none;
    box-shadow: none;
}

/* 4. Product card typography & price pill */
.mk-card-title {
    font-weight: 700;
    font-size: 0.95rem;
    line-height: 1.3;
    color: #0F172A;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    min-height: 2.6em;
}
.mk-price {
    display: inline-block;
    padding: 2px 12px;
    border-radius: 999px;
    background-color: #EEF2FF;
    color: #3730A3;
    border: 1px solid #C7D2FE;
    font-size: 1.25rem;
    font-weight: 800;
    margin: 4px 0;
}
.mk-price-missing {
    font-size: 0.95rem;
    font-weight: 600;
    color: #475569;
}
.mk-stars {
    color: #b45309;
    letter-spacing: 2px;
    font-size: 1rem;
}
.mk-brand {
    color: #475569;
    font-size: 0.82rem;
}
.mk-review-count {
    color: #475569;
    font-size: 0.82rem;
}

/* 5. Primary & secondary buttons */
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"],
button[kind="primary"] {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
    color: #FFFFFF;
    font-weight: 700;
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.12);
    box-shadow: 0 6px 16px rgba(79, 70, 229, 0.35);
}
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover,
button[kind="primary"]:hover {
    background: linear-gradient(135deg, #4338CA 0%, #6D28D9 100%);
    color: #FFFFFF;
    box-shadow: 0 10px 24px rgba(79, 70, 229, 0.45);
}
[data-testid="stBaseButton-primary"]:active,
[data-testid="stBaseButton-primaryFormSubmit"]:active,
button[kind="primary"]:active {
    box-shadow: 0 3px 10px rgba(79, 70, 229, 0.25);
}
[data-testid="stBaseButton-primary"]:focus-visible,
[data-testid="stBaseButton-primaryFormSubmit"]:focus-visible,
button[kind="primary"]:focus-visible {
    outline: 3px solid #A5B4FC;
    outline-offset: 2px;
}
[data-testid="stBaseButton-primary"]:disabled,
[data-testid="stBaseButton-primaryFormSubmit"]:disabled,
button[kind="primary"]:disabled {
    background: linear-gradient(135deg, #A5B4FC 0%, #C7D2FE 100%);
    color: #312E81;
    border-color: #A5B4FC;
    opacity: 1;
    box-shadow: none;
    cursor: not-allowed;
}

[data-testid="stBaseButton-secondary"],
button[kind="secondary"] {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    color: #1E293B;
    font-weight: 600;
}
[data-testid="stBaseButton-secondary"]:hover,
button[kind="secondary"]:hover {
    background-color: #E0E7FF;
    border-color: #A5B4FC;
    color: #3730A3;
}
[data-testid="stBaseButton-secondary"]:focus-visible,
button[kind="secondary"]:focus-visible {
    outline: 3px solid #A5B4FC;
    outline-offset: 2px;
}

/* 7. Navy-blue sidebar with white text */
[data-testid="stSidebar"] {
    background: #0F1D45;
    background: linear-gradient(180deg, #0B1530 0%, #14224F 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.10);
    box-shadow: 4px 0 20px rgba(11, 21, 48, 0.25);
    color: #FFFFFF;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h4,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] b,
[data-testid="stSidebar"] label {
    color: #FFFFFF;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #CBD5E1;
}
[data-testid="stSidebar"] a {
    color: #C7D2FE;
    text-decoration: none;
}
[data-testid="stSidebar"] a:hover {
    color: #FFFFFF;
    text-decoration: underline;
}
[data-testid="stSidebar"] hr,
[data-testid="stSidebar"] [data-testid="stDivider"] {
    border-color: rgba(255, 255, 255, 0.18);
}
[data-testid="stSidebar"] code {
    background-color: rgba(255, 255, 255, 0.12);
    color: #E0E7FF;
    border-radius: 4px;
    padding: 1px 5px;
}
[data-testid="stSidebar"] h3 {
    border-left: 3px solid #818CF8;
    padding-left: 10px;
    color: #FFFFFF;
}
[data-testid="stSidebarNav"] a,
[data-testid="stSidebarNav"] a span {
    color: #FFFFFF;
}
[data-testid="stSidebarNav"] a:hover {
    background-color: rgba(255, 255, 255, 0.08);
}
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background-color: rgba(255, 255, 255, 0.14);
    border-left: 3px solid #818CF8;
}
[data-testid="stSidebar"] svg,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="collapsedControl"] svg {
    color: #FFFFFF;
    fill: currentColor;
}
/* Solid light alert boxes in sidebar with dark readable text */
[data-testid="stSidebar"] [data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid rgba(15, 23, 42, 0.10);
}
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    background-color: #DCFCE7;
    border-color: #22C55E;
    color: #14532D;
}
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) p,
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) strong,
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) b,
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) code {
    color: #14532D;
}
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
    background-color: #FEF3C7;
    border-color: #F59E0B;
    color: #78350F;
}
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) p,
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) strong,
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) b,
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) code {
    color: #78350F;
}
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
    background-color: #FEE2E2;
    border-color: #EF4444;
    color: #7F1D1D;
}
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) p,
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) strong,
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) b,
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) code {
    color: #7F1D1D;
}
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
    background-color: #E0E7FF;
    border-color: #818CF8;
    color: #1E1B4B;
}
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) p,
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) strong,
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) b,
[data-testid="stSidebar"] [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) code {
    color: #1E1B4B;
}
[data-testid="stSidebar"] [data-testid="stAlert"] code {
    background-color: rgba(15, 23, 42, 0.08);
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] button[kind="secondary"] {
    background: transparent;
    border: 1px solid rgba(255, 255, 255, 0.55);
    color: #FFFFFF;
    border-radius: 10px;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover,
[data-testid="stSidebar"] button[kind="secondary"]:hover {
    background: rgba(255, 255, 255, 0.14);
    border-color: #FFFFFF;
    color: #FFFFFF;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:focus-visible,
[data-testid="stSidebar"] button[kind="secondary"]:focus-visible {
    outline: 3px solid #A5B4FC;
    outline-offset: 2px;
}

/* 8. Metrics */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #4F46E5;
    border-radius: 14px;
    padding: 14px 16px;
    box-shadow: 0 2px 8px rgba(49, 46, 129, 0.06);
}
[data-testid="stMetricLabel"] {
    color: #475569;
    text-transform: uppercase;
    font-size: 0.78rem;
    letter-spacing: 0.04em;
    font-weight: 600;
}
[data-testid="stMetricValue"] {
    color: #4338CA;
    font-weight: 800;
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* 9. Typography */
h1 {
    color: #0F172A;
    font-weight: 800;
    letter-spacing: -0.02em;
}
h1::after {
    content: "";
    display: block;
    width: 56px;
    height: 4px;
    margin-top: 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, #4F46E5, #7C3AED);
}
h2, h3 {
    color: #0F172A;
}
a {
    color: #4338CA;
}
a:hover {
    text-decoration: underline;
}

/* 10. Inputs and selects */
[data-testid="stTextInput"] input,
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    color: #1E293B;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
    border-color: #6366F1;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.20);
}

/* 11. Expanders, tabs, dividers */
[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
}
[data-baseweb="tab"][aria-selected="true"] {
    color: #4338CA;
    border-bottom-color: #4F46E5;
}
hr, [data-testid="stDivider"] {
    border-color: #E2E8F0;
}

/* 12. About-page chips & pipeline */
.mk-pipeline-container {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin: 12px 0 16px 0;
}
.mk-pipeline-step {
    background-color: #E0E7FF;
    border: 1px solid #C7D2FE;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 0.88rem;
    font-weight: 600;
    color: #3730A3;
    box-shadow: 0 1px 2px rgba(49, 46, 129, 0.06);
}
.mk-pipeline-arrow {
    color: #6366F1;
    font-weight: 700;
}
.mk-tech-badge {
    display: inline-block;
    background-color: #E0E7FF;
    border: 1px solid #C7D2FE;
    color: #3730A3;
    border-radius: 8px;
    padding: 5px 12px;
    font-size: 0.85rem;
    font-weight: 600;
    margin: 3px 4px 3px 0;
    box-shadow: 0 1px 2px rgba(49, 46, 129, 0.06);
}
.mk-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background-color: #E0E7FF;
    color: #3730A3;
    border: 1px solid #C7D2FE;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.78rem;
    font-weight: 600;
}

/* 13. Verdict cards & badges (colors preserved; subtle shadow added) */
.verdict-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 8px;
    font-weight: 700;
    font-size: 1.05rem;
    letter-spacing: 0.02em;
}
.verdict-card {
    border-radius: 10px;
    padding: 16px 20px;
    margin: 12px 0 20px 0;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
}
.verdict-card h3 {
    margin: 0 0 8px 0;
    display: flex;
    align-items: center;
    gap: 10px;
}

.stat-box {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 8px;
}

/* Consumer Advocate buy box (page 2). */
.mk-advocate {
    color: #0F172A;
}

/* 14. Footer & captions */
.mk-footer,
[data-testid="stCaptionContainer"] {
    color: #475569;
    font-size: 0.78rem;
    line-height: 1.5;
}

/* 15. Dataframes (body framing; header is themed via config.toml) */
[data-testid="stDataFrame"],
[data-testid="stDataFrameResizable"] {
    background-color: #FFFFFF;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #CBD5E1;
    box-shadow: 0 6px 20px rgba(15, 29, 69, 0.10);
}
[data-testid="stDataFrame"] [data-testid="stDataFrameResizable"] {
    border: none;
    box-shadow: none;
    border-radius: 0;
}

/* 16. About page hero, team cards, avatars, role badges & stage explorer */
.mk-about-hero {
    background:
        radial-gradient(420px 180px at 95% 0%, rgba(255, 255, 255, 0.10), transparent 70%),
        linear-gradient(120deg, #0F172A 0%, #312E81 55%, #5B21B6 100%);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 20px 24px;
    margin: 8px 0 18px 0;
    box-shadow: 0 10px 30px rgba(49, 46, 129, 0.28);
    color: #F8FAFC;
}
.mk-about-hero-title {
    color: #FFFFFF;
    font-size: 1.3rem;
    font-weight: 800;
    margin: 0 0 6px 0;
    line-height: 1.3;
}
.mk-about-hero-desc {
    color: #E2E8F0;
    font-size: 0.94rem;
    margin: 0 0 14px 0;
    line-height: 1.5;
}
.mk-about-stats {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
}
.mk-stat-tile {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.20);
    border-radius: 12px;
    padding: 10px 16px;
    min-width: 130px;
}
.mk-stat-tile-value {
    color: #FFFFFF;
    font-size: 1.35rem;
    font-weight: 800;
    line-height: 1.2;
}
.mk-stat-tile-label {
    color: #C7D2FE;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.mk-supervisor-card,
.mk-member-card,
.mk-role-detail {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05), 0 8px 24px rgba(49, 46, 129, 0.08);
    position: relative;
    overflow: hidden;
}
.mk-member-card.is-leader::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #4F46E5, #7C3AED);
}
.mk-member-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 10px;
}
.mk-avatar {
    width: 46px;
    height: 46px;
    border-radius: 999px;
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
    color: #FFFFFF;
    font-weight: 800;
    font-size: 1rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 4px 10px rgba(79, 70, 229, 0.25);
}
.mk-member-name {
    color: #0F172A;
    font-weight: 800;
    font-size: 1.02rem;
    line-height: 1.25;
}
.mk-member-reg {
    color: #475569;
    font-size: 0.82rem;
    font-weight: 600;
}
.mk-role-badge {
    display: inline-block;
    background-color: #E0E7FF;
    color: #3730A3;
    border: 1px solid #C7D2FE;
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 0.82rem;
    font-weight: 700;
    margin: 4px 0 10px 0;
}
.mk-stage-chip {
    display: inline-block;
    background-color: #EEF2FF;
    color: #3730A3;
    border: 1px solid #C7D2FE;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.76rem;
    font-weight: 600;
    margin: 2px 4px 2px 0;
}
.mk-member-resp {
    margin: 6px 0 10px 18px;
    padding: 0;
    color: #1E293B;
    font-size: 0.88rem;
    line-height: 1.5;
}

/* Motion: respect prefers-reduced-motion */
@media (prefers-reduced-motion: no-preference) {
    [data-testid="stVerticalBlockBorderWrapper"]:has(.mk-card-title),
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-primaryFormSubmit"],
    button[kind="primary"],
    [data-testid="stBaseButton-secondary"],
    button[kind="secondary"],
    .mk-member-card,
    .mk-supervisor-card,
    .mk-tech-badge {
        transition: transform 0.2s ease, box-shadow 0.2s ease, background-color 0.2s ease, border-color 0.2s ease;
    }
    .mk-member-card:hover,
    .mk-supervisor-card:hover,
    .mk-tech-badge:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 28px rgba(79, 70, 229, 0.16);
    }
    [data-testid="stVerticalBlockBorderWrapper"]:has(.mk-card-title):hover {
        transform: translateY(-4px);
    }
    [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stBaseButton-primaryFormSubmit"]:hover,
    button[kind="primary"]:hover {
        transform: translateY(-1px);
    }
    [data-testid="stBaseButton-primary"]:active,
    [data-testid="stBaseButton-primaryFormSubmit"]:active,
    button[kind="primary"]:active {
        transform: translateY(0);
    }
}
</style>
"""


def apply_theme(page_title: str = "Munasib Khareed") -> None:
    """Apply standard page configuration and inject offline styling.

    Safe to call on every page; suppresses duplicate page_config warnings.

    Args:
        page_title: Title suffix for browser tab.
    """
    full_title = f"{page_title} | Munasib Khareed" if page_title != "Munasib Khareed" else page_title
    # Browser page icon: the local logo when present, else a neutral fallback.
    # Never fetched from a CDN, so the tab works offline.
    icon: str = str(logo_path()) if logo_path().is_file() else "🛒"
    try:
        st.set_page_config(
            page_title=full_title,
            page_icon=icon,
            layout="wide",
            initial_sidebar_state="expanded",
        )
    except Exception:
        # Streamlit requires set_page_config to be first call; ignore if already called
        pass

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def get_verdict_style(label: str | VerdictLabel) -> dict[str, str]:
    """Retrieve color, icon, and text attributes for a verdict label.

    Args:
        label: Verdict string or VerdictLabel enum.

    Returns:
        Mapping containing icon, text, color, background, border, and description.
    """
    key = label.value if isinstance(label, VerdictLabel) else str(label).strip()
    return VERDICT_CONFIGS.get(
        key,
        {
            "icon": "ℹ️",
            "text": key,
            "color": "#1e293b",
            "background": "#f1f5f9",
            "border": "#94a3b8",
            "description": "Verdict information.",
        },
    )


def render_verdict_badge(label: str | VerdictLabel) -> str:
    """Generate HTML string for an accessible verdict badge.

    Args:
        label: Verdict label value.

    Returns:
        HTML snippet safe to render via markdown.
    """
    style = get_verdict_style(label)
    return (
        f'<span class="verdict-badge" style="'
        f'color: {style["color"]}; '
        f'background-color: {style["background"]}; '
        f'border: 2px solid {style["border"]};">'
        f'<span>{style["icon"]}</span>'
        f'<span>{style["text"]}</span>'
        f"</span>"
    )


def render_verdict_card(
    label: str | VerdictLabel,
    risk_score: float | None = None,
    evidence_strength: float | None = None,
    rationale: str | None = None,
) -> None:
    """Render a prominent verdict card with supporting risk metrics.

    Args:
        label: One of the 3 verdict labels.
        risk_score: Assessed risk score (0-100).
        evidence_strength: Evidence strength score (0.0-1.0).
        rationale: Consumer-facing narrative explanation.
    """
    style = get_verdict_style(label)
    metrics_html = ""
    if risk_score is not None or evidence_strength is not None:
        parts: list[str] = []
        if risk_score is not None:
            parts.append(f"<b>Risk Score:</b> {risk_score:.1f} / 100")
        if evidence_strength is not None:
            parts.append(f"<b>Evidence Strength:</b> {evidence_strength * 100:.1f}%")
        metrics_html = f"<p style='margin: 8px 0; font-size: 0.95rem;'>{' &nbsp;|&nbsp; '.join(parts)}</p>"

    rationale_html = ""
    if rationale:
        rationale_html = (
            f"<p style='margin: 8px 0 0 0; font-size: 0.95rem; line-height: 1.4;'>"
            f"<b>Rationale:</b> {rationale}</p>"
        )

    card_html = (
        f'<div class="verdict-card" style="'
        f'background-color: {style["background"]}; '
        f'border: 2px solid {style["border"]}; '
        f'color: {style["color"]};">'
        f'<h3 style="color: {style["color"]};">'
        f'<span>{style["icon"]}</span> {style["text"]}'
        f"</h3>"
        f'<p style="margin: 0; font-size: 0.95rem; font-style: italic;">{style["description"]}</p>'
        f"{metrics_html}"
        f"{rationale_html}"
        f"</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)
