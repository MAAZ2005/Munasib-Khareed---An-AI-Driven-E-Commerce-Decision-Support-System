"""Offline-first light-theme visual system for the Munasib Khareed storefront.

All CSS is injected once per page load via :func:`inject_styles`. No external
fonts, CDNs, or remote stylesheets are ever referenced.
"""

from __future__ import annotations

import streamlit as st

#: Light-theme design tokens (mirrored in .streamlit/config.toml).
PALETTE = {
    "bg": "#F8FAFC",
    "surface": "#FFFFFF",
    "border": "#E2E8F0",
    "heading": "#0F172A",
    "body": "#475569",
    "muted": "#64748B",
    "emerald": "#15803D",
    "emerald_hover": "#166534",
    "emerald_soft": "#DCFCE7",
    "amber": "#F59E0B",
    "amber_dark": "#D97706",
    "amber_soft": "#FEF3C7",
    "crimson": "#DC2626",
    "crimson_soft": "#FEE2E2",
}

FONT_STACK = (
    'ui-sans-serif, system-ui, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
)

STOREFRONT_CSS = f"""
<style>
/* Munasib Khareed Light Storefront Visual System */
html, body, [class*="css"] {{
    font-family: {FONT_STACK};
    color: {PALETTE["body"]};
}}

.stApp {{
    background-color: {PALETTE["bg"]};
}}

.block-container {{
    padding-top: 1.25rem !important;
    padding-bottom: 2rem !important;
    max-width: 1400px !important;
}}

/* Hide multipage sidebar, main menu, deploy button, and default footer */
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
#MainMenu,
[data-testid="stAppDeployButton"],
footer {{
    display: none !important;
}}

h1, h2, h3, h4, h5, h6 {{
    color: {PALETTE["heading"]};
}}

/* Sticky light navbar */
.st-key-mk_header {{
    position: sticky;
    top: 0;
    z-index: 999;
    background-color: {PALETTE["surface"]};
    border-bottom: 1px solid {PALETTE["border"]};
    padding: 0.65rem 1.25rem;
    margin: -0.75rem -1rem 1rem -1rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}}
.mk-wordmark {{
    color: {PALETTE["heading"]};
    font-weight: 800;
    font-size: 1.15rem;
    letter-spacing: -0.01em;
    line-height: 1.2;
}}
.mk-tagline {{
    color: {PALETTE["muted"]};
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}}

/* Primary emerald buttons */
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {{
    background-color: {PALETTE["emerald"]} !important;
    border-color: {PALETTE["emerald"]} !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {{
    background-color: {PALETTE["emerald_hover"]} !important;
    border-color: {PALETTE["emerald_hover"]} !important;
}}

/* Responsive 4 / 3 / 2 column product grid */
.st-key-mk_product_grid > div[data-testid="stVerticalBlock"] {{
    display: grid !important;
    grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
    gap: 1rem !important;
    align-items: stretch !important;
}}
@media (max-width: 1279px) {{
    .st-key-mk_product_grid > div[data-testid="stVerticalBlock"] {{
        grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    }}
}}
@media (max-width: 999px) {{
    .st-key-mk_product_grid > div[data-testid="stVerticalBlock"] {{
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    }}
}}

/* White cards with subtle shadow and hover elevation */
.st-key-mk_product_grid [data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: {PALETTE["surface"]};
    border: 1px solid {PALETTE["border"]} !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    padding: 0.25rem;
}}
.st-key-mk_product_grid [data-testid="stVerticalBlockBorderWrapper"]:hover {{
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
}}

/* Sticky Active Product Summary Strip in Workspace */
.st-key-mk_workspace_strip {{
    position: sticky;
    top: 4.5rem;
    z-index: 990;
    background-color: {PALETTE["surface"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: 12px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
}}

/* Storefront hero */
.mk-hero {{
    background: linear-gradient(135deg, #FFFFFF 0%, #F0FDF4 100%);
    border: 1px solid {PALETTE["border"]};
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}}
.mk-hero-title {{
    color: {PALETTE["heading"]};
    font-size: 1.65rem;
    font-weight: 800;
    margin: 0 0 0.35rem 0;
    line-height: 1.2;
}}
.mk-hero-subtitle {{
    color: {PALETTE["body"]};
    font-size: 0.95rem;
    margin: 0 0 0.85rem 0;
}}

/* Typography helpers */
.mk-card-title {{
    font-weight: 700;
    font-size: 0.92rem;
    line-height: 1.3;
    color: {PALETTE["heading"]};
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    min-height: 2.55em;
    margin-top: 0.35rem;
}}
.mk-price {{
    font-size: 1.2rem;
    font-weight: 800;
    color: {PALETTE["heading"]};
}}
.mk-price-missing {{
    font-size: 0.88rem;
    font-weight: 600;
    color: {PALETTE["muted"]};
}}
.mk-stars {{
    color: {PALETTE["amber_dark"]};
    letter-spacing: 1px;
    font-size: 0.95rem;
}}
.mk-brand {{
    color: {PALETTE["muted"]};
    font-size: 0.8rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.mk-review-count {{
    color: {PALETTE["body"]};
    font-size: 0.8rem;
}}

/* Chips & Pills */
.mk-chip-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 6px 0 8px 0;
}}
.mk-chip {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 8px;
    border-radius: 9999px;
    font-size: 0.72rem;
    font-weight: 600;
    line-height: 1.35;
    white-space: nowrap;
}}
.mk-chip-placeholder {{
    background-color: {PALETTE["amber_soft"]};
    color: #92400E;
    border: 1px solid {PALETTE["amber"]};
}}
.mk-chip-fyp2 {{
    background-color: #F1F5F9;
    color: {PALETTE["muted"]};
    border: 1px solid #CBD5E1;
}}
.mk-chip-good {{
    background-color: {PALETTE["emerald_soft"]};
    color: {PALETTE["emerald"]};
    border: 1px solid #86EFAC;
}}
.mk-chip-mid {{
    background-color: {PALETTE["amber_soft"]};
    color: #92400E;
    border: 1px solid #FCD34D;
}}
.mk-chip-low {{
    background-color: {PALETTE["crimson_soft"]};
    color: {PALETTE["crimson"]};
    border: 1px solid #FCA5A5;
}}
.mk-chip-muted {{
    background-color: #F1F5F9;
    color: {PALETTE["muted"]};
    border: 1px solid {PALETTE["border"]};
}}

/* Slim non-dismissible placeholder info bar */
.mk-slim-notice {{
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 14px;
    border-radius: 8px;
    background-color: #FFFBEB;
    border: 1px solid #FDE68A;
    color: #92400E;
    font-size: 0.84rem;
    font-weight: 500;
    margin: 6px 0 12px 0;
}}

/* Status pills in navbar */
.mk-status-online {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: 9999px;
    background-color: {PALETTE["emerald_soft"]};
    color: {PALETTE["emerald"]};
    border: 1px solid #86EFAC;
    font-size: 0.75rem;
    font-weight: 700;
    white-space: nowrap;
}}
.mk-status-offline {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: 9999px;
    background-color: {PALETTE["crimson_soft"]};
    color: {PALETTE["crimson"]};
    border: 1px solid #FCA5A5;
    font-size: 0.75rem;
    font-weight: 700;
    white-space: nowrap;
}}

/* Verdict badge & card */
.verdict-badge {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 8px;
    font-weight: 700;
    font-size: 1rem;
    letter-spacing: 0.02em;
}}
.verdict-card {{
    border-radius: 12px;
    padding: 16px 20px;
    margin: 10px 0 16px 0;
}}

/* Pipeline & tech chips on About view */
.mk-pipeline-container {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin: 10px 0 14px 0;
}}
.mk-pipeline-step {{
    background-color: #F1F5F9;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 0.86rem;
    font-weight: 600;
    color: {PALETTE["heading"]};
}}
.mk-pipeline-arrow {{
    color: {PALETTE["emerald"]};
    font-weight: 700;
}}
.mk-tech-badge {{
    display: inline-block;
    background-color: {PALETTE["emerald_soft"]};
    border: 1px solid #86EFAC;
    color: {PALETTE["emerald"]};
    border-radius: 6px;
    padding: 4px 11px;
    font-size: 0.84rem;
    font-weight: 600;
    margin: 3px 4px 3px 0;
}}
.mk-footer {{
    color: {PALETTE["muted"]};
    font-size: 0.78rem;
    line-height: 1.5;
}}
</style>
"""


def inject_styles() -> None:
    """Inject the storefront CSS once into the active Streamlit page."""
    st.markdown(STOREFRONT_CSS, unsafe_allow_html=True)
