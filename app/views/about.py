"""About view: project details, team, pipeline stages, and dataset citation."""

from __future__ import annotations

from html import escape

import streamlit as st

from app.about import AboutConfigError, format_pipeline, load_about_config

CONFIG_ERROR_MESSAGE = (
    "The About content could not be loaded from configs/about.yaml. "
    "Check that the file exists and that every field is filled in."
)


def render_about_view() -> None:
    """Render the About Project view from ``configs/about.yaml``."""
    try:
        config = load_about_config()
    except AboutConfigError as exc:
        st.error(CONFIG_ERROR_MESSAGE)
        st.caption(str(exc))
        return

    st.title("ℹ️ About Munasib Khareed")
    st.subheader(escape(config.title))
    st.markdown(escape(config.description))

    st.divider()
    col_team, col_meta = st.columns(2)
    with col_team:
        st.markdown("### Team")
        st.markdown(f"**Supervisor:** {escape(config.supervisor)}")
        st.markdown("**Members:**")
        for member in config.members:
            role = f" — **{escape(member.role)}**" if member.role else ""
            st.markdown(
                f"- **{escape(member.name)}** ({escape(member.registration)}){role}"
            )
    with col_meta:
        st.markdown("### Programme")
        st.markdown(f"**Department:** {escape(config.department)}")
        st.markdown(f"**Programme:** {escape(config.programme)}")
        st.markdown("### Data")
        st.markdown(escape(config.dataset_citation))

    st.divider()
    st.markdown("### Pipeline Architecture")
    st.markdown("**Pipeline:** " + escape(format_pipeline(config.pipeline)))
    pipeline_html_parts: list[str] = []
    for idx, stage in enumerate(config.pipeline):
        pipeline_html_parts.append(f'<span class="mk-pipeline-step">{escape(stage)}</span>')
        if idx < len(config.pipeline) - 1:
            pipeline_html_parts.append('<span class="mk-pipeline-arrow">➔</span>')
    st.markdown(
        f'<div class="mk-pipeline-container">{" ".join(pipeline_html_parts)}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("**Technologies:** " + escape(", ".join(config.technologies)))
    tech_html_parts = [
        f'<span class="mk-tech-badge">{escape(tech)}</span>' for tech in config.technologies
    ]
    st.markdown(
        f'<div style="margin-top: 6px;">{"".join(tech_html_parts)}</div>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.warning(config.notice)
