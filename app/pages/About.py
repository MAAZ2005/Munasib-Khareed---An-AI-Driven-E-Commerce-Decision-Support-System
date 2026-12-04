"""About page: the project, the team, pipeline stage explorer, and data notice.

All of the text on this page comes from ``configs/about.yaml``, validated by
:class:`app.about.AboutConfig`, so the content can be edited without touching code.
If the file is missing or invalid the page shows a friendly explanation instead of
crashing.

The project deliberately publishes **no** contact details: the page (and the whole
dashboard) contains no email address or phone number.
"""

from __future__ import annotations

import sys
from html import escape
from pathlib import Path

# Ensure repository root is on sys.path so 'app.*' imports resolve
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import streamlit as st  # noqa: E402

from app.about import (  # noqa: E402
    AboutConfig,
    AboutConfigError,
    AboutMember,
    format_pipeline,
    load_about_config,
)
from app.components import render_footer, render_header  # noqa: E402
from app.components.sidebar import render_sidebar  # noqa: E402
from app.theme import apply_theme  # noqa: E402

#: Shown when ``configs/about.yaml`` cannot be read or fails validation.
CONFIG_ERROR_MESSAGE = (
    "The About content could not be loaded from configs/about.yaml. "
    "Check that the file exists and that every field is filled in."
)


def _initials(name: str) -> str:
    """Return up to two uppercase initials for an avatar circle."""
    skip = {"mr.", "ms.", "mrs.", "dr.", "prof."}
    parts = [p.strip(".") for p in name.split() if p.strip() and p.lower() not in skip]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _render_hero(config: AboutConfig) -> None:
    """Render the Indigo Aurora hero banner with computed stat tiles."""
    stats = (
        (len(config.members), "Team Members"),
        (len(config.pipeline), "Pipeline Stages"),
        (len(config.technologies), "Core Technologies"),
    )
    tiles_html = "".join(
        f'<div class="mk-stat-tile">'
        f'<div class="mk-stat-tile-value">{count}</div>'
        f'<div class="mk-stat-tile-label">{escape(label)}</div>'
        f"</div>"
        for count, label in stats
    )
    st.markdown(
        f'<div class="mk-about-hero">'
        f'<div class="mk-about-hero-title">{escape(config.title)}</div>'
        f'<div class="mk-about-hero-desc">{escape(config.description)}</div>'
        f'<div class="mk-about-stats">{tiles_html}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_member_card(member: AboutMember) -> str:
    """Build escaped HTML for one team member card."""
    is_leader = bool(member.role and "leader" in member.role.lower())
    card_cls = "mk-member-card is-leader" if is_leader else "mk-member-card"
    leader_chip = ' <span class="mk-badge">Team Leader</span>' if is_leader else ""
    role_html = (
        f'<div class="mk-role-badge">{escape(member.role)}</div>'
        if member.role
        else ""
    )
    resp_html = ""
    if member.responsibilities:
        items = "".join(f"<li>{escape(item)}</li>" for item in member.responsibilities)
        resp_html = f'<ul class="mk-member-resp">{items}</ul>'
    stages_html = ""
    if member.stages:
        chips = "".join(
            f'<span class="mk-stage-chip">{escape(stage)}</span>'
            for stage in member.stages
        )
        stages_html = f"<div>{chips}</div>"

    return (
        f'<div class="{card_cls}">'
        f'<div class="mk-member-header">'
        f'<div class="mk-avatar">{escape(_initials(member.name))}</div>'
        f"<div>"
        f'<div class="mk-member-name">{escape(member.name)}{leader_chip}</div>'
        f'<div class="mk-member-reg">{escape(member.registration)}</div>'
        f"</div>"
        f"</div>"
        f"{role_html}"
        f"{resp_html}"
        f"{stages_html}"
        f"</div>"
    )


def _render_team_tab(config: AboutConfig) -> None:
    """Render the Supervisor card, 3-column member cards, summary table, and role filter."""
    sup_role = config.supervisor_role or "Project Supervisor"
    st.markdown(
        f'<div class="mk-supervisor-card">'
        f'<div class="mk-member-header">'
        f'<div class="mk-avatar">{escape(_initials(config.supervisor))}</div>'
        f"<div>"
        f'<div class="mk-member-name">{escape(config.supervisor)}</div>'
        f'<div class="mk-role-badge">{escape(sup_role)}</div>'
        f"</div>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    cols = st.columns(len(config.members), gap="medium")
    for col, member in zip(cols, config.members, strict=True):
        with col:
            st.markdown(_render_member_card(member), unsafe_allow_html=True)

    st.markdown("#### Roles at a glance")
    table_lines = ["| Name | Registration | Role |", "|---|---|---|"]
    for member in config.members:
        role_text = member.role or "Team Member"
        table_lines.append(
            f"| {escape(member.name)} | {escape(member.registration)} | {escape(role_text)} |"
        )
    st.markdown("\n".join(table_lines))

    st.markdown("#### Explore member responsibilities")
    filter_options = ["All", *[member.name for member in config.members]]
    selected = st.radio(
        "Filter by team member",
        options=filter_options,
        horizontal=True,
        key="about_role_filter",
    )
    visible_members = (
        config.members
        if selected == "All"
        else [m for m in config.members if m.name == selected]
    )
    for member in visible_members:
        role_label = member.role or "Team Member"
        resp_text = (
            ", ".join(member.responsibilities)
            if member.responsibilities
            else "No responsibilities listed."
        )
        stages_text = ", ".join(member.stages) if member.stages else "None listed"
        st.markdown(
            f'<div class="mk-role-detail">'
            f"<b>{escape(member.name)}</b> ({escape(member.registration)}) — "
            f'<span class="mk-role-badge">{escape(role_label)}</span><br/>'
            f"<b>Responsibilities:</b> {escape(resp_text)}<br/>"
            f"<b>Owned stages:</b> {escape(stages_text)}"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown(f"**Department:** {escape(config.department)}")
    st.markdown(f"**Programme:** {escape(config.programme)}")


def _render_how_it_works_tab(config: AboutConfig) -> None:
    """Render the pipeline line, styled stage chips, and interactive stage explorer."""
    st.markdown("**Pipeline:** " + format_pipeline(config.pipeline))
    pipeline_html_parts: list[str] = []
    for idx, stage in enumerate(config.pipeline):
        pipeline_html_parts.append(f'<span class="mk-pipeline-step">{escape(stage)}</span>')
        if idx < len(config.pipeline) - 1:
            pipeline_html_parts.append('<span class="mk-pipeline-arrow">➔</span>')
    st.markdown(
        f'<div class="mk-pipeline-container">{" ".join(pipeline_html_parts)}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### Interactive Stage Explorer")
    selected_stage = st.radio(
        "Select a pipeline stage",
        options=config.pipeline,
        horizontal=True,
        key="about_stage_select",
    )
    description = config.stage_details.get(
        selected_stage, "Part of the Munasib Khareed decision-support pipeline."
    )
    owners = [m for m in config.members if selected_stage in m.stages]
    if owners:
        owner_html = "".join(
            f"<li><b>{escape(m.name)}</b>"
            + (f" — {escape(m.role)}" if m.role else "")
            + "</li>"
            for m in owners
        )
        owners_block = f"<ul>{owner_html}</ul>"
    else:
        owners_block = "<p>No specific member ownership recorded for this stage.</p>"

    st.markdown(
        f'<div class="mk-role-detail">'
        f'<div class="mk-member-name">{escape(selected_stage)}</div>'
        f"<p style='margin: 6px 0 10px 0;'>{escape(description)}</p>"
        f"<b>Stage owner(s):</b>"
        f"{owners_block}"
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_technology_tab(config: AboutConfig) -> None:
    """Render the technology stack list and styled chips."""
    st.markdown("**Technologies:** " + escape(", ".join(config.technologies)))
    tech_html_parts = [
        f'<span class="mk-tech-badge">{escape(tech)}</span>' for tech in config.technologies
    ]
    st.markdown(
        f'<div style="margin-top: 8px;">{"".join(tech_html_parts)}</div>',
        unsafe_allow_html=True,
    )


def _render_data_notice_tab(config: AboutConfig) -> None:
    """Render the dataset citation and academic-prototype warning notice."""
    st.markdown("### Dataset Citation")
    st.markdown(escape(config.dataset_citation))
    st.divider()
    st.markdown("### Academic Prototype Notice")
    st.warning(config.notice)


def _render_body() -> None:
    """Render the About content loaded from the configuration."""
    try:
        config = load_about_config()
    except AboutConfigError as exc:
        st.error(CONFIG_ERROR_MESSAGE)
        st.caption(str(exc))
        return

    st.title("ℹ️ About Munasib Khareed")
    _render_hero(config)

    tab_team, tab_how, tab_tech, tab_data = st.tabs(
        ["👥 Team", "⚙️ How it works", "🧰 Technology", "📚 Data & Notice"]
    )
    with tab_team:
        _render_team_tab(config)
    with tab_how:
        _render_how_it_works_tab(config)
    with tab_tech:
        _render_technology_tab(config)
    with tab_data:
        _render_data_notice_tab(config)


def main() -> None:
    """Render the About page."""
    apply_theme("About")
    render_header()
    render_sidebar()

    _render_body()
    render_footer()


if __name__ == "__main__":
    main()
