"""Typed, validated content for the About page.

The About page is data, not code: its text lives in ``configs/about.yaml`` and is
validated here by a small Pydantic model, so the page can be edited without a code
change and a malformed edit fails loudly at load time instead of rendering blanks.

The loader is pure (no Streamlit, no network) and unit-tested: the "reject a member
with no name" rule lives in the model, not in the page. The page catches
:class:`AboutConfigError` and shows a friendly message, so an invalid file can
never crash the dashboard.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

#: Repository-relative location of the editable About content.
DEFAULT_ABOUT_PATH = Path(__file__).resolve().parents[1] / "configs" / "about.yaml"

#: Separator used to join the pipeline stages into the one-line overview.
PIPELINE_SEPARATOR = " -> "


class AboutConfigError(Exception):
    """Raised when ``configs/about.yaml`` is missing, unreadable or invalid."""


class AboutMember(BaseModel):
    """One project member shown on the About page.

    Attributes:
        name: Full name; must not be blank.
        registration: University registration number; must not be blank.
        role: Optional role label.
        responsibilities: Optional list of owned work-breakdown items.
        stages: Optional list of owned pipeline stage names.
    """

    name: str = Field(min_length=1)
    registration: str = Field(min_length=1)
    role: str | None = None
    responsibilities: list[str] = Field(default_factory=list)
    stages: list[str] = Field(default_factory=list)


class AboutConfig(BaseModel):
    """Validated, complete content of the About page.

    Attributes:
        title: Full project title.
        supervisor: Supervisor's name.
        supervisor_role: Optional supervisor role label.
        members: Project members (at least one).
        department: Department / campus line.
        programme: Degree, project type and session line.
        description: Short description of what the system does.
        pipeline: Ordered pipeline stage names.
        stage_details: Optional mapping from pipeline stage name to factual summary.
        technologies: Technology list.
        dataset_citation: Dataset citation text.
        notice: Academic-prototype / placeholder notice.
    """

    title: str = Field(min_length=1)
    supervisor: str = Field(min_length=1)
    supervisor_role: str | None = None
    members: list[AboutMember] = Field(min_length=1)
    department: str = Field(min_length=1)
    programme: str = Field(min_length=1)
    description: str = Field(min_length=1)
    pipeline: list[str] = Field(min_length=1)
    stage_details: dict[str, str] = Field(default_factory=dict)
    technologies: list[str] = Field(min_length=1)
    dataset_citation: str = Field(min_length=1)
    notice: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_stage_references(self) -> AboutConfig:
        """Ensure member stages and stage_details keys all exist in pipeline."""
        valid_stages = {stage.strip() for stage in self.pipeline if stage.strip()}
        for member in self.members:
            unknown = [s for s in member.stages if s not in valid_stages]
            if unknown:
                raise ValueError(
                    f"Member {member.name!r} references unknown pipeline stage(s): {unknown}"
                )
        unknown_details = [k for k in self.stage_details if k not in valid_stages]
        if unknown_details:
            raise ValueError(
                f"stage_details contains unknown pipeline stage(s): {unknown_details}"
            )
        return self


def format_pipeline(stages: list[str]) -> str:
    """Join the pipeline stages into the one-line overview.

    Args:
        stages: Ordered stage names.

    Returns:
        The stages joined by :data:`PIPELINE_SEPARATOR`.
    """
    return PIPELINE_SEPARATOR.join(stage.strip() for stage in stages if stage.strip())


def load_about_config(path: Path | None = None) -> AboutConfig:
    """Load and validate the About page content from YAML.

    Args:
        path: YAML file to read, or None to use :data:`DEFAULT_ABOUT_PATH`.

    Returns:
        The validated :class:`AboutConfig`.

    Raises:
        AboutConfigError: When the file cannot be read, is not a mapping, or fails
            validation (for example a member with no name).
    """
    target = path if path is not None else DEFAULT_ABOUT_PATH
    try:
        raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    except OSError as exc:
        raise AboutConfigError(f"Could not read the About configuration at {target}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise AboutConfigError(f"The About configuration at {target} is not valid YAML: {exc}") from exc

    if not isinstance(raw, dict):
        raise AboutConfigError(
            f"The About configuration at {target} must be a mapping of fields to values."
        )

    try:
        return AboutConfig.model_validate(raw)
    except ValidationError as exc:
        raise AboutConfigError(
            f"The About configuration at {target} is incomplete or invalid:\n{exc}"
        ) from exc


__all__ = [
    "AboutConfig",
    "AboutConfigError",
    "AboutMember",
    "DEFAULT_ABOUT_PATH",
    "PIPELINE_SEPARATOR",
    "format_pipeline",
    "load_about_config",
]
