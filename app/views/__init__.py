"""Single-page view modules for the Munasib Khareed storefront and workspace."""

from app.views.about import render_about_view
from app.views.storefront import render_storefront_view
from app.views.workspace import render_workspace_view

__all__ = [
    "render_about_view",
    "render_storefront_view",
    "render_workspace_view",
]
