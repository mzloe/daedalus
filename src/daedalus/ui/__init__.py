"""Daedalus dark-slate Gradio Studio UI package."""

from daedalus.ui.app import build_studio_app, launch_studio
from daedalus.ui.presenter import (
    build_gallery_preview,
    build_run_choices,
    extract_reloaded_params,
    find_run_by_key,
    format_run_choice_label,
    render_header_html,
    render_reloaded_params_html,
    resolution_to_preset_label,
    resolve_worker_status,
    run_record_key,
)
from daedalus.ui.records import (
    ExecutionMode,
    ReloadedRunParams,
    RunGalleryPreview,
    StudioConfig,
    WorkerPoolStatus,
    WorkerStatusKind,
)

__all__ = [
    "ExecutionMode",
    "ReloadedRunParams",
    "RunGalleryPreview",
    "StudioConfig",
    "WorkerPoolStatus",
    "WorkerStatusKind",
    "build_gallery_preview",
    "build_run_choices",
    "build_studio_app",
    "extract_reloaded_params",
    "find_run_by_key",
    "format_run_choice_label",
    "launch_studio",
    "render_header_html",
    "render_reloaded_params_html",
    "resolution_to_preset_label",
    "resolve_worker_status",
    "run_record_key",
]
