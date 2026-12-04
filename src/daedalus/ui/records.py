"""Immutable domain records for the Daedalus Studio UI shell."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ExecutionMode = Literal["gpu", "remote", "local", "mock"]
WorkerStatusKind = Literal["local_cpu", "mock", "connected", "local_gpu"]


@dataclass(frozen=True)
class StudioConfig:
    """Resolved startup configuration for launching the local Studio UI."""

    mode: ExecutionMode
    registry_path: Path
    runs_dir: Path
    showcase_dir: Path
    host: str = "127.0.0.1"
    port: int = 7860


@dataclass(frozen=True)
class WorkerPoolStatus:
    """Compact header status indicator for the Worker Pool."""

    kind: WorkerStatusKind
    label: str
    detail: str
    active_workers: int = 0


@dataclass(frozen=True)
class ReloadedRunParams:
    """Parameters reloaded from a persisted Run into Studio controls and state."""

    source_run_id: str
    source_title: str
    source_kind: str
    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    guidance_scale: float
    resolution: int
    capture_strip: bool
    slot_labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunGalleryPreview:
    """Pure view-model representing a selected Run in the Runs Gallery canvas."""

    header_html: str
    meta_html: str
    slot_gallery_items: tuple[tuple[str, str], ...]
    strip_gallery_items: tuple[tuple[str, str], ...]
    has_strips: bool
    benchmark_summary_rows: tuple[tuple[object, ...], ...]
    benchmark_detail_rows: tuple[tuple[object, ...], ...]
    has_benchmark: bool
    details_markdown: str
    manifest_json: str
