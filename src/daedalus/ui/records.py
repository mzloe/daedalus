"""Immutable domain records for the Daedalus Studio UI shell."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ExecutionMode = Literal["gpu", "remote", "local", "mock"]
WorkerStatusKind = Literal["local_cpu", "mock", "connected", "local_gpu", "degraded"]
StudioExtensionSlot = Literal["ddpm", "compare", "workers", "benchmark"]


@dataclass(frozen=True)
class StudioConfig:
    """Resolved startup configuration for launching the local Studio UI."""

    mode: ExecutionMode
    registry_path: Path
    runs_dir: Path
    showcase_dir: Path
    host: str = "127.0.0.1"
    port: int = 7860
    checkpoints_dirs: tuple[Path, ...] = (Path("checkpoints"),)


@dataclass(frozen=True)
class WorkerPoolStatus:
    """Compact status indicator for the Worker Pool."""

    kind: WorkerStatusKind
    label: str
    detail: str
    active_workers: int = 0


@dataclass(frozen=True)
class SlotAdapterDraft:
    """Weighted Style Adapter reference inside a UI Comparison Slot draft."""

    adapter_id: str
    strength: float


@dataclass(frozen=True)
class DefaultSlotSpec:
    """Default Comparison Slot seeded from the validated Registry."""

    slot_index: int
    label: str
    base_model_id: str
    adapters: tuple[SlotAdapterDraft, ...] = ()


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
    apply_trigger_words: bool = True
