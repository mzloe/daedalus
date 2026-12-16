"""Immutable domain records for persisted Daedalus Runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

RunKind = Literal["comparison", "benchmark", "ddpm"]
RunOrigin = Literal["local", "showcase"]


class RunPersistenceError(ValueError):
    """Raised when a Run manifest or on-disk artifact fails boundary validation."""


@dataclass(frozen=True)
class RunAdapterRef:
    """Weighted Style Adapter applied inside a Run Slot."""

    adapter_id: str
    strength: float


@dataclass(frozen=True)
class RunSlotConfig:
    """Candidate Slot configuration recorded inside a persisted Run."""

    slot_index: int
    label: str
    base_model_id: str | None = None
    adapters: tuple[RunAdapterRef, ...] = ()
    scratch_checkpoint_id: str | None = None
    apply_trigger_words: bool = True


@dataclass(frozen=True)
class RunSlotOutput:
    """Persisted visual output metadata for a single Slot in a Run."""

    slot: RunSlotConfig
    image_relpath: str
    strip_relpath: str | None = None
    elapsed_seconds: float | None = None
    worker_label: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class RunParameters:
    """Shared generation or evaluation parameters recorded for a Run."""

    prompt: str = ""
    negative_prompt: str = ""
    seed: int = 42
    steps: int = 25
    guidance_scale: float = 7.5
    resolution: int = 1024
    capture_strip: bool = False
    apply_trigger_words: bool = True
    execution_mode: str = "local"
    extra: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class RunBlindState:
    """Persisted Blind Mode mapping, pick, and reveal status for a Comparison Run."""

    enabled: bool = False
    display_order: tuple[int, ...] = ()
    anonymous_labels: tuple[str, ...] = ()
    winner_anonymous_label: str | None = None
    winner_slot_index: int | None = None
    tie: bool = False
    revealed: bool = False


@dataclass(frozen=True)
class RunBenchmarkRow:
    """Per-prompt, per-Slot quantitative CLIP Benchmark score row."""

    prompt_id: str
    prompt: str
    slot_label: str
    clip_text_score: float
    clip_style_score: float | None = None
    image_relpath: str | None = None


@dataclass(frozen=True)
class RunBenchmarkSlotSummary:
    """Aggregate CLIP alignment and style similarity metrics for one Benchmark Slot."""

    slot_label: str
    mean_clip_text: float
    std_clip_text: float
    sample_count: int
    mean_clip_style: float | None = None
    std_clip_style: float | None = None


@dataclass(frozen=True)
class RunBenchmarkSummary:
    """Complete quantitative Benchmark payload attached to a Run manifest."""

    suite_name: str
    rows: tuple[RunBenchmarkRow, ...] = ()
    slot_summaries: tuple[RunBenchmarkSlotSummary, ...] = ()
    table_csv_relpath: str | None = None
    table_json_relpath: str | None = None


@dataclass(frozen=True)
class RunManifest:
    """Canonical serializable metadata describing one persisted Run."""

    run_id: str
    kind: RunKind
    title: str
    created_at: str
    parameters: RunParameters
    slots: tuple[RunSlotOutput, ...] = ()
    blind_state: RunBlindState | None = None
    benchmark: RunBenchmarkSummary | None = None
    notes: str = ""
    schema_version: int = 1


@dataclass(frozen=True)
class RunRecord:
    """Loaded Run combining its validated manifest, origin, and resolved directory."""

    manifest: RunManifest
    origin: RunOrigin
    root_dir: Path
