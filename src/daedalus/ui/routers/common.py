"""Shared NDJSON, failover serialization, and execution-mode helpers for Studio routers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from daedalus.evaluation import (
    ClipScorer,
    EvaluationError,
    MockClipScorer,
    RemoteWorkerClipScorer,
    probe_openclip_availability,
)
from daedalus.inference import (
    InferenceAdapter,
    InferenceError,
    MissingGpuRuntimeError,
    MockAdapter,
    RemoteWorkerAdapter,
    ResolvedSlot,
    SlotGenerator,
    probe_cuda_sdxl_availability,
)
from daedalus.lora.errors import MissingGpuDependenciesError
from daedalus.registry import Registry
from daedalus.ui.records import StudioConfig
from daedalus.workers import (
    GpuBackendCache,
    WorkerFailoverEvent,
    WorkerPoolStore,
    image_to_png_data_url,
)

__all__ = [
    "image_to_png_data_url",
    "ndjson_line",
    "probe_benchmark_availability",
    "probe_compare_availability",
    "resolve_benchmark_backends",
    "resolve_compare_adapter",
    "serialize_failover_event",
]


def ndjson_line(payload: Mapping[str, object]) -> str:
    """Serialize a streaming event dictionary as a single newline-delimited JSON line."""
    return json.dumps(payload, separators=(",", ":")) + "\n"


def serialize_failover_event(
    event: WorkerFailoverEvent,
    *,
    include_slot_index: bool = True,
) -> dict[str, object]:
    """Serialize a WorkerFailoverEvent for NDJSON Studio progress streams."""
    payload: dict[str, object] = {
        "event": "worker_failover",
        "from_worker_id": event.from_worker_id,
        "from_worker_label": event.from_worker_label,
        "to_worker_id": event.to_worker_id,
        "to_worker_label": event.to_worker_label,
        "reason": event.reason,
    }
    if include_slot_index:
        payload["slot_index"] = event.slot_index
    return payload


def _unavailable_mode_reason(mode: str, *, surface: str) -> str:
    if mode == "local":
        return (
            f"Live {surface} are unavailable in Local CPU mode. "
            "Attach a remote GPU Worker in Worker Pool or launch with 'daedalus ui --mock'."
        )
    return (
        "No remote GPU Worker is connected yet. "
        "Attach a Worker URL & token in Worker Pool or launch with 'daedalus ui --mock'."
    )


def probe_compare_availability(
    config: StudioConfig,
    registry: Registry,
    *,
    override_adapter: InferenceAdapter | SlotGenerator | None = None,
    worker_pool: WorkerPoolStore | None = None,
) -> tuple[bool, str, str | None]:
    """Read-only capability check for `/api/compare/plan` (never touches or evicts GPU VRAM)."""
    if override_adapter is not None:
        return True, config.mode, None
    if worker_pool is not None and worker_pool.state.entries:
        return True, "remote", None
    if config.mode == "mock":
        return True, "mock", None
    if config.mode in {"local", "remote"}:
        return False, config.mode, _unavailable_mode_reason(config.mode, surface="SDXL Comparisons")

    available, reason = probe_cuda_sdxl_availability()
    if not available:
        return False, "gpu", reason
    if not registry.base_models:
        return False, "gpu", "No Base Model is registered in the Registry."
    return True, "gpu", None


def probe_benchmark_availability(
    config: StudioConfig,
    registry: Registry,
    *,
    override_adapter: InferenceAdapter | SlotGenerator | None = None,
    override_scorer: ClipScorer | None = None,
    worker_pool: WorkerPoolStore | None = None,
) -> tuple[bool, str, str | None]:
    """Read-only capability check for `/api/benchmark/suites` (never touches or evicts GPU VRAM)."""
    if override_adapter is not None and override_scorer is not None:
        return True, config.mode, None
    if worker_pool is not None and worker_pool.state.entries:
        return True, "remote", None
    if config.mode == "mock":
        return True, "mock", None
    if config.mode in {"local", "remote"}:
        return (
            False,
            config.mode,
            _unavailable_mode_reason(config.mode, surface="CLIP Benchmarks"),
        )

    cuda_ok, cuda_reason = probe_cuda_sdxl_availability()
    if not cuda_ok:
        return False, "gpu", cuda_reason
    clip_ok, clip_reason = probe_openclip_availability()
    if not clip_ok:
        return False, "gpu", clip_reason
    if not registry.base_models:
        return False, "gpu", "No Base Model is registered in the Registry."
    return True, "gpu", None


def resolve_compare_adapter(
    config: StudioConfig,
    registry: Registry,
    *,
    slots: Sequence[ResolvedSlot] = (),
    override_adapter: InferenceAdapter | SlotGenerator | None = None,
    worker_pool: WorkerPoolStore | None = None,
    gpu_cache: GpuBackendCache | None = None,
    failover_sink: list[WorkerFailoverEvent] | None = None,
) -> tuple[InferenceAdapter | SlotGenerator | None, str, str | None]:
    """Resolve the active inference adapter for `/api/compare` based on mode & Worker Pool."""
    if override_adapter is not None:
        return override_adapter, config.mode, None
    if worker_pool is not None and worker_pool.state.entries:
        on_failover = failover_sink.append if failover_sink is not None else None
        remote = RemoteWorkerAdapter(worker_pool, on_failover=on_failover)
        return remote, "remote", None
    if config.mode == "mock":
        return MockAdapter(), "mock", None
    if config.mode in {"local", "remote"}:
        return None, config.mode, _unavailable_mode_reason(config.mode, surface="SDXL Comparisons")

    available, reason = probe_cuda_sdxl_availability()
    if not available:
        return None, "gpu", reason
    cache = gpu_cache if gpu_cache is not None else GpuBackendCache()
    try:
        gpu_adapter = cache.resolve_sdxl_adapter_for_slots(slots, registry)
        return gpu_adapter, "gpu", None
    except (MissingGpuRuntimeError, MissingGpuDependenciesError, InferenceError) as exc:
        return None, "gpu", str(exc)


def resolve_benchmark_backends(
    config: StudioConfig,
    registry: Registry,
    *,
    slots: Sequence[ResolvedSlot] = (),
    override_adapter: InferenceAdapter | SlotGenerator | None = None,
    override_scorer: ClipScorer | None = None,
    worker_pool: WorkerPoolStore | None = None,
    gpu_cache: GpuBackendCache | None = None,
    failover_sink: list[WorkerFailoverEvent] | None = None,
) -> tuple[InferenceAdapter | SlotGenerator | None, ClipScorer | None, str, str | None]:
    """Resolve the active inference adapter and CLIP scorer for `/api/benchmark`."""
    if override_adapter is not None and override_scorer is not None:
        return override_adapter, override_scorer, config.mode, None
    if worker_pool is not None and worker_pool.state.entries:
        on_failover = failover_sink.append if failover_sink is not None else None
        remote_adapter = RemoteWorkerAdapter(worker_pool, on_failover=on_failover)
        remote_scorer = RemoteWorkerClipScorer(worker_pool, on_failover=on_failover)
        return remote_adapter, remote_scorer, "remote", None
    if config.mode == "mock":
        return MockAdapter(), MockClipScorer(), "mock", None
    if config.mode in {"local", "remote"}:
        return (
            None,
            None,
            config.mode,
            _unavailable_mode_reason(config.mode, surface="CLIP Benchmarks"),
        )

    cuda_ok, cuda_reason = probe_cuda_sdxl_availability()
    if not cuda_ok:
        return None, None, "gpu", cuda_reason
    clip_ok, clip_reason = probe_openclip_availability()
    if not clip_ok:
        return None, None, "gpu", clip_reason

    cache = gpu_cache if gpu_cache is not None else GpuBackendCache()
    try:
        gpu_adapter = cache.resolve_sdxl_adapter_for_slots(slots, registry)
        gpu_scorer = cache.get_clip_scorer(evict=False)
        return gpu_adapter, gpu_scorer, "gpu", None
    except (
        MissingGpuRuntimeError,
        MissingGpuDependenciesError,
        InferenceError,
        EvaluationError,
    ) as exc:
        return None, None, "gpu", str(exc)
