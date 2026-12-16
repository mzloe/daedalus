"""Unified read-only availability probing and execution backend resolution for Studio and CLI."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from daedalus.registry import Registry
from daedalus.workers.gpu_cache import GpuBackendCache
from daedalus.workers.records import WorkerFailoverEvent
from daedalus.workers.store import WorkerPoolStore

if TYPE_CHECKING:
    from daedalus.evaluation.records import ClipScorer
    from daedalus.inference.engine import SlotGenerator
    from daedalus.inference.records import InferenceAdapter, ResolvedSlot

FailoverDrainFn = Callable[[], tuple[WorkerFailoverEvent, ...]]


@dataclass(frozen=True)
class ExecutionAvailability:
    """Read-only capability probe outcome (zero VRAM mutation or cache eviction)."""

    available: bool
    effective_mode: str
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class ResolvedExecutionBackends:
    """Resolved execution adapter, optional CLIP scorer, mode, and isolated failover drainer."""

    adapter: InferenceAdapter | SlotGenerator | None
    scorer: ClipScorer | None
    effective_mode: str
    unavailable_reason: str | None
    drain_failovers: FailoverDrainFn | None = None
    uses_request_failover_sink: bool = False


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


def _make_request_failover_sink() -> tuple[list[WorkerFailoverEvent], FailoverDrainFn]:
    events: list[WorkerFailoverEvent] = []

    def _drain() -> tuple[WorkerFailoverEvent, ...]:
        if not events:
            return ()
        drained = tuple(events)
        events.clear()
        return drained

    return events, _drain


def probe_execution_availability(
    mode: str,
    registry: Registry,
    *,
    worker_pool: WorkerPoolStore | None = None,
    override_adapter: InferenceAdapter | SlotGenerator | None = None,
    override_scorer: ClipScorer | None = None,
    require_scorer: bool = False,
    surface: str | None = None,
) -> ExecutionAvailability:
    """Read-only availability probe for Comparison or Benchmark execution (zero VRAM mutation)."""
    resolved_surface = surface or ("CLIP Benchmarks" if require_scorer else "SDXL Comparisons")

    if require_scorer:
        if override_adapter is not None and override_scorer is not None:
            return ExecutionAvailability(True, mode, None)
    elif override_adapter is not None:
        return ExecutionAvailability(True, mode, None)

    if worker_pool is not None and worker_pool.state.entries:
        return ExecutionAvailability(True, "remote", None)

    if mode == "mock":
        return ExecutionAvailability(True, "mock", None)

    if mode in {"local", "remote"}:
        return ExecutionAvailability(
            False,
            mode,
            _unavailable_mode_reason(mode, surface=resolved_surface),
        )

    from daedalus.inference import probe_cuda_sdxl_availability

    cuda_ok, cuda_reason = probe_cuda_sdxl_availability()
    if not cuda_ok:
        return ExecutionAvailability(False, "gpu", cuda_reason)

    if require_scorer:
        from daedalus.evaluation import probe_openclip_availability

        clip_ok, clip_reason = probe_openclip_availability()
        if not clip_ok:
            return ExecutionAvailability(False, "gpu", clip_reason)

    if not registry.base_models:
        return ExecutionAvailability(False, "gpu", "No Base Model is registered in the Registry.")
    return ExecutionAvailability(True, "gpu", None)


def resolve_execution_backends(
    mode: str,
    registry: Registry,
    *,
    slots: Sequence[ResolvedSlot] = (),
    worker_pool: WorkerPoolStore | None = None,
    gpu_cache: GpuBackendCache | None = None,
    override_adapter: InferenceAdapter | SlotGenerator | None = None,
    override_scorer: ClipScorer | None = None,
    require_scorer: bool = False,
    surface: str | None = None,
) -> ResolvedExecutionBackends:
    """Resolve active execution adapter(s), optional scorer, and an isolated failover drainer."""
    from daedalus.evaluation import (
        EvaluationError,
        MockClipScorer,
        RemoteWorkerClipScorer,
        probe_openclip_availability,
    )
    from daedalus.inference import (
        InferenceError,
        MissingGpuRuntimeError,
        MockAdapter,
        RemoteWorkerAdapter,
        probe_cuda_sdxl_availability,
    )
    from daedalus.lora.errors import MissingGpuDependenciesError

    resolved_surface = surface or ("CLIP Benchmarks" if require_scorer else "SDXL Comparisons")

    if require_scorer:
        if override_adapter is not None and override_scorer is not None:
            return ResolvedExecutionBackends(
                adapter=override_adapter,
                scorer=override_scorer,
                effective_mode=mode,
                unavailable_reason=None,
            )
    elif override_adapter is not None:
        return ResolvedExecutionBackends(
            adapter=override_adapter,
            scorer=override_scorer,
            effective_mode=mode,
            unavailable_reason=None,
        )

    if worker_pool is not None and worker_pool.state.entries:
        sink, drainer = _make_request_failover_sink()
        remote_adapter = RemoteWorkerAdapter(worker_pool, on_failover=sink.append)
        remote_scorer = (
            RemoteWorkerClipScorer(worker_pool, on_failover=sink.append)
            if require_scorer
            else None
        )
        return ResolvedExecutionBackends(
            adapter=remote_adapter,
            scorer=remote_scorer,
            effective_mode="remote",
            unavailable_reason=None,
            drain_failovers=drainer,
            uses_request_failover_sink=True,
        )

    if mode == "mock":
        return ResolvedExecutionBackends(
            adapter=MockAdapter(),
            scorer=MockClipScorer() if require_scorer else None,
            effective_mode="mock",
            unavailable_reason=None,
        )

    if mode in {"local", "remote"}:
        return ResolvedExecutionBackends(
            adapter=None,
            scorer=None,
            effective_mode=mode,
            unavailable_reason=_unavailable_mode_reason(mode, surface=resolved_surface),
        )

    cuda_ok, cuda_reason = probe_cuda_sdxl_availability()
    if not cuda_ok:
        return ResolvedExecutionBackends(
            adapter=None,
            scorer=None,
            effective_mode="gpu",
            unavailable_reason=cuda_reason,
        )
    if require_scorer:
        clip_ok, clip_reason = probe_openclip_availability()
        if not clip_ok:
            return ResolvedExecutionBackends(
                adapter=None,
                scorer=None,
                effective_mode="gpu",
                unavailable_reason=clip_reason,
            )

    cache = gpu_cache if gpu_cache is not None else GpuBackendCache()
    try:
        gpu_adapter = cache.resolve_sdxl_adapter_for_slots(slots, registry)
        gpu_scorer = cache.get_clip_scorer(evict=False) if require_scorer else None
        return ResolvedExecutionBackends(
            adapter=gpu_adapter,
            scorer=gpu_scorer,
            effective_mode="gpu",
            unavailable_reason=None,
        )
    except (
        MissingGpuRuntimeError,
        MissingGpuDependenciesError,
        InferenceError,
        EvaluationError,
    ) as exc:
        return ResolvedExecutionBackends(
            adapter=None,
            scorer=None,
            effective_mode="gpu",
            unavailable_reason=str(exc),
        )
