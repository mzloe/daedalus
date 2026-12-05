"""Shared NDJSON, image encoding, GPU cache, and execution-mode helpers for Studio routers."""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Callable, Mapping, Sequence

from PIL import Image

from daedalus.evaluation import (
    ClipScorer,
    EvaluationError,
    MockClipScorer,
    OpenClipScorer,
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
    SdxlCudaAdapter,
    SlotGenerationRequest,
    SlotGenerationResult,
    SlotGenerator,
    WorkerFailoverEvent,
    WorkerPoolState,
    probe_cuda_sdxl_availability,
)
from daedalus.lora.errors import MissingGpuDependenciesError
from daedalus.registry import BaseModel, Registry
from daedalus.ui.records import StudioConfig
from daedalus.ui.routers.workers import WorkerPoolStore


def image_to_png_data_url(image: Image.Image) -> str:
    """Encode a PIL Image as an inline `data:image/png;base64,...` URL."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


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


class GpuBackendCache:
    """Explicit cache holding local GPU SdxlCudaAdapters keyed by Base Model ID + OpenClipScorer."""

    def __init__(
        self,
        *,
        adapter_factory: Callable[[BaseModel], SdxlCudaAdapter] | None = None,
        scorer_factory: Callable[[], OpenClipScorer] | None = None,
    ) -> None:
        self._sdxl_adapters: dict[str, SdxlCudaAdapter] = {}
        self._clip_scorer: OpenClipScorer | None = None
        self._adapter_factory = adapter_factory or (lambda bm: SdxlCudaAdapter(base_model=bm))
        self._scorer_factory = scorer_factory or OpenClipScorer

    @property
    def cached_base_model_ids(self) -> tuple[str, ...]:
        """Return Base Model IDs currently cached in this holder."""
        return tuple(self._sdxl_adapters.keys())

    def get_sdxl_adapter(self, base_model: BaseModel) -> SdxlCudaAdapter:
        """Return the cached SdxlCudaAdapter, evicting other resident pipelines to cap VRAM."""
        for existing_id, existing_adapter in self._sdxl_adapters.items():
            if existing_id != base_model.id and existing_adapter.is_loaded:
                existing_adapter.unload_pipeline()
        cached = self._sdxl_adapters.get(base_model.id)
        if cached is None:
            cached = self._adapter_factory(base_model)
            self._sdxl_adapters[base_model.id] = cached
        return cached

    def resolve_sdxl_adapter_for_slots(
        self,
        slots: Sequence[ResolvedSlot],
        registry: Registry,
    ) -> InferenceAdapter | SlotGenerator:
        """Resolve a local GPU adapter matching the requested Slot Base Model(s)."""
        requested: list[BaseModel] = []
        seen_ids: set[str] = set()
        for slot in slots:
            if slot.base_model.id not in seen_ids:
                seen_ids.add(slot.base_model.id)
                requested.append(slot.base_model)

        if not requested:
            if not registry.base_models:
                raise InferenceError("No Base Model is registered in the Registry.")
            return self.get_sdxl_adapter(registry.base_models[0])

        if len(requested) == 1:
            return self.get_sdxl_adapter(requested[0])

        # Pre-populate cache entries for every requested Base Model and dispatch per Slot.
        for base_model in requested:
            self.get_sdxl_adapter(base_model)

        def _dispatch_by_base_model(request: SlotGenerationRequest) -> SlotGenerationResult:
            return self.get_sdxl_adapter(request.slot.base_model).generate_slot(request)

        return _dispatch_by_base_model

    def get_clip_scorer(self) -> OpenClipScorer:
        """Return the cached local OpenClipScorer, creating it on first request."""
        if self._clip_scorer is None:
            self._clip_scorer = self._scorer_factory()
        return self._clip_scorer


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
        remote = RemoteWorkerAdapter(
            worker_pool.state,
            client_factory=worker_pool.client_factory,
            on_failover=(failover_sink.append if failover_sink is not None else None),
            on_state_change=worker_pool.set_state,
        )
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
        remote_adapter: RemoteWorkerAdapter | None = None
        remote_scorer: RemoteWorkerClipScorer | None = None

        def _sync_pool_state(new_state: WorkerPoolState) -> None:
            worker_pool.set_state(new_state)
            if remote_adapter is not None:
                remote_adapter.set_pool_state(new_state)
            if remote_scorer is not None:
                remote_scorer.set_pool_state(new_state)

        initial_state = worker_pool.state
        remote_adapter = RemoteWorkerAdapter(
            initial_state,
            client_factory=worker_pool.client_factory,
            on_failover=(failover_sink.append if failover_sink is not None else None),
            on_state_change=_sync_pool_state,
        )
        remote_scorer = RemoteWorkerClipScorer(
            initial_state,
            client_factory=worker_pool.client_factory,
            on_failover=(failover_sink.append if failover_sink is not None else None),
            on_state_change=_sync_pool_state,
        )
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
        gpu_scorer = cache.get_clip_scorer()
        return gpu_adapter, gpu_scorer, "gpu", None
    except (
        MissingGpuRuntimeError,
        MissingGpuDependenciesError,
        InferenceError,
        EvaluationError,
    ) as exc:
        return None, None, "gpu", str(exc)
