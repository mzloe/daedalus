"""Shared process-level GPU backend cache with clean VRAM eviction across SDXL and CLIP."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from daedalus.registry import BaseModel, Registry

if TYPE_CHECKING:
    from daedalus.evaluation.scorers import OpenClipScorer
    from daedalus.inference.engine import SlotGenerator
    from daedalus.inference.records import (
        InferenceAdapter,
        ResolvedSlot,
        SlotGenerationRequest,
        SlotGenerationResult,
    )
    from daedalus.inference.sdxl import SdxlCudaAdapter


def _default_sdxl_adapter_factory(base_model: BaseModel) -> SdxlCudaAdapter:
    import daedalus.inference as inference_mod

    return inference_mod.SdxlCudaAdapter(base_model=base_model)


def _default_clip_scorer_factory() -> OpenClipScorer:
    import daedalus.evaluation as evaluation_mod

    return evaluation_mod.OpenClipScorer()


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Return True when an exception indicates GPU/CUDA out-of-memory exhaustion."""
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = type(cur).__name__
        if name == "OutOfMemoryError":
            return True
        msg = str(cur).lower()
        if "out of memory" in msg and ("cuda" in msg or "gpu" in msg or "mps" in msg):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


class GpuBackendCache:
    """Thread-safe local GPU backend cache shared by Studio and CLI with VRAM eviction."""

    def __init__(
        self,
        *,
        adapter_factory: Callable[[BaseModel], SdxlCudaAdapter] | None = None,
        scorer_factory: Callable[[], OpenClipScorer] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._execution_lock = threading.Lock()
        self._sdxl_adapters: dict[str, SdxlCudaAdapter] = {}
        self._clip_scorer: OpenClipScorer | None = None
        self._adapter_factory = adapter_factory or _default_sdxl_adapter_factory
        self._scorer_factory = scorer_factory or _default_clip_scorer_factory

    @property
    def execution_lock(self) -> threading.Lock:
        """Per-Worker GPU execution lock serializing generate/score and OOM eviction.

        Kept separate from ``_lock`` so lightweight ``/health`` probes never stall
        behind an active inference or scoring call. Worker route handlers acquire
        ``execution_lock`` around cache lookups, execution, and OOM eviction; when
        holding both locks, always acquire ``execution_lock`` before ``_lock``.
        """
        return self._execution_lock

    @property
    def cached_base_model_ids(self) -> tuple[str, ...]:
        """Return Base Model IDs currently cached in this holder."""
        with self._lock:
            return tuple(self._sdxl_adapters.keys())

    def _evict_sdxl_locked(self, *, keep_base_model_id: str | None = None) -> None:
        for existing_id, existing_adapter in self._sdxl_adapters.items():
            if existing_id != keep_base_model_id and existing_adapter.is_loaded:
                existing_adapter.unload_pipeline()

    def _evict_clip_locked(self) -> None:
        if self._clip_scorer is not None and self._clip_scorer.is_loaded:
            self._clip_scorer.unload()

    def evict_sdxl_pipelines(self, *, keep_base_model_id: str | None = None) -> None:
        """Unload resident SDXL pipelines from GPU VRAM (optionally keeping one Base Model)."""
        with self._lock:
            self._evict_sdxl_locked(keep_base_model_id=keep_base_model_id)

    def evict_clip_scorer(self) -> None:
        """Unload a resident OpenCLIP scorer from GPU VRAM if loaded."""
        with self._lock:
            self._evict_clip_locked()

    def unload_all(self) -> None:
        """Release all loaded SDXL pipelines and OpenCLIP scorer models from GPU VRAM."""
        with self._lock:
            self._evict_sdxl_locked()
            self._evict_clip_locked()

    def get_sdxl_adapter(
        self,
        base_model: BaseModel,
        *,
        evict: bool = True,
        evict_clip: bool = True,
    ) -> SdxlCudaAdapter:
        """Return cached SdxlCudaAdapter; optionally evict CLIP & other SDXL pipelines."""
        with self._lock:
            if evict:
                if evict_clip:
                    self._evict_clip_locked()
                self._evict_sdxl_locked(keep_base_model_id=base_model.id)
            cached = self._sdxl_adapters.get(base_model.id)
            if cached is None:
                cached = self._adapter_factory(base_model)
                self._sdxl_adapters[base_model.id] = cached
            return cached

    def has_loaded_sdxl_pipeline(self) -> bool:
        """Return True if any cached SDXL adapter currently holds a loaded GPU pipeline."""
        with self._lock:
            return any(adapter.is_loaded for adapter in self._sdxl_adapters.values())

    def resolve_sdxl_adapter_for_slots(
        self,
        slots: Sequence[ResolvedSlot],
        registry: Registry,
    ) -> InferenceAdapter | SlotGenerator:
        """Resolve local GPU adapter(s) for Slots without evicting resident VRAM eagerly."""
        from daedalus.inference.records import InferenceError

        requested: list[BaseModel] = []
        seen_ids: set[str] = set()
        for slot in slots:
            if slot.base_model.id not in seen_ids:
                seen_ids.add(slot.base_model.id)
                requested.append(slot.base_model)

        if not requested:
            if not registry.base_models:
                raise InferenceError("No Base Model is registered in the Registry.")
            return self.get_sdxl_adapter(registry.base_models[0], evict=False)

        if len(requested) == 1:
            return self.get_sdxl_adapter(requested[0], evict=False)

        for base_model in requested:
            self.get_sdxl_adapter(base_model, evict=False)

        def _dispatch_by_base_model(request: SlotGenerationRequest) -> SlotGenerationResult:
            return self.get_sdxl_adapter(request.slot.base_model, evict=True).generate_slot(request)

        return _dispatch_by_base_model

    def get_clip_scorer(self, *, evict: bool = True) -> OpenClipScorer:
        """Return cached OpenClipScorer; optionally evict resident SDXL pipelines to free VRAM."""
        with self._lock:
            if evict:
                self._evict_sdxl_locked()
            if self._clip_scorer is None:
                self._clip_scorer = self._scorer_factory()
            return self._clip_scorer
