"""Discrete Worker `/v1/generate` codecs, FastAPI router, and RemoteWorkerAdapter (ADR-0003)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Body, HTTPException
from PIL import Image

from daedalus.inference.mock import MockAdapter
from daedalus.inference.planner import (
    parse_slot_spec,
    resolve_slot_spec,
    validate_generation_parameters,
)
from daedalus.inference.records import (
    ComparisonValidationError,
    InferenceAdapter,
    InferenceError,
    ResolvedSlot,
    SlotGenerationRequest,
    SlotGenerationResult,
)
from daedalus.inference.sdxl import SdxlCudaAdapter
from daedalus.registry import BaseModel, Registry
from daedalus.workers.codec import decode_image_base64_png, encode_image_base64_png
from daedalus.workers.gpu_cache import GpuBackendCache, is_cuda_oom_error
from daedalus.workers.pool import active_worker_entry, validate_worker_timeout
from daedalus.workers.records import (
    DEFAULT_WORKER_TIMEOUT_SECONDS,
    WorkerEndpoint,
    WorkerFailoverEvent,
    WorkerPoolState,
)
from daedalus.workers.store import WorkerPoolStore


def serialize_slot_request(request: SlotGenerationRequest) -> dict[str, object]:
    """Serialize a validated SlotGenerationRequest into the Worker `/v1/generate` JSON payload."""
    return {
        "slot_index": request.slot.slot_index,
        "label": request.slot.label,
        "base_model_id": request.slot.base_model.id,
        "adapters": [
            {"adapter_id": a.adapter.id, "strength": float(a.strength)}
            for a in request.slot.adapters
        ],
        "prompt": request.prompt,
        "negative_prompt": request.negative_prompt,
        "seed": request.seed,
        "steps": request.steps,
        "guidance_scale": float(request.guidance_scale),
        "resolution": request.resolution,
        "capture_strip": bool(request.capture_strip),
        "apply_trigger_words": bool(request.apply_trigger_words),
    }


def parse_slot_request_payload(
    raw: Mapping[str, Any],
    registry: Registry,
) -> SlotGenerationRequest:
    """Validate an incoming `/v1/generate` payload against the Registry at the HTTP seam."""
    if not isinstance(raw, Mapping):
        raise ComparisonValidationError("Request body must be a JSON object.")

    slot_index = raw.get("slot_index", 0)
    if isinstance(slot_index, bool) or not isinstance(slot_index, int) or slot_index < 0:
        raise ComparisonValidationError("slot_index must be an integer >= 0.")

    params = validate_generation_parameters(
        prompt=raw.get("prompt", ""),
        negative_prompt=raw.get("negative_prompt", ""),
        seed=raw.get("seed", 42),
        steps=raw.get("steps", 25),
        guidance_scale=raw.get("guidance_scale", 7.5),
        resolution=raw.get("resolution", 768),
        capture_strip=raw.get("capture_strip", False),
        apply_trigger_words=raw.get("apply_trigger_words", True),
    )
    slot_spec = parse_slot_spec(raw)
    resolved_slot = resolve_slot_spec(
        slot_spec,
        registry,
        slot_index=slot_index,
        default_apply_trigger_words=params.apply_trigger_words,
    )

    return SlotGenerationRequest(
        slot=resolved_slot,
        prompt=params.prompt,
        negative_prompt=params.negative_prompt,
        seed=params.seed,
        steps=params.steps,
        guidance_scale=params.guidance_scale,
        resolution=params.resolution,
        capture_strip=params.capture_strip,
        apply_trigger_words=resolved_slot.apply_trigger_words,
    )


def serialize_slot_result(
    result: SlotGenerationResult,
    request: SlotGenerationRequest,
    *,
    worker_mode: str,
) -> dict[str, object]:
    """Serialize a single-Slot generation result into the Worker `/v1/generate` JSON response."""
    width, height = result.image.size
    return {
        "slot_index": result.slot.slot_index,
        "label": result.slot.label,
        "worker_label": result.worker_label,
        "width": width,
        "height": height,
        "elapsed_seconds": result.elapsed_seconds,
        "image_png_base64": encode_image_base64_png(result.image),
        "strip_png_base64": (
            encode_image_base64_png(result.strip_image)
            if result.strip_image is not None
            else None
        ),
        "metadata": {
            "base_model_id": request.slot.base_model.id,
            "adapters": [
                {"adapter_id": a.adapter.id, "strength": a.strength}
                for a in request.slot.adapters
            ],
            "seed": request.seed,
            "steps": request.steps,
            "guidance_scale": request.guidance_scale,
            "resolution": request.resolution,
            "capture_strip": request.capture_strip,
            "apply_trigger_words": request.apply_trigger_words,
            "mode": worker_mode,
        },
    }


def parse_slot_result_payload(
    payload: Mapping[str, Any],
    slot: ResolvedSlot,
    *,
    fallback_worker_label: str,
) -> SlotGenerationResult:
    """Parse and decode a Worker `/v1/generate` JSON response into a SlotGenerationResult."""
    if not isinstance(payload, Mapping):
        raise InferenceError("Worker `/v1/generate` response must be a JSON object.")

    image_b64 = payload.get("image_png_base64")
    if not isinstance(image_b64, str):
        raise InferenceError("Worker response missing 'image_png_base64'.")
    try:
        image = decode_image_base64_png(image_b64)
    except ValueError as exc:
        raise InferenceError(str(exc)) from exc

    strip_b64 = payload.get("strip_png_base64")
    strip_image: Image.Image | None = None
    if strip_b64 is not None:
        if not isinstance(strip_b64, str):
            raise InferenceError("Worker response 'strip_png_base64' must be a string or null.")
        try:
            strip_image = decode_image_base64_png(strip_b64)
        except ValueError as exc:
            raise InferenceError(str(exc)) from exc

    elapsed_raw = payload.get("elapsed_seconds", 0.0)
    elapsed_seconds = (
        float(elapsed_raw)
        if isinstance(elapsed_raw, (int, float)) and not isinstance(elapsed_raw, bool)
        else 0.0
    )

    worker_label_raw = payload.get("worker_label")
    worker_label = (
        worker_label_raw.strip()
        if isinstance(worker_label_raw, str) and worker_label_raw.strip()
        else fallback_worker_label
    )

    return SlotGenerationResult(
        slot=slot,
        image=image,
        strip_image=strip_image,
        elapsed_seconds=round(elapsed_seconds, 3),
        worker_label=worker_label,
    )


def create_generate_router(
    *,
    registry: Registry,
    adapter: InferenceAdapter | None = None,
    gpu_cache: GpuBackendCache | None = None,
    mock: bool = False,
    worker_mode: str = "gpu",
    worker_label: str = "worker-cuda-sdxl",
    primary_base: BaseModel | None = None,
) -> APIRouter:
    """Create the discrete Worker SDXL generation router (mounted at `/v1/generate`)."""
    static_adapter: InferenceAdapter | None = adapter
    if static_adapter is None and mock:
        static_adapter = MockAdapter(worker_label=worker_label)
    elif static_adapter is None and gpu_cache is None:
        static_adapter = SdxlCudaAdapter(base_model=primary_base, worker_label=worker_label)

    router = APIRouter(tags=["generate"])

    @router.post("/generate")
    def worker_generate(
        payload: Annotated[dict[str, Any], Body()],
    ) -> dict[str, object]:
        try:
            slot_request = parse_slot_request_payload(payload, registry)
        except ComparisonValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            if static_adapter is not None:
                result = static_adapter.generate_slot(slot_request)
            else:
                assert gpu_cache is not None
                with gpu_cache.execution_lock:
                    active_adapter = gpu_cache.get_sdxl_adapter(
                        slot_request.slot.base_model,
                        evict=True,
                        evict_clip=False,
                    )
                    try:
                        result = active_adapter.generate_slot(slot_request)
                    except Exception as exc:
                        if not is_cuda_oom_error(exc):
                            raise
                        gpu_cache.evict_clip_scorer()
                        result = active_adapter.generate_slot(slot_request)
        except InferenceError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Worker inference failed: {exc}",
            ) from exc

        return serialize_slot_result(result, slot_request, worker_mode=worker_mode)

    return router


class RemoteWorkerAdapter:
    """InferenceAdapter dispatching one short HTTP POST per Slot via WorkerPoolStore."""

    def __init__(
        self,
        pool: WorkerPoolStore | WorkerPoolState | Sequence[WorkerEndpoint],
        *,
        timeout_seconds: float = DEFAULT_WORKER_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
        on_failover: Callable[[WorkerFailoverEvent], None] | None = None,
    ) -> None:
        self._timeout_seconds = validate_worker_timeout(timeout_seconds)
        self._pool_store = (
            pool if isinstance(pool, WorkerPoolStore) else WorkerPoolStore(pool, client=client)
        )
        self._client = client
        self._on_failover = on_failover

    @property
    def pool_store(self) -> WorkerPoolStore:
        """Return the shared WorkerPoolStore backing this adapter."""
        return self._pool_store

    @property
    def pool_state(self) -> WorkerPoolState:
        """Return the current immutable WorkerPoolState snapshot from the shared store."""
        return self._pool_store.state

    @property
    def label(self) -> str:
        active = active_worker_entry(self._pool_store.state)
        return active.endpoint.label if active is not None else "remote-worker-pool"

    def generate_slot(self, request: SlotGenerationRequest) -> SlotGenerationResult:
        """Execute ONE Slot via HTTP POST, failing over automatically on Worker failure."""
        resp = self._pool_store.post_json(
            path="/v1/generate",
            payload=serialize_slot_request(request),
            timeout_seconds=self._timeout_seconds,
            client=self._client,
            on_failover=self._on_failover,
            slot_index=request.slot.slot_index,
            operation_label="Slot generation",
            non_retriable_error=lambda ep, status, detail: InferenceError(
                f"Worker '{ep.label}' rejected Slot {request.slot.slot_index} "
                f"(HTTP {status}): {detail}"
            ),
        )
        result = parse_slot_result_payload(
            resp.data,
            request.slot,
            fallback_worker_label=resp.endpoint.label,
        )
        if resp.endpoint.label and result.worker_label != resp.endpoint.label:
            result = replace(result, worker_label=resp.endpoint.label)
        return result
