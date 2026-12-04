"""Thin FastAPI router for live N-way Comparisons, NDJSON streaming, and Blind Mode updates."""

from __future__ import annotations

import base64
import io
import json
import math
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from typing import Annotated, Any, cast

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image

from daedalus.inference import (
    ALLOWED_RESOLUTIONS,
    AdapterWeight,
    ComparisonOutcome,
    ComparisonPlan,
    ComparisonRequest,
    ComparisonValidationError,
    InferenceAdapter,
    InferenceError,
    MissingGpuRuntimeError,
    MockAdapter,
    RemoteWorkerAdapter,
    ResolutionPreset,
    SdxlCudaAdapter,
    SlotGenerationResult,
    SlotGenerator,
    SlotSpec,
    WorkerFailoverEvent,
    persist_blind_decision,
    plan_comparison,
    probe_cuda_sdxl_availability,
    run_comparison_stream,
    save_comparison_outcome,
)
from daedalus.lora.errors import MissingGpuDependenciesError
from daedalus.registry import Registry
from daedalus.runs import (
    RunPersistenceError,
    list_runs,
    validate_run_id,
)
from daedalus.ui.presenter import (
    find_run_by_id,
    serialize_run_detail,
    serialize_run_summary,
)
from daedalus.ui.records import StudioConfig
from daedalus.ui.routers.workers import WorkerPoolStore


def _image_to_png_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _parse_compare_request(raw: Mapping[str, Any]) -> ComparisonRequest:
    if not isinstance(raw, Mapping):
        raise ComparisonValidationError("Request body must be a JSON object.")

    raw_slots = raw.get("slots")
    if not isinstance(raw_slots, list):
        raise ComparisonValidationError("slots must be a JSON list of Slot objects.")

    parsed_slots: list[SlotSpec] = []
    for idx, item in enumerate(raw_slots):
        if not isinstance(item, Mapping):
            raise ComparisonValidationError(f"slots[{idx}] must be an object.")
        base_model_id = item.get("base_model_id")
        if not isinstance(base_model_id, str) or not base_model_id.strip():
            raise ComparisonValidationError(
                f"slots[{idx}].base_model_id must be a non-empty string."
            )
        raw_adapters = item.get("adapters", [])
        if raw_adapters is None:
            raw_adapters = []
        if not isinstance(raw_adapters, list):
            raise ComparisonValidationError(f"slots[{idx}].adapters must be a list.")

        adapters: list[AdapterWeight] = []
        for a_idx, raw_a in enumerate(raw_adapters):
            if not isinstance(raw_a, Mapping):
                raise ComparisonValidationError(
                    f"slots[{idx}].adapters[{a_idx}] must be an object."
                )
            adapter_id = raw_a.get("adapter_id")
            strength = raw_a.get("strength")
            if not isinstance(adapter_id, str) or not adapter_id.strip():
                raise ComparisonValidationError(
                    f"slots[{idx}].adapters[{a_idx}].adapter_id must be a non-empty string."
                )
            if isinstance(strength, bool) or not isinstance(strength, (int, float)):
                raise ComparisonValidationError(
                    f"slots[{idx}].adapters[{a_idx}].strength must be a number."
                )
            adapters.append(AdapterWeight(adapter_id=adapter_id.strip(), strength=float(strength)))

        label_raw = item.get("label")
        if label_raw is not None and not isinstance(label_raw, str):
            raise ComparisonValidationError(f"slots[{idx}].label must be a string or null.")

        parsed_slots.append(
            SlotSpec(
                base_model_id=base_model_id.strip(),
                adapters=tuple(adapters),
                label=label_raw,
            )
        )

    prompt = raw.get("prompt", "")
    negative_prompt = raw.get("negative_prompt", "")
    seed_raw = raw.get("seed", 42)
    steps_raw = raw.get("steps", 25)
    guidance_raw = raw.get("guidance_scale", 7.5)
    resolution_raw = raw.get("resolution", 768)
    capture_strip = raw.get("capture_strip", False)
    blind_mode = raw.get("blind_mode", False)
    blind_seed_raw = raw.get("blind_seed")
    title = raw.get("title")

    if not isinstance(capture_strip, bool):
        raise ComparisonValidationError("capture_strip must be a boolean.")
    if not isinstance(blind_mode, bool):
        raise ComparisonValidationError("blind_mode must be a boolean.")
    if title is not None and not isinstance(title, str):
        raise ComparisonValidationError("title must be a string or null.")
    if not isinstance(prompt, str):
        raise ComparisonValidationError("prompt must be a string.")
    if not isinstance(negative_prompt, str):
        raise ComparisonValidationError("negative_prompt must be a string.")
    if isinstance(seed_raw, bool) or not isinstance(seed_raw, int) or seed_raw < 0:
        raise ComparisonValidationError("seed must be an integer >= 0.")
    if isinstance(steps_raw, bool) or not isinstance(steps_raw, int) or not (1 <= steps_raw <= 150):
        raise ComparisonValidationError("steps must be an integer between 1 and 150.")
    if (
        isinstance(guidance_raw, bool)
        or not isinstance(guidance_raw, (int, float))
        or not math.isfinite(float(guidance_raw))
        or not (0.0 <= float(guidance_raw) <= 30.0)
    ):
        raise ComparisonValidationError(
            "guidance_scale must be a finite number between 0.0 and 30.0."
        )
    if (
        isinstance(resolution_raw, bool)
        or not isinstance(resolution_raw, int)
        or resolution_raw not in ALLOWED_RESOLUTIONS
    ):
        raise ComparisonValidationError(
            "resolution must be 768 or 1024 (Fast 768px or HD 1024px preset)."
        )
    if blind_seed_raw is not None and (
        isinstance(blind_seed_raw, bool) or not isinstance(blind_seed_raw, int)
    ):
        raise ComparisonValidationError("blind_seed must be an integer or null.")

    resolution = cast(ResolutionPreset, resolution_raw)

    return ComparisonRequest(
        prompt=prompt,
        negative_prompt=negative_prompt,
        seed=seed_raw,
        steps=steps_raw,
        guidance_scale=float(guidance_raw),
        resolution=resolution,
        capture_strip=capture_strip,
        blind_mode=blind_mode,
        blind_seed=blind_seed_raw,
        title=title,
        slots=tuple(parsed_slots),
    )


def _resolve_adapter(
    config: StudioConfig,
    registry: Registry,
    override_adapter: InferenceAdapter | SlotGenerator | None,
    worker_pool: WorkerPoolStore | None,
    *,
    gpu_cache: list[SdxlCudaAdapter | None] | None = None,
    failover_sink: list[WorkerFailoverEvent] | None = None,
) -> tuple[InferenceAdapter | SlotGenerator | None, str, str | None]:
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
    if config.mode == "local":
        return (
            None,
            "local",
            (
                "Live SDXL Comparisons are unavailable in Local CPU mode. "
                "Attach a remote GPU Worker in Worker Pool or launch with 'daedalus ui --mock'."
            ),
        )
    if config.mode == "remote":
        return (
            None,
            "remote",
            (
                "No remote GPU Worker is connected yet. "
                "Attach a Worker URL & token in Worker Pool or launch with 'daedalus ui --mock'."
            ),
        )
    available, reason = probe_cuda_sdxl_availability()
    if not available:
        return None, "gpu", reason
    try:
        if gpu_cache is not None and gpu_cache[0] is not None:
            return gpu_cache[0], "gpu", None
        primary_base = registry.base_models[0] if registry.base_models else None
        gpu_adapter = SdxlCudaAdapter(base_model=primary_base)
        if gpu_cache is not None:
            gpu_cache[0] = gpu_adapter
        return gpu_adapter, "gpu", None
    except (MissingGpuRuntimeError, MissingGpuDependenciesError, InferenceError) as exc:
        return None, "gpu", str(exc)


def _serialize_plan(
    plan: ComparisonPlan,
    *,
    mode: str,
    execution_available: bool,
    unavailable_reason: str | None,
) -> dict[str, object]:
    return {
        "title": plan.title,
        "prompt": plan.prompt,
        "negative_prompt": plan.negative_prompt,
        "seed": plan.seed,
        "steps": plan.steps,
        "guidance_scale": plan.guidance_scale,
        "resolution": plan.resolution,
        "capture_strip": plan.capture_strip,
        "mode": mode,
        "execution_available": execution_available,
        "unavailable_reason": unavailable_reason,
        "slots": [
            {
                "slot_index": slot.slot_index,
                "label": slot.label,
                "base_model_id": slot.base_model.id,
                "adapters": [
                    {"adapter_id": a.adapter.id, "strength": a.strength} for a in slot.adapters
                ],
            }
            for slot in plan.slots
        ],
        "blind_state": {
            "enabled": plan.blind.enabled,
            "display_order": list(plan.blind.display_order),
            "anonymous_labels": list(plan.blind.anonymous_labels),
            "winner_anonymous_label": plan.blind.winner_anonymous_label,
            "winner_slot_index": plan.blind.winner_slot_index,
            "revealed": plan.blind.revealed,
        },
    }


def _ndjson_line(payload: Mapping[str, object]) -> str:
    return json.dumps(payload, separators=(",", ":")) + "\n"


def create_compare_router(
    config: StudioConfig,
    registry: Registry,
    *,
    adapter: InferenceAdapter | SlotGenerator | None = None,
    worker_pool: WorkerPoolStore | None = None,
) -> APIRouter:
    """Create the FastAPI router mounted at `/api/compare`."""
    router = APIRouter(tags=["compare"])
    gpu_adapter_cache: list[SdxlCudaAdapter | None] = [None]

    @router.post("/plan")
    def api_compare_plan(
        payload: Annotated[dict[str, Any], Body()],
    ) -> dict[str, object]:
        try:
            req = _parse_compare_request(payload)
            plan = plan_comparison(req, registry)
        except ComparisonValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved_adapter, effective_mode, unavailable_reason = _resolve_adapter(
            config,
            registry,
            adapter,
            worker_pool,
            gpu_cache=gpu_adapter_cache,
        )
        return _serialize_plan(
            plan,
            mode=effective_mode,
            execution_available=resolved_adapter is not None,
            unavailable_reason=unavailable_reason,
        )

    @router.post("/run")
    def api_compare_run(
        payload: Annotated[dict[str, Any], Body()],
    ) -> StreamingResponse:
        try:
            req = _parse_compare_request(payload)
            plan = plan_comparison(req, registry)
        except ComparisonValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        failover_events: list[WorkerFailoverEvent] = []
        resolved_adapter, effective_mode, unavailable_reason = _resolve_adapter(
            config,
            registry,
            adapter,
            worker_pool,
            gpu_cache=gpu_adapter_cache,
            failover_sink=failover_events,
        )
        if resolved_adapter is None:
            raise HTTPException(
                status_code=503,
                detail=unavailable_reason
                or "No inference adapter is available for live Comparison execution.",
            )

        total_slots = len(plan.slots)

        def _event_stream() -> Iterator[str]:
            yield _ndjson_line(
                {
                    "event": "plan",
                    "plan": _serialize_plan(
                        plan,
                        mode=effective_mode,
                        execution_available=True,
                        unavailable_reason=None,
                    ),
                }
            )

            collected: list[SlotGenerationResult] = []
            stream = run_comparison_stream(plan, resolved_adapter)
            emitted_failovers = 0
            try:
                for slot in plan.slots:
                    yield _ndjson_line(
                        {
                            "event": "slot_started",
                            "slot_index": slot.slot_index,
                            "total_slots": total_slots,
                        }
                    )
                    result = next(stream)
                    while emitted_failovers < len(failover_events):
                        fo = failover_events[emitted_failovers]
                        emitted_failovers += 1
                        yield _ndjson_line(
                            {
                                "event": "worker_failover",
                                "slot_index": fo.slot_index,
                                "from_worker_id": fo.from_worker_id,
                                "from_worker_label": fo.from_worker_label,
                                "to_worker_id": fo.to_worker_id,
                                "to_worker_label": fo.to_worker_label,
                                "reason": fo.reason,
                            }
                        )
                    collected.append(result)
                    yield _ndjson_line(
                        {
                            "event": "slot_completed",
                            "slot_index": result.slot.slot_index,
                            "total_slots": total_slots,
                            "elapsed_seconds": result.elapsed_seconds,
                            "worker_label": result.worker_label,
                            "image_data_url": _image_to_png_data_url(result.image),
                            "strip_data_url": (
                                _image_to_png_data_url(result.strip_image)
                                if result.strip_image is not None
                                else None
                            ),
                            "error": result.error,
                        }
                    )

                created_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
                outcome = ComparisonOutcome(
                    plan=plan,
                    results=tuple(collected),
                    execution_mode=effective_mode,
                    created_at=created_at,
                )
                saved_record = save_comparison_outcome(
                    outcome,
                    runs_dir=config.runs_dir,
                    origin="local",
                )
                yield _ndjson_line(
                    {
                        "event": "run_saved",
                        "run_id": saved_record.manifest.run_id,
                        "run": serialize_run_detail(saved_record),
                        "summary": serialize_run_summary(saved_record),
                    }
                )
            except (InferenceError, RunPersistenceError, Exception) as exc:
                while emitted_failovers < len(failover_events):
                    fo = failover_events[emitted_failovers]
                    emitted_failovers += 1
                    yield _ndjson_line(
                        {
                            "event": "worker_failover",
                            "slot_index": fo.slot_index,
                            "from_worker_id": fo.from_worker_id,
                            "from_worker_label": fo.from_worker_label,
                            "to_worker_id": fo.to_worker_id,
                            "to_worker_label": fo.to_worker_label,
                            "reason": fo.reason,
                        }
                    )
                yield _ndjson_line(
                    {
                        "event": "error",
                        "detail": str(exc),
                        "completed_slots": len(collected),
                    }
                )

        return StreamingResponse(
            _event_stream(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/{run_id}/blind")
    def api_compare_blind_update(
        run_id: str,
        payload: Annotated[dict[str, Any], Body()],
    ) -> dict[str, object]:
        try:
            safe_run_id = validate_run_id(run_id)
        except RunPersistenceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        local_runs = list_runs(runs_dir=config.runs_dir, showcase_dir=None)
        record = find_run_by_id(local_runs, safe_run_id, origin="local")
        if record is None:
            # Check if user targeted a read-only showcase Run
            showcase_runs = list_runs(runs_dir=config.showcase_dir, showcase_dir=None)
            if find_run_by_id(showcase_runs, safe_run_id) is not None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Showcase Run '{safe_run_id}' is read-only.",
                )
            raise HTTPException(status_code=404, detail=f"Run '{safe_run_id}' not found.")

        winner_label = payload.get("winner_anonymous_label")
        winner_slot = payload.get("winner_slot_index")
        tie = payload.get("tie", False)
        reveal = payload.get("reveal")

        if winner_label is not None and not isinstance(winner_label, str):
            raise HTTPException(
                status_code=400,
                detail="winner_anonymous_label must be a string or null.",
            )
        if winner_slot is not None and (
            isinstance(winner_slot, bool) or not isinstance(winner_slot, int)
        ):
            raise HTTPException(
                status_code=400,
                detail="winner_slot_index must be an integer or null.",
            )
        if not isinstance(tie, bool):
            raise HTTPException(status_code=400, detail="tie must be a boolean.")
        if reveal is not None and not isinstance(reveal, bool):
            raise HTTPException(status_code=400, detail="reveal must be a boolean or null.")

        try:
            updated = persist_blind_decision(
                record,
                winner_anonymous_label=winner_label,
                winner_slot_index=winner_slot,
                tie=tie,
                reveal=reveal,
            )
        except (ComparisonValidationError, RunPersistenceError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return serialize_run_detail(updated)

    return router
