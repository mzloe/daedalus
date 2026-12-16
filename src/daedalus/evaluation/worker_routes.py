"""FastAPI Worker CLIP scoring route (POST /v1/score) and pure codecs (ADR-0001, ADR-0003)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException

from daedalus.evaluation.records import (
    ClipScorer,
    ClipScoreRequest,
    ClipScoreResult,
    EvaluationError,
)
from daedalus.evaluation.scorers import MockClipScorer, OpenClipScorer
from daedalus.lora.centroid import load_centroid
from daedalus.lora.errors import LoraPipelineError
from daedalus.registry import Registry, find_style_adapter
from daedalus.workers.codec import decode_image_base64_png, encode_image_base64_png
from daedalus.workers.gpu_cache import GpuBackendCache, is_cuda_oom_error


def serialize_score_request(request: ClipScoreRequest) -> dict[str, object]:
    """Serialize a validated ClipScoreRequest into the Worker `/v1/score` JSON payload."""
    adapters = [
        {"adapter_id": aid, "strength": float(strength)}
        for aid, strength in zip(
            request.adapter_ids,
            request.adapter_strengths or (0.8,) * len(request.adapter_ids),
            strict=False,
        )
    ]
    return {
        "image_png_base64": encode_image_base64_png(request.image),
        "prompt": request.prompt,
        "style_centroid": (
            list(request.style_centroid) if request.style_centroid is not None else None
        ),
        "style_adapter_id": request.style_adapter_id,
        "slot_label": request.slot_label,
        "adapters": adapters,
    }


def _parse_optional_centroid(raw: object) -> tuple[float, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        raise EvaluationError("style_centroid must be a non-empty list of finite numbers or null.")
    values: list[float] = []
    norm_sq = 0.0
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise EvaluationError(f"style_centroid[{idx}] must be a finite number.")
        fval = float(item)
        if not math.isfinite(fval):
            raise EvaluationError(f"style_centroid[{idx}] must be finite.")
        values.append(fval)
        norm_sq += fval * fval
    if norm_sq <= 0.0:
        raise EvaluationError("style_centroid must not be a zero-norm vector.")
    return tuple(values)


def parse_score_request_payload(
    raw: Mapping[str, Any],
    registry: Registry,
    *,
    centroid_base_dir: Path | None = None,
) -> ClipScoreRequest:
    """Validate an incoming `/v1/score` payload at the HTTP boundary."""
    if not isinstance(raw, Mapping):
        raise EvaluationError("Request body must be a JSON object.")

    image_b64 = raw.get("image_png_base64")
    if not isinstance(image_b64, str) or not image_b64.strip():
        raise EvaluationError("image_png_base64 must be a non-empty base64 PNG string.")
    try:
        image = decode_image_base64_png(image_b64)
    except ValueError as exc:
        raise EvaluationError(str(exc)) from exc

    prompt_raw = raw.get("prompt")
    if not isinstance(prompt_raw, str) or not prompt_raw.strip():
        raise EvaluationError("prompt must be a non-empty string.")
    prompt = prompt_raw.strip()

    style_centroid = _parse_optional_centroid(raw.get("style_centroid"))

    style_adapter_id_raw = raw.get("style_adapter_id")
    style_adapter_id: str | None = None
    if style_adapter_id_raw is not None:
        if not isinstance(style_adapter_id_raw, str) or not style_adapter_id_raw.strip():
            raise EvaluationError("style_adapter_id must be a non-empty string or null.")
        style_adapter_id = style_adapter_id_raw.strip()
        adapter_obj = find_style_adapter(registry, style_adapter_id)
        if adapter_obj is None:
            raise EvaluationError(f"Unknown style_adapter_id '{style_adapter_id}'.")
        # If no inline centroid was sent, opportunistically load the registered centroid file
        if style_centroid is None and adapter_obj.centroid_path:
            candidate = Path(adapter_obj.centroid_path)
            if not candidate.is_absolute() and centroid_base_dir is not None:
                candidate = centroid_base_dir / candidate
            if candidate.is_file():
                try:
                    loaded = load_centroid(candidate)
                    style_centroid = loaded.vector
                except LoraPipelineError as exc:
                    raise EvaluationError(
                        f"Failed to load centroid for '{style_adapter_id}': {exc}"
                    ) from exc

    slot_label_raw = raw.get("slot_label", "")
    if slot_label_raw is None:
        slot_label = ""
    elif not isinstance(slot_label_raw, str):
        raise EvaluationError("slot_label must be a string or null.")
    else:
        slot_label = slot_label_raw.strip()

    raw_adapters = raw.get("adapters", [])
    if raw_adapters is None:
        raw_adapters = []
    if not isinstance(raw_adapters, list):
        raise EvaluationError("adapters must be a list of {adapter_id, strength} objects.")

    adapter_ids: list[str] = []
    adapter_strengths: list[float] = []
    for idx, item in enumerate(raw_adapters):
        if not isinstance(item, Mapping):
            raise EvaluationError(f"adapters[{idx}] must be an object.")
        aid = item.get("adapter_id")
        strength = item.get("strength", 0.8)
        if not isinstance(aid, str) or not aid.strip():
            raise EvaluationError(f"adapters[{idx}].adapter_id must be a non-empty string.")
        if (
            isinstance(strength, bool)
            or not isinstance(strength, (int, float))
            or not math.isfinite(float(strength))
            or not (0.0 <= float(strength) <= 1.0)
        ):
            raise EvaluationError(
                f"adapters[{idx}].strength must be a finite number in [0.0, 1.0]."
            )
        adapter_ids.append(aid.strip())
        adapter_strengths.append(float(strength))

    return ClipScoreRequest(
        image=image,
        prompt=prompt,
        style_centroid=style_centroid,
        style_adapter_id=style_adapter_id,
        slot_label=slot_label,
        adapter_ids=tuple(adapter_ids),
        adapter_strengths=tuple(adapter_strengths),
    )


def serialize_score_result(
    result: ClipScoreResult,
    *,
    worker_label: str,
) -> dict[str, object]:
    """Serialize a ClipScoreResult into the discrete JSON response of `POST /v1/score`."""
    return {
        "clip_text_score": round(float(result.clip_text_score), 6),
        "clip_style_score": (
            None if result.clip_style_score is None else round(float(result.clip_style_score), 6)
        ),
        "scorer_model": result.scorer_model,
        "elapsed_seconds": round(float(result.elapsed_seconds), 4),
        "worker_label": result.worker_label or worker_label,
    }


def parse_score_result_payload(
    payload: Mapping[str, Any],
    *,
    fallback_worker_label: str,
) -> ClipScoreResult:
    """Validate and parse a remote Worker `/v1/score` JSON response."""
    if not isinstance(payload, Mapping):
        raise EvaluationError("Worker `/v1/score` response must be a JSON object.")

    text_raw = payload.get("clip_text_score")
    if (
        isinstance(text_raw, bool)
        or not isinstance(text_raw, (int, float))
        or not math.isfinite(float(text_raw))
    ):
        raise EvaluationError("Worker `/v1/score` response missing valid 'clip_text_score'.")
    clip_text = float(text_raw)
    if not (-1.0001 <= clip_text <= 1.0001):
        raise EvaluationError(f"Worker `/v1/score` clip_text_score out of [-1, 1]: {clip_text}")

    style_raw = payload.get("clip_style_score")
    clip_style: float | None = None
    if style_raw is not None:
        if (
            isinstance(style_raw, bool)
            or not isinstance(style_raw, (int, float))
            or not math.isfinite(float(style_raw))
        ):
            raise EvaluationError("Worker `/v1/score` 'clip_style_score' must be a number or null.")
        clip_style = float(style_raw)
        if not (-1.0001 <= clip_style <= 1.0001):
            raise EvaluationError(
                f"Worker `/v1/score` clip_style_score out of [-1, 1]: {clip_style}"
            )

    scorer_model_raw = payload.get("scorer_model")
    scorer_model = (
        scorer_model_raw.strip()
        if isinstance(scorer_model_raw, str) and scorer_model_raw.strip()
        else "remote-worker-clip"
    )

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

    return ClipScoreResult(
        clip_text_score=max(-1.0, min(1.0, clip_text)),
        clip_style_score=None if clip_style is None else max(-1.0, min(1.0, clip_style)),
        scorer_model=scorer_model,
        elapsed_seconds=round(elapsed_seconds, 4),
        worker_label=worker_label,
    )


def create_score_router(
    *,
    registry: Registry,
    scorer: ClipScorer | None = None,
    gpu_cache: GpuBackendCache | None = None,
    mock: bool = False,
    worker_label: str = "worker-mock",
    centroid_base_dir: Path | None = None,
) -> APIRouter:
    """Create the discrete Worker CLIP scoring router (mounted at `/v1` -> `POST /v1/score`)."""
    static_scorer: ClipScorer | None = scorer
    if static_scorer is None and mock:
        static_scorer = MockClipScorer()
    elif static_scorer is None and gpu_cache is None:
        static_scorer = OpenClipScorer()

    router = APIRouter(tags=["score"])

    @router.post("/score")
    def worker_score(
        payload: Annotated[dict[str, Any], Body()],
    ) -> dict[str, object]:
        try:
            score_request = parse_score_request_payload(
                payload,
                registry,
                centroid_base_dir=centroid_base_dir,
            )
        except EvaluationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            if static_scorer is not None:
                result = static_scorer.score(score_request)
            else:
                assert gpu_cache is not None
                with gpu_cache.execution_lock:
                    active_scorer = gpu_cache.get_clip_scorer(evict=False)
                    try:
                        result = active_scorer.score(score_request)
                    except Exception as exc:
                        if not is_cuda_oom_error(exc):
                            raise
                        gpu_cache.evict_sdxl_pipelines()
                        result = active_scorer.score(score_request)
        except EvaluationError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Worker CLIP scoring failed: {exc}",
            ) from exc

        return serialize_score_result(result, worker_label=worker_label)

    return router
