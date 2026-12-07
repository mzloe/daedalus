"""Authenticated FastAPI remote GPU Worker exposing discrete per-Slot HTTP endpoints.

Follows ADR-0001 and ADR-0003:
- Discrete short-lived HTTP endpoints ONLY (`GET /health`, `POST /v1/generate`) — NO SSE,
  keeping every request safely below Cloudflare Quick Tunnel's 125-second Error 524 limit.
- Constant-time bearer-token authentication (`hmac.compare_digest`) rejecting missing or
  invalid tokens with HTTP `401`.
- Pure serialization, validation, and image-codec helpers separated from the thin FastAPI
  and Uvicorn shell.
- Clean router-extension hook (`extra_routers` + `make_bearer_auth_dependency`) so Ticket #8
  can mount `POST /v1/score` without refactoring the Worker.
"""

from __future__ import annotations

import hmac
import inspect
import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import uvicorn
from fastapi import APIRouter, Body, Depends, FastAPI, Header, HTTPException
from PIL import Image

from daedalus import __version__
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
from daedalus.registry import BaseModel, Registry, load_registry
from daedalus.workers.codec import decode_image_base64_png, encode_image_base64_png

if TYPE_CHECKING:
    from daedalus.evaluation.records import ClipScorer


@dataclass(frozen=True)
class WorkerConfig:
    """Validated startup configuration for launching `daedalus worker`."""

    registry_path: Path
    host: str = "0.0.0.0"
    port: int = 8000
    token: str = ""
    mock: bool = False
    worker_label: str | None = None
    base_model_id: str | None = None
    preload: bool = False


def generate_worker_token() -> str:
    """Generate a cryptographically strong URL-safe per-session bearer token."""
    return secrets.token_urlsafe(32)


def extract_bearer_token(authorization_header: str | None) -> str | None:
    """Parse an `Authorization: Bearer <token>` header, returning None if malformed."""
    if not authorization_header or not isinstance(authorization_header, str):
        return None
    parts = authorization_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token if token else None


def verify_bearer_token(authorization_header: str | None, expected_token: str) -> bool:
    """Validate an Authorization header against `expected_token` in constant time."""
    if not expected_token:
        return False
    presented = extract_bearer_token(authorization_header)
    if presented is None:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected_token.encode("utf-8"))


def make_bearer_auth_dependency(expected_token: str) -> Callable[..., None]:
    """Build a reusable FastAPI dependency enforcing bearer-token auth (for Worker & Ticket #8)."""
    if not expected_token or not expected_token.strip():
        raise ValueError("Worker bearer token must be a non-empty string.")
    cleaned_token = expected_token.strip()

    def _require_bearer_auth(
        authorization: Annotated[str | None, Header(alias="Authorization")] = None,
    ) -> None:
        if not verify_bearer_token(authorization, cleaned_token):
            raise HTTPException(
                status_code=401,
                detail="Unauthorized: missing or invalid bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    return _require_bearer_auth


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
    }


def parse_slot_request_payload(
    raw: Mapping[str, Any],
    registry: Registry,
) -> SlotGenerationRequest:
    """Validate an incoming `/v1/generate` payload against the Registry at the HTTP boundary."""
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
    )
    slot_spec = parse_slot_spec(raw)
    resolved_slot = resolve_slot_spec(slot_spec, registry, slot_index=slot_index)

    return SlotGenerationRequest(
        slot=resolved_slot,
        prompt=params.prompt,
        negative_prompt=params.negative_prompt,
        seed=params.seed,
        steps=params.steps,
        guidance_scale=params.guidance_scale,
        resolution=params.resolution,
        capture_strip=params.capture_strip,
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


def _build_worker_fastapi() -> FastAPI:
    kwargs: dict[str, Any] = {
        "title": "Daedalus Worker",
        "version": __version__,
    }
    init_params = inspect.signature(FastAPI.__init__).parameters
    if "telemetry" in init_params:
        kwargs["telemetry"] = {
            "tracing": False,
            "metrics": False,
            "logs": False,
            "operation_spans": False,
        }
    return FastAPI(**kwargs)


def create_worker_app(
    *,
    registry: Registry,
    token: str,
    adapter: InferenceAdapter | None = None,
    scorer: ClipScorer | None = None,
    mock: bool = False,
    worker_label: str | None = None,
    base_model_id: str | None = None,
    extra_routers: Mapping[str, APIRouter] | None = None,
    extra_capabilities: Sequence[str] = (),
) -> FastAPI:
    """Create the authenticated FastAPI Worker app with discrete per-Slot & CLIP score endpoints."""
    if not token or not token.strip():
        raise ValueError("Worker bearer token must be a non-empty string.")
    cleaned_token = token.strip()
    require_auth = make_bearer_auth_dependency(cleaned_token)

    primary_base: BaseModel | None = None
    if base_model_id is not None:
        primary_base = next((bm for bm in registry.base_models if bm.id == base_model_id), None)
        if primary_base is None:
            raise ValueError(f"Base Model '{base_model_id}' not found in Registry.")
    elif registry.base_models:
        primary_base = registry.base_models[0]

    resolved_mode = "mock" if mock else "gpu"
    resolved_label = (worker_label or "").strip() or (
        "worker-mock" if mock else "worker-cuda-sdxl"
    )

    resolved_adapter: InferenceAdapter
    if adapter is not None:
        resolved_adapter = adapter
    elif mock:
        resolved_adapter = MockAdapter(worker_label=resolved_label)
    else:
        resolved_adapter = SdxlCudaAdapter(
            base_model=primary_base,
            worker_label=resolved_label,
        )

    capabilities = list(dict.fromkeys(["generate", "score", "ddpm", *extra_capabilities]))
    loaded_base_id = primary_base.id if primary_base is not None else "sdxl-base-1.0"

    app = _build_worker_fastapi()
    app.state.registry = registry
    app.state.worker_token = cleaned_token
    app.state.worker_mode = resolved_mode
    app.state.worker_label = resolved_label
    app.state.adapter = resolved_adapter
    app.state.auth_dependency = require_auth
    app.state.capabilities = tuple(capabilities)

    @app.get("/health", dependencies=[Depends(require_auth)])
    def worker_health() -> dict[str, object]:
        return {
            "status": "ok",
            "service": "daedalus-worker",
            "version": __version__,
            "mode": resolved_mode,
            "worker_label": resolved_adapter.label,
            "loaded_base_model": loaded_base_id,
            "pipeline_loaded": bool(getattr(resolved_adapter, "is_loaded", True)),
            "capabilities": capabilities,
            "adapters_registered": len(registry.style_adapters),
        }

    @app.post("/v1/generate", dependencies=[Depends(require_auth)])
    def worker_generate(
        payload: Annotated[dict[str, Any], Body()],
    ) -> dict[str, object]:
        try:
            slot_request = parse_slot_request_payload(payload, registry)
        except ComparisonValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            result = resolved_adapter.generate_slot(slot_request)
        except InferenceError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Worker inference failed: {exc}",
            ) from exc

        return serialize_slot_result(result, slot_request, worker_mode=resolved_mode)

    # Mount explicit extension routers first so custom overrides take precedence.
    has_custom_score_route = False
    has_custom_ddpm_route = False
    if extra_routers:
        for prefix, router in extra_routers.items():
            normalized_prefix = prefix.rstrip("/")
            for route in router.routes:
                route_path = getattr(route, "path", "")
                full_path = f"{normalized_prefix}{route_path}"
                if full_path == "/v1/score":
                    has_custom_score_route = True
                elif full_path == "/v1/ddpm/sample":
                    has_custom_ddpm_route = True
            app.include_router(
                router,
                prefix=prefix,
                dependencies=[Depends(require_auth)],
            )

    # Automatically mount discrete CLIP scoring (`POST /v1/score`) unless overridden.
    if not has_custom_score_route:
        from daedalus.evaluation.worker_routes import create_score_router

        score_router = create_score_router(
            registry=registry,
            scorer=scorer,
            mock=mock,
            worker_label=resolved_adapter.label,
        )
        app.include_router(
            score_router,
            prefix="/v1",
            dependencies=[Depends(require_auth)],
        )

    # Automatically mount discrete Scratch DDPM sampling (`POST /v1/ddpm/sample`) unless overridden.
    if not has_custom_ddpm_route:
        from daedalus.ddpm.worker_routes import create_ddpm_worker_router

        ddpm_router = create_ddpm_worker_router(
            registry=registry,
            mock=mock,
            worker_label=resolved_adapter.label,
        )
        app.include_router(
            ddpm_router,
            prefix="/v1",
            dependencies=[Depends(require_auth)],
        )

    return app


def launch_worker(config: WorkerConfig) -> None:
    """Validate Registry, construct the authenticated FastAPI Worker, and run Uvicorn."""
    registry = load_registry(config.registry_path)
    token = config.token.strip() if config.token else generate_worker_token()
    app = create_worker_app(
        registry=registry,
        token=token,
        mock=config.mock,
        worker_label=config.worker_label,
        base_model_id=config.base_model_id,
    )
    if config.preload and not config.mock and hasattr(app.state.adapter, "preload"):
        print(
            f"[worker] Preloading Base Model '{app.state.adapter.config.base_model_location}' "
            "into GPU VRAM before accepting HTTP requests...",
            flush=True,
        )
        t0 = time.perf_counter()
        app.state.adapter.preload()
        elapsed = time.perf_counter() - t0
        print(f"[worker] SDXL pipeline ready in GPU VRAM ({elapsed:.1f}s).", flush=True)

    mode_tag = "MOCK" if config.mock else "CUDA SDXL"
    display_host = "127.0.0.1" if config.host == "0.0.0.0" else config.host
    print(f"Daedalus Worker ({mode_tag}) listening on http://{display_host}:{config.port}")
    print(f"  Label   : {app.state.worker_label}")
    print(f"  Registry: {config.registry_path}")
    print(f"  Token   : {token}")
    print(
        "  Routes  : GET /health, POST /v1/generate, POST /v1/score, "
        "POST /v1/ddpm/sample (Bearer auth required)"
    )
    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        log_level="info",
    )
