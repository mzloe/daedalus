"""Authenticated FastAPI GPU Worker runtime and shared GPU cache assembly (ADR-0001, ADR-0003)."""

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
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException

from daedalus import __version__
from daedalus.registry import BaseModel, Registry, load_registry, resolve_registry_project_root
from daedalus.workers.gpu_cache import GpuBackendCache

if TYPE_CHECKING:
    from daedalus.evaluation.records import ClipScorer
    from daedalus.inference.records import InferenceAdapter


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
    """Build a reusable FastAPI dependency enforcing constant-time bearer-token auth."""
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
    gpu_cache: GpuBackendCache | None = None,
    base_dir: Path | None = None,
    mock: bool = False,
    worker_label: str | None = None,
    base_model_id: str | None = None,
    extra_routers: Mapping[str, APIRouter] | None = None,
    extra_capabilities: Sequence[str] = (),
) -> FastAPI:
    """Create the authenticated multi-domain FastAPI Worker app with shared GPU VRAM cache."""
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

    from daedalus.ddpm.worker_routes import create_ddpm_worker_router
    from daedalus.evaluation.worker_routes import create_score_router
    from daedalus.inference.mock import MockAdapter
    from daedalus.inference.sdxl import SdxlCudaAdapter
    from daedalus.inference.worker_routes import create_generate_router

    shared_gpu_cache: GpuBackendCache | None = None
    if not mock:
        shared_gpu_cache = (
            gpu_cache
            if gpu_cache is not None
            else GpuBackendCache(
                adapter_factory=lambda bm: SdxlCudaAdapter(
                    base_model=bm,
                    worker_label=resolved_label,
                )
            )
        )

    primary_adapter: InferenceAdapter
    if adapter is not None:
        primary_adapter = adapter
    elif mock:
        primary_adapter = MockAdapter(worker_label=resolved_label)
    elif shared_gpu_cache is not None and primary_base is not None:
        primary_adapter = shared_gpu_cache.get_sdxl_adapter(primary_base, evict=False)
    else:
        primary_adapter = SdxlCudaAdapter(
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
    app.state.adapter = primary_adapter
    app.state.primary_base = primary_base
    app.state.gpu_cache = shared_gpu_cache
    app.state.base_dir = base_dir
    app.state.auth_dependency = require_auth
    app.state.capabilities = tuple(capabilities)

    @app.get("/health", dependencies=[Depends(require_auth)])
    def worker_health() -> dict[str, object]:
        if adapter is not None or mock or shared_gpu_cache is None:
            pipeline_loaded = bool(getattr(primary_adapter, "is_loaded", True))
        else:
            pipeline_loaded = shared_gpu_cache.has_loaded_sdxl_pipeline()
        return {
            "status": "ok",
            "service": "daedalus-worker",
            "version": __version__,
            "mode": resolved_mode,
            "worker_label": primary_adapter.label,
            "loaded_base_model": loaded_base_id,
            "pipeline_loaded": pipeline_loaded,
            "capabilities": capabilities,
            "adapters_registered": len(registry.style_adapters),
        }

    # Mount explicit extension routers first so custom overrides take precedence.
    has_custom_generate_route = False
    has_custom_score_route = False
    has_custom_ddpm_route = False
    if extra_routers:
        for prefix, router in extra_routers.items():
            normalized_prefix = prefix.rstrip("/")
            for route in router.routes:
                route_path = getattr(route, "path", "")
                full_path = f"{normalized_prefix}{route_path}"
                if full_path == "/v1/generate":
                    has_custom_generate_route = True
                elif full_path == "/v1/score":
                    has_custom_score_route = True
                elif full_path == "/v1/ddpm/sample":
                    has_custom_ddpm_route = True
            app.include_router(
                router,
                prefix=prefix,
                dependencies=[Depends(require_auth)],
            )

    if not has_custom_generate_route:
        generate_router = create_generate_router(
            registry=registry,
            adapter=adapter if adapter is not None else (primary_adapter if mock else None),
            gpu_cache=shared_gpu_cache,
            mock=mock,
            worker_mode=resolved_mode,
            worker_label=primary_adapter.label,
            primary_base=primary_base,
        )
        app.include_router(
            generate_router,
            prefix="/v1",
            dependencies=[Depends(require_auth)],
        )

    if not has_custom_score_route:
        score_router = create_score_router(
            registry=registry,
            scorer=scorer,
            gpu_cache=shared_gpu_cache,
            mock=mock,
            worker_label=primary_adapter.label,
            centroid_base_dir=base_dir,
        )
        app.include_router(
            score_router,
            prefix="/v1",
            dependencies=[Depends(require_auth)],
        )

    if not has_custom_ddpm_route:
        ddpm_router = create_ddpm_worker_router(
            registry=registry,
            mock=mock,
            worker_label=primary_adapter.label,
            base_dir=base_dir,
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
    base_dir = resolve_registry_project_root(config.registry_path)
    token = config.token.strip() if config.token else generate_worker_token()
    app = create_worker_app(
        registry=registry,
        token=token,
        base_dir=base_dir,
        mock=config.mock,
        worker_label=config.worker_label,
        base_model_id=config.base_model_id,
    )
    if config.preload and not config.mock and hasattr(app.state.adapter, "preload"):
        if app.state.primary_base is None:
            print(
                "[worker] Skipping --preload: no Base Model is registered in the Registry.",
                flush=True,
            )
        else:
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
