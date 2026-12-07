"""Thin FastAPI application factory and launcher for Daedalus Studio."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from daedalus import __version__
from daedalus.registry import Registry, load_registry
from daedalus.runs import (
    RunOrigin,
    RunPersistenceError,
    filter_runs,
    list_runs,
    resolve_run_asset,
    validate_run_id,
)
from daedalus.ui.presenter import (
    build_bootstrap_payload,
    build_health_payload,
    find_run_by_id,
    normalize_kind_filter,
    normalize_origin_filter,
    serialize_run_detail,
    serialize_run_summary,
)
from daedalus.ui.records import StudioConfig, StudioExtensionSlot
from daedalus.ui.routers.benchmark import create_benchmark_router
from daedalus.ui.routers.compare import create_compare_router
from daedalus.ui.routers.ddpm import create_ddpm_router
from daedalus.ui.routers.workers import (
    create_workers_router,
    resolve_live_worker_status,
    serialize_worker_pool,
)
from daedalus.workers import GpuBackendCache, WorkerPoolStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


@lru_cache(maxsize=1)
def _load_offline_plotly_js() -> bytes:
    """Load the bundled offline plotly.min.js once from the installed plotly package."""
    import plotly.offline  # type: ignore[import-untyped]

    js_source = str(plotly.offline.get_plotlyjs())
    return js_source.encode("utf-8")

STUDIO_EXTENSION_PREFIXES: dict[StudioExtensionSlot, str] = {
    "ddpm": "/api/ddpm",
    "compare": "/api/compare",
    "workers": "/api/workers",
    "benchmark": "/api/benchmark",
}


def _build_fastapi_instance() -> FastAPI:
    kwargs: dict[str, Any] = {
        "title": "Daedalus Studio",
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


def _validate_origin_param(origin: str | None) -> RunOrigin | None:
    if origin is None or not origin.strip():
        return None
    cleaned = origin.strip().lower()
    if cleaned not in {"local", "showcase"}:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid origin '{origin}': expected 'local' or 'showcase'.",
        )
    return cast(Literal["local", "showcase"], cleaned)


def create_studio_app(
    config: StudioConfig,
    registry: Registry | None = None,
    *,
    extension_routers: Mapping[StudioExtensionSlot, APIRouter] | None = None,
    worker_pool: WorkerPoolStore | None = None,
    gpu_cache: GpuBackendCache | None = None,
) -> FastAPI:
    """Create the thin FastAPI application serving Daedalus Studio UI and Run APIs."""
    resolved_registry = (
        registry if registry is not None else load_registry(config.registry_path)
    )
    pool_store = worker_pool if worker_pool is not None else WorkerPoolStore()
    backend_cache = gpu_cache if gpu_cache is not None else GpuBackendCache()

    app = _build_fastapi_instance()
    app.state.studio_config = config
    app.state.registry = resolved_registry
    app.state.worker_pool = pool_store
    app.state.gpu_cache = backend_cache
    app.state.extension_prefixes = dict(STUDIO_EXTENSION_PREFIXES)

    def _load_current_runs() -> tuple[Any, ...]:
        return list_runs(runs_dir=config.runs_dir, showcase_dir=config.showcase_dir)

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="studio-static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=500, detail="Studio index.html asset missing.")
        return FileResponse(index_path, headers={"Cache-Control": "no-cache"})

    @app.get("/api/vendor/plotly.min.js", include_in_schema=False)
    def serve_vendor_plotly() -> Response:
        return Response(
            content=_load_offline_plotly_js(),
            media_type="application/javascript; charset=utf-8",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/health")
    def api_health() -> dict[str, object]:
        runs = _load_current_runs()
        live_status = resolve_live_worker_status(config.mode, pool_store.state)
        return build_health_payload(
            config,
            version=__version__,
            runs_count=len(runs),
            worker_status=live_status,
        )

    @app.get("/api/bootstrap")
    def api_bootstrap() -> dict[str, object]:
        runs = _load_current_runs()
        live_status = resolve_live_worker_status(config.mode, pool_store.state)
        pool_payload = serialize_worker_pool(config.mode, pool_store.state)
        return build_bootstrap_payload(
            config,
            resolved_registry,
            runs,
            version=__version__,
            worker_status=live_status,
            worker_pool=pool_payload,
        )

    @app.get("/api/runs")
    def api_list_runs(
        origin: str = Query(default=""),
        kind: str = Query(default=""),
        search: str = Query(default=""),
    ) -> dict[str, object]:
        try:
            origin_filter = normalize_origin_filter(origin)
            kind_filter = normalize_kind_filter(kind)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        all_runs = _load_current_runs()
        filtered = filter_runs(
            all_runs,
            origin=origin_filter,
            kind=kind_filter,
            query=search,
        )
        return {
            "runs": [serialize_run_summary(rec) for rec in filtered],
            "total_count": len(all_runs),
            "filtered_count": len(filtered),
            "local_count": sum(1 for r in all_runs if r.origin == "local"),
            "showcase_count": sum(1 for r in all_runs if r.origin == "showcase"),
        }

    @app.get("/api/runs/{run_id}")
    def api_get_run(
        run_id: str,
        origin: str | None = Query(default=None),
    ) -> dict[str, object]:
        try:
            safe_run_id = validate_run_id(run_id)
        except RunPersistenceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        origin_filter = _validate_origin_param(origin)
        runs = _load_current_runs()
        record = find_run_by_id(runs, safe_run_id, origin=origin_filter)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Run '{safe_run_id}' not found.")
        return serialize_run_detail(record)

    @app.get("/api/runs/{run_id}/assets/{asset_path:path}")
    def api_get_run_asset(
        run_id: str,
        asset_path: str,
        origin: str | None = Query(default=None),
    ) -> FileResponse:
        try:
            safe_run_id = validate_run_id(run_id)
        except RunPersistenceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        origin_filter = _validate_origin_param(origin)
        runs = _load_current_runs()
        record = find_run_by_id(runs, safe_run_id, origin=origin_filter)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Run '{safe_run_id}' not found.")

        try:
            resolved_asset = resolve_run_asset(record, asset_path)
        except RunPersistenceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not resolved_asset.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Asset '{asset_path}' not found in Run '{safe_run_id}'.",
            )
        return FileResponse(resolved_asset)

    # Mount default routers and clean extension hooks for Tickets #5 (ddpm), #6 (compare),
    # #7 (workers), #8 (benchmark). Explicit extension_routers take precedence.
    mounted_routers: dict[StudioExtensionSlot, APIRouter] = {
        "ddpm": create_ddpm_router(config, resolved_registry, worker_pool=pool_store),
        "compare": create_compare_router(
            config,
            resolved_registry,
            worker_pool=pool_store,
            gpu_cache=backend_cache,
        ),
        "workers": create_workers_router(config, pool_store),
        "benchmark": create_benchmark_router(
            config,
            resolved_registry,
            worker_pool=pool_store,
            gpu_cache=backend_cache,
        ),
    }
    if extension_routers:
        mounted_routers.update(extension_routers)

    for slot_name, router in mounted_routers.items():
        prefix = STUDIO_EXTENSION_PREFIXES[slot_name]
        app.include_router(router, prefix=prefix)

    return app


def launch_studio(config: StudioConfig) -> None:
    """Validate registry, build the FastAPI Studio app, and start Uvicorn."""
    app = create_studio_app(config)
    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        log_level="info",
    )
