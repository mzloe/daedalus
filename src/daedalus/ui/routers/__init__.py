"""Feature routers mounted into the Daedalus Studio FastAPI application."""

from daedalus.ui.routers.benchmark import create_benchmark_router
from daedalus.ui.routers.common import (
    GpuBackendCache,
    image_to_png_data_url,
    ndjson_line,
    resolve_benchmark_backends,
    resolve_compare_adapter,
    serialize_failover_event,
)
from daedalus.ui.routers.compare import create_compare_router
from daedalus.ui.routers.ddpm import create_ddpm_router
from daedalus.ui.routers.workers import (
    WorkerPoolStore,
    create_workers_router,
    resolve_live_worker_status,
    serialize_worker_pool,
)

__all__ = [
    "GpuBackendCache",
    "WorkerPoolStore",
    "create_benchmark_router",
    "create_compare_router",
    "create_ddpm_router",
    "create_workers_router",
    "image_to_png_data_url",
    "ndjson_line",
    "resolve_benchmark_backends",
    "resolve_compare_adapter",
    "resolve_live_worker_status",
    "serialize_failover_event",
    "serialize_worker_pool",
]
