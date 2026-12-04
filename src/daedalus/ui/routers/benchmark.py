"""Thin FastAPI router for live quantitative CLIP Benchmarks and NDJSON progress streaming."""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image

from daedalus.evaluation import (
    BenchmarkCellResult,
    BenchmarkRunOutcome,
    BenchmarkSlotAggregate,
    ClipScorer,
    EvaluationError,
    MockClipScorer,
    OpenClipScorer,
    RemoteWorkerClipScorer,
    aggregate_benchmark_scores,
    find_missing_suite_centroids,
    load_suite_centroids,
    probe_openclip_availability,
    resolve_benchmark_slots,
    run_benchmark_stream,
    save_benchmark_outcome,
)
from daedalus.inference import (
    InferenceAdapter,
    InferenceError,
    MissingGpuRuntimeError,
    MockAdapter,
    RemoteWorkerAdapter,
    SdxlCudaAdapter,
    SlotGenerator,
    WorkerFailoverEvent,
    WorkerPoolState,
    probe_cuda_sdxl_availability,
)
from daedalus.lora.errors import MissingGpuDependenciesError
from daedalus.registry import (
    BenchmarkConfig,
    ConfigValidationError,
    Registry,
    load_benchmark_config,
    validate_benchmark_against_registry,
)
from daedalus.runs import RunPersistenceError
from daedalus.ui.presenter import serialize_run_detail, serialize_run_summary
from daedalus.ui.records import StudioConfig
from daedalus.ui.routers.workers import WorkerPoolStore


def _image_to_png_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _ndjson_line(payload: Mapping[str, object]) -> str:
    return json.dumps(payload, separators=(",", ":")) + "\n"


def _candidate_configs_dirs(config: StudioConfig) -> tuple[Path, ...]:
    dirs: list[Path] = []
    seen: set[Path] = set()
    for raw in (config.registry_path.parent, Path("configs")):
        if not raw.is_dir():
            continue
        resolved = raw.resolve()
        if resolved not in seen:
            seen.add(resolved)
            dirs.append(raw)
    return tuple(dirs)


def discover_benchmark_suites(
    config: StudioConfig,
    registry: Registry,
) -> tuple[tuple[str, Path, BenchmarkConfig], ...]:
    """Discover and validate declarative Benchmark YAML suites from configs directories."""
    found: list[tuple[str, Path, BenchmarkConfig]] = []
    seen_ids: set[str] = set()

    for directory in _candidate_configs_dirs(config):
        yaml_paths = sorted(
            p
            for p in directory.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".yaml", ".yml"}
            and "benchmark" in p.stem.lower()
        )
        for path in yaml_paths:
            suite_id = path.stem
            if suite_id in seen_ids:
                continue
            try:
                bench_cfg = load_benchmark_config(path)
                validate_benchmark_against_registry(bench_cfg, registry, source=str(path))
            except ConfigValidationError:
                continue
            seen_ids.add(suite_id)
            found.append((suite_id, path, bench_cfg))

    return tuple(found)


def serialize_benchmark_suite(
    suite_id: str,
    path: Path,
    bench_cfg: BenchmarkConfig,
) -> dict[str, object]:
    """Serialize a validated BenchmarkConfig for the Studio UI suite selector."""
    return {
        "id": suite_id,
        "filename": path.name,
        "path": path.as_posix(),
        "name": bench_cfg.name,
        "seed": bench_cfg.seed,
        "steps": bench_cfg.steps,
        "guidance_scale": bench_cfg.guidance_scale,
        "resolution": bench_cfg.resolution,
        "prompts_count": len(bench_cfg.prompts),
        "slots_count": len(bench_cfg.slots),
        "total_cells": len(bench_cfg.prompts) * len(bench_cfg.slots),
        "prompts": [
            {
                "id": p.id,
                "prompt": p.prompt,
                "negative_prompt": p.negative_prompt,
                "category": p.category,
            }
            for p in bench_cfg.prompts
        ],
        "slots": [
            {
                "slot_index": idx,
                "label": s.label,
                "base_model_id": s.base_model_id,
                "adapters": [
                    {"adapter_id": a.adapter_id, "strength": a.strength} for a in s.adapters
                ],
            }
            for idx, s in enumerate(bench_cfg.slots)
        ],
    }


def serialize_aggregates(
    aggregates: Sequence[BenchmarkSlotAggregate],
) -> list[dict[str, object]]:
    """Serialize ranked BenchmarkSlotAggregate rows for charts & summary tables."""
    return [
        {
            "rank": agg.rank,
            "slot_index": agg.slot_index,
            "slot_label": agg.slot_label,
            "sample_count": agg.sample_count,
            "mean_clip_text": round(agg.mean_clip_text, 6),
            "std_clip_text": round(agg.std_clip_text, 6),
            "min_clip_text": round(agg.min_clip_text, 6),
            "max_clip_text": round(agg.max_clip_text, 6),
            "mean_clip_style": (
                None if agg.mean_clip_style is None else round(agg.mean_clip_style, 6)
            ),
            "std_clip_style": (
                None if agg.std_clip_style is None else round(agg.std_clip_style, 6)
            ),
            "min_clip_style": (
                None if agg.min_clip_style is None else round(agg.min_clip_style, 6)
            ),
            "max_clip_style": (
                None if agg.max_clip_style is None else round(agg.max_clip_style, 6)
            ),
            "composite_score": round(agg.composite_score, 6),
            "clip_text_display": f"{agg.mean_clip_text:.4f} ± {agg.std_clip_text:.4f}",
            "clip_style_display": (
                f"{agg.mean_clip_style:.4f} ± {agg.std_clip_style:.4f}"
                if agg.mean_clip_style is not None and agg.std_clip_style is not None
                else "—"
            ),
        }
        for agg in aggregates
    ]


def _resolve_centroid_base_dir(config: StudioConfig) -> Path:
    parent = config.registry_path.resolve().parent
    if parent.name == "configs" and parent.parent.is_dir():
        return parent.parent
    return parent


def _resolve_benchmark_backends(
    config: StudioConfig,
    registry: Registry,
    *,
    override_adapter: InferenceAdapter | SlotGenerator | None,
    override_scorer: ClipScorer | None,
    worker_pool: WorkerPoolStore | None,
    gpu_cache: list[tuple[SdxlCudaAdapter, OpenClipScorer] | None] | None = None,
    failover_sink: list[WorkerFailoverEvent] | None = None,
) -> tuple[InferenceAdapter | SlotGenerator | None, ClipScorer | None, str, str | None]:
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
    if config.mode == "local":
        return (
            None,
            None,
            "local",
            (
                "Live CLIP Benchmarks are unavailable in Local CPU mode with no remote Workers. "
                "Attach a remote GPU Worker in Worker Pool or launch with 'daedalus ui --mock'."
            ),
        )
    if config.mode == "remote":
        return (
            None,
            None,
            "remote",
            (
                "No remote GPU Worker is connected yet. "
                "Attach a Worker URL & token in Worker Pool or launch with 'daedalus ui --mock'."
            ),
        )
    cuda_ok, cuda_reason = probe_cuda_sdxl_availability()
    if not cuda_ok:
        return None, None, "gpu", cuda_reason
    clip_ok, clip_reason = probe_openclip_availability()
    if not clip_ok:
        return None, None, "gpu", clip_reason
    try:
        if gpu_cache is not None and gpu_cache[0] is not None:
            cached_adapter, cached_scorer = gpu_cache[0]
            return cached_adapter, cached_scorer, "gpu", None
        primary_base = registry.base_models[0] if registry.base_models else None
        gpu_adapter = SdxlCudaAdapter(base_model=primary_base)
        gpu_scorer = OpenClipScorer()
        if gpu_cache is not None:
            gpu_cache[0] = (gpu_adapter, gpu_scorer)
        return gpu_adapter, gpu_scorer, "gpu", None
    except (
        MissingGpuRuntimeError,
        MissingGpuDependenciesError,
        InferenceError,
        EvaluationError,
    ) as exc:
        return None, None, "gpu", str(exc)


def create_benchmark_router(
    config: StudioConfig,
    registry: Registry,
    *,
    adapter: InferenceAdapter | SlotGenerator | None = None,
    scorer: ClipScorer | None = None,
    worker_pool: WorkerPoolStore | None = None,
) -> APIRouter:
    """Create the FastAPI router mounted at `/api/benchmark`."""
    router = APIRouter(tags=["benchmark"])
    gpu_backend_cache: list[tuple[SdxlCudaAdapter, OpenClipScorer] | None] = [None]

    @router.get("/suites")
    def api_list_suites() -> dict[str, object]:
        suites = discover_benchmark_suites(config, registry)
        resolved_adapter, resolved_scorer, effective_mode, unavailable_reason = (
            _resolve_benchmark_backends(
                config,
                registry,
                override_adapter=adapter,
                override_scorer=scorer,
                worker_pool=worker_pool,
                gpu_cache=gpu_backend_cache,
            )
        )
        return {
            "suites": [
                serialize_benchmark_suite(suite_id, path, bench_cfg)
                for suite_id, path, bench_cfg in suites
            ],
            "mode": effective_mode,
            "execution_available": resolved_adapter is not None and resolved_scorer is not None,
            "unavailable_reason": unavailable_reason,
        }

    @router.post("/run")
    def api_run_benchmark(
        payload: Annotated[dict[str, Any] | None, Body()] = None,
    ) -> StreamingResponse:
        body: Mapping[str, Any] = payload if isinstance(payload, Mapping) else {}
        suites = discover_benchmark_suites(config, registry)
        if not suites:
            raise HTTPException(
                status_code=404,
                detail="No valid Benchmark YAML suites found in configs/.",
            )

        requested_suite_id = body.get("suite_id")
        if requested_suite_id is not None and (
            not isinstance(requested_suite_id, str) or not requested_suite_id.strip()
        ):
            raise HTTPException(
                status_code=400,
                detail="suite_id must be a non-empty string or null.",
            )

        selected: tuple[str, Path, BenchmarkConfig] | None = None
        if isinstance(requested_suite_id, str):
            needle = requested_suite_id.strip()
            selected = next(
                (item for item in suites if item[0] == needle or item[2].name == needle),
                None,
            )
            if selected is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Benchmark suite '{needle}' not found.",
                )
        else:
            selected = suites[0]

        max_prompts_raw = body.get("max_prompts")
        max_prompts: int | None = None
        if max_prompts_raw is not None:
            if (
                isinstance(max_prompts_raw, bool)
                or not isinstance(max_prompts_raw, int)
                or max_prompts_raw < 1
            ):
                raise HTTPException(
                    status_code=400,
                    detail="max_prompts must be an integer >= 1 or null.",
                )
            max_prompts = max_prompts_raw

        failover_events: list[WorkerFailoverEvent] = []
        resolved_adapter, resolved_scorer, effective_mode, unavailable_reason = (
            _resolve_benchmark_backends(
                config,
                registry,
                override_adapter=adapter,
                override_scorer=scorer,
                worker_pool=worker_pool,
                gpu_cache=gpu_backend_cache,
                failover_sink=failover_events,
            )
        )
        if resolved_adapter is None or resolved_scorer is None:
            raise HTTPException(
                status_code=503,
                detail=unavailable_reason
                or "No inference adapter / CLIP scorer is available for live Benchmark execution.",
            )

        suite_id, suite_path, bench_cfg = selected
        effective_cfg = (
            replace(bench_cfg, prompts=bench_cfg.prompts[:max_prompts])
            if max_prompts is not None
            else bench_cfg
        )
        slots = resolve_benchmark_slots(effective_cfg, registry)
        centroid_base_dir = _resolve_centroid_base_dir(config)
        loaded_centroids = load_suite_centroids(slots, base_dir=centroid_base_dir)
        missing_centroids = find_missing_suite_centroids(slots, loaded_centroids)
        total_prompts = len(effective_cfg.prompts)
        total_slots = len(slots)
        total_cells = total_prompts * total_slots

        def _event_stream() -> Iterator[str]:
            yield _ndjson_line(
                {
                    "event": "benchmark_started",
                    "suite": serialize_benchmark_suite(suite_id, suite_path, effective_cfg),
                    "mode": effective_mode,
                    "scorer_model": resolved_scorer.model_name,
                    "total_prompts": total_prompts,
                    "total_slots": total_slots,
                    "total_cells": total_cells,
                    "missing_centroid_adapters": list(missing_centroids),
                }
            )

            collected: list[BenchmarkCellResult] = []
            emitted_failovers = 0
            try:
                for progress in run_benchmark_stream(
                    bench_cfg,
                    registry,
                    resolved_adapter,
                    resolved_scorer,
                    max_prompts=max_prompts,
                    centroids=loaded_centroids,
                    centroid_base_dir=centroid_base_dir,
                ):
                    while emitted_failovers < len(failover_events):
                        fo = failover_events[emitted_failovers]
                        emitted_failovers += 1
                        yield _ndjson_line(
                            {
                                "event": "worker_failover",
                                "from_worker_id": fo.from_worker_id,
                                "from_worker_label": fo.from_worker_label,
                                "to_worker_id": fo.to_worker_id,
                                "to_worker_label": fo.to_worker_label,
                                "reason": fo.reason,
                            }
                        )

                    cell = progress.cell
                    collected.append(cell)
                    partial_aggs = aggregate_benchmark_scores(collected)
                    yield _ndjson_line(
                        {
                            "event": "cell_completed",
                            "prompt_index": cell.prompt_index,
                            "prompt_id": cell.prompt_id,
                            "prompt": cell.prompt,
                            "category": cell.category,
                            "slot_index": cell.slot_index,
                            "slot_label": cell.slot.label,
                            "clip_text_score": round(cell.clip_text_score, 6),
                            "clip_style_score": (
                                None
                                if cell.clip_style_score is None
                                else round(cell.clip_style_score, 6)
                            ),
                            "generation_seconds": round(cell.generation_seconds, 3),
                            "scoring_seconds": round(cell.scoring_seconds, 4),
                            "worker_label": cell.worker_label,
                            "scorer_model": cell.scorer_model,
                            "completed_cells": progress.completed_cells,
                            "total_cells": progress.total_cells,
                            "total_prompts": progress.total_prompts,
                            "total_slots": progress.total_slots,
                            "image_data_url": _image_to_png_data_url(cell.image),
                            "partial_aggregates": serialize_aggregates(partial_aggs),
                        }
                    )

                final_aggs = aggregate_benchmark_scores(collected)
                scorer_model = (
                    collected[-1].scorer_model if collected else resolved_scorer.model_name
                )
                outcome = BenchmarkRunOutcome(
                    config=effective_cfg,
                    slots=slots,
                    cells=tuple(collected),
                    aggregates=final_aggs,
                    execution_mode=effective_mode,
                    scorer_model=scorer_model,
                    created_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                    missing_centroid_adapters=missing_centroids,
                )
                saved_record = save_benchmark_outcome(
                    outcome,
                    runs_dir=config.runs_dir,
                    origin="local",
                )
                yield _ndjson_line(
                    {
                        "event": "benchmark_saved",
                        "run_id": saved_record.manifest.run_id,
                        "scorer_model": scorer_model,
                        "missing_centroid_adapters": list(missing_centroids),
                        "aggregates": serialize_aggregates(final_aggs),
                        "run": serialize_run_detail(saved_record),
                        "summary": serialize_run_summary(saved_record),
                    }
                )
            except (EvaluationError, InferenceError, RunPersistenceError, Exception) as exc:
                while emitted_failovers < len(failover_events):
                    fo = failover_events[emitted_failovers]
                    emitted_failovers += 1
                    yield _ndjson_line(
                        {
                            "event": "worker_failover",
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
                        "completed_cells": len(collected),
                    }
                )

        return StreamingResponse(
            _event_stream(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
