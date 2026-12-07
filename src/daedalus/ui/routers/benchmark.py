"""Thin FastAPI router for live quantitative CLIP Benchmarks and NDJSON progress streaming."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import StreamingResponse

from daedalus.evaluation import (
    BenchmarkCellCompletedEvent,
    BenchmarkFailoverEvent,
    BenchmarkRunSavedEvent,
    BenchmarkSlotAggregate,
    BenchmarkStartedEvent,
    BenchmarkStreamEvent,
    ClipScorer,
    EvaluationError,
    resolve_benchmark_slots,
    resolve_centroid_base_dir,
    select_benchmark_slots,
    stream_benchmark_and_save_run,
)
from daedalus.inference import (
    InferenceAdapter,
    SlotGenerator,
)
from daedalus.registry import (
    BenchmarkConfig,
    ConfigValidationError,
    Registry,
    load_benchmark_config,
    validate_benchmark_against_registry,
)
from daedalus.ui.presenter import serialize_run_detail, serialize_run_summary
from daedalus.ui.records import StudioConfig
from daedalus.ui.routers.common import (
    ndjson_line,
    probe_benchmark_availability,
    resolve_benchmark_backends,
    serialize_failover_event,
)
from daedalus.workers import (
    GpuBackendCache,
    WorkerFailoverEvent,
    WorkerPoolStore,
    image_to_png_data_url,
)


def _benchmark_config_dirs(config: StudioConfig) -> tuple[Path, ...]:
    config_dirs: list[Path] = []
    seen: set[Path] = set()
    for raw in (config.registry_path.parent, Path("configs")):
        if not raw.is_dir():
            continue
        resolved = raw.resolve()
        if resolved not in seen:
            seen.add(resolved)
            config_dirs.append(raw)
    return tuple(config_dirs)


def discover_benchmark_suites(
    config: StudioConfig,
    registry: Registry,
) -> tuple[tuple[str, Path, BenchmarkConfig], ...]:
    """Discover and validate declarative Benchmark YAML suites from config directories."""
    found: list[tuple[str, Path, BenchmarkConfig]] = []
    seen_ids: set[str] = set()

    for directory in _benchmark_config_dirs(config):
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


def _serialize_benchmark_event(
    event: BenchmarkStreamEvent,
    *,
    suite_id: str,
    suite_path: Path,
) -> dict[str, object]:
    """Serialize a domain BenchmarkStreamEvent into the Studio NDJSON wire format."""
    if isinstance(event, BenchmarkStartedEvent):
        return {
            "event": "benchmark_started",
            "suite": serialize_benchmark_suite(suite_id, suite_path, event.config),
            "mode": event.execution_mode,
            "scorer_model": event.scorer_model,
            "total_prompts": event.total_prompts,
            "total_slots": event.total_slots,
            "total_cells": event.total_cells,
            "missing_centroid_adapters": list(event.missing_centroid_adapters),
        }
    if isinstance(event, BenchmarkFailoverEvent):
        return serialize_failover_event(event.failover, include_slot_index=False)
    if isinstance(event, BenchmarkCellCompletedEvent):
        cell = event.cell
        return {
            "event": "cell_completed",
            "prompt_index": cell.prompt_index,
            "prompt_id": cell.prompt_id,
            "prompt": cell.prompt,
            "category": cell.category,
            "slot_index": cell.slot_index,
            "slot_label": cell.slot.label,
            "clip_text_score": round(cell.clip_text_score, 6),
            "clip_style_score": (
                None if cell.clip_style_score is None else round(cell.clip_style_score, 6)
            ),
            "generation_seconds": round(cell.generation_seconds, 3),
            "scoring_seconds": round(cell.scoring_seconds, 4),
            "worker_label": cell.worker_label,
            "scorer_model": cell.scorer_model,
            "completed_cells": event.completed_cells,
            "total_cells": event.total_cells,
            "total_prompts": event.total_prompts,
            "total_slots": event.total_slots,
            "image_data_url": image_to_png_data_url(cell.image),
            "partial_aggregates": serialize_aggregates(event.partial_aggregates),
        }
    if isinstance(event, BenchmarkRunSavedEvent):
        return {
            "event": "benchmark_saved",
            "run_id": event.record.manifest.run_id,
            "partial": event.partial,
            "completed_cells": event.completed_cells,
            "total_cells": event.total_cells,
            "scorer_model": event.outcome.scorer_model,
            "missing_centroid_adapters": list(event.outcome.missing_centroid_adapters),
            "aggregates": serialize_aggregates(event.outcome.aggregates),
            "run": serialize_run_detail(event.record),
            "summary": serialize_run_summary(event.record),
        }
    return {
        "event": "error",
        "detail": event.detail,
        "completed_cells": event.completed_cells,
        "total_cells": event.total_cells,
        "saved_run_id": event.saved_run_id,
        "partial_saved": event.partial_saved,
        "partial_save_error": event.partial_save_error,
    }


def create_benchmark_router(
    config: StudioConfig,
    registry: Registry,
    *,
    adapter: InferenceAdapter | SlotGenerator | None = None,
    scorer: ClipScorer | None = None,
    worker_pool: WorkerPoolStore | None = None,
    gpu_cache: GpuBackendCache | None = None,
) -> APIRouter:
    """Create the FastAPI router mounted at `/api/benchmark`."""
    router = APIRouter(tags=["benchmark"])
    backend_cache = gpu_cache if gpu_cache is not None else GpuBackendCache()

    @router.get("/suites")
    def api_list_suites() -> dict[str, object]:
        suites = discover_benchmark_suites(config, registry)
        execution_available, effective_mode, unavailable_reason = probe_benchmark_availability(
            config,
            registry,
            override_adapter=adapter,
            override_scorer=scorer,
            worker_pool=worker_pool,
        )
        return {
            "suites": [
                serialize_benchmark_suite(suite_id, path, bench_cfg)
                for suite_id, path, bench_cfg in suites
            ],
            "mode": effective_mode,
            "execution_available": execution_available,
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

        suite_id, suite_path, bench_cfg = selected

        selected_slots_raw = body.get("selected_slot_indices")
        filtered_cfg = bench_cfg
        if selected_slots_raw is not None:
            if not isinstance(selected_slots_raw, list):
                raise HTTPException(
                    status_code=400,
                    detail="selected_slot_indices must be a non-empty list of integers or null.",
                )
            try:
                filtered_cfg = select_benchmark_slots(
                    bench_cfg,
                    slot_indices=selected_slots_raw,
                )
            except EvaluationError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        effective_cfg = (
            replace(filtered_cfg, prompts=filtered_cfg.prompts[:max_prompts])
            if max_prompts is not None
            else filtered_cfg
        )
        slots = resolve_benchmark_slots(effective_cfg, registry)

        request_failovers: list[WorkerFailoverEvent] = []
        resolved_adapter, resolved_scorer, effective_mode, unavailable_reason = (
            resolve_benchmark_backends(
                config,
                registry,
                slots=slots,
                override_adapter=adapter,
                override_scorer=scorer,
                worker_pool=worker_pool,
                gpu_cache=backend_cache,
                failover_sink=request_failovers,
            )
        )
        if resolved_adapter is None or resolved_scorer is None:
            raise HTTPException(
                status_code=503,
                detail=unavailable_reason
                or "No inference adapter / CLIP scorer is available for live Benchmark execution.",
            )

        centroid_base_dir = resolve_centroid_base_dir(config.registry_path)

        def _drain_request_failovers() -> tuple[WorkerFailoverEvent, ...]:
            if not request_failovers:
                return ()
            drained = tuple(request_failovers)
            request_failovers.clear()
            return drained

        use_request_sink = adapter is None and scorer is None and effective_mode == "remote"

        def _event_stream() -> Iterator[str]:
            for event in stream_benchmark_and_save_run(
                effective_cfg,
                registry,
                resolved_adapter,
                resolved_scorer,
                runs_dir=config.runs_dir,
                centroid_base_dir=centroid_base_dir,
                execution_mode=effective_mode,
                origin="local",
                worker_pool=None if use_request_sink else worker_pool,
                drain_failovers=_drain_request_failovers if use_request_sink else None,
                gpu_cache=backend_cache if effective_mode == "gpu" else None,
            ):
                yield ndjson_line(
                    _serialize_benchmark_event(
                        event,
                        suite_id=suite_id,
                        suite_path=suite_path,
                    )
                )

        return StreamingResponse(
            _event_stream(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
