"""Thin FastAPI router for live quantitative CLIP Benchmarks and NDJSON progress streaming."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import StreamingResponse

from daedalus.evaluation import (
    BenchmarkCellResult,
    BenchmarkRunOutcome,
    BenchmarkSlotAggregate,
    ClipScorer,
    EvaluationError,
    aggregate_benchmark_scores,
    find_missing_suite_centroids,
    load_suite_centroids,
    resolve_benchmark_slots,
    resolve_centroid_base_dir,
    run_benchmark_stream,
    save_benchmark_outcome,
    select_benchmark_slots,
)
from daedalus.inference import (
    InferenceAdapter,
    InferenceError,
    SlotGenerator,
)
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
from daedalus.ui.routers.common import (
    ndjson_line,
    resolve_benchmark_backends,
    serialize_failover_event,
)
from daedalus.workers import (
    GpuBackendCache,
    WorkerFailoverEvent,
    WorkerPoolExhaustedError,
    WorkerPoolStore,
    image_to_png_data_url,
    utc_now_iso,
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
        probe_slots = resolve_benchmark_slots(suites[0][2], registry) if suites else ()
        resolved_adapter, resolved_scorer, effective_mode, unavailable_reason = (
            resolve_benchmark_backends(
                config,
                registry,
                slots=probe_slots,
                override_adapter=adapter,
                override_scorer=scorer,
                worker_pool=worker_pool,
                gpu_cache=backend_cache,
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

        failover_events: list[WorkerFailoverEvent] = []
        resolved_adapter, resolved_scorer, effective_mode, unavailable_reason = (
            resolve_benchmark_backends(
                config,
                registry,
                slots=slots,
                override_adapter=adapter,
                override_scorer=scorer,
                worker_pool=worker_pool,
                gpu_cache=backend_cache,
                failover_sink=failover_events,
            )
        )
        if resolved_adapter is None or resolved_scorer is None:
            raise HTTPException(
                status_code=503,
                detail=unavailable_reason
                or "No inference adapter / CLIP scorer is available for live Benchmark execution.",
            )

        centroid_base_dir = resolve_centroid_base_dir(config.registry_path)
        loaded_centroids = load_suite_centroids(slots, base_dir=centroid_base_dir)
        missing_centroids = find_missing_suite_centroids(slots, loaded_centroids)
        total_prompts = len(effective_cfg.prompts)
        total_slots = len(slots)
        total_cells = total_prompts * total_slots

        def _event_stream() -> Iterator[str]:
            yield ndjson_line(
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
                    effective_cfg,
                    registry,
                    resolved_adapter,
                    resolved_scorer,
                    centroids=loaded_centroids,
                    merge_suite_centroids=False,
                ):
                    while emitted_failovers < len(failover_events):
                        fo = failover_events[emitted_failovers]
                        emitted_failovers += 1
                        yield ndjson_line(serialize_failover_event(fo, include_slot_index=False))

                    cell = progress.cell
                    collected.append(cell)
                    partial_aggs = aggregate_benchmark_scores(collected)
                    yield ndjson_line(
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
                            "image_data_url": image_to_png_data_url(cell.image),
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
                    created_at=utc_now_iso(),
                    missing_centroid_adapters=missing_centroids,
                )
            except (EvaluationError, InferenceError, WorkerPoolExhaustedError) as exc:
                while emitted_failovers < len(failover_events):
                    fo = failover_events[emitted_failovers]
                    emitted_failovers += 1
                    yield ndjson_line(serialize_failover_event(fo, include_slot_index=False))

                saved_partial_run_id: str | None = None
                partial_save_error: str | None = None
                if collected:
                    try:
                        partial_aggs = aggregate_benchmark_scores(collected)
                        scorer_model = collected[-1].scorer_model or resolved_scorer.model_name
                        partial_title = f"[Partial] CLIP Benchmark: {effective_cfg.name}"
                        partial_notes = (
                            f"Partial Benchmark ({len(collected)}/{total_cells} cells completed): "
                            f"{exc}"
                        )
                        partial_outcome = BenchmarkRunOutcome(
                            config=effective_cfg,
                            slots=slots,
                            cells=tuple(collected),
                            aggregates=partial_aggs,
                            execution_mode=effective_mode,
                            scorer_model=scorer_model,
                            created_at=utc_now_iso(),
                            missing_centroid_adapters=missing_centroids,
                        )
                        saved_partial = save_benchmark_outcome(
                            partial_outcome,
                            runs_dir=config.runs_dir,
                            title=partial_title,
                            notes=partial_notes,
                            origin="local",
                        )
                        saved_partial_run_id = saved_partial.manifest.run_id
                        yield ndjson_line(
                            {
                                "event": "benchmark_saved",
                                "run_id": saved_partial_run_id,
                                "partial": True,
                                "completed_cells": len(collected),
                                "total_cells": total_cells,
                                "scorer_model": scorer_model,
                                "missing_centroid_adapters": list(missing_centroids),
                                "aggregates": serialize_aggregates(partial_aggs),
                                "run": serialize_run_detail(saved_partial),
                                "summary": serialize_run_summary(saved_partial),
                            }
                        )
                    except (RunPersistenceError, OSError) as save_exc:
                        saved_partial_run_id = None
                        partial_save_error = str(save_exc)

                yield ndjson_line(
                    {
                        "event": "error",
                        "detail": str(exc),
                        "completed_cells": len(collected),
                        "total_cells": total_cells,
                        "saved_run_id": saved_partial_run_id,
                        "partial_saved": saved_partial_run_id is not None,
                        "partial_save_error": partial_save_error,
                    }
                )
                return

            try:
                saved_record = save_benchmark_outcome(
                    outcome,
                    runs_dir=config.runs_dir,
                    origin="local",
                )
            except (RunPersistenceError, OSError) as save_exc:
                yield ndjson_line(
                    {
                        "event": "error",
                        "detail": f"All {total_cells} Benchmark cells completed, but saving Run "
                        f"failed: {save_exc}",
                        "completed_cells": len(collected),
                        "total_cells": total_cells,
                        "saved_run_id": None,
                        "partial_saved": False,
                    }
                )
                return

            yield ndjson_line(
                {
                    "event": "benchmark_saved",
                    "run_id": saved_record.manifest.run_id,
                    "partial": False,
                    "completed_cells": len(collected),
                    "total_cells": total_cells,
                    "scorer_model": scorer_model,
                    "missing_centroid_adapters": list(missing_centroids),
                    "aggregates": serialize_aggregates(final_aggs),
                    "run": serialize_run_detail(saved_record),
                    "summary": serialize_run_summary(saved_record),
                }
            )

        return StreamingResponse(
            _event_stream(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
