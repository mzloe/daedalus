"""Streaming quantitative CLIP Benchmark engine and Run persistence helpers (ADR-0001, ADR-0002)."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from daedalus.evaluation.metrics import (
    aggregate_benchmark_scores,
    combine_weighted_centroids,
    resolve_benchmark_slots,
    select_benchmark_slots,
)
from daedalus.evaluation.records import (
    BenchmarkCellCompletedEvent,
    BenchmarkCellResult,
    BenchmarkFailedEvent,
    BenchmarkFailoverEvent,
    BenchmarkPlan,
    BenchmarkProgressEvent,
    BenchmarkRunOutcome,
    BenchmarkRunSavedEvent,
    BenchmarkStartedEvent,
    BenchmarkStreamEvent,
    ClipScorer,
    ClipScoreRequest,
    ClipScoreResult,
    EvaluationError,
)
from daedalus.inference.engine import SlotGenerator
from daedalus.inference.planner import apply_slot_trigger_words
from daedalus.inference.records import (
    InferenceAdapter,
    InferenceError,
    ResolvedSlot,
    SlotGenerationRequest,
    SlotGenerationResult,
)
from daedalus.lora.centroid import load_centroid
from daedalus.lora.errors import LoraPipelineError
from daedalus.registry import BenchmarkConfig, Registry, resolve_registry_project_root
from daedalus.runs import (
    DEFAULT_BENCHMARK_CSV_RELPATH,
    DEFAULT_BENCHMARK_JSON_RELPATH,
    RunAdapterRef,
    RunBenchmarkRow,
    RunBenchmarkSlotSummary,
    RunBenchmarkSummary,
    RunManifest,
    RunOrigin,
    RunParameters,
    RunPersistenceError,
    RunRecord,
    RunSlotConfig,
    RunSlotOutput,
    allocate_unique_run_id,
    resolve_run_asset,
    save_run,
)
from daedalus.workers import (
    GpuBackendCache,
    WorkerFailoverEvent,
    WorkerPoolExhaustedError,
    WorkerPoolStore,
    utc_now_iso,
)

BenchmarkFailoverDrainer = Callable[[], Sequence[WorkerFailoverEvent]]

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _safe_file_slug(raw: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("-", raw.strip().lower()).strip("-")
    return cleaned[:48] or "prompt"


def resolve_centroid_base_dir(registry_path: Path | str) -> Path:
    """Resolve the project root directory used for relative Style Adapter centroid paths."""
    return resolve_registry_project_root(registry_path)


def _validate_and_resolve_benchmark_slots(
    config: BenchmarkConfig,
    registry: Registry,
    *,
    max_prompts: int | None = None,
    slot_indices: Sequence[int] | None = None,
    slot_selectors: Sequence[str] | None = None,
    apply_trigger_words: bool = True,
) -> tuple[BenchmarkConfig, tuple[ResolvedSlot, ...]]:
    """Validate Benchmark inputs, apply Slot/prompt filters, and resolve Slots once."""
    if not isinstance(apply_trigger_words, bool):
        raise EvaluationError("apply_trigger_words must be a boolean.")
    filtered_config = select_benchmark_slots(
        config,
        slot_indices=slot_indices,
        slot_selectors=slot_selectors,
    )
    if max_prompts is not None:
        if isinstance(max_prompts, bool) or not isinstance(max_prompts, int) or max_prompts < 1:
            raise EvaluationError(f"max_prompts must be >= 1, got {max_prompts!r}")
        effective_config = replace(filtered_config, prompts=filtered_config.prompts[:max_prompts])
    else:
        effective_config = filtered_config

    if not effective_config.prompts:
        raise EvaluationError(
            f"Benchmark suite '{effective_config.name}' has no prompts to evaluate."
        )

    slots = resolve_benchmark_slots(
        effective_config,
        registry,
        apply_trigger_words=apply_trigger_words,
    )
    return effective_config, slots


def _build_benchmark_plan(
    effective_config: BenchmarkConfig,
    slots: tuple[ResolvedSlot, ...],
    *,
    centroids: Mapping[str, Sequence[float]] | None = None,
    centroid_base_dir: Path | None = None,
    apply_trigger_words: bool = True,
) -> BenchmarkPlan:
    """Load suite CLIP centroids, merge overrides, and assemble an immutable BenchmarkPlan."""
    resolved_centroids = load_suite_centroids(slots, base_dir=centroid_base_dir)
    if centroids is not None:
        for aid, vec in centroids.items():
            resolved_centroids[aid] = tuple(float(x) for x in vec)
    missing = find_missing_suite_centroids(slots, resolved_centroids)
    return BenchmarkPlan(
        config=effective_config,
        slots=slots,
        centroids=tuple(resolved_centroids.items()),
        missing_centroid_adapters=missing,
        apply_trigger_words=apply_trigger_words,
    )


def plan_benchmark(
    config: BenchmarkConfig,
    registry: Registry,
    *,
    max_prompts: int | None = None,
    slot_indices: Sequence[int] | None = None,
    slot_selectors: Sequence[str] | None = None,
    centroids: Mapping[str, Sequence[float]] | None = None,
    centroid_base_dir: Path | None = None,
    apply_trigger_words: bool = True,
) -> BenchmarkPlan:
    """Validate, filter, resolve Slots, and load centroids once into an immutable BenchmarkPlan."""
    effective_config, slots = _validate_and_resolve_benchmark_slots(
        config,
        registry,
        max_prompts=max_prompts,
        slot_indices=slot_indices,
        slot_selectors=slot_selectors,
        apply_trigger_words=apply_trigger_words,
    )
    return _build_benchmark_plan(
        effective_config,
        slots,
        centroids=centroids,
        centroid_base_dir=centroid_base_dir,
        apply_trigger_words=apply_trigger_words,
    )


def load_suite_centroids(
    slots: Sequence[ResolvedSlot],
    *,
    base_dir: Path | None = None,
) -> dict[str, tuple[float, ...]]:
    """Load any available precomputed CLIP centroid vectors for Style Adapters in `slots`."""
    loaded: dict[str, tuple[float, ...]] = {}
    for slot in slots:
        for resolved_adapter in slot.adapters:
            adapter = resolved_adapter.adapter
            if adapter.id in loaded or not adapter.centroid_path:
                continue
            path = Path(adapter.centroid_path)
            if not path.is_absolute() and base_dir is not None:
                path = base_dir / path
            if not path.is_file():
                continue
            try:
                centroid = load_centroid(path)
            except LoraPipelineError as exc:
                raise EvaluationError(
                    f"Cannot load CLIP centroid '{path}' for Style Adapter '{adapter.id}': {exc}"
                ) from exc
            loaded[adapter.id] = centroid.vector
    return loaded


def find_missing_suite_centroids(
    slots: Sequence[ResolvedSlot],
    loaded_centroids: Mapping[str, Sequence[float]],
) -> tuple[str, ...]:
    """Return ordered unique Style Adapter IDs in `slots` lacking a loaded CLIP centroid."""
    missing: list[str] = []
    seen: set[str] = set()
    for slot in slots:
        for resolved_adapter in slot.adapters:
            aid = resolved_adapter.adapter.id
            if aid in seen:
                continue
            seen.add(aid)
            if aid not in loaded_centroids:
                missing.append(aid)
    return tuple(missing)


def _resolve_slot_style_target(
    slot: ResolvedSlot,
    *,
    suite_adapter_ids: Sequence[str],
    centroids: Mapping[str, Sequence[float]],
) -> tuple[tuple[float, ...] | None, str | None]:
    """Determine target (style_centroid, style_adapter_id) for scoring a Benchmark Slot.

    - If the Slot applies Style Adapter(s), use their (weighted normalized) centroid(s) and
      primary adapter ID.
    - If the Slot is a bare Base Model inside a suite that evaluates Style Adapter(s), score
      the Base Model against the suite's reference target style so Base vs. Style Adapter
      appears cleanly on the 2D Alignment-vs-Style trade-off chart.
    """
    active_adapters = [a for a in slot.adapters if a.strength > 0.0]
    if active_adapters:
        primary_id = active_adapters[0].adapter.id
        weighted_vecs = [
            (centroids[a.adapter.id], a.strength)
            for a in active_adapters
            if a.adapter.id in centroids
        ]
        blended = combine_weighted_centroids(weighted_vecs) if weighted_vecs else None
        return blended, primary_id

    if suite_adapter_ids:
        suite_vecs = [(centroids[aid], 1.0) for aid in suite_adapter_ids if aid in centroids]
        suite_centroid = combine_weighted_centroids(suite_vecs) if suite_vecs else None
        return suite_centroid, suite_adapter_ids[0]

    return None, None


def _invoke_generator(
    adapter: InferenceAdapter | SlotGenerator,
    request: SlotGenerationRequest,
) -> SlotGenerationResult:
    try:
        if isinstance(adapter, InferenceAdapter):
            return adapter.generate_slot(request)
        return adapter(request)
    except (InferenceError, EvaluationError, WorkerPoolExhaustedError):
        raise
    except Exception as exc:
        raise EvaluationError(
            f"Generation failed for Slot '{request.slot.label}': {exc}"
        ) from exc


def _invoke_scorer(
    scorer: ClipScorer,
    request: ClipScoreRequest,
) -> ClipScoreResult:
    try:
        return scorer.score(request)
    except (InferenceError, EvaluationError, WorkerPoolExhaustedError):
        raise
    except Exception as exc:
        raise EvaluationError(
            f"CLIP scoring failed for Slot '{request.slot_label}': {exc}"
        ) from exc


def _coerce_benchmark_plan(
    config_or_plan: BenchmarkPlan | BenchmarkConfig,
    registry: Registry | None,
    *,
    max_prompts: int | None = None,
    slot_indices: Sequence[int] | None = None,
    slot_selectors: Sequence[str] | None = None,
    centroids: Mapping[str, Sequence[float]] | None = None,
    centroid_base_dir: Path | None = None,
    apply_trigger_words: bool = True,
) -> BenchmarkPlan:
    if isinstance(config_or_plan, BenchmarkPlan):
        return config_or_plan
    if registry is None:
        raise EvaluationError("Registry is required when passing a raw BenchmarkConfig.")
    return plan_benchmark(
        config_or_plan,
        registry,
        max_prompts=max_prompts,
        slot_indices=slot_indices,
        slot_selectors=slot_selectors,
        centroids=centroids,
        centroid_base_dir=centroid_base_dir,
        apply_trigger_words=apply_trigger_words,
    )


def run_benchmark_stream(
    config: BenchmarkPlan | BenchmarkConfig,
    registry: Registry | None,
    adapter: InferenceAdapter | SlotGenerator,
    scorer: ClipScorer,
    *,
    max_prompts: int | None = None,
    slot_indices: Sequence[int] | None = None,
    centroids: Mapping[str, Sequence[float]] | None = None,
    centroid_base_dir: Path | None = None,
    apply_trigger_words: bool = True,
    gpu_cache: GpuBackendCache | None = None,
) -> Iterator[BenchmarkProgressEvent]:
    """Execute a Benchmark prompt suite sequentially across Slots, yielding live cell events."""
    plan = _coerce_benchmark_plan(
        config,
        registry,
        max_prompts=max_prompts,
        slot_indices=slot_indices,
        centroids=centroids,
        centroid_base_dir=centroid_base_dir,
        apply_trigger_words=apply_trigger_words,
    )
    prompts = plan.config.prompts
    slots = plan.slots
    resolved_centroids = plan.centroids_map

    # Unique ordered adapter IDs referenced anywhere in the suite
    suite_adapter_ids: list[str] = []
    for slot in slots:
        for a in slot.adapters:
            if a.adapter.id not in suite_adapter_ids:
                suite_adapter_ids.append(a.adapter.id)

    total_prompts = plan.total_prompts
    total_slots = plan.total_slots
    total_cells = plan.total_cells
    completed = 0

    for prompt_idx, prompt_entry in enumerate(prompts):
        # Deterministic per-prompt seed shared identically across all Slots
        prompt_seed = plan.config.seed + prompt_idx
        for slot in slots:
            gen_request = SlotGenerationRequest(
                slot=slot,
                prompt=apply_slot_trigger_words(
                    prompt_entry.prompt,
                    slot,
                    enabled=slot.apply_trigger_words,
                ),
                negative_prompt=prompt_entry.negative_prompt,
                seed=prompt_seed,
                steps=plan.config.steps,
                guidance_scale=plan.config.guidance_scale,
                resolution=plan.config.resolution,
                capture_strip=False,
                apply_trigger_words=slot.apply_trigger_words,
            )
            if gpu_cache is not None:
                gpu_cache.evict_clip_scorer()
                gpu_cache.evict_sdxl_pipelines(keep_base_model_id=slot.base_model.id)
            gen_result = _invoke_generator(adapter, gen_request)

            target_centroid, target_adapter_id = _resolve_slot_style_target(
                slot,
                suite_adapter_ids=suite_adapter_ids,
                centroids=resolved_centroids,
            )
            score_request = ClipScoreRequest(
                image=gen_result.image,
                prompt=prompt_entry.prompt,
                style_centroid=target_centroid,
                style_adapter_id=target_adapter_id,
                slot_label=slot.label,
                adapter_ids=tuple(a.adapter.id for a in slot.adapters),
                adapter_strengths=tuple(a.strength for a in slot.adapters),
            )
            if gpu_cache is not None:
                gpu_cache.evict_sdxl_pipelines()
            score_result = _invoke_scorer(scorer, score_request)

            cell = BenchmarkCellResult(
                prompt_index=prompt_idx,
                prompt_id=prompt_entry.id,
                prompt=prompt_entry.prompt,
                category=prompt_entry.category,
                slot_index=slot.slot_index,
                slot=slot,
                image=gen_result.image,
                clip_text_score=score_result.clip_text_score,
                clip_style_score=score_result.clip_style_score,
                generation_seconds=gen_result.elapsed_seconds,
                scoring_seconds=score_result.elapsed_seconds,
                worker_label=gen_result.worker_label,
                scorer_model=score_result.scorer_model,
            )
            completed += 1
            yield BenchmarkProgressEvent(
                cell=cell,
                completed_cells=completed,
                total_cells=total_cells,
                total_prompts=total_prompts,
                total_slots=total_slots,
            )


def run_benchmark(
    config: BenchmarkPlan | BenchmarkConfig,
    registry: Registry | None,
    adapter: InferenceAdapter | SlotGenerator,
    scorer: ClipScorer,
    *,
    max_prompts: int | None = None,
    slot_indices: Sequence[int] | None = None,
    centroids: Mapping[str, Sequence[float]] | None = None,
    centroid_base_dir: Path | None = None,
    apply_trigger_words: bool = True,
    execution_mode: str = "mock",
    created_at: str | None = None,
) -> BenchmarkRunOutcome:
    """Execute a full Benchmark suite and return an immutable BenchmarkRunOutcome."""
    plan = _coerce_benchmark_plan(
        config,
        registry,
        max_prompts=max_prompts,
        slot_indices=slot_indices,
        centroids=centroids,
        centroid_base_dir=centroid_base_dir,
        apply_trigger_words=apply_trigger_words,
    )
    cells = tuple(
        event.cell
        for event in run_benchmark_stream(
            plan,
            registry,
            adapter,
            scorer,
        )
    )
    aggregates = aggregate_benchmark_scores(cells)
    scorer_model = cells[-1].scorer_model if cells else scorer.model_name
    timestamp = created_at or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    return BenchmarkRunOutcome(
        config=plan.config,
        slots=plan.slots,
        cells=cells,
        aggregates=aggregates,
        execution_mode=execution_mode,
        scorer_model=scorer_model,
        created_at=timestamp,
        missing_centroid_adapters=plan.missing_centroid_adapters,
        apply_trigger_words=plan.apply_trigger_words,
    )


def _cell_image_relpath(cell: BenchmarkCellResult) -> str:
    prompt_slug = _safe_file_slug(cell.prompt_id)
    return f"benchmark/images/{cell.prompt_index:02d}_{prompt_slug}_slot_{cell.slot_index:02d}.png"


def benchmark_outcome_to_manifest(
    outcome: BenchmarkRunOutcome,
    *,
    run_id: str,
    title: str | None = None,
    notes: str = "",
) -> RunManifest:
    """Convert a completed BenchmarkRunOutcome into a canonical persisted RunManifest."""
    created_at = outcome.created_at or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    cfg = outcome.config

    # Representative first-prompt output per Slot for Gallery cards & Slot Outputs grid
    first_cell_by_slot: dict[int, BenchmarkCellResult] = {}
    total_time_by_slot: dict[int, float] = {}
    for cell in outcome.cells:
        first_cell_by_slot.setdefault(cell.slot_index, cell)
        total_time_by_slot[cell.slot_index] = (
            total_time_by_slot.get(cell.slot_index, 0.0)
            + cell.generation_seconds
            + cell.scoring_seconds
        )

    slot_outputs: list[RunSlotOutput] = []
    for slot in outcome.slots:
        rep = first_cell_by_slot.get(slot.slot_index)
        slot_outputs.append(
            RunSlotOutput(
                slot=RunSlotConfig(
                    slot_index=slot.slot_index,
                    label=slot.label,
                    base_model_id=slot.base_model.id,
                    adapters=tuple(
                        RunAdapterRef(adapter_id=a.adapter.id, strength=a.strength)
                        for a in slot.adapters
                    ),
                    apply_trigger_words=slot.apply_trigger_words,
                ),
                image_relpath=f"slots/slot_{slot.slot_index:02d}.png",
                elapsed_seconds=round(total_time_by_slot.get(slot.slot_index, 0.0), 3),
                worker_label=rep.worker_label if rep is not None else outcome.execution_mode,
            )
        )

    rows = tuple(
        RunBenchmarkRow(
            prompt_id=cell.prompt_id,
            prompt=cell.prompt,
            slot_label=cell.slot.label,
            clip_text_score=round(cell.clip_text_score, 6),
            clip_style_score=(
                None if cell.clip_style_score is None else round(cell.clip_style_score, 6)
            ),
            image_relpath=_cell_image_relpath(cell),
        )
        for cell in outcome.cells
    )

    slot_summaries = tuple(
        RunBenchmarkSlotSummary(
            slot_label=agg.slot_label,
            mean_clip_text=round(agg.mean_clip_text, 6),
            std_clip_text=round(agg.std_clip_text, 6),
            sample_count=agg.sample_count,
            mean_clip_style=(
                None if agg.mean_clip_style is None else round(agg.mean_clip_style, 6)
            ),
            std_clip_style=(
                None if agg.std_clip_style is None else round(agg.std_clip_style, 6)
            ),
        )
        for agg in outcome.aggregates
    )

    resolved_title = (title or "").strip() or f"CLIP Benchmark: {cfg.name}"
    prompt_summary = (
        f"Suite: {cfg.name} ({len(cfg.prompts)} prompts x {len(outcome.slots)} slots)"
    )

    return RunManifest(
        run_id=run_id,
        kind="benchmark",
        title=resolved_title,
        created_at=created_at,
        parameters=RunParameters(
            prompt=prompt_summary,
            negative_prompt=cfg.prompts[0].negative_prompt if cfg.prompts else "",
            seed=cfg.seed,
            steps=cfg.steps,
            guidance_scale=cfg.guidance_scale,
            resolution=cfg.resolution,
            capture_strip=False,
            apply_trigger_words=outcome.apply_trigger_words,
            execution_mode=outcome.execution_mode,
            extra=(
                ("suite_name", cfg.name),
                ("scorer_model", outcome.scorer_model),
                ("prompts_count", str(len(cfg.prompts))),
                ("slots_count", str(len(outcome.slots))),
                (
                    "missing_centroid_adapters",
                    ",".join(outcome.missing_centroid_adapters)
                    if outcome.missing_centroid_adapters
                    else "none",
                ),
            ),
        ),
        slots=tuple(slot_outputs),
        benchmark=RunBenchmarkSummary(
            suite_name=cfg.name,
            rows=rows,
            slot_summaries=slot_summaries,
            table_csv_relpath=DEFAULT_BENCHMARK_CSV_RELPATH,
            table_json_relpath=DEFAULT_BENCHMARK_JSON_RELPATH,
        ),
        notes=notes,
    )


def save_benchmark_outcome(
    outcome: BenchmarkRunOutcome,
    *,
    runs_dir: Path | str,
    run_id: str | None = None,
    title: str | None = None,
    notes: str = "",
    origin: RunOrigin = "local",
) -> RunRecord:
    """Persist a completed BenchmarkRunOutcome: manifest, slot previews, cell PNGs, CSV & JSON."""
    runs_path = Path(runs_dir)
    created_dt = datetime.now(UTC)
    if outcome.created_at:
        try:
            created_dt = datetime.fromisoformat(outcome.created_at.replace("Z", "+00:00"))
        except ValueError:
            created_dt = datetime.now(UTC)

    resolved_run_id = run_id or allocate_unique_run_id(
        runs_path,
        "benchmark",
        created_at=created_dt,
        slug=outcome.config.name,
    )
    manifest = benchmark_outcome_to_manifest(
        outcome,
        run_id=resolved_run_id,
        title=title,
        notes=notes,
    )

    # Save first-prompt representative PNG for each Slot under slots/slot_XX.png
    slot_images: dict[int, Image.Image] = {}
    for cell in outcome.cells:
        if cell.slot_index not in slot_images:
            slot_images[cell.slot_index] = cell.image

    record = save_run(
        manifest,
        runs_dir=runs_path,
        slot_images=slot_images,
        origin=origin,
    )

    # Persist every individual (prompt, Slot) PNG referenced by benchmark.rows
    for cell in outcome.cells:
        cell_rel = _cell_image_relpath(cell)
        dest = resolve_run_asset(record, cell_rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        cell.image.save(dest, format="PNG")

    return record


def _resolve_benchmark_failover_drainer(
    *,
    worker_pool: WorkerPoolStore | None,
    drain_failovers: BenchmarkFailoverDrainer | None,
    adapter: InferenceAdapter | SlotGenerator,
    scorer: ClipScorer,
) -> tuple[BenchmarkFailoverDrainer | None, bool]:
    """Return `(drainer, clear_before_start)` for draining Benchmark Worker failovers."""
    if drain_failovers is not None:
        return drain_failovers, False
    if worker_pool is not None:
        return worker_pool.drain_failovers, True

    stores: list[WorkerPoolStore] = []
    for candidate in (adapter, scorer):
        store = getattr(candidate, "pool_store", None)
        if isinstance(store, WorkerPoolStore) and store not in stores:
            stores.append(store)
    if not stores:
        return None, False
    if len(stores) == 1:
        return stores[0].drain_failovers, True

    def _drain_all() -> tuple[WorkerFailoverEvent, ...]:
        events: list[WorkerFailoverEvent] = []
        for store in stores:
            events.extend(store.drain_failovers())
        return tuple(events)

    return _drain_all, True


def stream_benchmark_and_save_run(
    config: BenchmarkPlan | BenchmarkConfig,
    registry: Registry | None,
    adapter: InferenceAdapter | SlotGenerator,
    scorer: ClipScorer,
    *,
    runs_dir: Path | str,
    max_prompts: int | None = None,
    slot_indices: Sequence[int] | None = None,
    centroids: Mapping[str, Sequence[float]] | None = None,
    centroid_base_dir: Path | None = None,
    apply_trigger_words: bool = True,
    execution_mode: str = "mock",
    title: str | None = None,
    notes: str = "",
    origin: RunOrigin = "local",
    worker_pool: WorkerPoolStore | None = None,
    drain_failovers: BenchmarkFailoverDrainer | None = None,
    gpu_cache: GpuBackendCache | None = None,
) -> Iterator[BenchmarkStreamEvent]:
    """Execute a Benchmark suite, emit lifecycle events, and persist a full or partial Run."""
    if isinstance(config, BenchmarkPlan):
        plan = config
    else:
        if registry is None:
            raise EvaluationError("Registry is required when passing a raw BenchmarkConfig.")
        effective_config, prelim_slots = _validate_and_resolve_benchmark_slots(
            config,
            registry,
            max_prompts=max_prompts,
            slot_indices=slot_indices,
            apply_trigger_words=apply_trigger_words,
        )
        prelim_total_cells = len(effective_config.prompts) * len(prelim_slots)
        try:
            plan = _build_benchmark_plan(
                effective_config,
                prelim_slots,
                centroids=centroids,
                centroid_base_dir=centroid_base_dir,
                apply_trigger_words=apply_trigger_words,
            )
        except (EvaluationError, InferenceError, WorkerPoolExhaustedError, OSError) as exc:
            yield BenchmarkFailedEvent(
                detail=str(exc),
                completed_cells=0,
                total_cells=prelim_total_cells,
                saved_record=None,
                partial_save_error=None,
            )
            return

    effective_config = plan.config
    slots = plan.slots
    total_prompts = plan.total_prompts
    total_slots = plan.total_slots
    total_cells = plan.total_cells
    missing_centroids = plan.missing_centroid_adapters

    failover_drainer, clear_before_start = _resolve_benchmark_failover_drainer(
        worker_pool=worker_pool,
        drain_failovers=drain_failovers,
        adapter=adapter,
        scorer=scorer,
    )
    if clear_before_start and failover_drainer is not None:
        failover_drainer()

    yield BenchmarkStartedEvent(
        config=effective_config,
        slots=slots,
        execution_mode=execution_mode,
        scorer_model=scorer.model_name,
        total_prompts=total_prompts,
        total_slots=total_slots,
        total_cells=total_cells,
        missing_centroid_adapters=missing_centroids,
        apply_trigger_words=plan.apply_trigger_words,
    )

    collected: list[BenchmarkCellResult] = []
    try:
        for progress in run_benchmark_stream(
            plan,
            registry,
            adapter,
            scorer,
            gpu_cache=gpu_cache,
        ):
            if failover_drainer is not None:
                for fo in failover_drainer():
                    yield BenchmarkFailoverEvent(failover=fo)

            cell = progress.cell
            collected.append(cell)
            partial_aggs = aggregate_benchmark_scores(collected)
            yield BenchmarkCellCompletedEvent(
                cell=cell,
                completed_cells=progress.completed_cells,
                total_cells=progress.total_cells,
                total_prompts=progress.total_prompts,
                total_slots=progress.total_slots,
                partial_aggregates=partial_aggs,
            )
    except (EvaluationError, InferenceError, WorkerPoolExhaustedError) as exc:
        if failover_drainer is not None:
            for fo in failover_drainer():
                yield BenchmarkFailoverEvent(failover=fo)

        saved_partial: RunRecord | None = None
        partial_save_error: str | None = None
        if collected:
            try:
                partial_aggs = aggregate_benchmark_scores(collected)
                scorer_model = collected[-1].scorer_model or scorer.model_name
                base_title = (title or "").strip() or f"CLIP Benchmark: {effective_config.name}"
                partial_title = (
                    base_title if base_title.startswith("[Partial]") else f"[Partial] {base_title}"
                )
                partial_notes = (
                    f"Partial Benchmark ({len(collected)}/{total_cells} cells completed): {exc}"
                )
                partial_outcome = BenchmarkRunOutcome(
                    config=effective_config,
                    slots=slots,
                    cells=tuple(collected),
                    aggregates=partial_aggs,
                    execution_mode=execution_mode,
                    scorer_model=scorer_model,
                    created_at=utc_now_iso(),
                    missing_centroid_adapters=missing_centroids,
                    apply_trigger_words=plan.apply_trigger_words,
                )
                saved_partial = save_benchmark_outcome(
                    partial_outcome,
                    runs_dir=runs_dir,
                    title=partial_title,
                    notes=partial_notes,
                    origin=origin,
                )
                yield BenchmarkRunSavedEvent(
                    record=saved_partial,
                    outcome=partial_outcome,
                    partial=True,
                    completed_cells=len(collected),
                    total_cells=total_cells,
                )
            except (RunPersistenceError, OSError) as save_exc:
                saved_partial = None
                partial_save_error = str(save_exc)

        yield BenchmarkFailedEvent(
            detail=str(exc),
            completed_cells=len(collected),
            total_cells=total_cells,
            saved_record=saved_partial,
            partial_save_error=partial_save_error,
        )
        return

    final_aggs = aggregate_benchmark_scores(collected)
    scorer_model = collected[-1].scorer_model if collected else scorer.model_name
    outcome = BenchmarkRunOutcome(
        config=effective_config,
        slots=slots,
        cells=tuple(collected),
        aggregates=final_aggs,
        execution_mode=execution_mode,
        scorer_model=scorer_model,
        created_at=utc_now_iso(),
        missing_centroid_adapters=missing_centroids,
        apply_trigger_words=plan.apply_trigger_words,
    )
    try:
        saved_record = save_benchmark_outcome(
            outcome,
            runs_dir=runs_dir,
            title=title,
            notes=notes,
            origin=origin,
        )
    except (RunPersistenceError, OSError) as save_exc:
        yield BenchmarkFailedEvent(
            detail=(
                f"All {total_cells} Benchmark cells completed, but saving Run failed: "
                f"{save_exc}"
            ),
            completed_cells=len(collected),
            total_cells=total_cells,
            saved_record=None,
            partial_save_error=None,
        )
        return

    yield BenchmarkRunSavedEvent(
        record=saved_record,
        outcome=outcome,
        partial=False,
        completed_cells=len(collected),
        total_cells=total_cells,
    )
