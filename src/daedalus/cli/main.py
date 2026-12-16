"""Single CLI entry point and subcommand dispatcher for Daedalus."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from daedalus.evaluation.engine import BenchmarkFailoverDrainer
    from daedalus.evaluation.records import ClipScorer
    from daedalus.inference.engine import SlotGenerator
    from daedalus.inference.records import InferenceAdapter, ResolvedSlot
    from daedalus.workers import GpuBackendCache

from daedalus import __version__
from daedalus.ddpm import (
    DdpmError,
    compare_checkpoints_and_save_run,
    parse_grid_spec,
    sample_checkpoint,
    train_ddpm,
)
from daedalus.lora import (
    DEFAULT_CENTROID_SAMPLES,
    DEFAULT_CLIP_MODEL,
    DEFAULT_CLIP_PRETRAINED,
    DEFAULT_LOL_TRIGGER_WORD,
    CaptionerKind,
    DataDragonParseError,
    ImageFetcher,
    LoraPipelineError,
    build_style_centroid,
    prepare_lol_dataset,
    run_lora_training,
    save_centroid,
)
from daedalus.registry import (
    ConfigValidationError,
    Registry,
    load_benchmark_config,
    load_ddpm_config,
    load_lora_config,
    load_registry,
    validate_benchmark_against_registry,
    validate_lora_against_registry,
)

_DEFAULT_REGISTRY_PATH = "configs/registry.yaml"
_DEFAULT_BENCHMARK_PATH = "configs/benchmark_styles.yaml"
EXIT_CODE_PARTIAL_BENCHMARK = 3


def _handle_validate(args: argparse.Namespace) -> int:
    registry_path: str | None = args.registry
    ddpm_paths: list[str] = list(args.ddpm or [])
    lora_paths: list[str] = list(args.lora or [])
    benchmark_paths: list[str] = list(args.benchmark or [])

    if (
        registry_path is None
        and not ddpm_paths
        and not lora_paths
        and not benchmark_paths
    ):
        registry_path = _DEFAULT_REGISTRY_PATH

    has_error = False
    registry: Registry | None = None

    if registry_path is not None:
        try:
            registry = load_registry(registry_path)
        except ConfigValidationError as exc:
            print(str(exc), file=sys.stderr)
            has_error = True
        else:
            print(
                f"OK registry: {registry_path} "
                f"({len(registry.base_models)} Base Model(s), "
                f"{len(registry.style_adapters)} Style Adapter(s), "
                f"{len(registry.scratch_checkpoints)} Scratch Checkpoint(s))"
            )

    for path in ddpm_paths:
        try:
            ddpm_cfg = load_ddpm_config(path)
        except ConfigValidationError as exc:
            print(str(exc), file=sys.stderr)
            has_error = True
        else:
            print(
                f"OK ddpm: {path} "
                f"(name={ddpm_cfg.name}, dataset={ddpm_cfg.dataset}, "
                f"schedule={ddpm_cfg.noise_schedule}, epochs={ddpm_cfg.epochs})"
            )

    for path in lora_paths:
        try:
            lora_cfg = load_lora_config(path)
            if registry is not None:
                validate_lora_against_registry(lora_cfg, registry, source=path)
        except ConfigValidationError as exc:
            print(str(exc), file=sys.stderr)
            has_error = True
        else:
            print(
                f"OK lora: {path} "
                f"(adapter={lora_cfg.adapter_id}, base={lora_cfg.base_model_id}, "
                f"resolution={lora_cfg.resolution})"
            )

    for path in benchmark_paths:
        try:
            bench_cfg = load_benchmark_config(path)
            if registry is not None:
                validate_benchmark_against_registry(bench_cfg, registry, source=path)
        except ConfigValidationError as exc:
            print(str(exc), file=sys.stderr)
            has_error = True
        else:
            print(
                f"OK benchmark: {path} "
                f"(name={bench_cfg.name}, prompts={len(bench_cfg.prompts)}, "
                f"slots={len(bench_cfg.slots)})"
            )

    return 1 if has_error else 0


def _handle_ui(args: argparse.Namespace) -> int:
    if not (1 <= args.port <= 65535):
        print(f"Invalid --port {args.port}: must be between 1 and 65535.", file=sys.stderr)
        return 1

    from daedalus.ui import ExecutionMode, StudioConfig, launch_studio

    mode_raw: str = "mock" if args.mock else str(args.mode)
    mode = cast(ExecutionMode, mode_raw)
    ckpt_dirs = tuple(Path(p) for p in (args.checkpoints_dir or ["checkpoints"]))
    config = StudioConfig(
        mode=mode,
        registry_path=Path(args.registry),
        runs_dir=Path(args.runs_dir),
        showcase_dir=Path(args.showcase_dir),
        host=str(args.host),
        port=int(args.port),
        checkpoints_dirs=ckpt_dirs,
    )
    try:
        launch_studio(config)
    except ConfigValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _handle_worker(args: argparse.Namespace) -> int:
    if not (1 <= args.port <= 65535):
        print(f"Invalid --port {args.port}: must be between 1 and 65535.", file=sys.stderr)
        return 1

    from daedalus.workers import WorkerConfig, generate_worker_token, launch_worker

    raw_token = args.token.strip() if isinstance(args.token, str) else ""
    token = raw_token or generate_worker_token()
    config = WorkerConfig(
        registry_path=Path(args.registry),
        host=str(args.host),
        port=int(args.port),
        token=token,
        mock=bool(args.mock),
        worker_label=args.label,
        preload=bool(args.preload),
    )
    try:
        launch_worker(config)
    except (ConfigValidationError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _format_duration_compact(seconds: float) -> str:
    total_sec = max(0, round(seconds))
    mins, secs = divmod(total_sec, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}h{mins:02d}m{secs:02d}s"
    if mins:
        return f"{mins}m{secs:02d}s"
    return f"{seconds:.1f}s"


def _handle_ddpm_train(args: argparse.Namespace) -> int:
    import time

    from daedalus.ddpm.records import TrainingEpochSummary

    train_start = [0.0]

    def _on_dataset_progress(done: int, total: int) -> None:
        print(f"  [dataset] prepared {done:,}/{total:,} images", flush=True)

    def _on_epoch_complete(
        ep_summary: TrainingEpochSummary,
        total_epochs: int,
        epoch_elapsed: float,
    ) -> None:
        if train_start[0] <= 0.0:
            train_start[0] = time.monotonic() - epoch_elapsed
        elapsed = time.monotonic() - train_start[0]
        remaining_epochs = max(0, total_epochs - ep_summary.epoch)
        eta_sec = (elapsed / max(1, ep_summary.epoch)) * remaining_epochs
        saved_note = (
            f" | saved {ep_summary.checkpoint_path}"
            if ep_summary.checkpoint_path is not None
            else ""
        )
        print(
            f"  [Epoch {ep_summary.epoch:02d}/{total_epochs:02d}] "
            f"loss={ep_summary.mean_loss:.4f} | batches={ep_summary.batches} | "
            f"{epoch_elapsed:.1f}s (elapsed {_format_duration_compact(elapsed)}, "
            f"eta {_format_duration_compact(eta_sec)}){saved_note}",
            flush=True,
        )

    try:
        ddpm_cfg = load_ddpm_config(args.config)
        summary = train_ddpm(
            ddpm_cfg,
            device=args.device,
            output_dir_override=args.output_dir,
            epochs_override=args.epochs,
            base_channels_override=args.base_channels,
            max_batches_per_epoch=args.max_batches,
            synthetic=bool(args.synthetic),
            synthetic_samples=int(args.synthetic_samples),
            data_dir=args.data_dir,
            dataset_dir=args.dataset_dir,
            on_dataset_progress=_on_dataset_progress,
            on_epoch_complete=_on_epoch_complete,
        )
    except (ConfigValidationError, DdpmError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(
        f"OK ddpm train: {summary.config_name} "
        f"(dataset={summary.dataset}, device={summary.device}, "
        f"params={summary.parameter_count:,}, epochs={summary.epochs_completed}, "
        f"final_loss={summary.final_loss:.4f})"
    )
    for path in summary.milestone_paths:
        print(f"  checkpoint: {path}")
    return 0


def _handle_ddpm_sample(args: argparse.Namespace) -> int:
    checkpoints: list[str] = list(args.checkpoint or [])
    if not checkpoints:
        print("At least one --checkpoint path is required.", file=sys.stderr)
        return 1

    capture_strip = not bool(args.no_strip)
    try:
        rows, cols = parse_grid_spec(args.grid)
        if args.runs_dir is not None:
            specs = [
                (Path(p).stem, "", Path(p))
                for p in checkpoints
            ]
            record, results = compare_checkpoints_and_save_run(
                specs,
                runs_dir=args.runs_dir,
                ddim_steps=int(args.steps),
                seed=int(args.seed),
                grid_size=args.grid,
                capture_strip=capture_strip,
                device=args.device,
                title=args.title,
            )
            print(
                f"OK ddpm sample: saved Run '{record.manifest.run_id}' to '{record.root_dir}' "
                f"({len(results)} checkpoint(s), steps={args.steps}, seed={args.seed}, "
                f"grid={rows}x{cols})"
            )
            for slot_out in record.manifest.slots:
                img_file = record.root_dir / slot_out.image_relpath
                print(f"  slot {slot_out.slot.slot_index}: {img_file}")
                if slot_out.strip_relpath is not None:
                    strip_file = record.root_dir / slot_out.strip_relpath
                    print(f"  strip {slot_out.slot.slot_index}: {strip_file}")
            return 0

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        for idx, ckpt in enumerate(checkpoints):
            res = sample_checkpoint(
                ckpt,
                ddim_steps=int(args.steps),
                seed=int(args.seed),
                grid_rows=rows,
                grid_cols=cols,
                capture_strip=capture_strip,
                device=args.device,
            )
            if len(checkpoints) == 1:
                grid_out = output_path
            else:
                grid_out = output_path.with_name(
                    f"{output_path.stem}_{idx:02d}{output_path.suffix or '.png'}"
                )
            res.grid_image.save(grid_out, format="PNG")
            strip_out: Path | None = None
            if res.strip_image is not None:
                strip_out = grid_out.with_name(f"{grid_out.stem}_strip.png")
                res.strip_image.save(strip_out, format="PNG")
            meta = res.checkpoint_meta
            print(
                f"OK ddpm sample: '{grid_out}' "
                f"(epoch={meta.epoch}, schedule={meta.noise_schedule}, "
                f"steps={res.ddim_steps}, seed={res.seed}, elapsed={res.elapsed_seconds:.2f}s)"
            )
            if strip_out is not None:
                print(f"  strip: {strip_out}")
    except (DdpmError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _handle_lora_prepare_lol(args: argparse.Namespace) -> int:
    fetcher: ImageFetcher | None = None
    fixture_image_path: str | None = args.fixture_image
    if fixture_image_path is not None:
        try:
            fixture_bytes = Path(fixture_image_path).read_bytes()
        except OSError as exc:
            print(f"Cannot read --fixture-image '{fixture_image_path}': {exc}", file=sys.stderr)
            return 1

        def _fixture_fetcher(_url: str) -> bytes:
            return fixture_bytes

        fetcher = _fixture_fetcher

    def _on_lol_progress(done: int, total: int, file_name: str) -> None:
        if done == 1 or done == total or done % 20 == 0:
            print(f"  [prepare-lol] {done}/{total} saved (latest: {file_name})", flush=True)

    try:
        summary = prepare_lol_dataset(
            output_dir=args.output_dir,
            metadata_json_path=args.metadata_json,
            version=args.version,
            include_skins=not bool(args.default_skin_only),
            limit=args.limit,
            trigger_word=args.trigger_word,
            captioner=cast(CaptionerKind, args.captioner),
            fetcher=fetcher,
            on_progress=_on_lol_progress,
        )
    except (DataDragonParseError, LoraPipelineError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    version_tag = summary.ddragon_version or "unknown"
    print(
        f"OK lora prepare-lol: wrote {summary.sample_count} splash image(s) "
        f"and manifest '{summary.manifest_path}' "
        f"(ddragon={version_tag}, captioner={summary.captioner})"
    )
    return 0


def _handle_lora_train(args: argparse.Namespace) -> int:
    try:
        lora_cfg = load_lora_config(args.config)
        registry: Registry | None = None
        if args.registry is not None:
            registry = load_registry(args.registry)
            validate_lora_against_registry(lora_cfg, registry, source=args.config)

        result = run_lora_training(
            lora_cfg,
            registry=registry,
            dry_run=bool(args.dry_run),
            output_dir_override=args.output_dir,
        )
    except (ConfigValidationError, LoraPipelineError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    plan = result.plan
    if result.dry_run:
        print(
            f"OK lora train (dry-run): adapter={plan.adapter_id}, "
            f"base={plan.base_model_location}, vae={plan.vae_location}, "
            f"resolution={plan.resolution}, precision={plan.mixed_precision}, "
            f"optimizer={plan.optimizer}, unet_only={plan.unet_only}, "
            f"steps={plan.train_steps}, effective_batch={plan.effective_batch_size}"
        )
        print(f"  dataset: {plan.dataset_status}")
        print(f"  plan saved: {result.plan_path}")
        for warning in plan.t4_warnings:
            print(f"  WARNING (T4): {warning}")
        return 0

    print(
        f"OK lora train: adapter={plan.adapter_id}, steps={result.steps_completed}, "
        f"weights='{result.adapter_path}', plan='{result.plan_path}'"
    )
    return 0


def _handle_lora_centroid(args: argparse.Namespace) -> int:
    try:
        centroid = build_style_centroid(
            images_dir=args.images_dir,
            dataset_id=args.dataset_id,
            split=args.split,
            image_column=args.image_column,
            sample_count=args.sample_count,
            model_name=args.model_name,
            pretrained=args.pretrained,
            mock=bool(args.mock),
            mock_dim=args.dim,
        )
        saved_path = save_centroid(centroid, args.output)
    except (LoraPipelineError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(
        f"OK lora centroid: saved '{saved_path}' "
        f"(model={centroid.model_name}, samples={centroid.sample_count}, "
        f"dim={centroid.embedding_dim}, norm={centroid.norm:.6f}, "
        f"mean_cos={centroid.mean_cosine_to_centroid:.4f}±{centroid.std_cosine_to_centroid:.4f})"
    )
    return 0


def _setup_benchmark_backends(
    args: argparse.Namespace,
    registry: Registry,
    slots: Sequence[ResolvedSlot],
    *,
    gpu_cache: GpuBackendCache | None = None,
) -> tuple[InferenceAdapter | SlotGenerator, ClipScorer, str, BenchmarkFailoverDrainer | None]:
    """Resolve CLI Benchmark (adapter, scorer, mode, drain_failovers) via daedalus.workers."""
    from daedalus.workers import (
        WorkerPoolStore,
        resolve_execution_backends,
        validate_worker_endpoint,
    )

    mode: str = "mock" if args.mock else str(args.mode)
    pool_store: WorkerPoolStore | None = None

    if mode == "remote":
        urls: list[str] = list(args.worker_url or [])
        tokens: list[str] = list(args.worker_token or [])
        if not urls:
            raise ValueError(
                "Remote benchmark mode requires at least one --worker-url and --worker-token "
                "(or pass --mock for deterministic local execution)."
            )
        if not tokens:
            raise ValueError(
                "Remote benchmark mode requires --worker-token matching each --worker-url."
            )
        if len(tokens) == 1 and len(urls) > 1:
            tokens = tokens * len(urls)
        elif len(tokens) != len(urls):
            raise ValueError(
                f"Mismatch between --worker-url count ({len(urls)}) and "
                f"--worker-token count ({len(tokens)})."
            )

        endpoints = [
            validate_worker_endpoint(url, tok, label=f"worker-{idx + 1}")
            for idx, (url, tok) in enumerate(zip(urls, tokens, strict=True))
        ]
        pool_store = WorkerPoolStore(endpoints)

    resolved = resolve_execution_backends(
        mode,
        registry,
        slots=slots,
        worker_pool=pool_store,
        gpu_cache=gpu_cache,
        require_scorer=True,
    )
    if resolved.adapter is None or resolved.scorer is None:
        raise ValueError(
            resolved.unavailable_reason
            or f"No Benchmark inference/scoring backend is available for mode '{mode}'."
        )
    return (
        resolved.adapter,
        resolved.scorer,
        resolved.effective_mode,
        resolved.drain_failovers,
    )


def _handle_benchmark(args: argparse.Namespace) -> int:
    from daedalus.evaluation import (
        BenchmarkCellCompletedEvent,
        BenchmarkFailedEvent,
        BenchmarkFailoverEvent,
        BenchmarkRunSavedEvent,
        BenchmarkStartedEvent,
        EvaluationError,
        format_benchmark_ranking_table,
        plan_benchmark,
        stream_benchmark_and_save_run,
    )
    from daedalus.inference import InferenceError
    from daedalus.registry import resolve_registry_project_root
    from daedalus.runs import RunPersistenceError
    from daedalus.workers import (
        GpuBackendCache,
        WorkerPoolExhaustedError,
        WorkerValidationError,
    )

    if args.max_prompts is not None and args.max_prompts < 1:
        print(f"Invalid --max-prompts {args.max_prompts}: must be >= 1.", file=sys.stderr)
        return 1

    try:
        registry = load_registry(args.registry)
        bench_cfg = load_benchmark_config(args.config)
        validate_benchmark_against_registry(bench_cfg, registry, source=args.config)
    except ConfigValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    centroid_base_dir = resolve_registry_project_root(Path(args.registry))
    apply_trigger_words = not bool(getattr(args, "no_trigger_words", False))
    try:
        plan = plan_benchmark(
            bench_cfg,
            registry,
            max_prompts=args.max_prompts,
            slot_selectors=args.slot if args.slot else None,
            centroid_base_dir=centroid_base_dir,
            apply_trigger_words=apply_trigger_words,
        )
    except EvaluationError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    gpu_cache = GpuBackendCache()
    saved_event: BenchmarkRunSavedEvent | None = None
    failed_event: BenchmarkFailedEvent | None = None

    try:
        adapter, scorer, mode, drain_failovers = _setup_benchmark_backends(
            args,
            registry,
            plan.slots,
            gpu_cache=gpu_cache,
        )

        for event in stream_benchmark_and_save_run(
            plan,
            registry,
            adapter,
            scorer,
            runs_dir=args.runs_dir,
            execution_mode=mode,
            origin="local",
            drain_failovers=drain_failovers,
            gpu_cache=gpu_cache if mode == "gpu" else None,
        ):
            if isinstance(event, BenchmarkStartedEvent):
                if event.missing_centroid_adapters:
                    print(
                        "NOTE: Style CLIP centroid file(s) missing for adapter(s): "
                        f"{', '.join(event.missing_centroid_adapters)}",
                        file=sys.stderr,
                    )
            elif isinstance(event, BenchmarkFailoverEvent):
                fo = event.failover
                print(
                    f"  [failover] {fo.from_worker_label} -> {fo.to_worker_label}: {fo.reason}",
                    file=sys.stderr,
                    flush=True,
                )
            elif isinstance(event, BenchmarkCellCompletedEvent):
                cell = event.cell
                style_str = (
                    f"{cell.clip_style_score:.4f}"
                    if cell.clip_style_score is not None
                    else "n/a"
                )
                elapsed = cell.generation_seconds + cell.scoring_seconds
                print(
                    f"  [{event.completed_cells}/{event.total_cells}] "
                    f"prompt={cell.prompt_id} | slot={cell.slot.label} | "
                    f"text={cell.clip_text_score:.4f} | style={style_str} | {elapsed:.2f}s",
                    flush=True,
                )
            elif isinstance(event, BenchmarkRunSavedEvent):
                saved_event = event
            elif isinstance(event, BenchmarkFailedEvent):
                failed_event = event
    except (
        EvaluationError,
        InferenceError,
        RunPersistenceError,
        WorkerPoolExhaustedError,
        WorkerValidationError,
        ValueError,
        OSError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        gpu_cache.unload_all()

    if failed_event is not None:
        if failed_event.saved_record is not None:
            partial_record = failed_event.saved_record
            if saved_event is not None:
                print()
                print(format_benchmark_ranking_table(saved_event.outcome))
                print()
            print(
                f"PARTIAL benchmark: saved partial Run '{partial_record.manifest.run_id}' "
                f"({failed_event.completed_cells}/{failed_event.total_cells} cells completed) "
                f"to '{partial_record.root_dir}'",
                file=sys.stderr,
            )
            print(f"  manifest : {partial_record.root_dir / 'manifest.json'}", file=sys.stderr)
            print(
                f"  scores   : {partial_record.root_dir / 'benchmark/scores.csv'}",
                file=sys.stderr,
            )
            print(f"  error    : {failed_event.detail}", file=sys.stderr)
            return EXIT_CODE_PARTIAL_BENCHMARK

        print(failed_event.detail, file=sys.stderr)
        if failed_event.partial_save_error:
            print(f"  partial save failed: {failed_event.partial_save_error}", file=sys.stderr)
        return 1

    if saved_event is None:
        print("Benchmark finished without saving a Run.", file=sys.stderr)
        return 1

    record = saved_event.record
    outcome = saved_event.outcome
    print()
    print(format_benchmark_ranking_table(outcome))
    print()
    csv_path = record.root_dir / "benchmark/scores.csv"
    json_path = record.root_dir / "benchmark/scores.json"
    print(f"OK benchmark: saved Run '{record.manifest.run_id}' to '{record.root_dir}'")
    print(f"  manifest : {record.root_dir / 'manifest.json'}")
    print(f"  scores   : {csv_path}")
    print(f"  json     : {json_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level Daedalus CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="daedalus",
        description="Daedalus 2D diffusion training, inference, and benchmarking workbench.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # validate
    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate declarative registry and DDPM/LoRA/Benchmark YAML configurations.",
    )
    validate_parser.add_argument(
        "--registry",
        metavar="PATH",
        help=f"Path to registry YAML (defaults to {_DEFAULT_REGISTRY_PATH} when no flags given).",
    )
    validate_parser.add_argument(
        "--ddpm",
        action="append",
        metavar="PATH",
        help="Path to a Stage 1 DDPM YAML config (repeatable).",
    )
    validate_parser.add_argument(
        "--lora",
        action="append",
        metavar="PATH",
        help="Path to a Stage 2 LoRA YAML config (repeatable).",
    )
    validate_parser.add_argument(
        "--benchmark",
        action="append",
        metavar="PATH",
        help="Path to a Benchmark suite YAML config (repeatable).",
    )
    validate_parser.set_defaults(handler=_handle_validate)

    # ui
    ui_parser = subparsers.add_parser(
        "ui",
        help="Launch the local Daedalus Studio web workbench.",
    )
    ui_parser.add_argument(
        "--mode",
        choices=("gpu", "remote", "local", "mock"),
        default="local",
        help="Execution mode for generation and scoring.",
    )
    ui_parser.add_argument(
        "--mock",
        action="store_true",
        help="Shortcut for --mode mock (deterministic zero-GPU local mode).",
    )
    ui_parser.add_argument("--registry", default=_DEFAULT_REGISTRY_PATH, metavar="PATH")
    ui_parser.add_argument("--runs-dir", default="runs", metavar="PATH")
    ui_parser.add_argument("--showcase-dir", default="runs/showcase", metavar="PATH")
    ui_parser.add_argument(
        "--checkpoints-dir",
        action="append",
        default=None,
        metavar="PATH",
        help="Directory to scan for local Stage 1 Scratch Checkpoints (.pt, repeatable).",
    )
    ui_parser.add_argument("--host", default="127.0.0.1")
    ui_parser.add_argument("--port", type=int, default=7860)
    ui_parser.set_defaults(handler=_handle_ui)

    # worker
    worker_parser = subparsers.add_parser(
        "worker",
        help="Start the authenticated FastAPI remote GPU Worker.",
    )
    worker_parser.add_argument("--registry", default=_DEFAULT_REGISTRY_PATH, metavar="PATH")
    worker_parser.add_argument("--host", default="0.0.0.0")
    worker_parser.add_argument("--port", type=int, default=8000)
    worker_parser.add_argument("--token", default=None, help="Per-session bearer token.")
    worker_parser.add_argument(
        "--label",
        default=None,
        help="Optional display label advertised by this Worker in /health and results.",
    )
    worker_parser.add_argument(
        "--mock",
        action="store_true",
        help="Serve deterministic mock outputs.",
    )
    worker_parser.add_argument(
        "--preload",
        action="store_true",
        help="Eagerly download and load the SDXL Base Model into GPU VRAM at startup.",
    )
    worker_parser.set_defaults(handler=_handle_worker)

    # ddpm
    ddpm_parser = subparsers.add_parser(
        "ddpm",
        help="Stage 1 from-scratch DDPM training and fast DDIM sampling.",
    )
    ddpm_sub = ddpm_parser.add_subparsers(dest="ddpm_command", required=True)

    ddpm_train = ddpm_sub.add_parser("train", help="Train a from-scratch DDPM model.")
    ddpm_train.add_argument("--config", required=True, metavar="PATH")
    ddpm_train.add_argument("--device", default="auto")
    ddpm_train.add_argument("--output-dir", default=None, metavar="PATH")
    ddpm_train.add_argument("--epochs", type=int, default=None)
    ddpm_train.add_argument(
        "--base-channels",
        type=int,
        default=None,
        help="Optional U-Net base channel width override (e.g. 16 for fast CPU smoke tests).",
    )
    ddpm_train.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on training batches per epoch for fast smoke tests.",
    )
    ddpm_train.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic offline synthetic sprites instead of downloading datasets.",
    )
    ddpm_train.add_argument(
        "--synthetic-samples",
        type=int,
        default=128,
        help="Sample count when --synthetic is enabled.",
    )
    ddpm_train.add_argument("--data-dir", default="data", metavar="PATH")
    ddpm_train.add_argument(
        "--dataset-dir",
        default=None,
        metavar="PATH",
        help="Optional local folder of images for pixel_sprites training.",
    )
    ddpm_train.set_defaults(handler=_handle_ddpm_train)

    ddpm_sample = ddpm_sub.add_parser("sample", help="Sample images from a Scratch Checkpoint.")
    ddpm_sample.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        metavar="PATH",
        help="Path to a Scratch Checkpoint (.pt). Repeat to compare multiple checkpoints.",
    )
    ddpm_sample.add_argument("--steps", type=int, default=50)
    ddpm_sample.add_argument("--seed", type=int, default=42)
    ddpm_sample.add_argument(
        "--grid", default="2x2", help="Output grid dimensions (e.g. 2x2, 4x4)."
    )
    ddpm_sample.add_argument("--output", default="runs/ddpm_sample.png", metavar="PATH")
    ddpm_sample.add_argument(
        "--no-strip",
        action="store_true",
        help="Skip saving intermediate denoising progression strips.",
    )
    ddpm_sample.add_argument(
        "--runs-dir",
        default=None,
        metavar="PATH",
        help="When set, persist outputs as a canonical DDPM Run inside this directory.",
    )
    ddpm_sample.add_argument("--title", default=None, help="Optional title when saving a Run.")
    ddpm_sample.add_argument("--device", default="cpu")
    ddpm_sample.set_defaults(handler=_handle_ddpm_sample)

    # lora
    lora_parser = subparsers.add_parser(
        "lora",
        help="Stage 2 SDXL Style Adapter dataset preparation, training, and centroids.",
    )
    lora_sub = lora_parser.add_subparsers(dest="lora_command", required=True)

    lora_lol = lora_sub.add_parser(
        "prepare-lol",
        help="Fetch Riot Data Dragon League of Legends splash arts and build caption manifest.",
    )
    lora_lol.add_argument("--output-dir", required=True, metavar="PATH")
    lora_lol.add_argument("--limit", type=int, default=None)
    lora_lol.add_argument("--captioner", choices=("template", "vlm"), default="template")
    lora_lol.add_argument("--trigger-word", default=DEFAULT_LOL_TRIGGER_WORD)
    lora_lol.add_argument("--version", default=None, help="Riot Data Dragon patch version.")
    lora_lol.add_argument(
        "--default-skin-only",
        action="store_true",
        help="Include only each champion's base splash art (skin 0).",
    )
    lora_lol.add_argument(
        "--metadata-json",
        default=None,
        metavar="PATH",
        help="Optional local Data Dragon champion JSON file instead of fetching from CDN.",
    )
    lora_lol.add_argument(
        "--fixture-image",
        default=None,
        metavar="PATH",
        help="Optional local image file used as splash bytes for offline verification.",
    )
    lora_lol.set_defaults(handler=_handle_lora_prepare_lol)

    lora_train = lora_sub.add_parser("train", help="Fine-tune an SDXL 1.0 Style Adapter.")
    lora_train.add_argument("--config", required=True, metavar="PATH")
    lora_train.add_argument("--registry", default=None, metavar="PATH")
    lora_train.add_argument("--output-dir", default=None, metavar="PATH")
    lora_train.add_argument("--dry-run", action="store_true")
    lora_train.set_defaults(handler=_handle_lora_train)

    lora_centroid = lora_sub.add_parser(
        "centroid",
        help="Precompute a CLIP style centroid from local images or a Hugging Face dataset.",
    )
    centroid_src = lora_centroid.add_mutually_exclusive_group(required=True)
    centroid_src.add_argument(
        "--images-dir",
        default=None,
        metavar="PATH",
        help="Directory of local reference images (.png, .jpg, .jpeg, .webp).",
    )
    centroid_src.add_argument(
        "--dataset-id",
        default=None,
        metavar="HF_ID",
        help="Hugging Face dataset ID (e.g. diffusers/pokemon-gpt4-captions).",
    )
    lora_centroid.add_argument(
        "--split",
        default="train",
        help="Hugging Face dataset split (used with --dataset-id, default: train).",
    )
    lora_centroid.add_argument(
        "--image-column",
        default="image",
        help="Image column name in the Hugging Face dataset (default: image).",
    )
    lora_centroid.add_argument("--output", required=True, metavar="PATH")
    lora_centroid.add_argument("--sample-count", type=int, default=DEFAULT_CENTROID_SAMPLES)
    lora_centroid.add_argument("--model-name", default=DEFAULT_CLIP_MODEL)
    lora_centroid.add_argument("--pretrained", default=DEFAULT_CLIP_PRETRAINED)
    lora_centroid.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic pixel-hash mock CLIP embeddings (no GPU dependencies).",
    )
    lora_centroid.add_argument("--dim", type=int, default=512, help="Mock embedding dimension.")
    lora_centroid.set_defaults(handler=_handle_lora_centroid)

    # benchmark
    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Execute a quantitative CLIP Benchmark suite and persist a Run.",
    )
    benchmark_parser.add_argument(
        "--config",
        default=_DEFAULT_BENCHMARK_PATH,
        metavar="PATH",
        help=f"Path to Benchmark suite YAML (default: {_DEFAULT_BENCHMARK_PATH}).",
    )
    benchmark_parser.add_argument("--registry", default=_DEFAULT_REGISTRY_PATH, metavar="PATH")
    benchmark_parser.add_argument(
        "--mode",
        choices=("gpu", "remote", "mock"),
        default="remote",
        help="Execution mode for image generation and CLIP scoring.",
    )
    benchmark_parser.add_argument(
        "--mock",
        action="store_true",
        help="Shortcut for --mode mock (deterministic zero-GPU execution).",
    )
    benchmark_parser.add_argument("--runs-dir", default="runs", metavar="PATH")
    benchmark_parser.add_argument(
        "--worker-url",
        action="append",
        default=None,
        metavar="URL",
        help="Remote GPU Worker base URL (repeatable for automatic failover).",
    )
    benchmark_parser.add_argument(
        "--worker-token",
        action="append",
        default=None,
        metavar="TOKEN",
        help="Bearer token matching --worker-url (repeatable or single shared token).",
    )
    benchmark_parser.add_argument(
        "--max-prompts",
        type=int,
        default=None,
        metavar="N",
        help="Optional cap on the number of prompts from the suite to evaluate.",
    )
    benchmark_parser.add_argument(
        "--slot",
        action="append",
        default=None,
        metavar="LABEL_OR_INDEX",
        help="Select a subset of Slots from the suite by label or 0-based index (repeatable).",
    )
    benchmark_parser.add_argument(
        "--no-trigger-words",
        action="store_true",
        help="Disable automatic per-Slot Style Adapter trigger-word injection.",
    )
    benchmark_parser.set_defaults(handler=_handle_benchmark)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the selected Daedalus subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = args.handler
    return int(handler(args))
