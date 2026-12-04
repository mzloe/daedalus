"""Single CLI entry point and subcommand dispatcher for Daedalus."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

from daedalus import __version__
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
    config = StudioConfig(
        mode=mode,
        registry_path=Path(args.registry),
        runs_dir=Path(args.runs_dir),
        showcase_dir=Path(args.showcase_dir),
        host=str(args.host),
        port=int(args.port),
    )
    try:
        launch_studio(config)
    except ConfigValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _make_stub_handler(
    command_label: str,
    ticket: str,
) -> Callable[[argparse.Namespace], int]:
    def _handler(_args: argparse.Namespace) -> int:
        print(
            f"Command 'daedalus {command_label}' is not implemented yet (scheduled for {ticket}).",
            file=sys.stderr,
        )
        return 2

    return _handler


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
        help="Launch the local dark-slate Gradio studio workbench.",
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
        "--mock",
        action="store_true",
        help="Serve deterministic mock outputs.",
    )
    worker_parser.set_defaults(handler=_make_stub_handler("worker", "Ticket #7"))

    # ddpm
    ddpm_parser = subparsers.add_parser(
        "ddpm",
        help="Stage 1 from-scratch DDPM training and fast DDIM sampling.",
    )
    ddpm_sub = ddpm_parser.add_subparsers(dest="ddpm_command", required=True)

    ddpm_train = ddpm_sub.add_parser("train", help="Train a from-scratch DDPM model.")
    ddpm_train.add_argument("--config", required=True, metavar="PATH")
    ddpm_train.add_argument("--device", default="auto")
    ddpm_train.set_defaults(handler=_make_stub_handler("ddpm train", "Ticket #5"))

    ddpm_sample = ddpm_sub.add_parser("sample", help="Sample images from a Scratch Checkpoint.")
    ddpm_sample.add_argument("--checkpoint", required=True, metavar="PATH")
    ddpm_sample.add_argument("--steps", type=int, default=50)
    ddpm_sample.add_argument("--seed", type=int, default=42)
    ddpm_sample.add_argument("--output", default="runs/ddpm_sample.png", metavar="PATH")
    ddpm_sample.set_defaults(handler=_make_stub_handler("ddpm sample", "Ticket #5"))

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
    lora_lol.add_argument("--captioner", default="template")
    lora_lol.set_defaults(handler=_make_stub_handler("lora prepare-lol", "Ticket #4"))

    lora_train = lora_sub.add_parser("train", help="Fine-tune an SDXL 1.0 Style Adapter.")
    lora_train.add_argument("--config", required=True, metavar="PATH")
    lora_train.add_argument("--dry-run", action="store_true")
    lora_train.set_defaults(handler=_make_stub_handler("lora train", "Ticket #4"))

    lora_centroid = lora_sub.add_parser(
        "centroid",
        help="Precompute a reference CLIP style centroid from dataset images.",
    )
    lora_centroid.add_argument("--images-dir", required=True, metavar="PATH")
    lora_centroid.add_argument("--output", required=True, metavar="PATH")
    lora_centroid.add_argument("--sample-count", type=int, default=24)
    lora_centroid.set_defaults(handler=_make_stub_handler("lora centroid", "Ticket #4"))

    # benchmark
    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Execute a quantitative CLIP Benchmark suite and persist a Run.",
    )
    benchmark_parser.add_argument("--config", required=True, metavar="PATH")
    benchmark_parser.add_argument("--registry", default=_DEFAULT_REGISTRY_PATH, metavar="PATH")
    benchmark_parser.add_argument(
        "--mode",
        choices=("gpu", "remote", "mock"),
        default="remote",
    )
    benchmark_parser.add_argument("--mock", action="store_true")
    benchmark_parser.add_argument("--runs-dir", default="runs", metavar="PATH")
    benchmark_parser.set_defaults(handler=_make_stub_handler("benchmark", "Ticket #8"))

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the selected Daedalus subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = args.handler
    return int(handler(args))
