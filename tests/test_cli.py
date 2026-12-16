"""Seam #8 tests for the daedalus CLI argument parsing and subcommand dispatch."""

from __future__ import annotations

from pathlib import Path

import pytest

from daedalus.cli import build_parser, main


def _write_valid_bundle(tmp_path: Path) -> dict[str, Path]:
    registry_path = tmp_path / "registry.yaml"
    registry_path.write_text(
        """
base_models:
  - id: sdxl-base-1.0
    name: SDXL 1.0 Base
    source:
      kind: huggingface
      location: stabilityai/stable-diffusion-xl-base-1.0

style_adapters:
  - id: pokemon-sdxl-lora
    name: Pokemon Style
    base_model_id: sdxl-base-1.0
    source:
      kind: local
      location: checkpoints/pokemon.safetensors

scratch_checkpoints:
  - id: ddpm-fashion-e15
    name: Fashion Epoch 15
    dataset: fashion_mnist
    epoch: 15
    in_channels: 1
    image_size: 32
    noise_schedule: cosine
    timesteps: 1000
    source:
      kind: local
      location: checkpoints/ddpm_fashion_e15.pt
""".strip()
        + "\n",
        encoding="utf-8",
    )

    ddpm_path = tmp_path / "ddpm.yaml"
    ddpm_path.write_text(
        """
name: fashion-smoke
dataset: fashion_mnist
in_channels: 1
image_size: 32
noise_schedule: linear
timesteps: 1000
ddim_steps: 50
epochs: 5
batch_size: 64
learning_rate: 0.0002
milestone_epochs: [5]
output_dir: checkpoints/ddpm_fashion
""".strip()
        + "\n",
        encoding="utf-8",
    )

    lora_path = tmp_path / "lora.yaml"
    lora_path.write_text(
        """
name: pokemon-lora
adapter_id: pokemon-sdxl-lora
base_model_id: sdxl-base-1.0
dataset_kind: huggingface
dataset_source: lambdalabs/pokemon-blip-captions
trigger_word: pokemon style
train_steps: 1000
batch_size: 1
learning_rate: 0.0001
output_dir: checkpoints/lora_pokemon
""".strip()
        + "\n",
        encoding="utf-8",
    )

    benchmark_path = tmp_path / "benchmark.yaml"
    benchmark_path.write_text(
        """
name: quick-bench
seed: 42
steps: 20
guidance_scale: 7.5
resolution: 1024
prompts:
  - id: p1
    prompt: a friendly forest creature
slots:
  - label: Base
    base_model_id: sdxl-base-1.0
    adapters: []
  - label: Pokemon
    base_model_id: sdxl-base-1.0
    adapters:
      - adapter_id: pokemon-sdxl-lora
        strength: 0.8
""".strip()
        + "\n",
        encoding="utf-8",
    )

    return {
        "registry": registry_path,
        "ddpm": ddpm_path,
        "lora": lora_path,
        "benchmark": benchmark_path,
    }


def test_cli_validate_succeeds_for_valid_configs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = _write_valid_bundle(tmp_path)

    exit_code = main(
        [
            "validate",
            "--registry",
            str(paths["registry"]),
            "--ddpm",
            str(paths["ddpm"]),
            "--lora",
            str(paths["lora"]),
            "--benchmark",
            str(paths["benchmark"]),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "OK registry" in captured.out
    assert "OK ddpm" in captured.out
    assert "OK lora" in captured.out
    assert "OK benchmark" in captured.out
    assert captured.err == ""


def test_cli_validate_fails_loudly_on_cross_reference_mismatch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = _write_valid_bundle(tmp_path)
    broken_benchmark = tmp_path / "broken_benchmark.yaml"
    broken_benchmark.write_text(
        """
name: broken-bench
seed: 42
steps: 20
guidance_scale: 7.5
resolution: 1024
prompts:
  - id: p1
    prompt: a wizard
slots:
  - label: Missing Adapter Slot
    base_model_id: sdxl-base-1.0
    adapters:
      - adapter_id: unknown-style-adapter
        strength: 0.8
""".strip()
        + "\n",
        encoding="utf-8",
    )

    exit_code = main(
        [
            "validate",
            "--registry",
            str(paths["registry"]),
            "--benchmark",
            str(broken_benchmark),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "unknown-style-adapter" in captured.err


def test_cli_parses_all_domain_subcommands_cleanly() -> None:
    parser = build_parser()

    ui_args = parser.parse_args(["ui", "--mock", "--port", "7861"])
    assert ui_args.command == "ui"
    assert ui_args.mock is True
    assert ui_args.port == 7861

    worker_args = parser.parse_args(["worker", "--port", "8080", "--mock"])
    assert worker_args.command == "worker"
    assert worker_args.port == 8080
    assert worker_args.mock is True

    ddpm_train = parser.parse_args(["ddpm", "train", "--config", "configs/ddpm.yaml"])
    assert ddpm_train.command == "ddpm"
    assert ddpm_train.ddpm_command == "train"
    assert ddpm_train.config == "configs/ddpm.yaml"

    ddpm_sample = parser.parse_args(
        ["ddpm", "sample", "--checkpoint", "ckpt.pt", "--steps", "50", "--seed", "7"]
    )
    assert ddpm_sample.ddpm_command == "sample"
    assert ddpm_sample.steps == 50

    lora_prep = parser.parse_args(["lora", "prepare-lol", "--output-dir", "data/lol"])
    assert lora_prep.command == "lora"
    assert lora_prep.lora_command == "prepare-lol"
    assert lora_prep.output_dir == "data/lol"

    lora_train = parser.parse_args(["lora", "train", "--config", "configs/lora.yaml", "--dry-run"])
    assert lora_train.lora_command == "train"
    assert lora_train.dry_run is True

    bench_args = parser.parse_args(
        ["benchmark", "--config", "configs/benchmark.yaml", "--mock"]
    )
    assert bench_args.command == "benchmark"
    assert bench_args.mock is True


def test_cli_benchmark_subcommand_executes_mock_suite(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runs_dir = tmp_path / "runs"
    exit_code = main(
        [
            "benchmark",
            "--config",
            "configs/benchmark_styles.yaml",
            "--registry",
            "configs/registry.yaml",
            "--mock",
            "--max-prompts",
            "1",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "OK benchmark:" in captured.out
    assert "SDXL Base" in captured.out


def test_cli_ui_rejects_invalid_port_and_missing_registry(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_port_code = main(["ui", "--port", "99999"])
    captured = capsys.readouterr()
    assert bad_port_code == 1
    assert "invalid --port" in captured.err.lower()

    missing_reg = tmp_path / "does_not_exist.yaml"
    missing_code = main(["ui", "--registry", str(missing_reg)])
    captured = capsys.readouterr()
    assert missing_code == 1
    assert "cannot read file" in captured.err.lower()


def test_cli_validate_passes_on_all_repo_sample_configs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    configs_dir = repo_root / "configs"

    exit_code = main(
        [
            "validate",
            "--registry",
            str(configs_dir / "registry.yaml"),
            "--ddpm",
            str(configs_dir / "ddpm_fashion_mnist.yaml"),
            "--ddpm",
            str(configs_dir / "ddpm_pixel_sprites.yaml"),
            "--lora",
            str(configs_dir / "lora_pokemon.yaml"),
            "--lora",
            str(configs_dir / "lora_lol.yaml"),
            "--benchmark",
            str(configs_dir / "benchmark_styles.yaml"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert captured.out.count("OK ") == 6


def test_cli_benchmark_exits_3_and_saves_partial_run_on_mid_suite_worker_failure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    import httpx
    from fastapi.testclient import TestClient

    cli_main_mod = importlib.import_module("daedalus.cli.main")
    from daedalus.evaluation import RemoteWorkerClipScorer
    from daedalus.inference import RemoteWorkerAdapter
    from daedalus.registry import load_registry
    from daedalus.runs import load_run
    from daedalus.workers import WorkerEndpoint, WorkerPoolStore, create_worker_app

    registry = load_registry("configs/registry.yaml")
    worker_app = create_worker_app(
        registry=registry,
        token="tok-cli-partial",
        mock=True,
        worker_label="Worker CLI-1",
    )
    worker_tc = TestClient(worker_app)

    def _run_with_fail_after(fail_on_gen_call: int, runs_dir: Path) -> tuple[int, str, str]:
        gen_calls = 0

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal gen_calls
            if request.url.path == "/v1/generate":
                gen_calls += 1
                if gen_calls >= fail_on_gen_call:
                    raise httpx.ConnectError(
                        f"Worker tunnel dropped on generation #{gen_calls}",
                        request=request,
                    )
            resp = worker_tc.request(
                request.method,
                request.url.path,
                headers=dict(request.headers),
                content=request.content,
            )
            return httpx.Response(
                status_code=resp.status_code,
                headers=dict(resp.headers),
                content=resp.content,
                request=request,
            )

        with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
            pool_store = WorkerPoolStore(
                (WorkerEndpoint("w1", "http://w1.cli.local", "tok-cli-partial", "Worker CLI-1"),),
                client=http_client,
            )
            adapter = RemoteWorkerAdapter(pool_store, timeout_seconds=15.0)
            scorer = RemoteWorkerClipScorer(pool_store, timeout_seconds=15.0)
            monkeypatch.setattr(
                cli_main_mod,
                "_setup_benchmark_backends",
                lambda _args, _reg, _slots, gpu_cache=None: (adapter, scorer, "remote", None),
            )
            rc = main(
                [
                    "benchmark",
                    "--config",
                    "configs/benchmark_styles.yaml",
                    "--registry",
                    "configs/registry.yaml",
                    "--mode",
                    "remote",
                    "--max-prompts",
                    "1",
                    "--runs-dir",
                    str(runs_dir),
                ]
            )
        captured = capsys.readouterr()
        return rc, captured.out, captured.err

    # 1. Fail on generation #3 (after 2/4 cells completed): saves [Partial] Run and exits with 3
    partial_runs_dir = tmp_path / "cli_partial_runs"
    rc_partial, _stdout_partial, stderr_partial = _run_with_fail_after(3, partial_runs_dir)

    assert rc_partial == cli_main_mod.EXIT_CODE_PARTIAL_BENCHMARK == 3
    saved_dirs = [p for p in partial_runs_dir.iterdir() if p.is_dir()]
    assert len(saved_dirs) == 1
    run_dir = saved_dirs[0]

    reloaded = load_run(run_dir)
    assert reloaded.manifest.kind == "benchmark"
    assert reloaded.manifest.title.startswith("[Partial]")
    assert reloaded.manifest.benchmark is not None
    assert len(reloaded.manifest.benchmark.rows) == 2
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "benchmark/scores.csv").is_file()
    assert (run_dir / "benchmark/scores.json").is_file()

    # stderr must report BOTH the saved partial Run path and the underlying Worker failure
    assert str(run_dir) in stderr_partial
    assert "manifest.json" in stderr_partial
    assert "Worker tunnel dropped on generation #3" in stderr_partial

    # 2. Fail on generation #1 (0 cells completed): saves nothing and exits with 1
    zero_runs_dir = tmp_path / "cli_zero_runs"
    rc_zero, _stdout_zero, stderr_zero = _run_with_fail_after(1, zero_runs_dir)

    assert rc_zero == 1
    assert "Worker tunnel dropped on generation #1" in stderr_zero
    assert not zero_runs_dir.exists() or list(zero_runs_dir.iterdir()) == []


def test_cli_benchmark_no_trigger_words_flag_persists_false_in_manifest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daedalus.runs import load_run

    parser = build_parser()
    assert parser.parse_args(["benchmark", "--mock"]).no_trigger_words is False
    assert parser.parse_args(["benchmark", "--mock", "--no-trigger-words"]).no_trigger_words is True

    runs_dir = tmp_path / "bench_no_trigger_runs"
    exit_code = main(
        [
            "benchmark",
            "--config",
            "configs/benchmark_styles.yaml",
            "--registry",
            "configs/registry.yaml",
            "--mock",
            "--max-prompts",
            "1",
            "--no-trigger-words",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "OK benchmark:" in captured.out

    saved_dirs = [p for p in runs_dir.iterdir() if p.is_dir()]
    assert len(saved_dirs) == 1
    reloaded = load_run(saved_dirs[0])
    assert reloaded.manifest.parameters.apply_trigger_words is False
    assert reloaded.manifest.slots
    assert all(slot.slot.apply_trigger_words is False for slot in reloaded.manifest.slots)


def test_cli_benchmark_remote_forwards_and_drains_failover_sink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI remote Benchmark drains the request-scoped failover sink and prints [failover] lines."""
    import argparse
    import importlib

    cli_main_mod = importlib.import_module("daedalus.cli.main")
    from daedalus.evaluation import MockClipScorer
    from daedalus.inference import MockAdapter, SlotGenerationRequest, SlotGenerationResult
    from daedalus.registry import load_registry
    from daedalus.workers import WorkerFailoverEvent

    registry = load_registry("configs/registry.yaml")
    # 1. _setup_benchmark_backends returns a non-None drain_failovers callable in remote mode
    remote_args = argparse.Namespace(
        mock=False,
        mode="remote",
        worker_url=["http://w1.local:8001", "http://w2.local:8002"],
        worker_token=["tok-shared"],
    )
    _adapter, _scorer, resolved_mode, resolved_drainer = cli_main_mod._setup_benchmark_backends(
        remote_args, registry, ()
    )
    assert resolved_mode == "remote"
    assert callable(resolved_drainer)

    # 2. _handle_benchmark forwards drain_failovers so the per-request list is emptied & printed
    sink: list[WorkerFailoverEvent] = []
    mock_adapter = MockAdapter(canvas_size=64, worker_label="Worker 2")
    call_count = 0

    def _adapter_recording_failover(req: SlotGenerationRequest) -> SlotGenerationResult:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            sink.append(
                WorkerFailoverEvent(
                    from_worker_id="w1",
                    from_worker_label="Worker 1",
                    to_worker_id="w2",
                    to_worker_label="Worker 2",
                    reason="HTTP 502",
                    slot_index=0,
                )
            )
        return mock_adapter.generate_slot(req)

    def _drain() -> tuple[WorkerFailoverEvent, ...]:
        drained = tuple(sink)
        sink.clear()
        return drained

    monkeypatch.setattr(
        cli_main_mod,
        "_setup_benchmark_backends",
        lambda _args, _reg, _slots, gpu_cache=None: (
            _adapter_recording_failover,
            MockClipScorer(),
            "remote",
            _drain,
        ),
    )

    runs_dir = tmp_path / "cli_failover_drain_runs"
    rc = main(
        [
            "benchmark",
            "--config",
            "configs/benchmark_styles.yaml",
            "--registry",
            "configs/registry.yaml",
            "--mode",
            "remote",
            "--max-prompts",
            "1",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert sink == []
    assert "[failover] Worker 1 -> Worker 2: HTTP 502" in captured.err


