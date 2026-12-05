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
