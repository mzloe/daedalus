"""Seam #8 tests for DDPM, LoRA, and Benchmark YAML config schemas."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from daedalus.registry import (
    BenchmarkAdapterRef,
    BenchmarkConfig,
    BenchmarkPrompt,
    BenchmarkSlotSpec,
    ConfigValidationError,
    DdpmConfig,
    LoraConfig,
    load_benchmark_config,
    load_ddpm_config,
    load_lora_config,
    load_registry,
    parse_benchmark_config,
    parse_ddpm_config,
    parse_lora_config,
    parse_registry,
    validate_benchmark_against_registry,
    validate_lora_against_registry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"


def test_load_ddpm_config_parses_valid_yaml(tmp_path: Path) -> None:
    cfg_path = tmp_path / "ddpm_sprites.yaml"
    cfg_path.write_text(
        """
name: pixel-sprites-32-cosine
dataset: pixel_sprites
in_channels: 3
image_size: 32
noise_schedule: cosine
timesteps: 1000
ddim_steps: 50
epochs: 50
batch_size: 64
learning_rate: 0.0002
milestone_epochs: [5, 15, 30, 50]
base_channels: 64
seed: 42
output_dir: checkpoints/ddpm_pixel_sprites
""".strip()
        + "\n",
        encoding="utf-8",
    )

    cfg = load_ddpm_config(cfg_path)

    assert cfg == DdpmConfig(
        name="pixel-sprites-32-cosine",
        dataset="pixel_sprites",
        in_channels=3,
        image_size=32,
        noise_schedule="cosine",
        timesteps=1000,
        ddim_steps=50,
        epochs=50,
        batch_size=64,
        learning_rate=0.0002,
        milestone_epochs=(5, 15, 30, 50),
        base_channels=64,
        seed=42,
        output_dir="checkpoints/ddpm_pixel_sprites",
    )

    with pytest.raises(FrozenInstanceError):
        cfg.epochs = 10  # type: ignore[misc]


def test_parse_ddpm_config_rejects_inconsistent_channels_and_bad_milestones() -> None:
    payload = {
        "name": "bad-ddpm",
        "dataset": "fashion_mnist",
        "in_channels": 3,  # fashion_mnist is 1-channel
        "image_size": 32,
        "noise_schedule": "linear",
        "timesteps": 100,
        "ddim_steps": 200,  # exceeds timesteps
        "epochs": 10,
        "batch_size": 32,
        "learning_rate": -0.001,
        "milestone_epochs": [5, 5, 12],  # duplicate and > epochs
        "output_dir": "checkpoints/bad",
    }

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_ddpm_config(payload)

    paths = {issue.path for issue in exc_info.value.issues}
    assert "in_channels" in paths
    assert "ddim_steps" in paths
    assert "learning_rate" in paths
    assert "milestone_epochs[1]" in paths
    assert "milestone_epochs[2]" in paths


def test_load_lora_config_parses_t4_recipe_and_validates_against_registry(tmp_path: Path) -> None:
    cfg_path = tmp_path / "lora_pokemon.yaml"
    cfg_path.write_text(
        """
name: sdxl-pokemon-style
adapter_id: pokemon-sdxl-lora
base_model_id: sdxl-base-1.0
dataset_kind: huggingface
dataset_source: lambdalabs/naruto-blip-captions
trigger_word: pokemon style
resolution: 768
rank: 16
alpha: 16
train_steps: 1200
batch_size: 1
gradient_accumulation_steps: 4
learning_rate: 0.0001
mixed_precision: fp16
use_8bit_adam: true
gradient_checkpointing: true
unet_only: true
centroid_sample_count: 24
seed: 42
output_dir: checkpoints/lora_pokemon
""".strip()
        + "\n",
        encoding="utf-8",
    )

    cfg = load_lora_config(cfg_path)
    assert cfg == LoraConfig(
        name="sdxl-pokemon-style",
        adapter_id="pokemon-sdxl-lora",
        base_model_id="sdxl-base-1.0",
        dataset_kind="huggingface",
        dataset_source="lambdalabs/naruto-blip-captions",
        trigger_word="pokemon style",
        resolution=768,
        rank=16,
        alpha=16,
        train_steps=1200,
        batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=0.0001,
        mixed_precision="fp16",
        use_8bit_adam=True,
        gradient_checkpointing=True,
        unet_only=True,
        centroid_sample_count=24,
        seed=42,
        output_dir="checkpoints/lora_pokemon",
    )

    registry = parse_registry(
        {
            "base_models": [
                {
                    "id": "sdxl-base-1.0",
                    "name": "SDXL 1.0",
                    "source": {
                        "kind": "huggingface",
                        "location": "stabilityai/stable-diffusion-xl-base-1.0",
                    },
                }
            ]
        }
    )
    validate_lora_against_registry(cfg, registry)

    empty_registry = parse_registry({})
    with pytest.raises(ConfigValidationError) as exc_info:
        validate_lora_against_registry(cfg, empty_registry)
    assert any(issue.path == "base_model_id" for issue in exc_info.value.issues)


def test_parse_lora_config_rejects_bad_resolution_precision_and_types() -> None:
    payload = {
        "name": "bad-lora",
        "adapter_id": "bad-lora",
        "base_model_id": "sdxl-base-1.0",
        "dataset_kind": "kaggle",
        "dataset_source": "foo/bar",
        "trigger_word": "style",
        "resolution": 770,  # not multiple of 8
        "rank": 0,
        "train_steps": 100,
        "batch_size": 1,
        "learning_rate": 0.0,
        "mixed_precision": "fp8",
        "use_8bit_adam": "yes",  # must be bool
        "output_dir": "checkpoints/bad",
    }

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_lora_config(payload)

    paths = {issue.path for issue in exc_info.value.issues}
    assert "dataset_kind" in paths
    assert "resolution" in paths
    assert "rank" in paths
    assert "learning_rate" in paths
    assert "mixed_precision" in paths
    assert "use_8bit_adam" in paths


def test_load_benchmark_config_parses_suite_and_cross_validates_registry(tmp_path: Path) -> None:
    cfg_path = tmp_path / "benchmark.yaml"
    cfg_path.write_text(
        """
name: style-tradeoff-suite
seed: 1234
steps: 25
guidance_scale: 7.5
resolution: 1024
prompts:
  - id: dragon-knight
    prompt: an armored dragon knight standing on a cliff at sunset
    negative_prompt: blurry, lowres
    category: character
  - id: forest-shrine
    prompt: an ancient mossy forest shrine glowing with lanterns
    category: environment
slots:
  - label: SDXL Base
    base_model_id: sdxl-base-1.0
    adapters: []
  - label: Pokemon + LoL Blend
    base_model_id: sdxl-base-1.0
    adapters:
      - adapter_id: pokemon-sdxl-lora
        strength: 0.6
      - adapter_id: lol-splash-sdxl-lora
        strength: 0.4
""".strip()
        + "\n",
        encoding="utf-8",
    )

    cfg = load_benchmark_config(cfg_path)
    assert cfg == BenchmarkConfig(
        name="style-tradeoff-suite",
        seed=1234,
        steps=25,
        guidance_scale=7.5,
        resolution=1024,
        prompts=(
            BenchmarkPrompt(
                id="dragon-knight",
                prompt="an armored dragon knight standing on a cliff at sunset",
                negative_prompt="blurry, lowres",
                category="character",
            ),
            BenchmarkPrompt(
                id="forest-shrine",
                prompt="an ancient mossy forest shrine glowing with lanterns",
                negative_prompt="",
                category="environment",
            ),
        ),
        slots=(
            BenchmarkSlotSpec(
                label="SDXL Base",
                base_model_id="sdxl-base-1.0",
                adapters=(),
            ),
            BenchmarkSlotSpec(
                label="Pokemon + LoL Blend",
                base_model_id="sdxl-base-1.0",
                adapters=(
                    BenchmarkAdapterRef(adapter_id="pokemon-sdxl-lora", strength=0.6),
                    BenchmarkAdapterRef(adapter_id="lol-splash-sdxl-lora", strength=0.4),
                ),
            ),
        ),
    )

    registry = parse_registry(
        {
            "base_models": [
                {
                    "id": "sdxl-base-1.0",
                    "name": "SDXL 1.0",
                    "source": {"kind": "huggingface", "location": "stabilityai/sdxl"},
                }
            ],
            "style_adapters": [
                {
                    "id": "pokemon-sdxl-lora",
                    "name": "Pokemon",
                    "base_model_id": "sdxl-base-1.0",
                    "source": {"kind": "local", "location": "adapters/pokemon.safetensors"},
                },
                {
                    "id": "lol-splash-sdxl-lora",
                    "name": "LoL Splash",
                    "base_model_id": "sdxl-base-1.0",
                    "source": {"kind": "local", "location": "adapters/lol.safetensors"},
                },
            ],
        }
    )
    validate_benchmark_against_registry(cfg, registry)

    partial_registry = parse_registry(
        {
            "base_models": [
                {
                    "id": "sdxl-base-1.0",
                    "name": "SDXL 1.0",
                    "source": {"kind": "huggingface", "location": "stabilityai/sdxl"},
                }
            ],
            "style_adapters": [],
        }
    )
    with pytest.raises(ConfigValidationError) as exc_info:
        validate_benchmark_against_registry(cfg, partial_registry)
    paths = {issue.path for issue in exc_info.value.issues}
    assert "slots[1].adapters[0].adapter_id" in paths
    assert "slots[1].adapters[1].adapter_id" in paths


def test_parse_benchmark_config_rejects_empty_suites_and_duplicate_ids() -> None:
    payload = {
        "name": "broken-bench",
        "seed": 1,
        "steps": 0,
        "guidance_scale": -1.0,
        "resolution": 510,
        "prompts": [
            {"id": "p1", "prompt": "a cat"},
            {"id": "p1", "prompt": "duplicate prompt id"},
        ],
        "slots": [
            {
                "label": "Same Label",
                "base_model_id": "sdxl-base-1.0",
                "adapters": [{"adapter_id": "a1", "strength": 2.5}],
            },
            {
                "label": "Same Label",
                "base_model_id": "sdxl-base-1.0",
                "adapters": [],
            },
        ],
    }

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_benchmark_config(payload)

    paths = {issue.path for issue in exc_info.value.issues}
    assert "steps" in paths
    assert "guidance_scale" in paths
    assert "resolution" in paths
    assert "prompts[1].id" in paths
    assert "slots[0].adapters[0].strength" in paths
    assert "slots[1].label" in paths


def test_validate_benchmark_against_registry_rejects_mismatched_adapter_base_model() -> None:
    registry = parse_registry(
        {
            "base_models": [
                {
                    "id": "sdxl-base-1.0",
                    "name": "SDXL 1.0",
                    "source": {"kind": "huggingface", "location": "stabilityai/sdxl"},
                },
                {
                    "id": "sdxl-alt",
                    "name": "SDXL Alt",
                    "source": {"kind": "local", "location": "models/sdxl-alt"},
                },
            ],
            "style_adapters": [
                {
                    "id": "pokemon-lora",
                    "name": "Pokemon",
                    "base_model_id": "sdxl-base-1.0",
                    "source": {"kind": "local", "location": "adapters/pokemon.safetensors"},
                }
            ],
        }
    )
    config = parse_benchmark_config(
        {
            "name": "mismatch-suite",
            "prompts": [{"id": "p1", "prompt": "a fox"}],
            "slots": [
                {
                    "label": "Wrong Base",
                    "base_model_id": "sdxl-alt",
                    "adapters": [{"adapter_id": "pokemon-lora", "strength": 0.8}],
                }
            ],
        }
    )

    with pytest.raises(ConfigValidationError) as exc_info:
        validate_benchmark_against_registry(config, registry)
    assert any(
        issue.path == "slots[0].adapters[0].adapter_id"
        and "targets Base Model 'sdxl-base-1.0'" in issue.message
        for issue in exc_info.value.issues
    )


def test_real_registry_yaml_loads_and_style_adapter_centroids_exist_on_disk() -> None:
    registry = load_registry(CONFIGS_DIR / "registry.yaml")
    assert registry.base_models
    assert registry.style_adapters
    assert registry.scratch_checkpoints

    for adapter in registry.style_adapters:
        assert adapter.centroid_path, (
            f"Style Adapter '{adapter.id}' in configs/registry.yaml is missing centroid_path"
        )
        centroid_file = REPO_ROOT / adapter.centroid_path
        assert centroid_file.is_file(), (
            f"Style Adapter '{adapter.id}' centroid_path does not exist on disk: {centroid_file}"
        )
        payload = json.loads(centroid_file.read_text(encoding="utf-8"))
        assert isinstance(payload, dict) and payload, (
            f"Centroid JSON for '{adapter.id}' must be a non-empty JSON object: {centroid_file}"
        )


def test_all_real_ddpm_yaml_configs_load_cleanly() -> None:
    ddpm_paths = sorted(CONFIGS_DIR.glob("ddpm_*.yaml"))
    assert ddpm_paths, f"Expected ddpm_*.yaml configs under {CONFIGS_DIR}"
    for cfg_path in ddpm_paths:
        cfg = load_ddpm_config(cfg_path)
        assert cfg.name
        assert cfg.epochs >= 1


def test_all_real_lora_yaml_configs_load_and_match_registry_entries() -> None:
    registry = load_registry(CONFIGS_DIR / "registry.yaml")
    adapters_by_id = {adapter.id: adapter for adapter in registry.style_adapters}

    lora_paths = sorted(CONFIGS_DIR.glob("lora_*.yaml"))
    assert lora_paths, f"Expected lora_*.yaml configs under {CONFIGS_DIR}"

    for cfg_path in lora_paths:
        cfg = load_lora_config(cfg_path)
        validate_lora_against_registry(cfg, registry)

        assert cfg.adapter_id in adapters_by_id, (
            f"{cfg_path.name} adapter_id='{cfg.adapter_id}' is missing from configs/registry.yaml"
        )
        adapter = adapters_by_id[cfg.adapter_id]
        assert cfg.base_model_id == adapter.base_model_id, (
            f"{cfg_path.name} base_model_id='{cfg.base_model_id}' does not match "
            f"registry.yaml StyleAdapter '{adapter.id}' base_model_id='{adapter.base_model_id}'"
        )
        assert cfg.trigger_word == adapter.trigger_word, (
            f"{cfg_path.name} trigger_word={cfg.trigger_word!r} does not match "
            f"registry.yaml StyleAdapter '{adapter.id}' trigger_word={adapter.trigger_word!r}"
        )


def test_real_benchmark_styles_yaml_loads_and_cross_validates_against_registry() -> None:
    registry = load_registry(CONFIGS_DIR / "registry.yaml")
    benchmark_paths = sorted(CONFIGS_DIR.glob("benchmark_*.yaml"))
    assert benchmark_paths, f"Expected benchmark_*.yaml configs under {CONFIGS_DIR}"

    for cfg_path in benchmark_paths:
        cfg = load_benchmark_config(cfg_path)
        validate_benchmark_against_registry(cfg, registry)
        assert cfg.prompts
        assert cfg.slots


def test_every_yaml_file_in_configs_directory_is_validated() -> None:
    all_yaml_names = {p.name for p in CONFIGS_DIR.glob("*.yaml")}
    covered = (
        {"registry.yaml"}
        | {p.name for p in CONFIGS_DIR.glob("ddpm_*.yaml")}
        | {p.name for p in CONFIGS_DIR.glob("lora_*.yaml")}
        | {p.name for p in CONFIGS_DIR.glob("benchmark_*.yaml")}
    )
    assert all_yaml_names == covered, (
        f"Uncovered YAML files in configs/: {sorted(all_yaml_names - covered)}"
    )
