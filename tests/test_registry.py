"""Seam #1 tests for the registry loader and config validators."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from daedalus.registry import (
    ArtifactSource,
    BaseModel,
    ConfigValidationError,
    Registry,
    ScratchCheckpoint,
    StyleAdapter,
    find_base_model,
    find_scratch_checkpoint,
    find_style_adapter,
    load_ddpm_config,
    load_registry,
    parse_ddpm_config,
    parse_registry,
)


def test_load_registry_parses_valid_artifacts_into_frozen_records(tmp_path: Path) -> None:
    registry_file = tmp_path / "registry.yaml"
    registry_file.write_text(
        """
base_models:
  - id: sdxl-base-1.0
    name: SDXL 1.0 Base
    architecture: sdxl
    default_resolution: 1024
    source:
      kind: huggingface
      location: stabilityai/stable-diffusion-xl-base-1.0
    vae_source:
      kind: huggingface
      location: madebyollin/sdxl-vae-fp16-fix

style_adapters:
  - id: pokemon-sdxl-lora
    name: Pokemon Style
    base_model_id: sdxl-base-1.0
    trigger_word: pokemon style
    default_strength: 0.85
    centroid_path: artifacts/centroids/pokemon.npy
    source:
      kind: gdrive
      location: /content/drive/MyDrive/daedalus/adapters/pokemon_lora.safetensors
  - id: lol-splash-sdxl-lora
    name: League Splash Style
    base_model_id: sdxl-base-1.0
    default_strength: 0.75
    source:
      kind: local
      location: checkpoints/lol_splash.safetensors
  - id: anime-sdxl-lora
    name: Anime Style
    base_model_id: sdxl-base-1.0
    source:
      kind: huggingface
      location: daedalus-demo/anime-sdxl-lora
      weight_name: pytorch_lora_weights.safetensors

scratch_checkpoints:
  - id: ddpm-fashion-e15
    name: Fashion-MNIST Epoch 15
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

    registry = load_registry(registry_file)

    assert isinstance(registry, Registry)
    assert len(registry.base_models) == 1
    assert len(registry.style_adapters) == 3
    assert len(registry.scratch_checkpoints) == 1

    base = find_base_model(registry, "sdxl-base-1.0")
    assert base == BaseModel(
        id="sdxl-base-1.0",
        name="SDXL 1.0 Base",
        source=ArtifactSource(
            kind="huggingface",
            location="stabilityai/stable-diffusion-xl-base-1.0",
        ),
        architecture="sdxl",
        vae_source=ArtifactSource(
            kind="huggingface",
            location="madebyollin/sdxl-vae-fp16-fix",
        ),
        default_resolution=1024,
        description="",
    )

    pokemon = find_style_adapter(registry, "pokemon-sdxl-lora")
    assert pokemon == StyleAdapter(
        id="pokemon-sdxl-lora",
        name="Pokemon Style",
        base_model_id="sdxl-base-1.0",
        source=ArtifactSource(
            kind="gdrive",
            location="/content/drive/MyDrive/daedalus/adapters/pokemon_lora.safetensors",
        ),
        trigger_word="pokemon style",
        default_strength=0.85,
        centroid_path="artifacts/centroids/pokemon.npy",
        description="",
    )

    anime = find_style_adapter(registry, "anime-sdxl-lora")
    assert anime is not None
    assert anime.source.kind == "huggingface"
    assert anime.source.weight_name == "pytorch_lora_weights.safetensors"

    ckpt = find_scratch_checkpoint(registry, "ddpm-fashion-e15")
    assert ckpt == ScratchCheckpoint(
        id="ddpm-fashion-e15",
        name="Fashion-MNIST Epoch 15",
        dataset="fashion_mnist",
        epoch=15,
        in_channels=1,
        image_size=32,
        noise_schedule="cosine",
        timesteps=1000,
        source=ArtifactSource(
            kind="local",
            location="checkpoints/ddpm_fashion_e15.pt",
        ),
        description="",
    )

    assert find_base_model(registry, "missing") is None
    assert find_style_adapter(registry, "missing") is None
    assert find_scratch_checkpoint(registry, "missing") is None

    with pytest.raises(FrozenInstanceError):
        registry.base_models = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        base.name = "mutated"  # type: ignore[misc]


def test_load_registry_rejects_malformed_yaml_and_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(ConfigValidationError) as exc_missing:
        load_registry(missing)
    assert "Cannot read file" in str(exc_missing.value)
    assert str(missing) in str(exc_missing.value)

    broken = tmp_path / "broken.yaml"
    broken.write_text("base_models:\n  - id: [unterminated\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError) as exc_broken:
        load_registry(broken)
    assert "Malformed YAML" in str(exc_broken.value)


def test_parse_registry_rejects_duplicate_ids_and_broken_base_model_refs() -> None:
    payload = {
        "base_models": [
            {
                "id": "sdxl-base-1.0",
                "name": "SDXL 1.0",
                "source": {"kind": "huggingface", "location": "stabilityai/sdxl"},
            },
            {
                "id": "sdxl-base-1.0",
                "name": "SDXL Duplicate",
                "source": {"kind": "local", "location": "models/sdxl"},
            },
        ],
        "style_adapters": [
            {
                "id": "pokemon-lora",
                "name": "Pokemon",
                "base_model_id": "nonexistent-base",
                "source": {"kind": "local", "location": "adapters/pokemon.safetensors"},
            },
            {
                "id": "sdxl-base-1.0",
                "name": "Collides With Base",
                "base_model_id": "sdxl-base-1.0",
                "source": {"kind": "local", "location": "adapters/clash.safetensors"},
            },
        ],
        "scratch_checkpoints": [
            {
                "id": "pokemon-lora",
                "name": "Collides With Adapter",
                "dataset": "fashion_mnist",
                "epoch": 5,
                "in_channels": 1,
                "image_size": 32,
                "noise_schedule": "linear",
                "timesteps": 1000,
                "source": {"kind": "local", "location": "checkpoints/e5.pt"},
            }
        ],
    }

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_registry(payload)

    messages = {issue.path: issue.message for issue in exc_info.value.issues}
    assert "base_models[1].id" in messages
    assert "Duplicate" in messages["base_models[1].id"]
    assert "style_adapters[0].base_model_id" in messages
    assert "unknown Base Model 'nonexistent-base'" in messages["style_adapters[0].base_model_id"]
    assert "style_adapters[1].id" in messages
    assert "scratch_checkpoints[0].id" in messages


def test_parse_registry_rejects_missing_fields_bad_enums_and_unknown_top_level_keys() -> None:
    payload = {
        "style_adapter": [],  # typo for style_adapters
        "base_models": [
            {
                "id": "sdxl-base-1.0",
                # missing name
                "source": {"kind": "s3", "location": ""},
            }
        ],
        "style_adapters": [
            {
                "id": "bad-adapter",
                "name": "Bad Adapter",
                "base_model_id": "sdxl-base-1.0",
                "default_strength": 3.5,
                "source": {"kind": "local", "location": "adapters/a.safetensors"},
            }
        ],
        "scratch_checkpoints": [
            {
                "id": "bad-ckpt",
                "name": "Bad Ckpt",
                "dataset": "pixel_sprites",
                "epoch": 0,
                "in_channels": 4,
                "image_size": 32,
                "noise_schedule": "quadratic",
                "timesteps": -10,
                "source": {"kind": "local", "location": "checkpoints/bad.pt"},
            }
        ],
    }

    with pytest.raises(ConfigValidationError) as exc_info:
        parse_registry(payload)

    paths = {issue.path for issue in exc_info.value.issues}
    assert "style_adapter" in paths
    assert "base_models[0].name" in paths
    assert "base_models[0].source.kind" in paths
    assert "base_models[0].source.location" in paths
    assert "style_adapters[0].default_strength" in paths
    assert "scratch_checkpoints[0].epoch" in paths
    assert "scratch_checkpoints[0].in_channels" in paths
    assert "scratch_checkpoints[0].noise_schedule" in paths
    assert "scratch_checkpoints[0].timesteps" in paths


def test_ddpm_smoke_and_full_configs_max_batches_per_epoch() -> None:
    fashion = load_ddpm_config("configs/ddpm_fashion_mnist.yaml")
    assert fashion.epochs == 3
    assert fashion.milestone_epochs == (1, 3)
    assert fashion.base_channels == 16
    assert fashion.max_batches_per_epoch == 12

    sprites = load_ddpm_config("configs/ddpm_pixel_sprites.yaml")
    assert sprites.epochs == 50
    assert sprites.base_channels == 64
    assert sprites.max_batches_per_epoch is None

    bad_payload = {
        "name": "bad-max-batches",
        "dataset": "fashion_mnist",
        "in_channels": 1,
        "image_size": 32,
        "noise_schedule": "cosine",
        "timesteps": 1000,
        "ddim_steps": 50,
        "epochs": 3,
        "batch_size": 64,
        "learning_rate": 0.0002,
        "milestone_epochs": [1, 3],
        "base_channels": 16,
        "max_batches_per_epoch": 0,
        "output_dir": "checkpoints/bad",
    }
    with pytest.raises(ConfigValidationError) as exc_info:
        parse_ddpm_config(bad_payload)
    assert any(issue.path == "max_batches_per_epoch" for issue in exc_info.value.issues)

