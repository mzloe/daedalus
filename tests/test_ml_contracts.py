"""Offline cross-module ML contract tests for LoRA weight round-trips and trigger-word wiring."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image

from daedalus.inference import (
    AdapterWeight,
    ComparisonRequest,
    InferenceError,
    SdxlAdapterConfig,
    SdxlCudaAdapter,
    SlotSpec,
    build_slot_requests,
    plan_comparison,
)
from daedalus.inference.sdxl import normalize_lora_state_dict_for_diffusers
from daedalus.lora.errors import LoraPipelineError
from daedalus.lora.trainer import (
    SDXL_UNET_LORA_TARGETS,
    normalize_peft_unet_lora_state_dict,
)
from daedalus.registry import load_registry

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = REPO_ROOT / "configs" / "registry.yaml"


def _sample_sdxl_unet_lora_tensors() -> dict[str, torch.Tensor]:
    """Build representative SDXL UNet LoRA weight tensors across all target projections."""
    tensors: dict[str, torch.Tensor] = {}
    for idx, target in enumerate(SDXL_UNET_LORA_TARGETS):
        base = f"down_blocks.1.attentions.0.transformer_blocks.0.attn1.{target}"
        tensors[f"{base}.lora.down.weight"] = torch.full((4, 8), float(idx + 1))
        tensors[f"{base}.lora.up.weight"] = torch.full((8, 4), float(idx + 10))
    return tensors


def test_peft_lora_key_schema_round_trip_clean_and_legacy_prefixes() -> None:
    """Trainer normalization + diffusers save/load normalization keep identical `unet.*` keys."""
    canonical_unet_layers = _sample_sdxl_unet_lora_tensors()
    expected_diffusers_keys = {f"unet.{k}" for k in canonical_unet_layers}

    # 1. Trainer side: `get_peft_model_state_dict` emits `base_model.model.*` keys.
    peft_wrapped = {f"base_model.model.{k}": v for k, v in canonical_unet_layers.items()}
    trainer_cleaned = normalize_peft_unet_lora_state_dict(peft_wrapped)
    assert set(trainer_cleaned) == set(canonical_unet_layers)
    assert all(
        not key.startswith(("base_model.model.", "unet.base_model.model."))
        for key in trainer_cleaned
    )

    # 2. Simulate `StableDiffusionXLPipeline.save_lora_weights(...)` adding the `unet.` prefix.
    saved_clean_state = {f"unet.{k}": v for k, v in trainer_cleaned.items()}
    loaded_clean = normalize_lora_state_dict_for_diffusers(saved_clean_state)

    # 3. Legacy checkpoints (`unet.base_model.model.*`) and raw `base_model.model.*` keys.
    legacy_double_wrapped = {
        f"unet.base_model.model.{k}": v for k, v in canonical_unet_layers.items()
    }
    raw_peft_wrapped = {f"base_model.model.{k}": v for k, v in canonical_unet_layers.items()}

    loaded_legacy = normalize_lora_state_dict_for_diffusers(legacy_double_wrapped)
    loaded_raw_peft = normalize_lora_state_dict_for_diffusers(raw_peft_wrapped)

    for variant_name, loaded in (
        ("clean", loaded_clean),
        ("unet.base_model.model.*", loaded_legacy),
        ("base_model.model.*", loaded_raw_peft),
    ):
        assert set(loaded) == expected_diffusers_keys, (
            f"{variant_name} key set mismatch: {set(loaded) ^ expected_diffusers_keys}"
        )
        assert len(loaded) == len(canonical_unet_layers), f"{variant_name} dropped weights"
        for clean_key, orig_tensor in canonical_unet_layers.items():
            assert torch.equal(loaded[f"unet.{clean_key}"], orig_tensor), (
                f"{variant_name} tensor mismatch for key 'unet.{clean_key}'"
            )


def test_peft_lora_key_normalization_rejects_duplicate_key_collisions() -> None:
    sample_key = "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.lora.down.weight"
    t1 = torch.ones((4, 8))
    t2 = torch.zeros((4, 8))

    with pytest.raises(LoraPipelineError, match="Duplicate UNet LoRA key"):
        normalize_peft_unet_lora_state_dict(
            {
                sample_key: t1,
                f"base_model.model.{sample_key}": t2,
            }
        )

    with pytest.raises(InferenceError, match="Duplicate LoRA weight key"):
        normalize_lora_state_dict_for_diffusers(
            {
                f"unet.{sample_key}": t1,
                f"unet.base_model.model.{sample_key}": t2,
            }
        )


class _FakeDiffusersPipe:
    def __init__(
        self,
        raw_state: Mapping[str, torch.Tensor],
        loaded_states: list[Mapping[str, Any]],
    ) -> None:
        self._raw_state = dict(raw_state)
        self._loaded_states = loaded_states

    def lora_state_dict(
        self, _source: str, **_kwargs: Any
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return dict(self._raw_state), {}

    def load_lora_weights(
        self, state: Mapping[str, Any], *, adapter_name: str
    ) -> None:
        assert adapter_name
        self._loaded_states.append(state)

    def enable_lora(self) -> None:
        return None

    def set_adapters(self, names: list[str], adapter_weights: list[float]) -> None:
        assert len(names) == len(adapter_weights) == 1

    def __call__(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(images=[Image.new("RGB", (64, 64), (16, 32, 48))])


def _make_pipeline_factory(pipe: _FakeDiffusersPipe) -> Callable[[SdxlAdapterConfig], Any]:
    def _factory(_cfg: SdxlAdapterConfig) -> Any:
        return pipe

    return _factory


def test_sdxl_cuda_adapter_loads_trainer_and_legacy_lora_schemas_without_dropping_weights() -> None:
    """End-to-end offline seam: SdxlCudaAdapter normalizes state dicts before load_lora_weights."""
    registry = load_registry(REGISTRY_PATH)
    base_model = registry.base_models[0]
    real_adapter = registry.style_adapters[0]

    canonical_unet_layers = _sample_sdxl_unet_lora_tensors()
    expected_keys = {f"unet.{k}" for k in canonical_unet_layers}

    trainer_cleaned = normalize_peft_unet_lora_state_dict(
        {f"base_model.model.{k}": v for k, v in canonical_unet_layers.items()}
    )
    variants: tuple[dict[str, torch.Tensor], ...] = (
        {f"unet.{k}": v for k, v in trainer_cleaned.items()},
        {f"unet.base_model.model.{k}": v for k, v in canonical_unet_layers.items()},
        {f"base_model.model.{k}": v for k, v in canonical_unet_layers.items()},
    )

    for variant_idx, raw_state in enumerate(variants):
        loaded_states: list[Mapping[str, Any]] = []
        pipe = _FakeDiffusersPipe(raw_state=raw_state, loaded_states=loaded_states)

        adapter = SdxlCudaAdapter(
            SdxlAdapterConfig(
                base_model_id=base_model.id,
                base_model_location=base_model.source.location,
                device="cpu",
                use_fp16=False,
            ),
            pipeline_factory=_make_pipeline_factory(pipe),
        )

        plan = plan_comparison(
            ComparisonRequest(
                prompt="a crystalline dragon perched on a mountain peak",
                seed=7 + variant_idx,
                steps=4,
                guidance_scale=7.0,
                resolution=768,
                capture_strip=False,
                slots=(
                    SlotSpec(
                        base_model_id=base_model.id,
                        adapters=(AdapterWeight(adapter_id=real_adapter.id, strength=0.8),),
                    ),
                ),
            ),
            registry,
        )
        req = build_slot_requests(plan)[0]
        adapter.generate_slot(req)

        assert len(loaded_states) == 1
        assert set(loaded_states[0].keys()) == expected_keys
        for clean_key, orig_tensor in canonical_unet_layers.items():
            assert torch.equal(loaded_states[0][f"unet.{clean_key}"], orig_tensor)


def test_trigger_word_contract_for_every_real_registry_style_adapter() -> None:
    """Every StyleAdapter in configs/registry.yaml injects trigger_word into Slot prompts only."""
    registry = load_registry(REGISTRY_PATH)
    assert registry.style_adapters, "Expected Style Adapters in configs/registry.yaml"

    base_model_id = registry.base_models[0].id
    user_prompt = "a lone explorer crossing a glowing crystal bridge at twilight"

    for adapter in registry.style_adapters:
        assert adapter.trigger_word and adapter.trigger_word.strip(), (
            f"Style Adapter '{adapter.id}' in configs/registry.yaml must define a trigger_word"
        )
        trigger = adapter.trigger_word.strip()

        plan = plan_comparison(
            ComparisonRequest(
                prompt=user_prompt,
                seed=2026,
                steps=20,
                guidance_scale=7.5,
                resolution=1024,
                blind_mode=True,
                blind_seed=123,
                slots=(
                    SlotSpec(base_model_id=base_model_id, adapters=()),
                    SlotSpec(
                        base_model_id=base_model_id,
                        adapters=(
                            AdapterWeight(
                                adapter_id=adapter.id,
                                strength=adapter.default_strength,
                            ),
                        ),
                    ),
                    SlotSpec(
                        base_model_id=base_model_id,
                        adapters=(AdapterWeight(adapter_id=adapter.id, strength=0.0),),
                    ),
                ),
            ),
            registry,
        )

        # ComparisonPlan.prompt and Blind Mode labels must stay completely free of trigger words.
        assert plan.prompt == user_prompt
        assert trigger.lower() not in plan.prompt.lower()
        assert plan.blind.enabled is True
        assert plan.blind.revealed is False
        assert len(plan.blind.anonymous_labels) == 3
        for anon_label in plan.blind.anonymous_labels:
            assert trigger.lower() not in anon_label.lower()
            assert adapter.id.lower() not in anon_label.lower()
            assert adapter.name.lower() not in anon_label.lower()

        slot_requests = build_slot_requests(plan)
        assert len(slot_requests) == 3

        # Slot 0: bare Base Model Slot leaves prompt untouched.
        assert slot_requests[0].prompt == user_prompt
        assert trigger.lower() not in slot_requests[0].prompt.lower()

        # Slot 1: active Style Adapter Slot injects its trigger word ahead of the user prompt.
        assert trigger in slot_requests[1].prompt
        assert slot_requests[1].prompt == f"{trigger}, {user_prompt}"

        # Slot 2: zero-strength Style Adapter Slot leaves prompt untouched.
        assert slot_requests[2].prompt == user_prompt


def test_trigger_word_contract_blended_real_adapters_and_idempotency() -> None:
    """Blended real Style Adapters order trigger words by strength and never duplicate them."""
    registry = load_registry(REGISTRY_PATH)
    assert len(registry.style_adapters) >= 2

    first, second = registry.style_adapters[0], registry.style_adapters[1]
    assert first.trigger_word and second.trigger_word

    user_prompt = "an armored mechanical owl perched on a lantern post"
    plan = plan_comparison(
        ComparisonRequest(
            prompt=user_prompt,
            seed=42,
            steps=20,
            guidance_scale=7.5,
            resolution=768,
            blind_mode=True,
            blind_seed=99,
            slots=(
                SlotSpec(base_model_id=first.base_model_id, adapters=()),
                SlotSpec(
                    base_model_id=first.base_model_id,
                    adapters=(
                        AdapterWeight(adapter_id=first.id, strength=0.35),
                        AdapterWeight(adapter_id=second.id, strength=0.85),
                    ),
                ),
            ),
        ),
        registry,
    )

    slot_requests = build_slot_requests(plan)
    assert plan.prompt == user_prompt
    assert slot_requests[0].prompt == user_prompt
    # Higher-strength adapter (`second`, 0.85) leads lower-strength adapter (`first`, 0.35).
    assert slot_requests[1].prompt == (
        f"{second.trigger_word}, {first.trigger_word}, {user_prompt}"
    )

    # Idempotency: if the user already wrote one trigger word, it is not prepended twice.
    already_triggered_prompt = f"{first.trigger_word}, {user_prompt}"
    plan_existing = plan_comparison(
        ComparisonRequest(
            prompt=already_triggered_prompt,
            seed=42,
            steps=20,
            guidance_scale=7.5,
            resolution=768,
            slots=(
                SlotSpec(
                    base_model_id=first.base_model_id,
                    adapters=(AdapterWeight(adapter_id=first.id, strength=0.8),),
                ),
            ),
        ),
        registry,
    )
    req_existing = build_slot_requests(plan_existing)[0]
    assert req_existing.prompt == already_triggered_prompt
    assert req_existing.prompt.lower().count(first.trigger_word.lower()) == 1
