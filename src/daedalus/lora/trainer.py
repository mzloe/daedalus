"""Stage 2 SDXL 1.0 LoRA Style Adapter training plan and Colab T4 16 GB VRAM trainer.

Follows ADR-0001: pure training plan construction, T4 memory-recipe validation,
and JSON plan serialization have zero GPU dependencies and run cleanly on CPU
(including `--dry-run`). Heavy `[gpu]` training libraries (`diffusers`, `peft`,
`transformers`, `bitsandbytes`, `safetensors`) are imported lazily only when
executing real GPU training.
"""

from __future__ import annotations

import importlib
import json
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daedalus.lora.datasets import (
    DatasetPreset,
    inspect_local_dataset_dir,
    iter_training_samples,
    resolve_dataset_spec,
)
from daedalus.lora.errors import LoraPipelineError, MissingGpuDependenciesError
from daedalus.registry.loader import find_base_model, validate_lora_against_registry
from daedalus.registry.records import LoraConfig, LoraDatasetKind, MixedPrecisionKind, Registry

DEFAULT_SDXL_BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_SDXL_FP16_VAE = "madebyollin/sdxl-vae-fp16-fix"
SDXL_UNET_LORA_TARGETS: tuple[str, ...] = ("to_k", "to_q", "to_v", "to_out.0")


def normalize_peft_unet_lora_state_dict[T](
    state_dict: Mapping[str, T],
) -> dict[str, T]:
    """Strip PEFT `base_model.model.` wrapper prefixes before `save_lora_weights`.

    When a diffusers UNet is wrapped with `peft.get_peft_model`, `get_peft_model_state_dict`
    emits keys prefixed with `base_model.model.` (or `unet.base_model.model.`). Passing those
    directly to `StableDiffusionXLPipeline.save_lora_weights(unet_lora_layers=...)` produces
    `unet.base_model.model.*` keys that fail to match UNet target modules on `load_lora_weights`.
    """
    cleaned: dict[str, T] = {}
    for key, value in state_dict.items():
        if key.startswith("unet.base_model.model."):
            normalized_key = key[len("unet.base_model.model.") :]
        elif key.startswith("base_model.model."):
            normalized_key = key[len("base_model.model.") :]
        else:
            normalized_key = key
        if normalized_key in cleaned:
            raise LoraPipelineError(
                f"Duplicate UNet LoRA key '{normalized_key}' after stripping PEFT wrapper prefix."
            )
        cleaned[normalized_key] = value
    return cleaned


@dataclass(frozen=True)
class LoraTrainingPlan:
    """Validated, immutable SDXL 1.0 LoRA training plan and T4 optimization summary."""

    name: str
    adapter_id: str
    base_model_id: str
    base_model_location: str
    vae_location: str
    dataset_preset: DatasetPreset
    dataset_kind: LoraDatasetKind
    dataset_source: str
    dataset_ready: bool
    dataset_sample_count: int | None
    dataset_status: str
    trigger_word: str
    resolution: int
    rank: int
    alpha: int
    train_steps: int
    batch_size: int
    gradient_accumulation_steps: int
    effective_batch_size: int
    learning_rate: float
    mixed_precision: MixedPrecisionKind
    use_8bit_adam: bool
    optimizer: str
    gradient_checkpointing: bool
    unet_only: bool
    target_modules: tuple[str, ...]
    centroid_sample_count: int
    seed: int
    output_dir: Path
    adapter_output_path: Path
    plan_output_path: Path
    t4_warnings: tuple[str, ...]


@dataclass(frozen=True)
class LoraTrainingResult:
    """Outcome of a `--dry-run` validation or completed SDXL 1.0 LoRA training run."""

    dry_run: bool
    plan: LoraTrainingPlan
    plan_path: Path
    adapter_path: Path | None
    steps_completed: int


def validate_t4_recipe_warnings(config: LoraConfig) -> tuple[str, ...]:
    """Return human-readable warnings when a config deviates from the 16 GB Colab T4 recipe."""
    warnings: list[str] = []
    if config.resolution > 768:
        warnings.append(
            f"resolution={config.resolution} exceeds 768px recommended for 16 GB Colab T4 VRAM"
        )
    if config.mixed_precision == "no":
        warnings.append(
            "mixed_precision='no' disables fp16/bf16 and risks OOM on 16 GB Colab T4"
        )
    if not config.use_8bit_adam:
        warnings.append(
            "use_8bit_adam=False disables 8-bit AdamW optimizer states and increases VRAM usage"
        )
    if not config.gradient_checkpointing:
        warnings.append(
            "gradient_checkpointing=False disables gradient checkpointing and risks T4 OOM"
        )
    if not config.unet_only:
        warnings.append(
            "unet_only=False trains text encoders in addition to UNet; UNet-only LoRA is "
            "recommended for 16 GB Colab T4"
        )
    if config.batch_size > 2:
        warnings.append(
            f"batch_size={config.batch_size} is high for SDXL on 16 GB T4; prefer batch_size=1 "
            "with gradient_accumulation_steps"
        )
    return tuple(warnings)


def _check_dataset_readiness(config: LoraConfig) -> tuple[bool, int | None, str]:
    spec = resolve_dataset_spec(config)
    if spec.dataset_kind == "huggingface":
        return True, None, f"Remote Hugging Face dataset ({spec.source})"

    source_dir = Path(spec.source)
    if not source_dir.is_dir():
        return (
            False,
            0,
            f"Local dataset directory not found: {source_dir} "
            "(run `daedalus lora prepare-lol` first)",
        )
    try:
        refs = inspect_local_dataset_dir(source_dir, trigger_word=spec.trigger_word)
    except LoraPipelineError as exc:
        return False, 0, str(exc)
    return True, len(refs), f"Ready ({len(refs)} local samples in {source_dir})"


def build_training_plan(
    config: LoraConfig,
    *,
    registry: Registry | None = None,
    output_dir_override: Path | str | None = None,
) -> LoraTrainingPlan:
    """Build a complete, immutable SDXL 1.0 LoRA training plan from a validated LoraConfig."""
    base_model_location = DEFAULT_SDXL_BASE_MODEL
    vae_location = DEFAULT_SDXL_FP16_VAE

    if registry is not None:
        validate_lora_against_registry(config, registry)
        base_model = find_base_model(registry, config.base_model_id)
        if base_model is not None:
            base_model_location = base_model.source.location
            if base_model.vae_source is not None:
                vae_location = base_model.vae_source.location

    dataset_spec = resolve_dataset_spec(config)
    dataset_ready, sample_count, dataset_status = _check_dataset_readiness(config)

    output_dir = Path(output_dir_override) if output_dir_override is not None else Path(
        config.output_dir
    )
    adapter_filename = f"{config.adapter_id.replace('-', '_')}.safetensors"
    adapter_output_path = output_dir / adapter_filename
    plan_output_path = output_dir / "training_plan.json"
    optimizer = "bitsandbytes.optim.AdamW8bit" if config.use_8bit_adam else "torch.optim.AdamW"

    return LoraTrainingPlan(
        name=config.name,
        adapter_id=config.adapter_id,
        base_model_id=config.base_model_id,
        base_model_location=base_model_location,
        vae_location=vae_location,
        dataset_preset=dataset_spec.preset,
        dataset_kind=config.dataset_kind,
        dataset_source=config.dataset_source,
        dataset_ready=dataset_ready,
        dataset_sample_count=sample_count,
        dataset_status=dataset_status,
        trigger_word=config.trigger_word,
        resolution=config.resolution,
        rank=config.rank,
        alpha=config.alpha,
        train_steps=config.train_steps,
        batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        effective_batch_size=config.batch_size * config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        mixed_precision=config.mixed_precision,
        use_8bit_adam=config.use_8bit_adam,
        optimizer=optimizer,
        gradient_checkpointing=config.gradient_checkpointing,
        unet_only=config.unet_only,
        target_modules=SDXL_UNET_LORA_TARGETS,
        centroid_sample_count=config.centroid_sample_count,
        seed=config.seed,
        output_dir=output_dir,
        adapter_output_path=adapter_output_path,
        plan_output_path=plan_output_path,
        t4_warnings=validate_t4_recipe_warnings(config),
    )


def training_plan_to_dict(plan: LoraTrainingPlan) -> dict[str, object]:
    """Serialize a LoraTrainingPlan into a JSON-compatible summary dictionary."""
    return {
        "name": plan.name,
        "adapter_id": plan.adapter_id,
        "base_model_id": plan.base_model_id,
        "base_model_location": plan.base_model_location,
        "vae_location": plan.vae_location,
        "dataset_preset": plan.dataset_preset,
        "dataset_kind": plan.dataset_kind,
        "dataset_source": plan.dataset_source,
        "dataset_ready": plan.dataset_ready,
        "dataset_sample_count": plan.dataset_sample_count,
        "dataset_status": plan.dataset_status,
        "trigger_word": plan.trigger_word,
        "resolution": plan.resolution,
        "rank": plan.rank,
        "alpha": plan.alpha,
        "train_steps": plan.train_steps,
        "batch_size": plan.batch_size,
        "gradient_accumulation_steps": plan.gradient_accumulation_steps,
        "effective_batch_size": plan.effective_batch_size,
        "learning_rate": plan.learning_rate,
        "mixed_precision": plan.mixed_precision,
        "use_8bit_adam": plan.use_8bit_adam,
        "optimizer": plan.optimizer,
        "gradient_checkpointing": plan.gradient_checkpointing,
        "unet_only": plan.unet_only,
        "target_modules": list(plan.target_modules),
        "centroid_sample_count": plan.centroid_sample_count,
        "seed": plan.seed,
        "output_dir": str(plan.output_dir),
        "adapter_output_path": str(plan.adapter_output_path),
        "plan_output_path": str(plan.plan_output_path),
        "t4_warnings": list(plan.t4_warnings),
    }


def write_training_plan(plan: LoraTrainingPlan) -> Path:
    """Persist the structured training plan summary JSON inside `plan.output_dir`."""
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    plan.plan_output_path.write_text(
        json.dumps(training_plan_to_dict(plan), indent=2) + "\n",
        encoding="utf-8",
    )
    return plan.plan_output_path


def cast_trainable_params_to_fp32(model: Any) -> list[Any]:
    """Cast all trainable parameters (e.g. PEFT LoRA weights) to float32 for FP16 GradScaler.

    Frozen base weights remain in their lower precision (fp16/bf16) while trainable LoRA
    master weights are promoted to float32 so `torch.amp.GradScaler.unscale_(optimizer)`
    never raises `ValueError: Attempting to unscale FP16 gradients` on CUDA T4.
    """
    import torch

    trainable: list[Any] = []
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)
            trainable.append(param)
    return trainable


def _check_gpu_training_imports(config: LoraConfig) -> dict[str, object]:
    required = [
        ("diffusers", "diffusers"),
        ("peft", "peft"),
        ("transformers", "transformers"),
        ("safetensors.torch", "safetensors"),
    ]
    if config.use_8bit_adam:
        required.append(("bitsandbytes", "bitsandbytes"))
    if config.dataset_kind == "huggingface":
        required.append(("datasets", "datasets"))

    loaded: dict[str, object] = {}
    missing: list[str] = []
    for mod_name, pkg_name in required:
        try:
            loaded[mod_name] = importlib.import_module(mod_name)
        except ImportError:
            missing.append(pkg_name)

    if missing:
        raise MissingGpuDependenciesError(
            tuple(missing),
            action="run SDXL 1.0 LoRA GPU training",
        )
    return loaded


def _train_sdxl_lora_gpu(config: LoraConfig, plan: LoraTrainingPlan) -> tuple[Path, int]:
    """Execute the 16 GB Colab T4 SDXL 1.0 UNet-only LoRA fine-tuning loop."""
    _check_gpu_training_imports(config)

    import time

    import numpy as np
    import torch
    import torch.nn.functional as functional
    from PIL import Image

    diffusers_mod = importlib.import_module("diffusers")
    diffusers_utils = importlib.import_module("diffusers.utils")
    peft_mod = importlib.import_module("peft")
    transformers_mod = importlib.import_module("transformers")

    if not torch.cuda.is_available():
        raise LoraPipelineError(
            "SDXL 1.0 LoRA training requires a CUDA GPU (use `--dry-run` on CPU laptops "
            "or run inside notebooks/stage2_lora_training.ipynb on Colab T4)."
        )

    if not plan.dataset_ready:
        raise LoraPipelineError(f"Training dataset is not ready: {plan.dataset_status}")

    device = torch.device("cuda")
    if plan.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif plan.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    else:
        weight_dtype = torch.float32

    random.seed(plan.seed)
    np.random.seed(plan.seed)
    torch.manual_seed(plan.seed)
    torch.cuda.manual_seed_all(plan.seed)

    print(
        f"[lora] loading SDXL Base Model '{plan.base_model_location}' "
        f"and VAE '{plan.vae_location}' ({plan.mixed_precision})...",
        flush=True,
    )
    tokenizer_one = transformers_mod.CLIPTokenizer.from_pretrained(
        plan.base_model_location,
        subfolder="tokenizer",
    )
    tokenizer_two = transformers_mod.CLIPTokenizer.from_pretrained(
        plan.base_model_location,
        subfolder="tokenizer_2",
    )
    text_encoder_one = transformers_mod.CLIPTextModel.from_pretrained(
        plan.base_model_location,
        subfolder="text_encoder",
        torch_dtype=weight_dtype,
    ).to(device)
    text_encoder_two = transformers_mod.CLIPTextModelWithProjection.from_pretrained(
        plan.base_model_location,
        subfolder="text_encoder_2",
        torch_dtype=weight_dtype,
    ).to(device)
    vae = diffusers_mod.AutoencoderKL.from_pretrained(
        plan.vae_location,
        torch_dtype=weight_dtype,
    ).to(device)
    noise_scheduler = diffusers_mod.DDPMScheduler.from_pretrained(
        plan.base_model_location,
        subfolder="scheduler",
    )
    unet = diffusers_mod.UNet2DConditionModel.from_pretrained(
        plan.base_model_location,
        subfolder="unet",
        torch_dtype=weight_dtype,
    ).to(device)

    vae.requires_grad_(False)
    text_encoder_one.requires_grad_(False)
    text_encoder_two.requires_grad_(False)
    unet.requires_grad_(False)
    vae.eval()
    text_encoder_one.eval()
    text_encoder_two.eval()

    if plan.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    lora_config = peft_mod.LoraConfig(
        r=plan.rank,
        lora_alpha=plan.alpha,
        init_lora_weights="gaussian",
        target_modules=list(plan.target_modules),
    )
    unet = peft_mod.get_peft_model(unet, lora_config)
    trainable_params = cast_trainable_params_to_fp32(unet)

    if plan.use_8bit_adam:
        bnb_mod = importlib.import_module("bitsandbytes")
        optimizer = bnb_mod.optim.AdamW8bit(trainable_params, lr=plan.learning_rate)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=plan.learning_rate)

    use_autocast = plan.mixed_precision in ("fp16", "bf16")
    scaler = torch.amp.GradScaler("cuda", enabled=(plan.mixed_precision == "fp16"))

    print(
        f"[lora] models ready on CUDA; loading dataset '{plan.dataset_source}'...",
        flush=True,
    )
    samples = list(iter_training_samples(config))
    if not samples:
        raise LoraPipelineError(f"Loaded zero training samples from {plan.dataset_source}")
    print(
        f"[lora] starting SDXL LoRA training '{plan.adapter_id}' "
        f"({len(samples)} samples, {plan.train_steps} steps, "
        f"res={plan.resolution}, rank={plan.rank}, precision={plan.mixed_precision})",
        flush=True,
    )

    def _preprocess_image(img: Image.Image) -> torch.Tensor:
        width, height = img.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        cropped = img.crop((left, top, left + side, top + side)).resize(
            (plan.resolution, plan.resolution),
            Image.Resampling.BICUBIC,
        )
        arr = np.asarray(cropped, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def _encode_prompts(captions: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            tok_one = tokenizer_one(
                captions,
                padding="max_length",
                max_length=tokenizer_one.model_max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(device)
            tok_two = tokenizer_two(
                captions,
                padding="max_length",
                max_length=tokenizer_two.model_max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(device)

            out_one = text_encoder_one(tok_one, output_hidden_states=True)
            out_two = text_encoder_two(tok_two, output_hidden_states=True)
            prompt_embeds = torch.cat(
                [out_one.hidden_states[-2], out_two.hidden_states[-2]],
                dim=-1,
            )
            pooled_embeds = out_two[0]
        return prompt_embeds.to(dtype=weight_dtype), pooled_embeds.to(dtype=weight_dtype)

    add_time_ids_single = torch.tensor(
        [[plan.resolution, plan.resolution, 0, 0, plan.resolution, plan.resolution]],
        dtype=weight_dtype,
        device=device,
    )

    unet.train()
    optimizer.zero_grad(set_to_none=True)
    completed_steps = 0
    micro_step = 0
    sample_idx = 0
    order = list(range(len(samples)))
    random.shuffle(order)
    train_t0 = time.monotonic()
    accum_loss = 0.0
    log_every = max(1, min(25, plan.train_steps // 20 or 1))

    while completed_steps < plan.train_steps:
        batch_images: list[torch.Tensor] = []
        batch_captions: list[str] = []
        for _ in range(plan.batch_size):
            if sample_idx >= len(order):
                random.shuffle(order)
                sample_idx = 0
            pil_img, caption = samples[order[sample_idx]]
            sample_idx += 1
            batch_images.append(_preprocess_image(pil_img))
            batch_captions.append(caption)

        pixel_values = torch.stack(batch_images, dim=0).to(device=device, dtype=weight_dtype)
        with torch.no_grad():
            latents = vae.encode(pixel_values).latent_dist.sample()
            latents = latents * vae.config.scaling_factor

        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0,
            noise_scheduler.config.num_train_timesteps,
            (latents.shape[0],),
            device=device,
            dtype=torch.long,
        )
        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
        prompt_embeds, pooled_embeds = _encode_prompts(batch_captions)
        add_time_ids = add_time_ids_single.repeat(latents.shape[0], 1)

        with torch.amp.autocast("cuda", dtype=weight_dtype, enabled=use_autocast):
            model_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs={"text_embeds": pooled_embeds, "time_ids": add_time_ids},
            ).sample
            target = (
                noise_scheduler.get_velocity(latents, noise, timesteps)
                if noise_scheduler.config.prediction_type == "v_prediction"
                else noise
            )
            loss = (
                functional.mse_loss(model_pred.float(), target.float(), reduction="mean")
                / plan.gradient_accumulation_steps
            )

        scaled_loss = scaler.scale(loss)
        scaled_loss.backward()  # type: ignore[no-untyped-call]
        accum_loss += float(loss.detach().item())
        micro_step += 1

        if micro_step % plan.gradient_accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            completed_steps += 1
            step_loss = accum_loss
            accum_loss = 0.0
            if (
                completed_steps == 1
                or completed_steps == plan.train_steps
                or completed_steps % log_every == 0
            ):
                elapsed = time.monotonic() - train_t0
                sec_per_step = elapsed / completed_steps
                eta_min = (sec_per_step * max(0, plan.train_steps - completed_steps)) / 60.0
                print(
                    f"  [Step {completed_steps:04d}/{plan.train_steps:04d}] "
                    f"loss={step_loss:.4f} | {sec_per_step:.2f}s/step | "
                    f"elapsed {elapsed / 60.0:.1f}m | eta {eta_min:.1f}m",
                    flush=True,
                )

    print(
        f"[lora] training complete ({completed_steps} steps); "
        f"saving Style Adapter to '{plan.adapter_output_path}'...",
        flush=True,
    )
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    unet_lora_state = normalize_peft_unet_lora_state_dict(
        diffusers_utils.convert_state_dict_to_diffusers(
            peft_mod.get_peft_model_state_dict(unet)
        )
    )
    diffusers_mod.StableDiffusionXLPipeline.save_lora_weights(
        save_directory=str(plan.output_dir),
        unet_lora_layers=unet_lora_state,
        weight_name=plan.adapter_output_path.name,
    )
    return plan.adapter_output_path, completed_steps


def run_lora_training(
    config: LoraConfig,
    *,
    registry: Registry | None = None,
    dry_run: bool = False,
    output_dir_override: Path | str | None = None,
) -> LoraTrainingResult:
    """Validate/write the SDXL LoRA training plan, and execute training unless `dry_run=True`."""
    plan = build_training_plan(
        config,
        registry=registry,
        output_dir_override=output_dir_override,
    )
    if dry_run:
        plan_path = write_training_plan(plan)
        return LoraTrainingResult(
            dry_run=True,
            plan=plan,
            plan_path=plan_path,
            adapter_path=None,
            steps_completed=0,
        )

    adapter_path, steps_completed = _train_sdxl_lora_gpu(config, plan)
    plan_path = write_training_plan(plan)
    return LoraTrainingResult(
        dry_run=False,
        plan=plan,
        plan_path=plan_path,
        adapter_path=adapter_path,
        steps_completed=steps_completed,
    )
