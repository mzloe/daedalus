"""CUDA SDXL 1.0 inference adapter with single-load VRAM caching and LoRA hot-swapping.

Follows ADR-0001: pure adapter-swap planning, LoRA path resolution, step-index selection,
and denoising-strip composition have zero GPU dependencies and import cleanly on CPU-only
laptops. Heavy `[gpu]` packages (`diffusers`, `peft`, `safetensors`, `transformers`, `torch`)
are imported lazily only when instantiating a real CUDA pipeline.
"""

from __future__ import annotations

import importlib
import importlib.util
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from daedalus.inference.planner import apply_slot_trigger_words
from daedalus.inference.records import (
    InferenceError,
    ResolvedSlot,
    SlotGenerationRequest,
    SlotGenerationResult,
)
from daedalus.registry import BaseModel, StyleAdapter

DEFAULT_SDXL_BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_SDXL_FP16_VAE = "madebyollin/sdxl-vae-fp16-fix"


def normalize_lora_state_dict_for_diffusers[T](
    state_dict: Mapping[str, T],
) -> dict[str, T]:
    """Normalize legacy PEFT-wrapped `unet.base_model.model.*` LoRA keys to `unet.*`."""
    normalized: dict[str, T] = {}
    for key, value in state_dict.items():
        if key.startswith("unet.base_model.model."):
            clean_key = "unet." + key[len("unet.base_model.model.") :]
        elif key.startswith("base_model.model."):
            clean_key = "unet." + key[len("base_model.model.") :]
        else:
            clean_key = key
        if clean_key in normalized:
            raise InferenceError(
                f"Duplicate LoRA weight key '{clean_key}' after normalizing legacy PEFT prefixes."
            )
        normalized[clean_key] = value
    return normalized

_REQUIRED_GPU_PACKAGES: tuple[tuple[str, str], ...] = (
    ("torch", "torch"),
    ("diffusers", "diffusers"),
    ("peft", "peft"),
    ("transformers", "transformers"),
    ("safetensors", "safetensors"),
)


class MissingGpuRuntimeError(InferenceError):
    """Raised when GPU SDXL inference is requested without CUDA or `[gpu]` extras."""


@dataclass(frozen=True)
class SdxlAdapterConfig:
    """Immutable configuration for loading SDXL 1.0 Base Model + fp16-safe VAE."""

    base_model_id: str = "sdxl-base-1.0"
    base_model_location: str = DEFAULT_SDXL_BASE_MODEL
    vae_location: str = DEFAULT_SDXL_FP16_VAE
    device: str = "cuda"
    use_fp16: bool = True
    enable_attention_slicing: bool = True
    enable_vae_slicing: bool = True
    strip_panel_size: int = 160
    strip_frame_count: int = 5


@dataclass(frozen=True)
class AdapterSwapPlan:
    """Pure plan describing which Style Adapters to load and activate for one Slot."""

    adapter_names: tuple[str, ...]
    adapter_weights: tuple[float, ...]
    active_adapters: tuple[tuple[str, StyleAdapter], ...]
    use_lora: bool


def sanitize_adapter_name(adapter_id: str) -> str:
    """Convert a Registry Style Adapter ID into a PEFT-safe adapter identifier."""
    cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in adapter_id.strip())
    return cleaned or "adapter"


def plan_adapter_swap(slot: ResolvedSlot) -> AdapterSwapPlan:
    """Build an immutable LoRA hot-swap plan for a single ResolvedSlot."""
    names: list[str] = []
    weights: list[float] = []
    sources: list[tuple[str, StyleAdapter]] = []

    for resolved in slot.adapters:
        if resolved.strength <= 0.0:
            continue
        peft_name = sanitize_adapter_name(resolved.adapter.id)
        names.append(peft_name)
        weights.append(float(resolved.strength))
        sources.append((peft_name, resolved.adapter))

    return AdapterSwapPlan(
        adapter_names=tuple(names),
        adapter_weights=tuple(weights),
        active_adapters=tuple(sources),
        use_lora=bool(names),
    )


def resolve_lora_load_args(adapter: StyleAdapter) -> tuple[str, dict[str, str]]:
    """Resolve a StyleAdapter's ArtifactSource into `(path_or_repo, kwargs)` for diffusers."""
    src = adapter.source
    if src.kind in {"local", "gdrive"}:
        path = Path(src.location)
        if path.suffix.lower() in {".safetensors", ".bin", ".pt"}:
            parent = str(path.parent) if str(path.parent) else "."
            return parent, {"weight_name": path.name}
        kwargs: dict[str, str] = {}
        if src.weight_name:
            kwargs["weight_name"] = src.weight_name
        return str(path), kwargs

    kwargs = {}
    if src.weight_name:
        kwargs["weight_name"] = src.weight_name
    return src.location, kwargs


def select_strip_step_indices(total_steps: int, frame_count: int = 5) -> tuple[int, ...]:
    """Choose 0-based denoising step indices to capture intermediate frames before final t=0."""
    if total_steps <= 1 or frame_count <= 1:
        return ()
    intermediate_count = min(frame_count - 1, total_steps)
    if intermediate_count <= 1:
        return (0,)
    last_intermediate = max(0, total_steps - 2)
    if last_intermediate == 0:
        return (0,)
    raw = np.linspace(0, last_intermediate, num=intermediate_count)
    indices: list[int] = []
    for value in raw:
        idx = round(float(value))
        if idx not in indices:
            indices.append(idx)
    return tuple(indices)


def compose_denoising_strip(
    frames: Sequence[tuple[int, Image.Image]],
    *,
    panel_size: int = 160,
) -> Image.Image:
    """Stitch captured denoising progression frames with neutral timestep badges (Blind-safe)."""
    if not frames:
        raise InferenceError("Cannot compose a denoising strip from zero frames.")

    strip = Image.new("RGB", (panel_size * len(frames), panel_size), (12, 13, 16))
    draw = ImageDraw.Draw(strip)

    for idx, (timestep, raw_frame) in enumerate(frames):
        frame = raw_frame.convert("RGB").resize(
            (panel_size, panel_size),
            resample=Image.Resampling.LANCZOS,
        )
        x0 = idx * panel_size
        strip.paste(frame, (x0, 0))
        if idx > 0:
            draw.line([(x0, 0), (x0, panel_size)], fill=(26, 29, 38), width=2)
        badge_text = f"t={max(0, int(timestep))}"
        draw.rounded_rectangle(
            [x0 + 6, 6, x0 + 60, 24],
            radius=4,
            fill=(12, 13, 16),
            outline=(56, 62, 76),
            width=1,
        )
        draw.text((x0 + 11, 9), badge_text, fill=(228, 232, 240))

    return strip


def config_from_base_model(
    base_model: BaseModel,
    *,
    device: str = "cuda",
    use_fp16: bool = True,
) -> SdxlAdapterConfig:
    """Derive an immutable SdxlAdapterConfig from a validated Registry BaseModel."""
    vae_location = (
        base_model.vae_source.location
        if base_model.vae_source is not None
        else DEFAULT_SDXL_FP16_VAE
    )
    return SdxlAdapterConfig(
        base_model_id=base_model.id,
        base_model_location=base_model.source.location,
        vae_location=vae_location,
        device=device,
        use_fp16=use_fp16,
    )


def probe_cuda_sdxl_availability() -> tuple[bool, str | None]:
    """Check whether `[gpu]` SDXL dependencies and a CUDA device are available locally."""
    missing = [
        package_label
        for module_name, package_label in _REQUIRED_GPU_PACKAGES
        if importlib.util.find_spec(module_name) is None
    ]
    if missing:
        joined = ", ".join(missing)
        return (
            False,
            f"Local GPU SDXL inference requires `[gpu]` packages ({joined}). "
            "Install with `uv sync --extra gpu` on a CUDA machine, attach a Worker in "
            "Worker Pool, or launch with 'daedalus ui --mock'.",
        )
    try:
        torch_mod = importlib.import_module("torch")
        if not torch_mod.cuda.is_available():
            return (
                False,
                "CUDA GPU is not available on this machine for local SDXL inference. "
                "Attach a remote GPU Worker in Worker Pool or launch with 'daedalus ui --mock'.",
            )
    except Exception as exc:
        return (
            False,
            f"Cannot initialize CUDA runtime for local SDXL inference: {exc}",
        )
    return True, None


def _import_gpu_runtime() -> dict[str, Any]:
    missing: list[str] = []
    modules: dict[str, Any] = {}
    for module_name, package_label in _REQUIRED_GPU_PACKAGES:
        try:
            modules[module_name] = importlib.import_module(module_name)
        except ImportError:
            missing.append(package_label)

    if missing:
        joined = ", ".join(missing)
        raise MissingGpuRuntimeError(
            f"SDXL CUDA inference requires `[gpu]` packages ({joined}). "
            "Install with `pip install -e '.[gpu]'` on a CUDA machine or run with `--mock`."
        )
    return modules


def _default_cuda_pipeline_factory(config: SdxlAdapterConfig) -> Any:
    mods = _import_gpu_runtime()
    torch_mod = mods["torch"]
    diffusers_mod = mods["diffusers"]

    if config.device.startswith("cuda") and not torch_mod.cuda.is_available():
        raise MissingGpuRuntimeError(
            "CUDA device is not available for SDXL 1.0 inference. "
            "Run on a CUDA GPU (e.g. Colab T4) or launch `daedalus worker --mock`."
        )

    dtype = torch_mod.float16 if config.use_fp16 else torch_mod.float32
    vae = diffusers_mod.AutoencoderKL.from_pretrained(
        config.vae_location,
        torch_dtype=dtype,
    )
    pipe_kwargs: dict[str, Any] = {
        "vae": vae,
        "torch_dtype": dtype,
        "use_safetensors": True,
    }
    if config.use_fp16:
        pipe_kwargs["variant"] = "fp16"

    try:
        pipe = diffusers_mod.StableDiffusionXLPipeline.from_pretrained(
            config.base_model_location,
            **pipe_kwargs,
        )
    except Exception:
        # Fallback if a checkpoint repository does not publish fp16-variant filenames
        pipe_kwargs.pop("variant", None)
        pipe = diffusers_mod.StableDiffusionXLPipeline.from_pretrained(
            config.base_model_location,
            **pipe_kwargs,
        )

    pipe = pipe.to(config.device)
    if config.enable_attention_slicing and hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    if config.enable_vae_slicing and hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    return pipe


def _decode_latents_to_preview(pipe: Any, latents: Any, *, panel_size: int) -> Image.Image:
    """Decode SDXL intermediate latents via VAE (or lightweight RGB projection fallback)."""
    # Preferred path: real diffusers VAE decode when available on a torch tensor
    vae = getattr(pipe, "vae", None)
    if vae is not None and hasattr(latents, "detach") and hasattr(vae, "decode"):
        try:
            torch_mod = importlib.import_module("torch")
            scaling = float(getattr(getattr(vae, "config", None), "scaling_factor", 0.13025))
            with torch_mod.no_grad():
                scaled = (latents.detach() / scaling).to(dtype=vae.dtype)
                decoded = vae.decode(scaled, return_dict=False)[0]
                img_tensor = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
                arr = (
                    img_tensor[0]
                    .permute(1, 2, 0)
                    .to(dtype=torch_mod.float32)
                    .cpu()
                    .numpy()
                )
            pil_img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")
            return pil_img.resize((panel_size, panel_size), resample=Image.Resampling.LANCZOS)
        except Exception:
            pass

    # Fast RGB projection fallback for synthetic tensors or mock pipelines
    arr_np: np.ndarray[Any, Any]
    if hasattr(latents, "detach"):
        arr_np = np.asarray(latents.detach().cpu().numpy(), dtype=np.float32)
    else:
        arr_np = np.asarray(latents, dtype=np.float32)

    if arr_np.ndim == 4:
        arr_np = arr_np[0]
    if arr_np.ndim == 3 and arr_np.shape[0] in {3, 4}:
        # Channels-first (C, H, W) -> take first 3 channels
        rgb = np.transpose(arr_np[:3], (1, 2, 0))
    elif arr_np.ndim == 3 and arr_np.shape[-1] >= 3:
        rgb = arr_np[..., :3]
    else:
        rgb = np.zeros((panel_size, panel_size, 3), dtype=np.float32)

    lo = float(np.min(rgb))
    hi = float(np.max(rgb))
    norm = (rgb - lo) / (hi - lo) if hi > lo else np.full_like(rgb, 0.5)
    img = Image.fromarray(np.clip(norm * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    return img.resize((panel_size, panel_size), resample=Image.Resampling.LANCZOS)


class SdxlCudaAdapter:
    """Stateful CUDA SDXL 1.0 InferenceAdapter with single-load VRAM caching and LoRA hot-swap."""

    def __init__(
        self,
        config: SdxlAdapterConfig | None = None,
        *,
        base_model: BaseModel | None = None,
        worker_label: str = "cuda-sdxl",
        pipeline_factory: Callable[[SdxlAdapterConfig], Any] | None = None,
    ) -> None:
        if config is not None:
            self._config = config
        elif base_model is not None:
            self._config = config_from_base_model(base_model)
        else:
            self._config = SdxlAdapterConfig()
        self._worker_label = worker_label
        self._pipeline_factory = pipeline_factory or _default_cuda_pipeline_factory
        self._pipe: Any | None = None
        self._loaded_adapters: set[str] = set()
        self._lora_active = False
        self._lock = threading.Lock()

    @property
    def label(self) -> str:
        return self._worker_label

    @property
    def config(self) -> SdxlAdapterConfig:
        return self._config

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    @property
    def loaded_adapter_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._loaded_adapters))

    def _ensure_pipeline_loaded(self) -> Any:
        if self._pipe is None:
            self._pipe = self._pipeline_factory(self._config)
        return self._pipe

    def preload(self) -> None:
        """Eagerly download and load the SDXL Base Model into GPU VRAM before serving traffic."""
        with self._lock:
            self._ensure_pipeline_loaded()

    def _load_single_lora(
        self,
        pipe: Any,
        *,
        source_path: str,
        peft_name: str,
        load_kwargs: dict[str, str],
    ) -> None:
        if hasattr(pipe, "lora_state_dict"):
            raw_loaded = pipe.lora_state_dict(source_path, **load_kwargs)
            raw_state = raw_loaded[0] if isinstance(raw_loaded, tuple) else raw_loaded
            if isinstance(raw_state, Mapping):
                normalized_state = normalize_lora_state_dict_for_diffusers(raw_state)
                pipe.load_lora_weights(normalized_state, adapter_name=peft_name)
                return
        pipe.load_lora_weights(source_path, adapter_name=peft_name, **load_kwargs)

    def _apply_swap_plan(self, pipe: Any, plan: AdapterSwapPlan) -> None:
        if not plan.use_lora:
            if self._lora_active or self._loaded_adapters:
                if hasattr(pipe, "disable_lora"):
                    pipe.disable_lora()
                elif hasattr(pipe, "unload_lora_weights"):
                    pipe.unload_lora_weights()
                    self._loaded_adapters.clear()
                self._lora_active = False
            return

        for peft_name, adapter in plan.active_adapters:
            if peft_name in self._loaded_adapters:
                continue
            source_path, load_kwargs = resolve_lora_load_args(adapter)
            if adapter.source.kind in {"local", "gdrive"} and not Path(
                adapter.source.location
            ).exists():
                raise InferenceError(
                    f"Style Adapter '{adapter.id}' weights not found at "
                    f"'{adapter.source.location}'."
                )
            self._load_single_lora(
                pipe,
                source_path=source_path,
                peft_name=peft_name,
                load_kwargs=load_kwargs,
            )
            self._loaded_adapters.add(peft_name)

        if hasattr(pipe, "enable_lora"):
            pipe.enable_lora()
        pipe.set_adapters(list(plan.adapter_names), adapter_weights=list(plan.adapter_weights))
        self._lora_active = True

    def unload_adapters(self) -> None:
        """Unload all cached Style Adapters from the loaded SDXL pipeline."""
        with self._lock:
            if self._pipe is not None and hasattr(self._pipe, "unload_lora_weights"):
                self._pipe.unload_lora_weights()
            self._loaded_adapters.clear()
            self._lora_active = False

    def unload_pipeline(self) -> None:
        """Release the loaded SDXL pipeline from VRAM so another Base Model can load cleanly."""
        with self._lock:
            self._pipe = None
            self._loaded_adapters.clear()
            self._lora_active = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _build_generator(self, seed: int) -> Any | None:
        try:
            torch_mod = importlib.import_module("torch")
        except ImportError:
            return None
        gen_device = self._config.device
        if gen_device.startswith("cuda") and not torch_mod.cuda.is_available():
            gen_device = "cpu"
        return torch_mod.Generator(device=gen_device).manual_seed(int(seed))

    def generate_slot(self, request: SlotGenerationRequest) -> SlotGenerationResult:
        """Load SDXL Base once, hot-swap Style Adapters for the Slot, and generate PNG + strip."""
        started = time.perf_counter()
        with self._lock:
            pipe = self._ensure_pipeline_loaded()
            if (
                request.slot.base_model.id != self._config.base_model_id
                and request.slot.base_model.source.location != self._config.base_model_location
            ):
                raise InferenceError(
                    f"Loaded Base Model is '{self._config.base_model_id}', "
                    f"cannot execute Slot requesting '{request.slot.base_model.id}'."
                )

            swap_plan = plan_adapter_swap(request.slot)
            self._apply_swap_plan(pipe, swap_plan)

            captured_frames: list[tuple[int, Image.Image]] = []
            target_steps = (
                set(select_strip_step_indices(request.steps, self._config.strip_frame_count))
                if request.capture_strip
                else set()
            )

            effective_prompt = apply_slot_trigger_words(
                request.prompt,
                request.slot,
                enabled=request.apply_trigger_words,
            )
            call_kwargs: dict[str, Any] = {
                "prompt": effective_prompt,
                "negative_prompt": request.negative_prompt or None,
                "num_inference_steps": request.steps,
                "guidance_scale": request.guidance_scale,
                "width": request.resolution,
                "height": request.resolution,
            }
            generator = self._build_generator(request.seed)
            if generator is not None:
                call_kwargs["generator"] = generator

            if request.capture_strip and target_steps:
                def _on_step_end(
                    _pipe_obj: Any,
                    step_index: int,
                    timestep: Any,
                    callback_kwargs: dict[str, Any],
                ) -> dict[str, Any]:
                    if step_index in target_steps and "latents" in callback_kwargs:
                        t_int = (
                            int(timestep.item())
                            if hasattr(timestep, "item")
                            else int(timestep)
                        )
                        preview = _decode_latents_to_preview(
                            pipe,
                            callback_kwargs["latents"],
                            panel_size=self._config.strip_panel_size,
                        )
                        captured_frames.append((t_int, preview))
                    return callback_kwargs

                call_kwargs["callback_on_step_end"] = _on_step_end
                call_kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]

            output = pipe(**call_kwargs)
            images = getattr(output, "images", None)
            if not images:
                raise InferenceError("SDXL pipeline returned no generated images.")
            final_image: Image.Image = images[0].convert("RGB")

            strip_image: Image.Image | None = None
            if request.capture_strip:
                captured_frames.append((0, final_image))
                strip_image = compose_denoising_strip(
                    captured_frames,
                    panel_size=self._config.strip_panel_size,
                )

        elapsed = round(time.perf_counter() - started, 3)
        return SlotGenerationResult(
            slot=request.slot,
            image=final_image,
            strip_image=strip_image,
            elapsed_seconds=elapsed,
            worker_label=self._worker_label,
        )
