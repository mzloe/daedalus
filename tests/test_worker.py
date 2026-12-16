"""Seam #3 tests for the authenticated FastAPI Worker, SDXL adapter, CLI, and Colab notebook."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient
from PIL import Image

from daedalus.cli import main as cli_main
from daedalus.inference import (
    SdxlAdapterConfig,
    SdxlCudaAdapter,
    SlotGenerationRequest,
    plan_adapter_swap,
    resolve_lora_load_args,
    select_strip_step_indices,
)
from daedalus.inference.records import ResolvedAdapter, ResolvedSlot
from daedalus.registry import ArtifactSource, BaseModel, Registry, StyleAdapter
from daedalus.workers import WorkerConfig, create_worker_app, decode_image_base64_png


def _sample_registry(tmp_path: Path | None = None) -> Registry:
    poke_loc = (
        str(tmp_path / "pokemon_sdxl_lora.safetensors")
        if tmp_path is not None
        else "checkpoints/pokemon.safetensors"
    )
    lol_loc = (
        str(tmp_path / "lol_splash_sdxl_lora.safetensors")
        if tmp_path is not None
        else "checkpoints/lol.safetensors"
    )
    if tmp_path is not None:
        Path(poke_loc).write_bytes(b"fake-safetensors-poke")
        Path(lol_loc).write_bytes(b"fake-safetensors-lol")

    return Registry(
        base_models=(
            BaseModel(
                id="sdxl-base-1.0",
                name="Stable Diffusion XL 1.0 Base",
                architecture="sdxl",
                default_resolution=1024,
                source=ArtifactSource(
                    kind="huggingface",
                    location="stabilityai/stable-diffusion-xl-base-1.0",
                ),
                vae_source=ArtifactSource(
                    kind="huggingface",
                    location="madebyollin/sdxl-vae-fp16-fix",
                ),
            ),
        ),
        style_adapters=(
            StyleAdapter(
                id="pokemon-sdxl-lora",
                name="Pokemon Illustration Style",
                base_model_id="sdxl-base-1.0",
                trigger_word="pokemon style illustration",
                default_strength=0.8,
                source=ArtifactSource(kind="local", location=poke_loc),
            ),
            StyleAdapter(
                id="lol-splash-sdxl-lora",
                name="League Champion Splash Style",
                base_model_id="sdxl-base-1.0",
                trigger_word="league champion splash art",
                default_strength=0.8,
                source=ArtifactSource(kind="local", location=lol_loc),
            ),
            StyleAdapter(
                id="anime-sdxl-lora",
                name="Anime Cel Style",
                base_model_id="sdxl-base-1.0",
                trigger_word="anime cel shading",
                default_strength=0.75,
                source=ArtifactSource(
                    kind="huggingface",
                    location="daedalus-project/anime-sdxl-lora",
                    weight_name="pytorch_lora_weights.safetensors",
                ),
            ),
        ),
        scratch_checkpoints=(),
    )


def _valid_generate_payload(
    *,
    adapters: list[dict[str, object]] | None = None,
    capture_strip: bool = False,
    resolution: int = 768,
) -> dict[str, object]:
    return {
        "slot_index": 0,
        "label": "Test Slot",
        "base_model_id": "sdxl-base-1.0",
        "adapters": adapters or [],
        "prompt": "a flame-tailed fox on a mossy cliff at twilight",
        "negative_prompt": "blurry, watermark",
        "seed": 2026,
        "steps": 20,
        "guidance_scale": 7.5,
        "resolution": resolution,
        "capture_strip": capture_strip,
    }


def test_worker_rejects_missing_malformed_and_invalid_bearer_tokens() -> None:
    token = "secret-session-token-12345"
    app = create_worker_app(registry=_sample_registry(), token=token, mock=True)
    client = TestClient(app)

    bad_headers: list[dict[str, str]] = [
        {},
        {"Authorization": ""},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Bearer "},
        {"Authorization": "Bearer wrong-token"},
        {"Authorization": f"Token {token}"},
    ]
    for headers in bad_headers:
        health_resp = client.get("/health", headers=headers)
        assert health_resp.status_code == 401
        assert health_resp.headers.get("www-authenticate") == "Bearer"

        gen_resp = client.post("/v1/generate", json=_valid_generate_payload(), headers=headers)
        assert gen_resp.status_code == 401
        assert gen_resp.headers.get("www-authenticate") == "Bearer"


def test_worker_health_and_generate_roundtrip_with_blend_and_strip() -> None:
    token = "valid-worker-token-999"
    app = create_worker_app(
        registry=_sample_registry(),
        token=token,
        mock=True,
        worker_label="colab-mock-1",
    )
    client = TestClient(app)
    auth = {"Authorization": f"Bearer {token}"}

    health_resp = client.get("/health", headers=auth)
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["service"] == "daedalus-worker"
    assert health["mode"] == "mock"
    assert health["worker_label"] == "colab-mock-1"
    assert health["loaded_base_model"] == "sdxl-base-1.0"
    assert "generate" in health["capabilities"]
    assert health["adapters_registered"] == 3

    base_resp = client.post(
        "/v1/generate",
        json=_valid_generate_payload(capture_strip=True, resolution=768),
        headers=auth,
    )
    assert base_resp.status_code == 200
    base_data = base_resp.json()
    assert base_data["width"] == 768
    assert base_data["height"] == 768
    assert base_data["worker_label"] == "colab-mock-1"
    assert base_data["elapsed_seconds"] >= 0.0
    assert base_data["metadata"]["base_model_id"] == "sdxl-base-1.0"
    assert base_data["metadata"]["capture_strip"] is True
    assert base_data["metadata"]["mode"] == "mock"

    base_img = decode_image_base64_png(base_data["image_png_base64"])
    assert base_img.size == (768, 768)
    strip_img = decode_image_base64_png(base_data["strip_png_base64"])
    assert strip_img.width > strip_img.height * 3

    blend_resp = client.post(
        "/v1/generate",
        json=_valid_generate_payload(
            adapters=[
                {"adapter_id": "pokemon-sdxl-lora", "strength": 0.6},
                {"adapter_id": "lol-splash-sdxl-lora", "strength": 0.5},
            ],
            capture_strip=False,
        ),
        headers=auth,
    )
    assert blend_resp.status_code == 200
    blend_data = blend_resp.json()
    assert blend_data["strip_png_base64"] is None
    assert len(blend_data["metadata"]["adapters"]) == 2
    blend_img = decode_image_base64_png(blend_data["image_png_base64"])
    assert blend_img.size == (768, 768)
    # Blended LoRA Slot must produce visually distinct pixels from bare Base Model
    assert not np.array_equal(np.asarray(base_img), np.asarray(blend_img))


def test_worker_rejects_invalid_generate_payloads_with_400() -> None:
    token = "tok-validation"
    app = create_worker_app(registry=_sample_registry(), token=token, mock=True)
    client = TestClient(app)
    auth = {"Authorization": f"Bearer {token}"}

    invalid_payloads: list[dict[str, object]] = [
        {**_valid_generate_payload(), "prompt": "   "},
        {**_valid_generate_payload(), "base_model_id": "nonexistent-base"},
        {**_valid_generate_payload(), "resolution": 512},
        {**_valid_generate_payload(), "steps": 0},
        {**_valid_generate_payload(), "guidance_scale": 99.0},
        {**_valid_generate_payload(), "seed": -1},
        {**_valid_generate_payload(), "slot_index": -1},
        {**_valid_generate_payload(), "capture_strip": "yes"},
        {
            **_valid_generate_payload(),
            "adapters": [{"adapter_id": "pokemon-sdxl-lora", "strength": 1.5}],
        },
        {
            **_valid_generate_payload(),
            "adapters": [
                {"adapter_id": "pokemon-sdxl-lora", "strength": 0.5},
                {"adapter_id": "pokemon-sdxl-lora", "strength": 0.8},
            ],
        },
        {
            **_valid_generate_payload(),
            "adapters": [
                {"adapter_id": "pokemon-sdxl-lora", "strength": 0.5},
                {"adapter_id": "lol-splash-sdxl-lora", "strength": 0.5},
                {"adapter_id": "anime-sdxl-lora", "strength": 0.5},
            ],
        },
    ]
    for bad in invalid_payloads:
        resp = client.post("/v1/generate", json=bad, headers=auth)
        assert resp.status_code == 400


def test_worker_supports_authenticated_extension_router_for_ticket_8() -> None:
    token = "tok-ext-score"
    score_router = APIRouter()

    @score_router.post("/score")
    def fake_score() -> dict[str, object]:
        return {"clip_text_score": 0.3125}

    app = create_worker_app(
        registry=_sample_registry(),
        token=token,
        mock=True,
        extra_routers={"/v1": score_router},
        extra_capabilities=("score",),
    )
    client = TestClient(app)

    assert client.post("/v1/score").status_code == 401
    auth = {"Authorization": f"Bearer {token}"}
    health = client.get("/health", headers=auth).json()
    assert health["capabilities"] == ["generate", "score", "ddpm"]

    scored = client.post("/v1/score", headers=auth)
    assert scored.status_code == 200
    assert scored.json()["clip_text_score"] == pytest.approx(0.3125)


class _FakeSdxlOutput:
    def __init__(self, image: Image.Image) -> None:
        self.images = [image]


class _FakeSdxlPipeline:
    """Deterministic fake diffusers SDXL pipeline verifying single load & LoRA hot-swaps."""

    def __init__(self) -> None:
        self.events: list[tuple[object, ...]] = []
        self.active_adapters: list[str] = []
        self.active_weights: list[float] = []
        self.lora_enabled = False

    def load_lora_weights(
        self,
        pretrained_model_name_or_path: str,
        *,
        adapter_name: str,
        weight_name: str | None = None,
    ) -> None:
        self.events.append(("load", pretrained_model_name_or_path, adapter_name, weight_name))

    def enable_lora(self) -> None:
        self.lora_enabled = True
        self.events.append(("enable",))

    def disable_lora(self) -> None:
        self.lora_enabled = False
        self.active_adapters = []
        self.active_weights = []
        self.events.append(("disable",))

    def set_adapters(self, adapter_names: list[str], adapter_weights: list[float]) -> None:
        self.active_adapters = list(adapter_names)
        self.active_weights = list(adapter_weights)
        self.events.append(("set", tuple(adapter_names), tuple(adapter_weights)))

    def unload_lora_weights(self) -> None:
        self.lora_enabled = False
        self.active_adapters = []
        self.active_weights = []
        self.events.append(("unload",))

    def __call__(self, **kwargs: Any) -> _FakeSdxlOutput:
        steps = int(kwargs["num_inference_steps"])
        width = int(kwargs["width"])
        height = int(kwargs["height"])
        cb = kwargs.get("callback_on_step_end")
        if cb is not None:
            for step_i in range(steps):
                timestep = max(1, round(1000 * (1.0 - step_i / max(steps, 1))))
                latents = np.full((1, 4, 16, 16), float(step_i + 1) / steps, dtype=np.float32)
                cb(self, step_i, timestep, {"latents": latents})

        # Distinct color based on active adapters so test can verify swap took effect
        color = (
            (40, 80, 140)
            if not self.lora_enabled
            else (220, 120, 60)
            if len(self.active_adapters) == 1
            else (120, 200, 160)
        )
        return _FakeSdxlOutput(Image.new("RGB", (width, height), color))


def test_sdxl_adapter_lazy_gpu_imports_single_load_lora_hotswap_and_strip(
    tmp_path: Path,
) -> None:
    # Importing daedalus.inference.sdxl in CPU environment must NEVER pull diffusers/peft
    assert "diffusers" not in sys.modules
    assert "peft" not in sys.modules

    registry = _sample_registry(tmp_path)
    base = registry.base_models[0]
    poke = registry.style_adapters[0]
    lol = registry.style_adapters[1]
    anime = registry.style_adapters[2]

    # Pure helper assertions
    hf_path, hf_kwargs = resolve_lora_load_args(anime)
    assert hf_path == "daedalus-project/anime-sdxl-lora"
    assert hf_kwargs == {"weight_name": "pytorch_lora_weights.safetensors"}

    local_dir, local_kwargs = resolve_lora_load_args(poke)
    assert local_dir == str(tmp_path)
    assert local_kwargs == {"weight_name": "pokemon_sdxl_lora.safetensors"}

    assert len(select_strip_step_indices(20, frame_count=5)) == 4

    zero_slot = ResolvedSlot(
        slot_index=0,
        label="Zero",
        base_model=base,
        adapters=(ResolvedAdapter(adapter=poke, strength=0.0),),
    )
    assert plan_adapter_swap(zero_slot).use_lora is False

    # Seam test: single VRAM load + single/blend LoRA hot-swap + denoising strip callback
    factory_calls: list[SdxlAdapterConfig] = []
    fake_pipe = _FakeSdxlPipeline()

    def _factory(cfg: SdxlAdapterConfig) -> _FakeSdxlPipeline:
        factory_calls.append(cfg)
        return fake_pipe

    adapter = SdxlCudaAdapter(base_model=base, worker_label="t4-test", pipeline_factory=_factory)
    assert adapter.is_loaded is False

    # Slot 0: bare Base Model with denoising strip enabled
    res0 = adapter.generate_slot(
        SlotGenerationRequest(
            slot=ResolvedSlot(slot_index=0, label="Base", base_model=base, adapters=()),
            prompt="a lantern forge",
            negative_prompt="blurry",
            seed=42,
            steps=20,
            guidance_scale=7.5,
            resolution=768,
            capture_strip=True,
        )
    )
    assert adapter.is_loaded is True
    assert len(factory_calls) == 1
    assert factory_calls[0].vae_location == "madebyollin/sdxl-vae-fp16-fix"
    assert res0.image.size == (768, 768)
    assert res0.strip_image is not None
    assert res0.strip_image.size == (160 * 5, 160)

    # Slot 1: single Style Adapter
    res1 = adapter.generate_slot(
        SlotGenerationRequest(
            slot=ResolvedSlot(
                slot_index=1,
                label="Pokemon",
                base_model=base,
                adapters=(ResolvedAdapter(adapter=poke, strength=0.8),),
            ),
            prompt="a lantern forge",
            negative_prompt="blurry",
            seed=42,
            steps=20,
            guidance_scale=7.5,
            resolution=768,
            capture_strip=False,
        )
    )
    assert res1.strip_image is None
    assert len(factory_calls) == 1  # Base Model loaded ONCE!

    # Slot 2: 2-Style-Adapter blend (reuses already-loaded Pokemon + loads LoL once)
    adapter.generate_slot(
        SlotGenerationRequest(
            slot=ResolvedSlot(
                slot_index=2,
                label="Blend",
                base_model=base,
                adapters=(
                    ResolvedAdapter(adapter=poke, strength=0.6),
                    ResolvedAdapter(adapter=lol, strength=0.5),
                ),
            ),
            prompt="a lantern forge",
            negative_prompt="blurry",
            seed=42,
            steps=20,
            guidance_scale=7.5,
            resolution=768,
            capture_strip=False,
        )
    )
    assert len(factory_calls) == 1
    load_events = [e for e in fake_pipe.events if e[0] == "load"]
    assert len(load_events) == 2  # pokemon loaded once, lol loaded once
    assert ("set", ("pokemon_sdxl_lora", "lol_splash_sdxl_lora"), (0.6, 0.5)) in fake_pipe.events

    # Slot 3: back to bare Base Model -> disables LoRA cleanly
    adapter.generate_slot(
        SlotGenerationRequest(
            slot=ResolvedSlot(slot_index=3, label="Base Again", base_model=base, adapters=()),
            prompt="a lantern forge",
            negative_prompt="blurry",
            seed=42,
            steps=20,
            guidance_scale=7.5,
            resolution=768,
            capture_strip=False,
        )
    )
    assert ("disable",) in fake_pipe.events

    adapter.unload_adapters()
    assert ("unload",) in fake_pipe.events
    assert adapter.loaded_adapter_names == ()


def test_cli_worker_dispatch_and_boundary_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_port = cli_main(["worker", "--port", "99999"])
    err_port = capsys.readouterr().err
    assert bad_port == 1
    assert "invalid --port" in err_port.lower()

    missing_reg = tmp_path / "missing_registry.yaml"
    bad_reg = cli_main(["worker", "--registry", str(missing_reg), "--mock"])
    err_reg = capsys.readouterr().err
    assert bad_reg == 1
    assert "cannot read file" in err_reg.lower()

    captured_configs: list[WorkerConfig] = []

    def _fake_launch(cfg: WorkerConfig) -> None:
        captured_configs.append(cfg)

    monkeypatch.setattr("daedalus.workers.launch_worker", _fake_launch)
    ok_code = cli_main(
        [
            "worker",
            "--mock",
            "--host",
            "127.0.0.1",
            "--port",
            "8123",
            "--label",
            "worker-alpha",
        ]
    )
    assert ok_code == 0
    assert len(captured_configs) == 1
    cfg = captured_configs[0]
    assert cfg.mock is True
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8123
    assert cfg.worker_label == "worker-alpha"
    assert len(cfg.token) >= 24


def test_colab_worker_notebook_is_valid_nbformat_4() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    nb_path = repo_root / "notebooks" / "colab_worker_tunnel.ipynb"
    assert nb_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)
    assert len(nb["cells"]) >= 5

    joined_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"]
    )
    assert "daedalus worker" in joined_source
    assert "cloudflared" in joined_source
    assert '"tunnel"' in joined_source and '"--url"' in joined_source
    assert "trycloudflare.com" in joined_source
    assert ".[gpu]" in joined_source
    assert "threading.Thread" in joined_source
    assert "daemon=True" in joined_source
    assert "--preload" in joined_source


def test_sdxl_adapter_normalizes_legacy_peft_base_model_lora_keys_on_load(tmp_path: Path) -> None:
    from daedalus.inference.sdxl import normalize_lora_state_dict_for_diffusers

    k_down = "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k.lora.down.weight"
    k_up = "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k.lora.up.weight"
    legacy_state = {
        f"unet.base_model.model.{k_down}": "w_down",
        f"unet.base_model.model.{k_up}": "w_up",
    }
    normalized = normalize_lora_state_dict_for_diffusers(legacy_state)
    assert normalized == {
        f"unet.{k_down}": "w_down",
        f"unet.{k_up}": "w_up",
    }

    class _LegacyStateDictPipeline(_FakeSdxlPipeline):
        def lora_state_dict(
            self,
            pretrained_model_name_or_path: str,
            **kwargs: Any,
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            self.events.append(("lora_state_dict", pretrained_model_name_or_path, kwargs))
            return dict(legacy_state), {}

        def load_lora_weights(
            self,
            pretrained_model_name_or_path: Any,
            *,
            adapter_name: str,
            weight_name: str | None = None,
        ) -> None:
            self.events.append(("load", pretrained_model_name_or_path, adapter_name, weight_name))

    registry = _sample_registry(tmp_path)
    base = registry.base_models[0]
    poke = registry.style_adapters[0]
    pipe = _LegacyStateDictPipeline()
    adapter = SdxlCudaAdapter(
        base_model=base,
        worker_label="t4-legacy",
        pipeline_factory=lambda _c: pipe,
    )

    adapter.generate_slot(
        SlotGenerationRequest(
            slot=ResolvedSlot(
                slot_index=0,
                label="Pokemon",
                base_model=base,
                adapters=(ResolvedAdapter(adapter=poke, strength=0.8),),
            ),
            prompt="a flame-tailed fox",
            negative_prompt="",
            seed=42,
            steps=10,
            guidance_scale=7.5,
            resolution=768,
            capture_strip=False,
        )
    )
    load_events = [e for e in pipe.events if e[0] == "load"]
    assert len(load_events) == 1
    loaded_payload = load_events[0][1]
    assert isinstance(loaded_payload, dict)
    assert all("base_model.model." not in k for k in loaded_payload)
    assert f"unet.{k_down}" in loaded_payload


def test_sdxl_adapter_preload_and_worker_cli_preload_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _sample_registry(tmp_path)
    base = registry.base_models[0]
    factory_calls: list[SdxlAdapterConfig] = []
    fake_pipe = _FakeSdxlPipeline()

    def _factory(cfg: SdxlAdapterConfig) -> _FakeSdxlPipeline:
        factory_calls.append(cfg)
        return fake_pipe

    adapter = SdxlCudaAdapter(base_model=base, worker_label="t4-preload", pipeline_factory=_factory)
    assert adapter.is_loaded is False
    adapter.preload()
    assert adapter.is_loaded is True
    assert len(factory_calls) == 1
    # Calling preload again is a no-op
    adapter.preload()
    assert len(factory_calls) == 1

    captured: list[WorkerConfig] = []
    monkeypatch.setattr("daedalus.workers.launch_worker", captured.append)
    rc = cli_main(["worker", "--preload", "--port", "8124"])
    assert rc == 0
    assert len(captured) == 1
    assert captured[0].preload is True


def test_extract_http_error_detail_clamps_huge_worker_tracebacks() -> None:
    import httpx

    from daedalus.workers import MAX_HTTP_ERROR_DETAIL_CHARS, extract_http_error_detail

    huge_modules = ", ".join(f"'base_model.model.up_blocks.{i}.attn1.to_q'" for i in range(600))
    huge_detail = (
        f"Worker inference failed: Target modules {{{huge_modules}}} "
        "not found in the base model. Please check the target modules and try again."
    )
    assert len(huge_detail) > 20_000

    resp = httpx.Response(
        status_code=500,
        json={"detail": huge_detail},
        request=httpx.Request("POST", "https://worker.example/v1/generate"),
    )
    extracted = extract_http_error_detail(resp)
    assert len(extracted) <= MAX_HTTP_ERROR_DETAIL_CHARS
    assert extracted.startswith("Worker inference failed:")
    assert extracted.endswith("…")


def test_sdxl_cuda_adapter_injects_slot_trigger_word_idempotently(tmp_path: Path) -> None:
    captured_prompts: list[str] = []

    class _PromptCapturingPipe(_FakeSdxlPipeline):
        def __call__(self, **kwargs: Any) -> _FakeSdxlOutput:
            captured_prompts.append(str(kwargs["prompt"]))
            return super().__call__(**kwargs)

    registry = _sample_registry(tmp_path)
    base = registry.base_models[0]
    poke = registry.style_adapters[0]
    adapter = SdxlCudaAdapter(
        base_model=base,
        worker_label="t4-trigger",
        pipeline_factory=lambda _c: _PromptCapturingPipe(),
    )

    # Direct Worker call without pre-enrichment injects trigger word
    adapter.generate_slot(
        SlotGenerationRequest(
            slot=ResolvedSlot(
                slot_index=0,
                label="Pokemon",
                base_model=base,
                adapters=(ResolvedAdapter(adapter=poke, strength=0.8),),
            ),
            prompt="a crystal dragon soaring above clouds",
            negative_prompt="",
            seed=42,
            steps=10,
            guidance_scale=7.0,
            resolution=768,
            capture_strip=False,
        )
    )
    # Pre-enriched call from client does NOT double-inject
    adapter.generate_slot(
        SlotGenerationRequest(
            slot=ResolvedSlot(
                slot_index=0,
                label="Pokemon",
                base_model=base,
                adapters=(ResolvedAdapter(adapter=poke, strength=0.8),),
            ),
            prompt="pokemon style illustration, a crystal dragon soaring above clouds",
            negative_prompt="",
            seed=42,
            steps=10,
            guidance_scale=7.0,
            resolution=768,
            capture_strip=False,
        )
    )
    assert captured_prompts == [
        "pokemon style illustration, a crystal dragon soaring above clouds",
        "pokemon style illustration, a crystal dragon soaring above clouds",
    ]


def test_worker_app_shared_gpu_cache_multi_base_dispatch_and_score_oom_recovery(
    tmp_path: Path,
) -> None:
    """Worker app shares GpuBackendCache: evicts competing SDXL on /v1/generate,
    keeps SDXL resident on /v1/score by default, and evicts + retries once on CUDA OOM."""
    from daedalus.evaluation import ClipScoreRequest, ClipScoreResult, OpenClipScorer
    from daedalus.inference import SlotGenerationResult
    from daedalus.lora.centroid import build_style_centroid, save_centroid
    from daedalus.workers import GpuBackendCache, encode_image_base64_png

    ref_dir = tmp_path / "ref_poke"
    ref_dir.mkdir(parents=True)
    for idx in range(2):
        Image.new("RGB", (32, 32), (200 - idx * 20, 120, 80)).save(ref_dir / f"r{idx}.png")
    centroid = build_style_centroid(ref_dir, sample_count=2, mock=True, mock_dim=32)
    rel_centroid = Path("centroids") / "pokemon.json"
    save_centroid(centroid, tmp_path / rel_centroid)

    base_a = BaseModel(
        id="sdxl-base-a",
        name="SDXL Base A",
        source=ArtifactSource(kind="huggingface", location="org/sdxl-a"),
    )
    base_b = BaseModel(
        id="sdxl-base-b",
        name="SDXL Base B",
        source=ArtifactSource(kind="huggingface", location="org/sdxl-b"),
    )
    poke = StyleAdapter(
        id="pokemon-sdxl-lora",
        name="Pokemon Illustration Style",
        base_model_id="sdxl-base-a",
        trigger_word="pokemon style illustration",
        default_strength=0.8,
        centroid_path=rel_centroid.as_posix(),
        source=ArtifactSource(kind="local", location="checkpoints/pokemon.safetensors"),
    )
    registry = Registry(
        base_models=(base_a, base_b),
        style_adapters=(poke,),
        scratch_checkpoints=(),
    )

    events: list[str] = []

    class _TrackingSdxlAdapter(SdxlCudaAdapter):
        def __init__(self, *, base_model: BaseModel) -> None:
            super().__init__(base_model=base_model, worker_label=f"gpu-{base_model.id}")
            self._loaded = False

        @property
        def is_loaded(self) -> bool:
            return self._loaded

        def unload_pipeline(self) -> None:
            if self._loaded:
                self._loaded = False
                events.append(f"evict_sdxl:{self.config.base_model_id}")

        def generate_slot(self, request: SlotGenerationRequest) -> SlotGenerationResult:
            if not self._loaded:
                self._loaded = True
                events.append(f"load_sdxl:{self.config.base_model_id}")
            events.append(f"gen:{self.config.base_model_id}")
            return SlotGenerationResult(
                slot=request.slot,
                image=Image.new("RGB", (64, 64), (30, 60, 90)),
                worker_label=self.label,
            )

    class _OomAwareClipScorer(OpenClipScorer):
        def __init__(self) -> None:
            super().__init__()
            self._loaded = False
            self.fail_next_with_oom = False
            self.seen_has_centroid: list[bool] = []

        @property
        def is_loaded(self) -> bool:
            return self._loaded

        def unload(self) -> None:
            if self._loaded:
                self._loaded = False
                events.append("evict_clip")

        def score(self, request: ClipScoreRequest) -> ClipScoreResult:
            self._loaded = True
            self.seen_has_centroid.append(request.style_centroid is not None)
            if self.fail_next_with_oom:
                self.fail_next_with_oom = False
                events.append("score_oom")
                raise RuntimeError("CUDA out of memory while encoding CLIP image")
            events.append("score_ok")
            return ClipScoreResult(
                clip_text_score=0.31,
                clip_style_score=0.42 if request.style_centroid is not None else None,
                scorer_model="fake-openclip",
            )

    scorer_box: list[_OomAwareClipScorer] = []

    def _make_scorer() -> _OomAwareClipScorer:
        sc = _OomAwareClipScorer()
        scorer_box.append(sc)
        return sc

    cache = GpuBackendCache(
        adapter_factory=lambda bm: _TrackingSdxlAdapter(base_model=bm),
        scorer_factory=_make_scorer,
    )
    token = "tok-shared-gpu-cache"
    app = create_worker_app(
        registry=registry,
        token=token,
        gpu_cache=cache,
        base_dir=tmp_path,
        mock=False,
        worker_label="worker-gpu-shared",
    )
    client = TestClient(app)
    auth = {"Authorization": f"Bearer {token}"}

    # 1. Generate on Base A -> loads Base A; /health reports pipeline_loaded=True
    resp_a = client.post(
        "/v1/generate",
        json={**_valid_generate_payload(), "base_model_id": "sdxl-base-a"},
        headers=auth,
    )
    assert resp_a.status_code == 200
    assert client.get("/health", headers=auth).json()["pipeline_loaded"] is True

    # 2. Generate on Base B -> evicts Base A and loads Base B
    resp_b = client.post(
        "/v1/generate",
        json={**_valid_generate_payload(), "base_model_id": "sdxl-base-b"},
        headers=auth,
    )
    assert resp_b.status_code == 200
    assert cache.get_sdxl_adapter(base_a, evict=False).is_loaded is False
    assert cache.get_sdxl_adapter(base_b, evict=False).is_loaded is True

    # 3. /v1/score without OOM keeps SDXL Base B resident & resolves relative centroid via base_dir
    png_b64 = encode_image_base64_png(Image.new("RGB", (32, 32), (10, 20, 30)))
    score_payload = {
        "image_png_base64": png_b64,
        "prompt": "a flame-tailed fox",
        "style_adapter_id": "pokemon-sdxl-lora",
        "slot_label": "Pokemon",
    }
    score_ok = client.post("/v1/score", json=score_payload, headers=auth)
    assert score_ok.status_code == 200
    assert score_ok.json()["clip_style_score"] == pytest.approx(0.42)
    assert cache.get_sdxl_adapter(base_b, evict=False).is_loaded is True
    assert scorer_box[0].seen_has_centroid == [True]

    # 4. /v1/score hitting CUDA OOM evicts SDXL Base B and retries ONCE cleanly
    scorer_box[0].fail_next_with_oom = True
    score_retry = client.post("/v1/score", json=score_payload, headers=auth)
    assert score_retry.status_code == 200
    assert score_retry.json()["clip_text_score"] == pytest.approx(0.31)
    assert cache.get_sdxl_adapter(base_b, evict=False).is_loaded is False
    assert events == [
        "load_sdxl:sdxl-base-a",
        "gen:sdxl-base-a",
        "evict_sdxl:sdxl-base-a",
        "load_sdxl:sdxl-base-b",
        "gen:sdxl-base-b",
        "score_ok",
        "score_oom",
        "evict_sdxl:sdxl-base-b",
        "score_ok",
    ]


def test_worker_generate_roundtrip_preserves_apply_trigger_words_false(tmp_path: Path) -> None:
    """`/v1/generate` preserves `apply_trigger_words=False` so SdxlCudaAdapter skips injection."""
    import httpx

    from daedalus.inference import RemoteWorkerAdapter
    from daedalus.workers import WorkerEndpoint

    captured_prompts: list[str] = []
    wire_payloads: list[dict[str, Any]] = []

    class _PromptCapturingPipe(_FakeSdxlPipeline):
        def __call__(self, **kwargs: Any) -> _FakeSdxlOutput:
            captured_prompts.append(str(kwargs["prompt"]))
            return super().__call__(**kwargs)

    registry = _sample_registry(tmp_path)
    base = registry.base_models[0]
    poke = registry.style_adapters[0]
    sdxl_adapter = SdxlCudaAdapter(
        base_model=base,
        worker_label="t4-no-trigger",
        pipeline_factory=lambda _c: _PromptCapturingPipe(),
    )
    token = "tok-trigger-roundtrip"
    worker_app = create_worker_app(
        registry=registry,
        token=token,
        adapter=sdxl_adapter,
        mock=False,
        worker_label="t4-no-trigger",
    )
    worker_tc = TestClient(worker_app)

    # Non-boolean apply_trigger_words rejected at /v1/generate HTTP boundary
    bad_resp = worker_tc.post(
        "/v1/generate",
        json={**_valid_generate_payload(), "apply_trigger_words": "no"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert bad_resp.status_code == 400

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/generate":
            wire_payloads.append(json.loads(request.content.decode("utf-8")))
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

    slot_off = ResolvedSlot(
        slot_index=0,
        label="Pokemon · 0.8 (no trigger)",
        base_model=base,
        adapters=(ResolvedAdapter(adapter=poke, strength=0.8),),
        apply_trigger_words=False,
    )
    slot_on = ResolvedSlot(
        slot_index=1,
        label="Pokemon · 0.8",
        base_model=base,
        adapters=(ResolvedAdapter(adapter=poke, strength=0.8),),
        apply_trigger_words=True,
    )
    endpoint = WorkerEndpoint("w1", "http://worker.local", token, "T4 Trigger")

    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        remote = RemoteWorkerAdapter((endpoint,), timeout_seconds=30.0, client=http_client)
        remote.generate_slot(
            SlotGenerationRequest(
                slot=slot_off,
                prompt="a crystal dragon soaring above clouds",
                negative_prompt="",
                seed=42,
                steps=10,
                guidance_scale=7.0,
                resolution=768,
                capture_strip=False,
                apply_trigger_words=False,
            )
        )
        remote.generate_slot(
            SlotGenerationRequest(
                slot=slot_on,
                prompt="a crystal dragon soaring above clouds",
                negative_prompt="",
                seed=42,
                steps=10,
                guidance_scale=7.0,
                resolution=768,
                capture_strip=False,
                apply_trigger_words=True,
            )
        )

    assert [p["apply_trigger_words"] for p in wire_payloads] == [False, True]
    assert captured_prompts == [
        "a crystal dragon soaring above clouds",
        "pokemon style illustration, a crystal dragon soaring above clouds",
    ]


def test_worker_gpu_execution_lock_serializes_generate_and_score_oom_eviction(
    tmp_path: Path,
) -> None:
    """Concurrent /v1/score OOM waits for /v1/generate while /health stays live."""
    import threading

    from daedalus.evaluation.records import ClipScoreRequest, ClipScoreResult
    from daedalus.inference import SlotGenerationResult
    from daedalus.workers import GpuBackendCache, encode_image_base64_png

    registry = _sample_registry(tmp_path)
    events: list[str] = []
    gen_entered = threading.Event()
    allow_gen_finish = threading.Event()

    class _BlockingSdxlAdapter:
        def __init__(self, base_model: BaseModel) -> None:
            self.label = f"gpu-{base_model.id}"
            self.is_loaded = True

        def unload_pipeline(self) -> None:
            self.is_loaded = False
            events.append("evict_sdxl")

        def generate_slot(self, request: SlotGenerationRequest) -> SlotGenerationResult:
            events.append("gen_start")
            gen_entered.set()
            assert allow_gen_finish.wait(timeout=5.0), "generate_slot timed out waiting for release"
            assert self.is_loaded is True, "SDXL pipeline evicted while generate_slot was active"
            events.append("gen_end")
            return SlotGenerationResult(
                slot=request.slot,
                image=Image.new("RGB", (64, 64), (80, 120, 160)),
                worker_label=self.label,
            )

    class _OomOnceScorer:
        def __init__(self) -> None:
            self.is_loaded = False
            self.failed_once = False

        def unload(self) -> None:
            self.is_loaded = False

        def score(self, request: ClipScoreRequest) -> ClipScoreResult:
            self.is_loaded = True
            if not self.failed_once:
                self.failed_once = True
                events.append("score_oom")
                raise RuntimeError("CUDA out of memory while scoring")
            events.append("score_ok")
            return ClipScoreResult(
                clip_text_score=0.33,
                clip_style_score=None,
                scorer_model="fake-openclip",
            )

    cache = GpuBackendCache(
        adapter_factory=lambda bm: _BlockingSdxlAdapter(bm),  # type: ignore[arg-type,return-value]
        scorer_factory=lambda: _OomOnceScorer(),  # type: ignore[arg-type,return-value]
    )
    token = "tok-gpu-exec-lock"
    app = create_worker_app(
        registry=registry,
        token=token,
        gpu_cache=cache,
        mock=False,
        worker_label="worker-gpu-lock",
    )
    client = TestClient(app)
    auth = {"Authorization": f"Bearer {token}"}
    png_b64 = encode_image_base64_png(Image.new("RGB", (32, 32), (10, 20, 30)))

    gen_status: list[int] = []
    score_status: list[int] = []

    def _run_generate() -> None:
        resp = client.post("/v1/generate", json=_valid_generate_payload(), headers=auth)
        gen_status.append(resp.status_code)

    def _run_score() -> None:
        resp = client.post(
            "/v1/score",
            json={
                "image_png_base64": png_b64,
                "prompt": "a flame-tailed fox",
                "style_adapter_id": None,
                "slot_label": "SDXL Base",
            },
            headers=auth,
        )
        score_status.append(resp.status_code)

    t_gen = threading.Thread(target=_run_generate)
    t_gen.start()
    assert gen_entered.wait(timeout=5.0), "generate request did not start"

    # /health must remain non-blocking while execution_lock is held
    health_resp = client.get("/health", headers=auth)
    assert health_resp.status_code == 200
    assert health_resp.json()["pipeline_loaded"] is True

    t_score = threading.Thread(target=_run_score)
    t_score.start()
    # Give /v1/score a brief window to attempt acquiring execution_lock; it must wait.
    allow_gen_finish.wait(timeout=0.05)
    assert events == ["gen_start"]

    allow_gen_finish.set()
    t_gen.join(timeout=5.0)
    t_score.join(timeout=5.0)

    assert gen_status == [200]
    assert score_status == [200]
    assert events == ["gen_start", "gen_end", "score_oom", "evict_sdxl", "score_ok"]


def test_launch_worker_preload_skips_when_registry_has_no_base_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`launch_worker(..., preload=True)` skips preload if Registry has no Base Models."""
    import uvicorn

    from daedalus.workers import WorkerConfig, launch_worker

    empty_registry = tmp_path / "empty_registry.yaml"
    empty_registry.write_text(
        "base_models: []\nstyle_adapters: []\nscratch_checkpoints: []\n",
        encoding="utf-8",
    )

    preload_calls: list[str] = []
    captured_apps: list[Any] = []

    def _fail_if_preloaded(self: Any) -> None:
        preload_calls.append("called")

    monkeypatch.setattr(SdxlCudaAdapter, "preload", _fail_if_preloaded)
    monkeypatch.setattr(
        uvicorn,
        "run",
        lambda app, **_kwargs: captured_apps.append(app),
    )

    launch_worker(
        WorkerConfig(
            registry_path=empty_registry,
            token="tok-empty-preload",
            mock=False,
            preload=True,
        )
    )

    captured = capsys.readouterr()
    assert preload_calls == []
    assert "Skipping --preload" in captured.out
    assert len(captured_apps) == 1
    assert captured_apps[0].state.primary_base is None
