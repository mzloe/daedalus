"""Seam tests for the FastAPI Studio UI API, asset boundary safety, and pure presenters."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient
from PIL import Image

from daedalus.runs import (
    RunAdapterRef,
    RunBenchmarkRow,
    RunBenchmarkSlotSummary,
    RunBenchmarkSummary,
    RunBlindState,
    RunManifest,
    RunParameters,
    RunSlotConfig,
    RunSlotOutput,
    save_run,
)
from daedalus.ui import (
    StudioConfig,
    create_studio_app,
    normalize_kind_filter,
    normalize_origin_filter,
    resolve_worker_status,
)


def _write_test_registry(tmp_path: Path) -> Path:
    reg_path = tmp_path / "registry.yaml"
    reg_path.write_text(
        """
base_models:
  - id: sdxl-base-1.0
    name: Stable Diffusion XL 1.0 Base
    architecture: sdxl
    default_resolution: 1024
    source:
      kind: huggingface
      location: stabilityai/stable-diffusion-xl-base-1.0

style_adapters:
  - id: pokemon-sdxl-lora
    name: Pokemon Illustration Style
    base_model_id: sdxl-base-1.0
    default_strength: 0.8
    source:
      kind: local
      location: checkpoints/pokemon.safetensors
  - id: lol-splash-sdxl-lora
    name: League Champion Splash Style
    base_model_id: sdxl-base-1.0
    default_strength: 0.8
    source:
      kind: local
      location: checkpoints/lol.safetensors

scratch_checkpoints:
  - id: ddpm-fashion-e15
    name: Fashion-MNIST Cosine (Epoch 15)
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
    return reg_path


def _seed_ui_test_runs(runs_dir: Path, showcase_dir: Path) -> None:
    save_run(
        RunManifest(
            run_id="20261203_120000_comparison_fox",
            kind="comparison",
            title="Flame Fox Showcase",
            created_at="2026-12-03T12:00:00Z",
            parameters=RunParameters(
                prompt="a flame-tailed fox at twilight",
                negative_prompt="blurry",
                seed=2026,
                steps=25,
                guidance_scale=7.5,
                resolution=768,
                capture_strip=True,
                execution_mode="mock",
            ),
            slots=(
                RunSlotOutput(
                    slot=RunSlotConfig(
                        slot_index=0,
                        label="SDXL Base",
                        base_model_id="sdxl-base-1.0",
                    ),
                    image_relpath="slots/slot_00.png",
                    strip_relpath="strips/slot_00_strip.png",
                    elapsed_seconds=11.2,
                ),
                RunSlotOutput(
                    slot=RunSlotConfig(
                        slot_index=1,
                        label="Pokemon 0.8",
                        base_model_id="sdxl-base-1.0",
                        adapters=(RunAdapterRef(adapter_id="pokemon-sdxl-lora", strength=0.8),),
                    ),
                    image_relpath="slots/slot_01.png",
                    elapsed_seconds=12.4,
                ),
            ),
            blind_state=RunBlindState(
                enabled=True,
                display_order=(1, 0),
                anonymous_labels=("Model A", "Model B"),
                winner_anonymous_label="Model A",
                winner_slot_index=1,
                revealed=True,
            ),
        ),
        runs_dir=showcase_dir,
        origin="showcase",
        slot_images={
            0: Image.new("RGB", (32, 32), (30, 80, 140)),
            1: Image.new("RGB", (32, 32), (210, 90, 50)),
        },
        slot_strips={0: Image.new("RGB", (128, 32), (80, 120, 180))},
    )

    save_run(
        RunManifest(
            run_id="20261204_150000_benchmark_styles",
            kind="benchmark",
            title="CLIP Style Tradeoff",
            created_at="2026-12-04T15:00:00Z",
            parameters=RunParameters(
                prompt="Suite: style-tradeoff",
                seed=42,
                steps=20,
                guidance_scale=7.5,
                resolution=1024,
                execution_mode="mock",
            ),
            slots=(
                RunSlotOutput(
                    slot=RunSlotConfig(
                        slot_index=0,
                        label="SDXL Base",
                        base_model_id="sdxl-base-1.0",
                    ),
                    image_relpath="slots/slot_00.png",
                ),
            ),
            benchmark=RunBenchmarkSummary(
                suite_name="style-tradeoff",
                rows=(
                    RunBenchmarkRow(
                        prompt_id="p1",
                        prompt="storm knight",
                        slot_label="SDXL Base",
                        clip_text_score=0.321,
                        clip_style_score=0.145,
                        image_relpath="slots/slot_00.png",
                    ),
                ),
                slot_summaries=(
                    RunBenchmarkSlotSummary(
                        slot_label="SDXL Base",
                        mean_clip_text=0.321,
                        std_clip_text=0.0,
                        sample_count=1,
                        mean_clip_style=0.145,
                        std_clip_style=0.0,
                    ),
                ),
            ),
        ),
        runs_dir=runs_dir,
        origin="local",
        slot_images={0: Image.new("RGB", (32, 32), (40, 40, 60))},
    )


def _make_client(
    tmp_path: Path,
    *,
    mode: str = "local",
    extension_routers: dict[str, APIRouter] | None = None,
) -> TestClient:
    registry_path = _write_test_registry(tmp_path)
    runs_dir = tmp_path / "runs"
    showcase_dir = runs_dir / "showcase"
    _seed_ui_test_runs(runs_dir, showcase_dir)
    config = StudioConfig(
        mode=mode,  # type: ignore[arg-type]
        registry_path=registry_path,
        runs_dir=runs_dir,
        showcase_dir=showcase_dir,
    )
    app = create_studio_app(
        config,
        extension_routers=extension_routers,  # type: ignore[arg-type]
    )
    return TestClient(app)


def test_studio_serves_index_static_assets_and_health(tmp_path: Path) -> None:
    client = _make_client(tmp_path, mode="mock")

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "Daedalus Studio" in index_resp.text
    assert 'id="composer-prompt"' in index_resp.text
    assert 'id="sidebar-recent-runs"' in index_resp.text
    assert "gradio" not in index_resp.text.lower()

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert "/static/css/tokens.css" in css_resp.text

    tokens_resp = client.get("/static/css/tokens.css")
    assert tokens_resp.status_code == 200
    assert "--bg-obsidian" in tokens_resp.text

    js_resp = client.get("/static/js/app.js")
    assert js_resp.status_code == 200
    assert "fetchBootstrap" in js_resp.text

    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["title"] == "Daedalus Studio"
    assert health["mode"] == "mock"
    assert health["runs_count"] == 2
    assert health["worker_status"]["kind"] == "mock"


def test_studio_bootstrap_and_runs_listing_filters(tmp_path: Path) -> None:
    client = _make_client(tmp_path, mode="local")

    boot_resp = client.get("/api/bootstrap")
    assert boot_resp.status_code == 200
    boot = boot_resp.json()
    assert boot["mode"] == "local"
    assert len(boot["registry"]["base_models"]) == 1
    assert len(boot["registry"]["style_adapters"]) == 2
    assert len(boot["registry"]["scratch_checkpoints"]) == 1
    assert [s["label"] for s in boot["default_slots"]] == [
        "SDXL Base",
        "Pokemon · 0.8",
        "LoL Splash · 0.8",
    ]
    assert boot["counts"]["total_runs"] == 2
    assert boot["counts"]["local_runs"] == 1
    assert boot["counts"]["showcase_runs"] == 1

    # Default newest-first order
    all_runs = client.get("/api/runs").json()
    assert all_runs["total_count"] == 2
    assert all_runs["filtered_count"] == 2
    assert [r["run_id"] for r in all_runs["runs"]] == [
        "20261204_150000_benchmark_styles",
        "20261203_120000_comparison_fox",
    ]

    # Filter by origin=showcase
    showcase_only = client.get("/api/runs", params={"origin": "showcase"}).json()
    assert [r["run_id"] for r in showcase_only["runs"]] == ["20261203_120000_comparison_fox"]

    # Filter by kind=benchmark
    bench_only = client.get("/api/runs", params={"kind": "benchmark"}).json()
    assert [r["run_id"] for r in bench_only["runs"]] == ["20261204_150000_benchmark_styles"]

    # Filter by search substring
    search_fox = client.get("/api/runs", params={"search": "TWILIGHT"}).json()
    assert [r["run_id"] for r in search_fox["runs"]] == ["20261203_120000_comparison_fox"]

    # Boundary rejects invalid filter query values
    bad_origin = client.get("/api/runs", params={"origin": "remote-evil"})
    assert bad_origin.status_code == 400
    bad_kind = client.get("/api/runs", params={"kind": "invalid"})
    assert bad_kind.status_code == 400


def test_studio_run_detail_asset_serving_and_traversal_rejection(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Write a secret sentinel outside the runs directory
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("do-not-expose", encoding="utf-8")

    detail_resp = client.get("/api/runs/20261203_120000_comparison_fox")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["title"] == "Flame Fox Showcase"
    assert detail["origin"] == "showcase"
    assert detail["has_strips"] is True
    assert detail["blind_state"]["revealed"] is True
    assert detail["reloaded_params"]["seed"] == 2026
    assert len(detail["slots"]) == 2
    assert detail["slots"][0]["image_url"].startswith(
        "/api/runs/20261203_120000_comparison_fox/assets/slots/slot_00.png"
    )

    # Serve verified PNG image & denoising strip
    img_resp = client.get(detail["slots"][0]["image_url"])
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"].startswith("image/png")
    assert len(img_resp.content) > 20

    strip_resp = client.get(detail["strips"][0]["strip_url"])
    assert strip_resp.status_code == 200
    assert strip_resp.headers["content-type"].startswith("image/png")

    # Benchmark detail includes tables and CSV URL
    bench_resp = client.get("/api/runs/20261204_150000_benchmark_styles")
    assert bench_resp.status_code == 200
    bench = bench_resp.json()
    assert bench["has_benchmark"] is True
    assert bench["benchmark"]["slot_summaries"][0]["mean_clip_text"] == pytest.approx(0.321)
    csv_resp = client.get(bench["benchmark"]["table_csv_url"])
    assert csv_resp.status_code == 200
    assert "clip_text_score" in csv_resp.text

    # Reject path traversal attempts cleanly (never serve secret.txt)
    for evil_url in (
        "/api/runs/20261203_120000_comparison_fox/assets/..%2f..%2f..%2fsecret.txt",
        "/api/runs/20261203_120000_comparison_fox/assets/slots/../../secret.txt",
        "/api/runs/20261203_120000_comparison_fox/assets/..\\..\\secret.txt",
    ):
        resp = client.get(evil_url)
        assert resp.status_code in {400, 404}
        assert "do-not-expose" not in resp.text

    assert client.get("/api/runs/nonexistent_run").status_code == 404
    assert client.get("/api/runs/..bad_id").status_code == 400


def test_studio_mounts_extension_routers_and_pure_helpers(tmp_path: Path) -> None:
    dummy_router = APIRouter()

    @dummy_router.get("/ping")
    def ping() -> dict[str, str]:
        return {"slot": "compare", "status": "ok"}

    client = _make_client(tmp_path, extension_routers={"compare": dummy_router})
    resp = client.get("/api/compare/ping")
    assert resp.status_code == 200
    assert resp.json() == {"slot": "compare", "status": "ok"}

    assert resolve_worker_status("remote").kind == "connected"
    assert resolve_worker_status("gpu").kind == "local_gpu"
    assert normalize_origin_filter("") == "all"
    assert normalize_kind_filter("DDPM") == "ddpm"
    with pytest.raises(ValueError, match="Invalid origin filter"):
        normalize_origin_filter("unknown")
    with pytest.raises(ValueError, match="Invalid kind filter"):
        normalize_kind_filter("unknown")


def test_build_default_slots_reuses_planner_format_slot_label(tmp_path: Path) -> None:
    from daedalus.inference import ResolvedAdapter, format_slot_label
    from daedalus.registry import load_registry
    from daedalus.ui.presenter import build_default_slots

    registry = load_registry(_write_test_registry(tmp_path))
    defaults = build_default_slots(registry)
    base = registry.base_models[0]

    assert defaults[0].label == format_slot_label(base, ())
    for slot, adapter in zip(defaults[1:], registry.style_adapters[:2], strict=True):
        expected = format_slot_label(
            base,
            (ResolvedAdapter(adapter=adapter, strength=adapter.default_strength),),
        )
        assert slot.label == expected
