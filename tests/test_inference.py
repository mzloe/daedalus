"""Seam #3 tests for N-way Comparison planning, Blind Mode, MockAdapter, streaming, and API."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from daedalus.inference import (
    AdapterWeight,
    ComparisonRequest,
    ComparisonValidationError,
    MockAdapter,
    SlotGenerationRequest,
    SlotGenerationResult,
    SlotSpec,
    parse_comparison_request,
    parse_slot_spec,
    persist_blind_decision,
    plan_comparison,
    record_blind_vote,
    resolve_slot_spec,
    reveal_blind_assignment,
    run_comparison,
    run_comparison_stream,
    save_comparison_outcome,
    validate_generation_parameters,
)
from daedalus.registry import ArtifactSource, BaseModel, Registry, StyleAdapter
from daedalus.runs import RunBlindState, load_run, load_run_image, resolve_run_asset
from daedalus.ui import StudioConfig, create_studio_app


def _sample_registry() -> Registry:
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
            ),
            BaseModel(
                id="sd15-base",
                name="Stable Diffusion 1.5",
                architecture="sd15",
                default_resolution=512,
                source=ArtifactSource(kind="huggingface", location="runwayml/sd-1-5"),
            ),
        ),
        style_adapters=(
            StyleAdapter(
                id="pokemon-sdxl-lora",
                name="Pokemon Illustration Style",
                base_model_id="sdxl-base-1.0",
                trigger_word="pokemon style illustration",
                default_strength=0.8,
                source=ArtifactSource(kind="local", location="checkpoints/pokemon.safetensors"),
            ),
            StyleAdapter(
                id="lol-splash-sdxl-lora",
                name="League Champion Splash Style",
                base_model_id="sdxl-base-1.0",
                trigger_word="league champion splash art",
                default_strength=0.8,
                source=ArtifactSource(kind="local", location="checkpoints/lol.safetensors"),
            ),
            StyleAdapter(
                id="anime-sdxl-lora",
                name="Anime Cel Style",
                base_model_id="sdxl-base-1.0",
                trigger_word="anime cel shading",
                default_strength=0.75,
                source=ArtifactSource(kind="local", location="checkpoints/anime.safetensors"),
            ),
            StyleAdapter(
                id="retro-sd15-lora",
                name="Retro SD15 Style",
                base_model_id="sd15-base",
                default_strength=0.7,
                source=ArtifactSource(kind="local", location="checkpoints/retro.safetensors"),
            ),
        ),
        scratch_checkpoints=(),
    )


def test_plan_comparison_validates_n_slots_blends_and_shared_parameters() -> None:
    registry = _sample_registry()
    req = ComparisonRequest(
        prompt="  a flame-tailed fox crouching on a mossy cliff  ",
        negative_prompt="  blurry, watermark  ",
        seed=2026,
        steps=30,
        guidance_scale=7.5,
        resolution=1024,
        capture_strip=True,
        slots=(
            SlotSpec(base_model_id="sdxl-base-1.0"),
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(AdapterWeight(adapter_id="pokemon-sdxl-lora", strength=0.8),),
            ),
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(
                    AdapterWeight(adapter_id="pokemon-sdxl-lora", strength=0.6),
                    AdapterWeight(adapter_id="lol-splash-sdxl-lora", strength=0.5),
                ),
            ),
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(AdapterWeight(adapter_id="anime-sdxl-lora", strength=0.0),),
                label="Anime Zero Check",
            ),
        ),
    )

    plan = plan_comparison(req, registry)

    assert plan.prompt == "a flame-tailed fox crouching on a mossy cliff"
    assert plan.negative_prompt == "blurry, watermark"
    assert plan.seed == 2026
    assert plan.steps == 30
    assert plan.guidance_scale == 7.5
    assert plan.resolution == 1024
    assert plan.capture_strip is True
    assert len(plan.slots) == 4
    assert [s.slot_index for s in plan.slots] == [0, 1, 2, 3]
    assert plan.slots[0].label == "SDXL Base"
    assert plan.slots[0].adapters == ()
    assert plan.slots[1].label == "Pokemon · 0.8"
    assert len(plan.slots[2].adapters) == 2
    assert plan.slots[2].label == "Pokemon · 0.6 + LoL Splash · 0.5"
    assert plan.slots[3].label == "Anime Zero Check"
    assert plan.blind.enabled is False
    assert plan.blind.revealed is True
    assert plan.blind.display_order == (0, 1, 2, 3)


@pytest.mark.parametrize(
    ("request_overrides", "expected_fragment"),
    [
        ({"prompt": "   "}, "prompt"),
        (
            {"slots": ()},
            "at least 1",
        ),
        (
            {"slots": (SlotSpec(base_model_id="sdxl-base-1.0"),), "blind_mode": True},
            "at least 2",
        ),
        (
            {
                "slots": (
                    SlotSpec(base_model_id="missing-base"),
                    SlotSpec(base_model_id="sdxl-base-1.0"),
                )
            },
            "Unknown Base Model",
        ),
        (
            {
                "slots": (
                    SlotSpec(base_model_id="sdxl-base-1.0"),
                    SlotSpec(
                        base_model_id="sdxl-base-1.0",
                        adapters=(AdapterWeight("nonexistent-lora", 0.5),),
                    ),
                )
            },
            "Unknown Style Adapter",
        ),
        (
            {
                "slots": (
                    SlotSpec(base_model_id="sdxl-base-1.0"),
                    SlotSpec(
                        base_model_id="sdxl-base-1.0",
                        adapters=(AdapterWeight("retro-sd15-lora", 0.7),),
                    ),
                )
            },
            "belongs to Base Model 'sd15-base'",
        ),
        (
            {
                "slots": (
                    SlotSpec(base_model_id="sdxl-base-1.0"),
                    SlotSpec(
                        base_model_id="sdxl-base-1.0",
                        adapters=(AdapterWeight("pokemon-sdxl-lora", 1.25),),
                    ),
                )
            },
            "[0.0, 1.0]",
        ),
        (
            {
                "slots": (
                    SlotSpec(base_model_id="sdxl-base-1.0"),
                    SlotSpec(
                        base_model_id="sdxl-base-1.0",
                        adapters=(AdapterWeight("pokemon-sdxl-lora", -0.1),),
                    ),
                )
            },
            "[0.0, 1.0]",
        ),
        (
            {
                "slots": (
                    SlotSpec(base_model_id="sdxl-base-1.0"),
                    SlotSpec(
                        base_model_id="sdxl-base-1.0",
                        adapters=(
                            AdapterWeight("pokemon-sdxl-lora", 0.5),
                            AdapterWeight("pokemon-sdxl-lora", 0.8),
                        ),
                    ),
                )
            },
            "duplicate",
        ),
        (
            {
                "slots": (
                    SlotSpec(base_model_id="sdxl-base-1.0"),
                    SlotSpec(
                        base_model_id="sdxl-base-1.0",
                        adapters=(
                            AdapterWeight("pokemon-sdxl-lora", 0.5),
                            AdapterWeight("lol-splash-sdxl-lora", 0.5),
                            AdapterWeight("anime-sdxl-lora", 0.5),
                        ),
                    ),
                )
            },
            "at most 2",
        ),
        ({"resolution": 512}, "768 or 1024"),
        ({"seed": -5}, "seed"),
        ({"steps": 0}, "steps"),
        ({"guidance_scale": -1.0}, "guidance_scale"),
    ],
)
def test_plan_comparison_rejects_invalid_inputs(
    request_overrides: dict[str, object],
    expected_fragment: str,
) -> None:
    registry = _sample_registry()
    base_kwargs: dict[str, object] = {
        "prompt": "a lantern-lit forge",
        "slots": (
            SlotSpec(base_model_id="sdxl-base-1.0"),
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(AdapterWeight("pokemon-sdxl-lora", 0.8),),
            ),
        ),
        "seed": 42,
        "steps": 25,
        "guidance_scale": 7.5,
        "resolution": 768,
    }
    base_kwargs.update(request_overrides)
    req = ComparisonRequest(**base_kwargs)  # type: ignore[arg-type]

    with pytest.raises(ComparisonValidationError) as exc_info:
        plan_comparison(req, registry)

    assert expected_fragment.lower() in str(exc_info.value).lower()


def test_blind_mode_deterministic_shuffle_vote_tie_reveal_and_run_state_roundtrip() -> None:
    registry = _sample_registry()
    req = ComparisonRequest(
        prompt="armored storm knight in rain",
        blind_mode=True,
        blind_seed=1337,
        slots=(
            SlotSpec(base_model_id="sdxl-base-1.0"),
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(AdapterWeight("pokemon-sdxl-lora", 0.8),),
            ),
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(AdapterWeight("lol-splash-sdxl-lora", 0.8),),
            ),
        ),
    )

    plan_a = plan_comparison(req, registry)
    plan_b = plan_comparison(req, registry)

    assert isinstance(plan_a.blind, RunBlindState)
    assert plan_a.blind == plan_b.blind
    assert plan_a.blind.enabled is True
    assert plan_a.blind.revealed is False
    assert plan_a.blind.anonymous_labels == ("Model A", "Model B", "Model C")
    assert sorted(plan_a.blind.display_order) == [0, 1, 2]
    assert plan_a.blind.winner_anonymous_label is None
    assert plan_a.blind.winner_slot_index is None

    # Vote by anonymous label stays masked until Reveal
    voted = record_blind_vote(plan_a.blind, anonymous_label="Model B")
    assert isinstance(voted, RunBlindState)
    assert voted.revealed is False
    assert voted.winner_anonymous_label == "Model B"
    assert voted.winner_slot_index == plan_a.blind.display_order[1]

    # Marking Tie clears winner
    tied = record_blind_vote(voted, tie=True)
    assert isinstance(tied, RunBlindState)
    assert tied.winner_anonymous_label is None
    assert tied.winner_slot_index is None
    assert tied.tie is True
    assert tied.revealed is False

    # Re-vote and Reveal directly on RunBlindState
    voted_again = record_blind_vote(tied, anonymous_label="Model A")
    revealed = reveal_blind_assignment(voted_again)
    assert isinstance(revealed, RunBlindState)
    assert revealed.revealed is True
    assert revealed.tie is False
    assert revealed.winner_anonymous_label == "Model A"
    assert revealed.winner_slot_index == plan_a.blind.display_order[0]

    # Reject unknown anonymous label
    with pytest.raises(ComparisonValidationError, match="Model Z"):
        record_blind_vote(plan_a.blind, anonymous_label="Model Z")


def test_run_comparison_stream_propagates_shared_params_and_yields_sequentially() -> None:
    registry = _sample_registry()
    req = ComparisonRequest(
        prompt="floating botanical glasshouse at dawn",
        negative_prompt="blurry",
        seed=9001,
        steps=20,
        guidance_scale=6.5,
        resolution=768,
        capture_strip=True,
        slots=(
            SlotSpec(base_model_id="sdxl-base-1.0"),
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(AdapterWeight("pokemon-sdxl-lora", 0.8),),
            ),
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(
                    AdapterWeight("pokemon-sdxl-lora", 0.5),
                    AdapterWeight("lol-splash-sdxl-lora", 0.6),
                ),
            ),
        ),
    )
    plan = plan_comparison(req, registry)

    seen_requests: list[SlotGenerationRequest] = []

    def fake_generator(slot_req: SlotGenerationRequest) -> SlotGenerationResult:
        seen_requests.append(slot_req)
        color = (slot_req.slot.slot_index * 50, 80, 140)
        return SlotGenerationResult(
            slot=slot_req.slot,
            image=Image.new("RGB", (64, 64), color),
            strip_image=Image.new("RGB", (320, 64), color) if slot_req.capture_strip else None,
            elapsed_seconds=0.1 * (slot_req.slot.slot_index + 1),
            worker_label="fake-worker",
        )

    stream = run_comparison_stream(plan, fake_generator)
    # Streaming must be lazy: nothing executed before advancing the iterator.
    assert len(seen_requests) == 0

    first = next(stream)
    assert first.slot.slot_index == 0
    assert len(seen_requests) == 1

    rest = list(stream)
    assert [r.slot.slot_index for r in rest] == [1, 2]
    assert len(seen_requests) == 3

    assert seen_requests[0].prompt == "floating botanical glasshouse at dawn"
    assert (
        seen_requests[1].prompt
        == "pokemon style illustration, floating botanical glasshouse at dawn"
    )
    assert (
        seen_requests[2].prompt
        == "league champion splash art, pokemon style illustration, "
        "floating botanical glasshouse at dawn"
    )
    for slot_req in seen_requests:
        assert slot_req.negative_prompt == "blurry"
        assert slot_req.seed == 9001
        assert slot_req.steps == 20
        assert slot_req.guidance_scale == 6.5
        assert slot_req.resolution == 768
        assert slot_req.capture_strip is True


def test_mock_adapter_determinism_visual_distinction_and_denoising_strip() -> None:
    registry = _sample_registry()
    req = ComparisonRequest(
        prompt="a flame-tailed fox crouching on a mossy cliff at twilight",
        seed=2026,
        steps=25,
        guidance_scale=7.5,
        resolution=768,
        capture_strip=True,
        slots=(
            SlotSpec(base_model_id="sdxl-base-1.0"),
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(AdapterWeight("pokemon-sdxl-lora", 0.8),),
            ),
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(
                    AdapterWeight("pokemon-sdxl-lora", 0.6),
                    AdapterWeight("lol-splash-sdxl-lora", 0.5),
                ),
            ),
        ),
    )
    plan = plan_comparison(req, registry)
    adapter = MockAdapter()

    outcome_1 = run_comparison(plan, adapter, execution_mode="mock")
    outcome_2 = run_comparison(plan, adapter, execution_mode="mock")

    assert len(outcome_1.results) == 3
    for r1, r2 in zip(outcome_1.results, outcome_2.results, strict=True):
        assert r1.image.size == (768, 768)
        assert r1.image.mode == "RGB"
        assert np.array_equal(np.asarray(r1.image), np.asarray(r2.image))
        assert r1.strip_image is not None and r2.strip_image is not None
        assert r1.strip_image.width > r1.strip_image.height * 3
        assert np.array_equal(np.asarray(r1.strip_image), np.asarray(r2.strip_image))

    # Different Slots (Base vs Pokemon vs Blend) must look visually distinct
    arr_base = np.asarray(outcome_1.results[0].image, dtype=np.float32)
    arr_poke = np.asarray(outcome_1.results[1].image, dtype=np.float32)
    arr_blend = np.asarray(outcome_1.results[2].image, dtype=np.float32)
    assert float(np.mean(np.abs(arr_base - arr_poke))) > 12.0
    assert float(np.mean(np.abs(arr_poke - arr_blend))) > 8.0
    assert float(np.mean(np.abs(arr_base - arr_blend))) > 10.0

    # Denoising strip should progressively move closer to final image (t=1000 -> t=0)
    strip = outcome_1.results[1].strip_image
    assert strip is not None
    frame_w = strip.width // 5
    frame_0 = np.asarray(strip.crop((0, 0, frame_w, strip.height)), dtype=np.float32)
    frame_last = np.asarray(
        strip.crop((4 * frame_w, 0, 5 * frame_w, strip.height)), dtype=np.float32
    )
    resized_final = np.asarray(
        outcome_1.results[1].image.resize((frame_w, strip.height)), dtype=np.float32
    )
    err_start = float(np.mean(np.abs(frame_0 - resized_final)))
    err_end = float(np.mean(np.abs(frame_last - resized_final)))
    assert err_start > err_end * 2.0


def test_save_comparison_outcome_and_persist_blind_decision_roundtrip(tmp_path: Path) -> None:
    registry = _sample_registry()
    req = ComparisonRequest(
        prompt="obsidian lantern forge overlooking volcanic coast",
        seed=777,
        steps=20,
        guidance_scale=7.0,
        resolution=768,
        capture_strip=True,
        blind_mode=True,
        blind_seed=42,
        slots=(
            SlotSpec(base_model_id="sdxl-base-1.0"),
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(AdapterWeight("lol-splash-sdxl-lora", 0.85),),
            ),
        ),
    )
    plan = plan_comparison(req, registry)
    outcome = run_comparison(plan, MockAdapter(), execution_mode="mock")

    saved = save_comparison_outcome(outcome, runs_dir=tmp_path)
    assert (saved.root_dir / "manifest.json").is_file()
    assert saved.manifest.kind == "comparison"
    assert saved.manifest.blind_state is not None
    assert saved.manifest.blind_state.enabled is True
    assert saved.manifest.blind_state.revealed is False
    assert len(saved.manifest.slots) == 2

    # Verify saved PNGs & strips load cleanly
    for slot_out in saved.manifest.slots:
        img = load_run_image(saved, slot_out.image_relpath)
        assert img.size == (768, 768)
        assert slot_out.strip_relpath is not None
        assert resolve_run_asset(saved, slot_out.strip_relpath).is_file()

    # Vote while staying masked
    voted = persist_blind_decision(saved, winner_anonymous_label="Model A")
    reloaded_voted = load_run(saved.root_dir)
    assert reloaded_voted.manifest.blind_state is not None
    assert reloaded_voted.manifest.blind_state.revealed is False
    assert reloaded_voted.manifest.blind_state.winner_anonymous_label == "Model A"
    assert reloaded_voted.manifest.blind_state.winner_slot_index == plan.blind.display_order[0]

    # Reveal and persist
    revealed = persist_blind_decision(voted, reveal=True)
    assert revealed.manifest.blind_state is not None
    reloaded_revealed = load_run(saved.root_dir)
    assert reloaded_revealed.manifest.blind_state is not None
    assert reloaded_revealed.manifest.blind_state.revealed is True
    assert reloaded_revealed.manifest.blind_state.winner_anonymous_label == "Model A"
    assert reloaded_revealed.manifest.blind_state.display_order == plan.blind.display_order


def _make_studio_client(tmp_path: Path, *, mode: str = "mock") -> tuple[TestClient, Path]:
    runs_dir = tmp_path / "runs"
    showcase_dir = runs_dir / "showcase"
    runs_dir.mkdir(parents=True, exist_ok=True)
    showcase_dir.mkdir(parents=True, exist_ok=True)
    config = StudioConfig(
        mode=mode,  # type: ignore[arg-type]
        registry_path=tmp_path / "unused_registry.yaml",
        runs_dir=runs_dir,
        showcase_dir=showcase_dir,
    )
    app = create_studio_app(config, registry=_sample_registry())
    return TestClient(app), runs_dir


def test_api_compare_plan_stream_run_blind_reveal_and_local_cpu_notice(tmp_path: Path) -> None:
    # 1. Mock mode: plan + NDJSON stream + persistence + Blind Mode vote/reveal
    client, runs_dir = _make_studio_client(tmp_path, mode="mock")

    payload = {
        "prompt": "a flame-tailed fox on a cliff at twilight",
        "negative_prompt": "blurry, watermark",
        "seed": 2026,
        "steps": 25,
        "guidance_scale": 7.5,
        "resolution": 768,
        "capture_strip": True,
        "blind_mode": True,
        "blind_seed": 99,
        "slots": [
            {"base_model_id": "sdxl-base-1.0", "adapters": []},
            {
                "base_model_id": "sdxl-base-1.0",
                "adapters": [{"adapter_id": "pokemon-sdxl-lora", "strength": 0.8}],
            },
            {
                "base_model_id": "sdxl-base-1.0",
                "adapters": [
                    {"adapter_id": "pokemon-sdxl-lora", "strength": 0.5},
                    {"adapter_id": "lol-splash-sdxl-lora", "strength": 0.6},
                ],
            },
        ],
    }

    plan_resp = client.post("/api/compare/plan", json=payload)
    assert plan_resp.status_code == 200
    plan_json = plan_resp.json()
    assert plan_json["execution_available"] is True
    assert len(plan_json["slots"]) == 3
    assert plan_json["blind_state"]["enabled"] is True
    assert plan_json["blind_state"]["revealed"] is False

    # Run streaming NDJSON comparison
    run_resp = client.post("/api/compare/run", json=payload)
    assert run_resp.status_code == 200
    assert "application/x-ndjson" in run_resp.headers["content-type"]

    events = [json.loads(line) for line in run_resp.text.splitlines() if line.strip()]
    event_types = [e["event"] for e in events]
    assert event_types == [
        "plan",
        "slot_started",
        "slot_completed",
        "slot_started",
        "slot_completed",
        "slot_started",
        "slot_completed",
        "run_saved",
    ]
    completed_events = [e for e in events if e["event"] == "slot_completed"]
    assert [e["slot_index"] for e in completed_events] == [0, 1, 2]
    for ev in completed_events:
        assert ev["image_data_url"].startswith("data:image/png;base64,")
        assert ev["strip_data_url"].startswith("data:image/png;base64,")

    saved_event = events[-1]
    run_id = saved_event["run_id"]
    assert saved_event["run"]["has_strips"] is True
    assert saved_event["run"]["blind_state"]["revealed"] is False

    # Verify Run is persisted on disk and immediately listed in /api/runs
    runs_list = client.get("/api/runs").json()
    assert any(r["run_id"] == run_id for r in runs_list["runs"])
    assert (runs_dir / run_id / "manifest.json").is_file()

    # Record Blind Mode vote (stays unrevealed)
    vote_resp = client.post(
        f"/api/compare/{run_id}/blind",
        json={"winner_anonymous_label": "Model A"},
    )
    assert vote_resp.status_code == 200
    vote_data = vote_resp.json()
    assert vote_data["blind_state"]["revealed"] is False
    assert vote_data["blind_state"]["winner_anonymous_label"] == "Model A"

    # Reveal and confirm disk manifest reflects reveal + winner
    reveal_resp = client.post(
        f"/api/compare/{run_id}/blind",
        json={"reveal": True},
    )
    assert reveal_resp.status_code == 200
    reveal_data = reveal_resp.json()
    assert reveal_data["blind_state"]["revealed"] is True
    assert reveal_data["blind_state"]["winner_anonymous_label"] == "Model A"

    on_disk = json.loads((runs_dir / run_id / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["blind_state"]["revealed"] is True
    assert on_disk["blind_state"]["winner_anonymous_label"] == "Model A"
    assert len(on_disk["blind_state"]["display_order"]) == 3

    # Invalid strength rejected with 400
    bad_payload = {
        **payload,
        "slots": [
            {"base_model_id": "sdxl-base-1.0", "adapters": []},
            {
                "base_model_id": "sdxl-base-1.0",
                "adapters": [{"adapter_id": "pokemon-sdxl-lora", "strength": 1.8}],
            },
        ],
    }
    bad_resp = client.post("/api/compare/run", json=bad_payload)
    assert bad_resp.status_code == 400
    assert "[0.0, 1.0]" in bad_resp.json()["detail"]

    # 2. Local CPU mode without --mock returns clear 503 guidance (never crashes)
    local_client, _ = _make_studio_client(tmp_path / "local_mode", mode="local")
    local_resp = local_client.post("/api/compare/run", json=payload)
    assert local_resp.status_code == 503
    detail = local_resp.json()["detail"]
    assert "--mock" in detail
    assert "Worker" in detail

    # 3. Strict HTTP boundary narrowing in /api/compare/plan & /run rejects invalid types with 400
    for bad_field in (
        {"seed": True},
        {"seed": -5},
        {"steps": "25"},
        {"steps": 0},
        {"guidance_scale": True},
        {"guidance_scale": 99.0},
        {"resolution": 512},
        {"blind_seed": False},
        {"capture_strip": "yes"},
    ):
        resp = client.post("/api/compare/plan", json={**payload, **bad_field})
        assert resp.status_code == 400, f"Expected 400 for {bad_field}, got {resp.status_code}"

    # 4. --mode gpu without CUDA/[gpu] returns clear 503 and reports execution_available=False
    gpu_client, _ = _make_studio_client(tmp_path / "gpu_mode", mode="gpu")
    gpu_plan = gpu_client.post("/api/compare/plan", json=payload).json()
    assert gpu_plan["mode"] == "gpu"
    assert gpu_plan["execution_available"] is False
    assert gpu_plan["unavailable_reason"]
    gpu_run = gpu_client.post("/api/compare/run", json=payload)
    assert gpu_run.status_code == 503


def test_multi_base_model_gpu_cache_selects_requested_base_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GpuBackendCache & CLI backend setup resolve SdxlCudaAdapter by requested base_model.id."""
    import argparse

    from PIL import Image

    from daedalus.cli.main import _setup_benchmark_backends
    from daedalus.inference import (
        ResolvedSlot,
        SdxlCudaAdapter,
        SlotGenerationRequest,
        SlotGenerationResult,
    )
    from daedalus.registry import ArtifactSource, BaseModel, Registry
    from daedalus.workers import GpuBackendCache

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
    registry = Registry(base_models=(base_a, base_b), style_adapters=(), scratch_checkpoints=())

    created_ids: list[str] = []
    dispatched_ids: list[str] = []

    class _FakeCudaAdapter(SdxlCudaAdapter):
        def __init__(self, *, base_model: BaseModel) -> None:
            super().__init__(base_model=base_model, worker_label=f"gpu-{base_model.id}")
            created_ids.append(base_model.id)

        def generate_slot(self, request: SlotGenerationRequest) -> SlotGenerationResult:
            dispatched_ids.append(self.config.base_model_id)
            return SlotGenerationResult(
                slot=request.slot,
                image=Image.new("RGB", (64, 64), (10, 20, 30)),
                worker_label=self.label,
            )

    cache = GpuBackendCache(adapter_factory=lambda bm: _FakeCudaAdapter(base_model=bm))

    # 1. Requesting only base_models[1] resolves base_b (never hardcodes base_models[0])
    slot_b = ResolvedSlot(slot_index=0, label="Base B", base_model=base_b)
    resolved_b = cache.resolve_sdxl_adapter_for_slots((slot_b,), registry)
    assert isinstance(resolved_b, SdxlCudaAdapter)
    assert resolved_b.config.base_model_id == "sdxl-base-b"
    assert created_ids == ["sdxl-base-b"]

    # Subsequent lookup hits cache without constructing a duplicate adapter
    resolved_b_again = cache.resolve_sdxl_adapter_for_slots((slot_b,), registry)
    assert resolved_b_again is resolved_b
    assert created_ids == ["sdxl-base-b"]

    # 2. Multi-Base-Model Comparison routes each Slot to its matching cached SdxlCudaAdapter
    slot_a = ResolvedSlot(slot_index=0, label="Base A", base_model=base_a)
    slot_b_1 = ResolvedSlot(slot_index=1, label="Base B", base_model=base_b)
    dispatcher = cache.resolve_sdxl_adapter_for_slots((slot_a, slot_b_1), registry)
    assert callable(dispatcher)
    assert set(cache.cached_base_model_ids) == {"sdxl-base-a", "sdxl-base-b"}

    for slot in (slot_a, slot_b_1):
        req = SlotGenerationRequest(
            slot=slot,
            prompt="test prompt",
            negative_prompt="",
            seed=1,
            steps=10,
            guidance_scale=7.5,
            resolution=768,
            capture_strip=False,
        )
        res = dispatcher(req)
        assert res.worker_label == f"gpu-{slot.base_model.id}"
    assert dispatched_ids == ["sdxl-base-a", "sdxl-base-b"]

    # 3. CLI _setup_benchmark_backends in gpu mode selects requested base_model.id
    monkeypatch.setattr(
        "daedalus.inference.probe_cuda_sdxl_availability",
        lambda: (True, None),
    )
    monkeypatch.setattr(
        "daedalus.evaluation.probe_openclip_availability",
        lambda: (True, None),
    )
    monkeypatch.setattr("daedalus.inference.SdxlCudaAdapter", _FakeCudaAdapter)
    cli_args = argparse.Namespace(mock=False, mode="gpu", worker_url=None, worker_token=None)
    cli_adapter, _cli_scorer, cli_mode, _cli_drainer = _setup_benchmark_backends(
        cli_args, registry, (slot_b,)
    )
    assert cli_mode == "gpu"
    assert isinstance(cli_adapter, SdxlCudaAdapter)
    assert cli_adapter.config.base_model_id == "sdxl-base-b"


def test_blind_mode_tie_persists_through_manifest_and_api(tmp_path: Path) -> None:
    """Blind Mode Tie pick survives manifest serialization, API update, and reload."""
    client, runs_dir = _make_studio_client(tmp_path, mode="mock")
    payload = {
        "prompt": "an ancient bronze compass on dark obsidian stone",
        "seed": 19,
        "steps": 15,
        "guidance_scale": 7.0,
        "resolution": 768,
        "blind_mode": True,
        "blind_seed": 7,
        "slots": [
            {"base_model_id": "sdxl-base-1.0", "adapters": []},
            {
                "base_model_id": "sdxl-base-1.0",
                "adapters": [{"adapter_id": "pokemon-sdxl-lora", "strength": 0.8}],
            },
        ],
    }
    resp = client.post("/api/compare/run", json=payload)
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    saved = next(ev for ev in events if ev["event"] == "run_saved")
    run_id = saved["run_id"]

    tie_resp = client.post(f"/api/compare/{run_id}/blind", json={"tie": True, "reveal": True})
    assert tie_resp.status_code == 200
    body = tie_resp.json()
    assert body["blind_state"]["tie"] is True
    assert body["blind_state"]["revealed"] is True
    assert body["blind_state"]["winner_slot_index"] is None

    reloaded = load_run(runs_dir / run_id)
    assert reloaded.manifest.blind_state is not None
    assert reloaded.manifest.blind_state.tie is True
    assert reloaded.manifest.blind_state.revealed is True


def test_single_slot_generation_plan_and_api_run_persists_run(tmp_path: Path) -> None:
    """1-Slot generation succeeds through planner and /api/compare while Blind Mode requires >=2."""
    registry = _sample_registry()
    req = ComparisonRequest(
        prompt="a solitary ember fox beside a lantern",
        seed=101,
        steps=20,
        guidance_scale=7.0,
        resolution=768,
        capture_strip=True,
        blind_mode=False,
        slots=(
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(AdapterWeight("pokemon-sdxl-lora", 0.8),),
            ),
        ),
    )
    plan = plan_comparison(req, registry)
    assert len(plan.slots) == 1
    assert plan.slots[0].label == "Pokemon · 0.8"
    assert plan.blind.enabled is False
    assert plan.blind.display_order == (0,)
    assert plan.blind.revealed is True

    client, runs_dir = _make_studio_client(tmp_path, mode="mock")

    # 1-Slot + Blind Mode is rejected cleanly
    blind_single = client.post(
        "/api/compare/plan",
        json={
            "prompt": "a solitary ember fox beside a lantern",
            "blind_mode": True,
            "slots": [{"base_model_id": "sdxl-base-1.0", "adapters": []}],
        },
    )
    assert blind_single.status_code == 400
    assert "at least 2" in blind_single.json()["detail"]

    # 1-Slot single generation executes and persists cleanly
    resp = client.post(
        "/api/compare/run",
        json={
            "prompt": "a solitary ember fox beside a lantern",
            "seed": 101,
            "steps": 20,
            "guidance_scale": 7.0,
            "resolution": 768,
            "capture_strip": True,
            "blind_mode": False,
            "slots": [
                {
                    "base_model_id": "sdxl-base-1.0",
                    "adapters": [{"adapter_id": "pokemon-sdxl-lora", "strength": 0.8}],
                }
            ],
        },
    )
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    saved = next(ev for ev in events if ev["event"] == "run_saved")
    assert saved["completed_slots"] == 1
    assert saved["total_slots"] == 1
    assert len(saved["run"]["slots"]) == 1
    reloaded = load_run(runs_dir / saved["run_id"])
    assert len(reloaded.manifest.slots) == 1
    assert (reloaded.root_dir / "slots/slot_00.png").is_file()
    assert (reloaded.root_dir / "strips/slot_00_strip.png").is_file()


def test_apply_slot_trigger_words_deduplicates_skips_zero_strength_and_is_idempotent() -> None:
    from daedalus.inference import ResolvedAdapter, ResolvedSlot, apply_slot_trigger_words

    registry = _sample_registry()
    base = registry.base_models[0]
    poke = registry.style_adapters[0]
    lol = registry.style_adapters[1]

    base_slot = ResolvedSlot(slot_index=0, label="SDXL Base", base_model=base)
    assert apply_slot_trigger_words("a flame fox", base_slot) == "a flame fox"

    zero_slot = ResolvedSlot(
        slot_index=1,
        label="Zero",
        base_model=base,
        adapters=(ResolvedAdapter(adapter=poke, strength=0.0),),
    )
    assert apply_slot_trigger_words("a flame fox", zero_slot) == "a flame fox"

    poke_slot = ResolvedSlot(
        slot_index=2,
        label="Pokemon",
        base_model=base,
        adapters=(ResolvedAdapter(adapter=poke, strength=0.8),),
    )
    once = apply_slot_trigger_words("a flame fox", poke_slot)
    assert once == "pokemon style illustration, a flame fox"
    # Idempotent & case-insensitive deduplication
    assert apply_slot_trigger_words(once, poke_slot) == once
    assert (
        apply_slot_trigger_words("Pokemon Style Illustration, a flame fox", poke_slot)
        == "Pokemon Style Illustration, a flame fox"
    )

    # Blend orders active triggers by descending strength
    blend_slot = ResolvedSlot(
        slot_index=3,
        label="Blend",
        base_model=base,
        adapters=(
            ResolvedAdapter(adapter=poke, strength=0.45),
            ResolvedAdapter(adapter=lol, strength=0.75),
        ),
    )
    blended = apply_slot_trigger_words("a flame fox", blend_slot)
    assert blended == "league champion splash art, pokemon style illustration, a flame fox"
    assert apply_slot_trigger_words(blended, blend_slot) == blended


def test_parse_comparison_request_and_slot_spec_single_source_validation() -> None:
    registry = _sample_registry()

    raw_payload = {
        "prompt": "  obsidian lantern forge at midnight  ",
        "negative_prompt": "  blurry, watermark  ",
        "seed": 123,
        "steps": 30,
        "guidance_scale": 6.5,
        "resolution": 1024,
        "capture_strip": True,
        "blind_mode": True,
        "blind_seed": 7,
        "title": "  Forge Test  ",
        "slots": [
            {"base_model_id": " sdxl-base-1.0 ", "adapters": None},
            {
                "base_model_id": "sdxl-base-1.0",
                "adapters": [
                    {"adapter_id": " pokemon-sdxl-lora ", "strength": 0.75},
                    {"adapter_id": "lol-splash-sdxl-lora", "strength": 0.5},
                ],
                "label": "Custom Blend",
            },
        ],
    }

    parsed_req = parse_comparison_request(raw_payload)
    assert parsed_req.prompt == "obsidian lantern forge at midnight"
    assert parsed_req.negative_prompt == "blurry, watermark"
    assert parsed_req.seed == 123
    assert parsed_req.steps == 30
    assert parsed_req.guidance_scale == 6.5
    assert parsed_req.resolution == 1024
    assert parsed_req.capture_strip is True
    assert parsed_req.blind_mode is True
    assert parsed_req.blind_seed == 7
    assert parsed_req.title == "  Forge Test  "
    assert len(parsed_req.slots) == 2
    assert parsed_req.slots[0] == SlotSpec(base_model_id="sdxl-base-1.0", adapters=(), label=None)
    assert parsed_req.slots[1] == SlotSpec(
        base_model_id="sdxl-base-1.0",
        adapters=(
            AdapterWeight(adapter_id="pokemon-sdxl-lora", strength=0.75),
            AdapterWeight(adapter_id="lol-splash-sdxl-lora", strength=0.5),
        ),
        label="Custom Blend",
    )

    plan = plan_comparison(parsed_req, registry)
    assert isinstance(plan.blind, RunBlindState)
    assert plan.title == "Forge Test"
    assert plan.slots[1].label == "Custom Blend"

    # parse_slot_spec + resolve_slot_spec work standalone for single-Slot boundaries
    slot_spec = parse_slot_spec(
        {
            "base_model_id": "sdxl-base-1.0",
            "adapters": [{"adapter_id": "pokemon-sdxl-lora", "strength": 0.8}],
        }
    )
    resolved_slot = resolve_slot_spec(slot_spec, registry, slot_index=3)
    assert resolved_slot.slot_index == 3
    assert resolved_slot.label == "Pokemon · 0.8"

    # validate_generation_parameters enforces identical bounds
    params = validate_generation_parameters(
        prompt="  a fox  ",
        negative_prompt="  blurry  ",
        seed=0,
        steps=1,
        guidance_scale=0.0,
        resolution=768,
        capture_strip=False,
    )
    assert params.prompt == "a fox"
    assert params.negative_prompt == "blurry"
    assert params.resolution == 768

    # Exhaustive invalid raw payloads rejected with ComparisonValidationError
    valid_slots = [
        {"base_model_id": "sdxl-base-1.0", "adapters": []},
        {"base_model_id": "sdxl-base-1.0", "adapters": []},
    ]
    bad_cases: list[tuple[dict[str, object], str]] = [
        ({"prompt": "   ", "slots": valid_slots}, "prompt"),
        ({"prompt": "ok", "negative_prompt": 123, "slots": valid_slots}, "negative_prompt"),
        ({"prompt": "ok", "seed": True, "slots": valid_slots}, "seed"),
        ({"prompt": "ok", "steps": 151, "slots": valid_slots}, "steps"),
        ({"prompt": "ok", "guidance_scale": float("nan"), "slots": valid_slots}, "guidance_scale"),
        ({"prompt": "ok", "resolution": 512, "slots": valid_slots}, "768 or 1024"),
        ({"prompt": "ok", "capture_strip": "yes", "slots": valid_slots}, "capture_strip"),
        ({"prompt": "ok", "blind_mode": "yes", "slots": valid_slots}, "blind_mode"),
        ({"prompt": "ok", "blind_seed": True, "slots": valid_slots}, "blind_seed"),
        ({"prompt": "ok", "title": 42, "slots": valid_slots}, "title"),
        ({"prompt": "ok", "slots": "not-a-list"}, "slots"),
        ({"prompt": "ok", "slots": []}, "at least 1"),
        (
            {"prompt": "ok", "blind_mode": True, "slots": [{"base_model_id": "sdxl-base-1.0"}]},
            "at least 2",
        ),
        ({"prompt": "ok", "slots": [{"base_model_id": "  "}]}, "base_model_id"),
        (
            {
                "prompt": "ok",
                "slots": [
                    {
                        "base_model_id": "sdxl-base-1.0",
                        "adapters": [
                            {"adapter_id": "pokemon-sdxl-lora", "strength": 0.5},
                            {"adapter_id": "pokemon-sdxl-lora", "strength": 0.8},
                        ],
                    }
                ],
            },
            "duplicate",
        ),
        (
            {
                "prompt": "ok",
                "slots": [
                    {
                        "base_model_id": "sdxl-base-1.0",
                        "adapters": [
                            {"adapter_id": "pokemon-sdxl-lora", "strength": 0.5},
                            {"adapter_id": "lol-splash-sdxl-lora", "strength": 0.5},
                            {"adapter_id": "anime-sdxl-lora", "strength": 0.5},
                        ],
                    }
                ],
            },
            "at most 2",
        ),
        (
            {
                "prompt": "ok",
                "slots": [
                    {
                        "base_model_id": "sdxl-base-1.0",
                        "adapters": [{"adapter_id": "pokemon-sdxl-lora", "strength": 1.2}],
                    }
                ],
            },
            "[0.0, 1.0]",
        ),
        (
            {
                "prompt": "ok",
                "slots": [{"base_model_id": "sdxl-base-1.0", "label": 99}],
            },
            "label",
        ),
    ]
    for bad_payload, expected_fragment in bad_cases:
        with pytest.raises(ComparisonValidationError) as exc_info:
            parse_comparison_request(bad_payload)
        assert expected_fragment.lower() in str(exc_info.value).lower()

    with pytest.raises(ComparisonValidationError, match="object"):
        parse_comparison_request("not-an-object")  # type: ignore[arg-type]
    with pytest.raises(ComparisonValidationError, match="object"):
        parse_slot_spec("not-an-object")  # type: ignore[arg-type]


def test_stream_comparison_and_save_run_complete_failover_and_partial_persistence(
    tmp_path: Path,
) -> None:
    from daedalus.inference import (
        ComparisonFailedEvent,
        ComparisonFailoverEvent,
        ComparisonRunSavedEvent,
        ComparisonSlotCompletedEvent,
        ComparisonSlotStartedEvent,
        ComparisonStartedEvent,
        stream_comparison_and_save_run,
    )
    from daedalus.workers import (
        WorkerFailoverEvent,
        WorkerFailure,
        WorkerPoolExhaustedError,
        WorkerPoolStore,
    )

    registry = _sample_registry()
    req = ComparisonRequest(
        prompt="a clockwork owl perched on a lantern spire",
        seed=314,
        steps=20,
        guidance_scale=7.5,
        resolution=768,
        capture_strip=True,
        blind_mode=True,
        blind_seed=21,
        slots=(
            SlotSpec(base_model_id="sdxl-base-1.0"),
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(AdapterWeight("pokemon-sdxl-lora", 0.8),),
            ),
            SlotSpec(
                base_model_id="sdxl-base-1.0",
                adapters=(AdapterWeight("lol-splash-sdxl-lora", 0.8),),
            ),
        ),
    )
    plan = plan_comparison(req, registry)

    # 1. Complete run: drains failovers from WorkerPoolStore (ignoring stale pre-run failovers)
    pool_store = WorkerPoolStore()
    pool_store.record_failover(
        WorkerFailoverEvent(
            from_worker_id="w-old",
            from_worker_label="Stale Worker",
            to_worker_id="w1",
            to_worker_label="Worker 1",
            reason="stale pre-run event",
            slot_index=0,
        )
    )

    def _complete_with_failover(slot_req: SlotGenerationRequest) -> SlotGenerationResult:
        idx = slot_req.slot.slot_index
        if idx == 1:
            pool_store.record_failover(
                WorkerFailoverEvent(
                    from_worker_id="w1",
                    from_worker_label="Worker 1",
                    to_worker_id="w2",
                    to_worker_label="Worker 2",
                    reason="HTTP 502",
                    slot_index=1,
                )
            )
        color = (30 + idx * 60, 80, 150)
        return SlotGenerationResult(
            slot=slot_req.slot,
            image=Image.new("RGB", (64, 64), color),
            strip_image=Image.new("RGB", (256, 64), color),
            elapsed_seconds=0.25,
            worker_label="Worker 1" if idx == 0 else "Worker 2",
        )

    complete_runs_dir = tmp_path / "complete_runs"
    events = list(
        stream_comparison_and_save_run(
            plan,
            _complete_with_failover,
            runs_dir=complete_runs_dir,
            execution_mode="remote",
            worker_pool=pool_store,
        )
    )
    assert [type(ev) for ev in events] == [
        ComparisonStartedEvent,
        ComparisonSlotStartedEvent,
        ComparisonSlotCompletedEvent,
        ComparisonSlotStartedEvent,
        ComparisonFailoverEvent,
        ComparisonSlotCompletedEvent,
        ComparisonSlotStartedEvent,
        ComparisonSlotCompletedEvent,
        ComparisonRunSavedEvent,
    ]
    fo_ev = next(ev for ev in events if isinstance(ev, ComparisonFailoverEvent))
    assert fo_ev.failover.from_worker_id == "w1"
    assert fo_ev.failover.to_worker_id == "w2"
    assert fo_ev.failover.slot_index == 1

    saved_ev = events[-1]
    assert isinstance(saved_ev, ComparisonRunSavedEvent)
    assert saved_ev.partial is False
    assert saved_ev.completed_slots == 3
    assert saved_ev.total_slots == 3
    reloaded = load_run(saved_ev.record.root_dir)
    assert len(reloaded.manifest.slots) == 3
    assert reloaded.manifest.blind_state is not None
    assert reloaded.manifest.blind_state.enabled is True
    assert reloaded.manifest.blind_state.revealed is False

    # 2. Mid-run WorkerPoolExhaustedError saves [Partial] Run with Blind Mode preserved
    def _fail_on_slot_2(slot_req: SlotGenerationRequest) -> SlotGenerationResult:
        idx = slot_req.slot.slot_index
        if idx == 2:
            pool_store.record_failover(
                WorkerFailoverEvent(
                    from_worker_id="w2",
                    from_worker_label="Worker 2",
                    to_worker_id="w3",
                    to_worker_label="Worker 3",
                    reason="disconnect",
                    slot_index=2,
                )
            )
            raise WorkerPoolExhaustedError(
                (
                    WorkerFailure("w2", "Worker 2", "http://w2.local", "disconnect"),
                    WorkerFailure("w3", "Worker 3", "http://w3.local", "HTTP 503", 503),
                ),
                operation_label="Slot generation",
            )
        color = (40 + idx * 70, 90, 140)
        return SlotGenerationResult(
            slot=slot_req.slot,
            image=Image.new("RGB", (64, 64), color),
            strip_image=Image.new("RGB", (256, 64), color),
            elapsed_seconds=0.2,
            worker_label="Worker 2",
        )

    partial_runs_dir = tmp_path / "partial_runs"
    partial_events = list(
        stream_comparison_and_save_run(
            plan,
            _fail_on_slot_2,
            runs_dir=partial_runs_dir,
            execution_mode="remote",
            worker_pool=pool_store,
        )
    )
    assert [type(ev) for ev in partial_events] == [
        ComparisonStartedEvent,
        ComparisonSlotStartedEvent,
        ComparisonSlotCompletedEvent,
        ComparisonSlotStartedEvent,
        ComparisonSlotCompletedEvent,
        ComparisonSlotStartedEvent,
        ComparisonFailoverEvent,
        ComparisonRunSavedEvent,
        ComparisonFailedEvent,
    ]
    partial_saved_ev = partial_events[-2]
    failed_ev = partial_events[-1]
    assert isinstance(partial_saved_ev, ComparisonRunSavedEvent)
    assert isinstance(failed_ev, ComparisonFailedEvent)
    assert partial_saved_ev.partial is True
    assert partial_saved_ev.completed_slots == 2
    assert partial_saved_ev.total_slots == 3
    assert failed_ev.partial_saved is True
    assert failed_ev.saved_run_id == partial_saved_ev.record.manifest.run_id
    assert failed_ev.failed_slot_index == 2
    assert failed_ev.completed_slots == 2
    assert "Worker 2" in failed_ev.detail

    reloaded_partial = load_run(partial_saved_ev.record.root_dir)
    assert reloaded_partial.manifest.title.startswith("[Partial]")
    assert (
        "Partial Comparison (2/3 Slots completed; Slot 3 failed)"
        in reloaded_partial.manifest.notes
    )
    assert len(reloaded_partial.manifest.slots) == 2
    assert reloaded_partial.manifest.blind_state is not None
    assert reloaded_partial.manifest.blind_state.enabled is True
    assert reloaded_partial.manifest.blind_state.revealed is False
    assert sorted(reloaded_partial.manifest.blind_state.display_order) == [0, 1]
    assert len(reloaded_partial.manifest.blind_state.anonymous_labels) == 2
    for slot_out in reloaded_partial.manifest.slots:
        assert (reloaded_partial.root_dir / slot_out.image_relpath).is_file()
        assert slot_out.strip_relpath is not None
        assert (reloaded_partial.root_dir / slot_out.strip_relpath).is_file()

    # 3. Failure on Slot 0 saves no partial Run and emits ComparisonFailedEvent(partial_saved=False)
    def _fail_immediately(_slot_req: SlotGenerationRequest) -> SlotGenerationResult:
        raise WorkerPoolExhaustedError(
            (WorkerFailure("w1", "Worker 1", "http://w1.local", "timeout"),),
            operation_label="Slot generation",
        )

    zero_runs_dir = tmp_path / "zero_runs"
    zero_events = list(
        stream_comparison_and_save_run(
            plan,
            _fail_immediately,
            runs_dir=zero_runs_dir,
            execution_mode="remote",
        )
    )
    assert [type(ev) for ev in zero_events] == [
        ComparisonStartedEvent,
        ComparisonSlotStartedEvent,
        ComparisonFailedEvent,
    ]
    zero_failed = zero_events[-1]
    assert isinstance(zero_failed, ComparisonFailedEvent)
    assert zero_failed.partial_saved is False
    assert zero_failed.saved_run_id is None
    assert zero_failed.completed_slots == 0
    assert zero_failed.failed_slot_index == 0
    assert not zero_runs_dir.exists() or list(zero_runs_dir.iterdir()) == []


def test_apply_trigger_words_run_wide_per_slot_override_labels_and_studio_api(
    tmp_path: Path,
) -> None:
    """Run-wide & per-Slot apply_trigger_words control prompt injection, labels, and Studio API."""
    from daedalus.inference.planner import build_slot_requests, format_slot_label
    from daedalus.inference.records import ResolvedAdapter

    registry = _sample_registry()
    base_sdxl, base_sd15 = registry.base_models
    poke = registry.style_adapters[0]
    retro_no_trigger = registry.style_adapters[3]

    # 1. format_slot_label appends '(no trigger)' ONLY when disabled AND active adapter has trigger
    assert (
        format_slot_label(
            base_sdxl,
            (ResolvedAdapter(adapter=poke, strength=0.8),),
            apply_trigger_words=True,
        )
        == "Pokemon · 0.8"
    )
    assert (
        format_slot_label(
            base_sdxl,
            (ResolvedAdapter(adapter=poke, strength=0.8),),
            apply_trigger_words=False,
        )
        == "Pokemon · 0.8 (no trigger)"
    )
    assert (
        format_slot_label(
            base_sdxl,
            (ResolvedAdapter(adapter=poke, strength=0.0),),
            apply_trigger_words=False,
        )
        == "Pokemon · 0"
    )
    assert (
        format_slot_label(
            base_sd15,
            (ResolvedAdapter(adapter=retro_no_trigger, strength=0.7),),
            apply_trigger_words=False,
        )
        == "Retro · 0.7"
    )
    assert format_slot_label(base_sdxl, (), apply_trigger_words=False) == "SDXL Base"

    # 2. Run-wide apply_trigger_words=False disables injection across all Slots by default
    plan_off = plan_comparison(
        ComparisonRequest(
            prompt="a lantern-lit fox in mist",
            seed=42,
            apply_trigger_words=False,
            slots=(
                SlotSpec(base_model_id="sdxl-base-1.0"),
                SlotSpec(
                    base_model_id="sdxl-base-1.0",
                    adapters=(AdapterWeight("pokemon-sdxl-lora", 0.8),),
                ),
            ),
        ),
        registry,
    )
    assert plan_off.apply_trigger_words is False
    assert plan_off.slots[1].apply_trigger_words is False
    assert plan_off.slots[1].label == "Pokemon · 0.8 (no trigger)"
    reqs_off = build_slot_requests(plan_off)
    assert reqs_off[1].prompt == "a lantern-lit fox in mist"
    assert reqs_off[1].apply_trigger_words is False

    # 3. Per-Slot A/B override: Slot 0 ON vs Slot 1 OFF on same Style Adapter & seed
    plan_ab = plan_comparison(
        ComparisonRequest(
            prompt="a lantern-lit fox in mist",
            seed=42,
            apply_trigger_words=True,
            slots=(
                SlotSpec(
                    base_model_id="sdxl-base-1.0",
                    adapters=(AdapterWeight("pokemon-sdxl-lora", 0.8),),
                    apply_trigger_words=True,
                ),
                SlotSpec(
                    base_model_id="sdxl-base-1.0",
                    adapters=(AdapterWeight("pokemon-sdxl-lora", 0.8),),
                    apply_trigger_words=False,
                ),
            ),
        ),
        registry,
    )
    assert plan_ab.slots[0].label == "Pokemon · 0.8"
    assert plan_ab.slots[1].label == "Pokemon · 0.8 (no trigger)"
    reqs_ab = build_slot_requests(plan_ab)
    assert reqs_ab[0].prompt == "pokemon style illustration, a lantern-lit fox in mist"
    assert reqs_ab[0].apply_trigger_words is True
    assert reqs_ab[1].prompt == "a lantern-lit fox in mist"
    assert reqs_ab[1].apply_trigger_words is False

    # 4. Studio API /api/compare/plan & /api/compare/run persist run-wide + per-Slot toggle
    client, runs_dir = _make_studio_client(tmp_path, mode="mock")
    api_payload = {
        "prompt": "a lantern-lit fox in mist",
        "seed": 42,
        "steps": 15,
        "guidance_scale": 7.5,
        "resolution": 768,
        "apply_trigger_words": False,
        "slots": [
            {
                "base_model_id": "sdxl-base-1.0",
                "adapters": [{"adapter_id": "pokemon-sdxl-lora", "strength": 0.8}],
                "apply_trigger_words": True,
            },
            {
                "base_model_id": "sdxl-base-1.0",
                "adapters": [{"adapter_id": "pokemon-sdxl-lora", "strength": 0.8}],
                "apply_trigger_words": False,
            },
        ],
    }
    plan_resp = client.post("/api/compare/plan", json=api_payload)
    assert plan_resp.status_code == 200
    plan_data = plan_resp.json()
    assert plan_data["apply_trigger_words"] is False
    assert plan_data["slots"][0]["apply_trigger_words"] is True
    assert plan_data["slots"][0]["label"] == "Pokemon · 0.8"
    assert plan_data["slots"][1]["apply_trigger_words"] is False
    assert plan_data["slots"][1]["label"] == "Pokemon · 0.8 (no trigger)"

    # Non-boolean apply_trigger_words rejected with 400
    assert (
        client.post(
            "/api/compare/plan",
            json={**api_payload, "apply_trigger_words": "no"},
        ).status_code
        == 400
    )

    run_resp = client.post("/api/compare/run", json=api_payload)
    assert run_resp.status_code == 200
    events = [json.loads(line) for line in run_resp.text.splitlines() if line.strip()]
    saved_ev = next(e for e in events if e["event"] == "run_saved")
    reloaded = load_run(runs_dir / saved_ev["run_id"])
    assert reloaded.manifest.parameters.apply_trigger_words is False
    assert [s.slot.apply_trigger_words for s in reloaded.manifest.slots] == [True, False]






