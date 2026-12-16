"""Seam #5 tests for CLIP Benchmark engine, scorers, Worker /v1/score, CLI, and Studio API."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from daedalus.evaluation import (
    BenchmarkCellResult,
    BenchmarkRunOutcome,
    ClipScoreRequest,
    EvaluationError,
    MockClipScorer,
    OpenClipScorer,
    RemoteWorkerClipScorer,
    aggregate_benchmark_scores,
    cosine_similarity,
    format_benchmark_ranking_table,
    run_benchmark,
    run_benchmark_stream,
    save_benchmark_outcome,
    serialize_score_request,
)
from daedalus.inference import MockAdapter
from daedalus.inference.records import ResolvedAdapter, ResolvedSlot
from daedalus.lora.centroid import build_style_centroid, save_centroid
from daedalus.registry import (
    ArtifactSource,
    BaseModel,
    BenchmarkAdapterRef,
    BenchmarkConfig,
    BenchmarkPrompt,
    BenchmarkSlotSpec,
    Registry,
    StyleAdapter,
)
from daedalus.runs import load_run, parse_benchmark_csv
from daedalus.workers import (
    WorkerEndpoint,
    WorkerFailoverEvent,
    WorkerPoolEntry,
    WorkerPoolExhaustedError,
    WorkerPoolState,
    WorkerPoolStore,
    create_worker_app,
    encode_image_base64_png,
)


def _make_registry(tmp_path: Path | None = None) -> Registry:
    poke_centroid: str | None = None
    lol_centroid: str | None = None
    if tmp_path is not None:
        poke_dir = tmp_path / "ref_pokemon"
        poke_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(3):
            Image.new("RGB", (48, 48), (240 - idx * 10, 180, 70 + idx * 15)).save(
                poke_dir / f"p{idx}.png"
            )
        poke_c = build_style_centroid(poke_dir, sample_count=3, mock=True, mock_dim=64)
        poke_path = save_centroid(poke_c, tmp_path / "pokemon_centroid.json")
        poke_centroid = str(poke_path)

        lol_dir = tmp_path / "ref_lol"
        lol_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(3):
            Image.new("RGB", (48, 48), (25 + idx * 10, 40, 120 + idx * 20)).save(
                lol_dir / f"l{idx}.png"
            )
        lol_c = build_style_centroid(lol_dir, sample_count=3, mock=True, mock_dim=64)
        lol_path = save_centroid(lol_c, tmp_path / "lol_centroid.npz")
        lol_centroid = str(lol_path)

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
        ),
        style_adapters=(
            StyleAdapter(
                id="pokemon-sdxl-lora",
                name="Pokemon Illustration Style",
                base_model_id="sdxl-base-1.0",
                trigger_word="pokemon style illustration",
                default_strength=0.8,
                centroid_path=poke_centroid,
                source=ArtifactSource(kind="local", location="checkpoints/pokemon.safetensors"),
            ),
            StyleAdapter(
                id="lol-splash-sdxl-lora",
                name="League Champion Splash Style",
                base_model_id="sdxl-base-1.0",
                trigger_word="league champion splash art",
                default_strength=0.8,
                centroid_path=lol_centroid,
                source=ArtifactSource(kind="local", location="checkpoints/lol.safetensors"),
            ),
        ),
        scratch_checkpoints=(),
    )


def _make_benchmark_config() -> BenchmarkConfig:
    return BenchmarkConfig(
        name="unit-style-suite",
        seed=2026,
        steps=15,
        guidance_scale=7.5,
        resolution=768,
        prompts=(
            BenchmarkPrompt(
                id="flame-fox",
                prompt="a mystical flame-tailed fox on a mossy cliff at twilight",
                negative_prompt="blurry, watermark",
                category="creature",
            ),
            BenchmarkPrompt(
                id="storm-knight",
                prompt="an armored storm knight wielding a glowing spear in rain",
                negative_prompt="blurry, watermark",
                category="character",
            ),
            BenchmarkPrompt(
                id="sky-citadel",
                prompt="a floating crystal citadel above golden clouds at sunrise",
                negative_prompt="blurry, watermark",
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
                label="Pokemon (0.8)",
                base_model_id="sdxl-base-1.0",
                adapters=(BenchmarkAdapterRef(adapter_id="pokemon-sdxl-lora", strength=0.8),),
            ),
            BenchmarkSlotSpec(
                label="LoL Splash (0.8)",
                base_model_id="sdxl-base-1.0",
                adapters=(BenchmarkAdapterRef(adapter_id="lol-splash-sdxl-lora", strength=0.8),),
            ),
            BenchmarkSlotSpec(
                label="Pokemon + LoL Blend (0.5 / 0.5)",
                base_model_id="sdxl-base-1.0",
                adapters=(
                    BenchmarkAdapterRef(adapter_id="pokemon-sdxl-lora", strength=0.5),
                    BenchmarkAdapterRef(adapter_id="lol-splash-sdxl-lora", strength=0.5),
                ),
            ),
        ),
    )


def test_cosine_similarity_mathematical_properties_and_boundary_errors() -> None:
    # Identical, opposite, orthogonal, and known 60-degree angle vectors
    assert cosine_similarity([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]) == pytest.approx(1.0, abs=1e-9)
    assert cosine_similarity([3.0, 4.0], [-6.0, -8.0]) == pytest.approx(-1.0, abs=1e-9)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0, abs=1e-9)
    assert cosine_similarity([1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]) == pytest.approx(
        0.5, abs=1e-9
    )

    # Scale invariance and strict [-1, 1] bounds on random high-D vectors
    rng = np.random.default_rng(7)
    a = rng.standard_normal(512)
    b = rng.standard_normal(512)
    sim = cosine_similarity(a, b)
    assert -1.0 <= sim <= 1.0
    assert cosine_similarity(a * 42.5, b * 0.001) == pytest.approx(sim, abs=1e-7)

    # Boundary errors: mismatched dim, empty, zero-norm, non-finite, non-1D
    with pytest.raises(EvaluationError, match="match"):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(EvaluationError, match="non-empty"):
        cosine_similarity([], [])
    with pytest.raises(EvaluationError, match="zero-norm"):
        cosine_similarity([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    with pytest.raises(EvaluationError, match="finite"):
        cosine_similarity([float("nan"), 1.0], [1.0, 1.0])
    with pytest.raises(EvaluationError, match="1D"):
        cosine_similarity(np.asarray([[1.0, 0.0]]), np.asarray([[1.0, 0.0]]))


def test_aggregate_benchmark_scores_computes_exact_stats_and_deterministic_ranking() -> None:
    registry = _make_registry()
    base = registry.base_models[0]
    poke = registry.style_adapters[0]

    slot_a = ResolvedSlot(slot_index=0, label="SDXL Base", base_model=base, adapters=())
    slot_b = ResolvedSlot(
        slot_index=1,
        label="Pokemon (0.8)",
        base_model=base,
        adapters=(ResolvedAdapter(adapter=poke, strength=0.8),),
    )
    img = Image.new("RGB", (32, 32), (10, 20, 30))

    # Hand-worked numbers:
    # Slot A text: [0.30, 0.34] -> mean=0.32, std=0.02, min=0.30, max=0.34
    # Slot A style: [0.16, 0.20] -> mean=0.18, std=0.02, composite=0.25
    # Slot B text: [0.28, 0.32] -> mean=0.30, std=0.02, min=0.28, max=0.32
    # Slot B style: [0.46, 0.50] -> mean=0.48, std=0.02, composite=0.39
    cells = (
        BenchmarkCellResult(
            prompt_index=0,
            prompt_id="p1",
            prompt="fox",
            category="creature",
            slot_index=0,
            slot=slot_a,
            image=img,
            clip_text_score=0.30,
            clip_style_score=0.16,
        ),
        BenchmarkCellResult(
            prompt_index=0,
            prompt_id="p1",
            prompt="fox",
            category="creature",
            slot_index=1,
            slot=slot_b,
            image=img,
            clip_text_score=0.28,
            clip_style_score=0.46,
        ),
        BenchmarkCellResult(
            prompt_index=1,
            prompt_id="p2",
            prompt="knight",
            category="character",
            slot_index=0,
            slot=slot_a,
            image=img,
            clip_text_score=0.34,
            clip_style_score=0.20,
        ),
        BenchmarkCellResult(
            prompt_index=1,
            prompt_id="p2",
            prompt="knight",
            category="character",
            slot_index=1,
            slot=slot_b,
            image=img,
            clip_text_score=0.32,
            clip_style_score=0.50,
        ),
    )

    aggs = aggregate_benchmark_scores(cells)
    assert len(aggs) == 2

    # Slot B has composite 0.39 > Slot A 0.25 -> Rank 1
    assert aggs[0].rank == 1
    assert aggs[0].slot_label == "Pokemon (0.8)"
    assert aggs[0].sample_count == 2
    assert aggs[0].mean_clip_text == pytest.approx(0.30, abs=1e-9)
    assert aggs[0].std_clip_text == pytest.approx(0.02, abs=1e-9)
    assert aggs[0].min_clip_text == pytest.approx(0.28, abs=1e-9)
    assert aggs[0].max_clip_text == pytest.approx(0.32, abs=1e-9)
    assert aggs[0].mean_clip_style == pytest.approx(0.48, abs=1e-9)
    assert aggs[0].std_clip_style == pytest.approx(0.02, abs=1e-9)
    assert aggs[0].composite_score == pytest.approx(0.39, abs=1e-9)

    assert aggs[1].rank == 2
    assert aggs[1].slot_label == "SDXL Base"
    assert aggs[1].sample_count == 2
    assert aggs[1].mean_clip_text == pytest.approx(0.32, abs=1e-9)
    assert aggs[1].std_clip_text == pytest.approx(0.02, abs=1e-9)
    assert aggs[1].mean_clip_style == pytest.approx(0.18, abs=1e-9)
    assert aggs[1].composite_score == pytest.approx(0.25, abs=1e-9)


def test_mock_clip_scorer_is_deterministic_and_reflects_alignment_style_tradeoff() -> None:
    scorer = MockClipScorer()
    img_base = Image.new("RGB", (64, 64), (40, 70, 110))
    img_style = Image.new("RGB", (64, 64), (245, 160, 65))

    req_base = ClipScoreRequest(
        image=img_base,
        prompt="a flame-tailed fox on a cliff",
        style_adapter_id="pokemon-sdxl-lora",
        slot_label="SDXL Base",
        adapter_ids=(),
        adapter_strengths=(),
    )
    req_style = ClipScoreRequest(
        image=img_style,
        prompt="a flame-tailed fox on a cliff",
        style_adapter_id="pokemon-sdxl-lora",
        slot_label="Pokemon (0.8)",
        adapter_ids=("pokemon-sdxl-lora",),
        adapter_strengths=(0.8,),
    )

    r1 = scorer.score(req_base)
    r2 = scorer.score(req_base)
    assert r1.clip_text_score == r2.clip_text_score
    assert r1.clip_style_score == r2.clip_style_score
    assert -1.0 <= r1.clip_text_score <= 1.0
    assert r1.clip_style_score is not None and -1.0 <= r1.clip_style_score <= 1.0

    r_style = scorer.score(req_style)
    assert r_style.clip_style_score is not None
    # Style Adapter boosts style similarity substantially over bare Base Model,
    # while Base Model retains slightly stronger raw text alignment.
    assert r_style.clip_style_score > r1.clip_style_score + 0.15
    assert r1.clip_text_score > r_style.clip_text_score

    # Without any style centroid or style_adapter_id, clip_style_score is None
    r_text_only = scorer.score(ClipScoreRequest(image=img_base, prompt="a wolf"))
    assert r_text_only.clip_style_score is None


def test_benchmark_engine_streams_persists_run_and_roundtrips_csv_json(tmp_path: Path) -> None:
    registry = _make_registry(tmp_path)
    config = _make_benchmark_config()
    adapter = MockAdapter(canvas_size=128)
    scorer = MockClipScorer()

    events = list(run_benchmark_stream(config, registry, adapter, scorer, max_prompts=2))
    assert len(events) == 2 * len(config.slots)
    assert events[0].completed_cells == 1
    assert events[-1].completed_cells == 8
    assert events[-1].total_cells == 8

    outcome: BenchmarkRunOutcome = run_benchmark(
        config,
        registry,
        adapter,
        scorer,
        max_prompts=2,
        execution_mode="mock",
    )
    assert len(outcome.cells) == 8
    assert len(outcome.aggregates) == 4
    assert all(agg.sample_count == 2 for agg in outcome.aggregates)

    table_str = format_benchmark_ranking_table(outcome)
    assert "SDXL Base" in table_str
    assert "n=2" in table_str or " 2 " in table_str

    record = save_benchmark_outcome(outcome, runs_dir=tmp_path / "runs")
    reloaded = load_run(record.root_dir)
    assert reloaded.manifest.kind == "benchmark"
    assert reloaded.manifest.benchmark is not None
    assert reloaded.manifest.benchmark.suite_name == "unit-style-suite"
    assert len(reloaded.manifest.benchmark.rows) == 8
    assert len(reloaded.manifest.benchmark.slot_summaries) == 4
    assert len(reloaded.manifest.slots) == 4

    # Verify all generated PNGs, scores.csv, and scores.json exist on disk
    for slot_out in reloaded.manifest.slots:
        assert (record.root_dir / slot_out.image_relpath).is_file()
    for row in reloaded.manifest.benchmark.rows:
        assert row.image_relpath is not None
        assert (record.root_dir / row.image_relpath).is_file()

    csv_path = record.root_dir / "benchmark/scores.csv"
    json_path = record.root_dir / "benchmark/scores.json"
    assert csv_path.is_file()
    assert json_path.is_file()
    parsed_rows = parse_benchmark_csv(csv_path.read_text(encoding="utf-8"))
    assert len(parsed_rows) == 8


def test_openclip_scorer_is_lazy_on_cpu_without_gpu_imports() -> None:
    scorer = OpenClipScorer()
    assert scorer.model_name == "ViT-B-32/laion2b_s34b_b79k"
    with pytest.raises(EvaluationError, match="open-clip-torch"):
        scorer.score(ClipScoreRequest(image=Image.new("RGB", (32, 32)), prompt="a fox"))


def test_worker_score_endpoint_enforces_bearer_auth_and_roundtrips_scores(tmp_path: Path) -> None:
    registry = _make_registry(tmp_path)
    token = "score-secret-token-77"
    app = create_worker_app(
        registry=registry,
        token=token,
        mock=True,
        worker_label="worker-score-mock",
    )
    client = TestClient(app)

    # /health advertises 'score' capability out of the box
    auth = {"Authorization": f"Bearer {token}"}
    health = client.get("/health", headers=auth).json()
    assert "generate" in health["capabilities"]
    assert "score" in health["capabilities"]

    req = ClipScoreRequest(
        image=Image.new("RGB", (64, 64), (240, 140, 60)),
        prompt="a flame-tailed fox at twilight",
        style_adapter_id="pokemon-sdxl-lora",
        slot_label="Pokemon (0.8)",
        adapter_ids=("pokemon-sdxl-lora",),
        adapter_strengths=(0.8,),
    )
    payload = serialize_score_request(req)

    # Missing or invalid bearer token -> 401
    assert client.post("/v1/score", json=payload).status_code == 401
    wrong_resp = client.post(
        "/v1/score",
        json=payload,
        headers={"Authorization": "Bearer wrong"},
    )
    assert wrong_resp.status_code == 401

    # Valid authenticated request -> discrete JSON response (no SSE)
    resp = client.post("/v1/score", json=payload, headers=auth)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    body = resp.json()
    assert -1.0 <= body["clip_text_score"] <= 1.0
    assert body["clip_style_score"] is not None
    assert -1.0 <= body["clip_style_score"] <= 1.0
    assert body["scorer_model"] == "mock-clip-ViT-B-32"
    assert body["elapsed_seconds"] >= 0.0

    # Invalid payloads -> HTTP 400
    blank_prompt_resp = client.post("/v1/score", json={**payload, "prompt": "  "}, headers=auth)
    assert blank_prompt_resp.status_code == 400
    assert (
        client.post(
            "/v1/score",
            json={**payload, "style_centroid": [0.0, 0.0, 0.0]},
            headers=auth,
        ).status_code
        == 400
    )


def test_remote_worker_clip_scorer_fails_over_on_5xx_and_timeout(tmp_path: Path) -> None:
    registry = _make_registry(tmp_path)
    primary_ep = WorkerEndpoint(
        worker_id="wrk-primary",
        url="https://primary.example",
        token="tok-primary",
        label="Primary T4",
    )
    backup_ep = WorkerEndpoint(
        worker_id="wrk-backup",
        url="https://backup.example",
        token="tok-backup",
        label="Backup T4",
    )
    pool = WorkerPoolState(
        entries=(WorkerPoolEntry(endpoint=primary_ep), WorkerPoolEntry(endpoint=backup_ep)),
        active_worker_id="wrk-primary",
    )

    backup_app = create_worker_app(
        registry=registry,
        token="tok-backup",
        mock=True,
        worker_label="Backup T4",
    )
    backup_client = TestClient(backup_app)
    calls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url}")
        if request.url.host == "primary.example":
            return httpx.Response(502, json={"detail": "Bad gateway from dead tunnel"})
        forwarded = backup_client.post(
            request.url.path,
            content=request.content,
            headers=dict(request.headers),
        )
        return httpx.Response(
            forwarded.status_code,
            content=forwarded.content,
            headers={"content-type": forwarded.headers.get("content-type", "application/json")},
        )

    failovers: list[WorkerFailoverEvent] = []
    http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    scorer = RemoteWorkerClipScorer(
        pool,
        timeout_seconds=30.0,
        client=http_client,
        on_failover=failovers.append,
    )

    score_req = ClipScoreRequest(
        image=Image.new("RGB", (64, 64), (220, 150, 70)),
        prompt="a flame-tailed fox on a cliff",
        style_adapter_id="pokemon-sdxl-lora",
        adapter_ids=("pokemon-sdxl-lora",),
        adapter_strengths=(0.8,),
    )
    result = scorer.score(score_req)
    assert -1.0 <= result.clip_text_score <= 1.0
    assert result.clip_style_score is not None
    assert len(failovers) == 1
    assert failovers[0].from_worker_id == "wrk-primary"
    assert failovers[0].to_worker_id == "wrk-backup"
    assert scorer.pool_state.active_worker_id == "wrk-backup"
    assert len(calls) == 2

    # When all Workers time out, unified WorkerPoolExhaustedError is raised cleanly
    def _timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout")

    with httpx.Client(transport=httpx.MockTransport(_timeout_handler)) as dead_client:
        dead_scorer = RemoteWorkerClipScorer(
            pool,
            timeout_seconds=10.0,
            client=dead_client,
        )
        with pytest.raises(WorkerPoolExhaustedError) as exc_info:
            dead_scorer.score(score_req)
    assert len(exc_info.value.failures) == 2

    # Satisfy typing for Any import usage
    _: Any = result


def test_cli_benchmark_mock_runs_and_persists_metrics(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daedalus.cli import main as cli_main

    runs_dir = tmp_path / "cli_runs"
    exit_code = cli_main(
        [
            "benchmark",
            "--config",
            "configs/benchmark_styles.yaml",
            "--registry",
            "configs/registry.yaml",
            "--mock",
            "--max-prompts",
            "2",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0, captured.err
    assert "Benchmark Suite: style-tradeoff-suite-v1" in captured.out
    assert "SDXL Base" in captured.out
    assert "scores.csv" in captured.out
    assert "scores.json" in captured.out

    run_dirs = [p for p in runs_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    reloaded = load_run(run_dirs[0])
    assert reloaded.manifest.kind == "benchmark"
    assert reloaded.manifest.benchmark is not None
    assert len(reloaded.manifest.benchmark.rows) == 8
    assert (run_dirs[0] / "benchmark/scores.csv").is_file()
    assert (run_dirs[0] / "benchmark/scores.json").is_file()

    # Remote mode without --worker-url fails cleanly at boundary
    bad_code = cli_main(
        [
            "benchmark",
            "--config",
            "configs/benchmark_styles.yaml",
            "--registry",
            "configs/registry.yaml",
            "--mode",
            "remote",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    bad_cap = capsys.readouterr()
    assert bad_code == 1
    assert "--worker-url" in bad_cap.err


def test_studio_benchmark_api_and_offline_plotly_bundle(tmp_path: Path) -> None:
    import json

    from daedalus.ui import StudioConfig, create_studio_app

    runs_dir = tmp_path / "runs"
    showcase_dir = runs_dir / "showcase"
    config = StudioConfig(
        mode="mock",
        registry_path=Path("configs/registry.yaml"),
        runs_dir=runs_dir,
        showcase_dir=showcase_dir,
    )
    app = create_studio_app(config)
    client = TestClient(app)

    # Offline Plotly JS bundle served with JS content-type and cache headers
    plotly_resp = client.get("/api/vendor/plotly.min.js")
    assert plotly_resp.status_code == 200
    assert "javascript" in plotly_resp.headers["content-type"]
    assert "max-age" in plotly_resp.headers.get("cache-control", "")
    assert len(plotly_resp.content) > 500_000

    # List available benchmark suites from configs/
    suites_resp = client.get("/api/benchmark/suites")
    assert suites_resp.status_code == 200
    suites_data = suites_resp.json()
    assert suites_data["execution_available"] is True
    assert suites_data["mode"] == "mock"
    assert len(suites_data["suites"]) >= 1
    suite = next(
        (s for s in suites_data["suites"] if s["name"] == "style-tradeoff-suite-v1"),
        None,
    )
    assert suite is not None
    assert suite["prompts_count"] == 5
    assert suite["slots_count"] == 4

    # Stream NDJSON benchmark run (capped to 2 prompts for fast unit test)
    run_resp = client.post(
        "/api/benchmark/run",
        json={"suite_id": suite["id"], "max_prompts": 2},
    )
    assert run_resp.status_code == 200
    assert "ndjson" in run_resp.headers["content-type"]
    events = [json.loads(line) for line in run_resp.text.splitlines() if line.strip()]
    event_types = [ev["event"] for ev in events]
    assert event_types[0] == "benchmark_started"
    assert event_types.count("cell_completed") == 8
    assert event_types[-1] == "benchmark_saved"

    saved_ev = events[-1]
    assert len(saved_ev["aggregates"]) == 4
    assert all(a["sample_count"] == 2 for a in saved_ev["aggregates"])
    run_id = saved_ev["run_id"]

    # Saved Run is immediately listed in /api/runs and readable via /api/runs/{run_id}
    runs_list = client.get("/api/runs", params={"kind": "benchmark"}).json()
    assert any(r["run_id"] == run_id for r in runs_list["runs"])
    detail = client.get(f"/api/runs/{run_id}").json()
    assert detail["has_benchmark"] is True
    assert len(detail["benchmark"]["rows"]) == 8

    # Local CPU mode without remote Workers returns HTTP 503 with clear inline guidance
    local_app = create_studio_app(
        StudioConfig(
            mode="local",
            registry_path=Path("configs/registry.yaml"),
            runs_dir=tmp_path / "local_runs",
            showcase_dir=tmp_path / "local_runs/showcase",
        )
    )
    local_client = TestClient(local_app)
    local_suites = local_client.get("/api/benchmark/suites").json()
    assert local_suites["execution_available"] is False
    assert local_suites["unavailable_reason"]
    unavail_resp = local_client.post(
        "/api/benchmark/run",
        json={"suite_id": suite["id"]},
    )
    assert unavail_resp.status_code == 503
    assert "Worker" in unavail_resp.json()["detail"]

    # GPU mode without local [gpu]/CUDA returns clear HTTP 503
    gpu_app = create_studio_app(
        StudioConfig(
            mode="gpu",
            registry_path=Path("configs/registry.yaml"),
            runs_dir=tmp_path / "gpu_runs",
            showcase_dir=tmp_path / "gpu_runs/showcase",
        )
    )
    gpu_client = TestClient(gpu_app)
    gpu_suites = gpu_client.get("/api/benchmark/suites").json()
    assert gpu_suites["mode"] == "gpu"
    assert gpu_suites["execution_available"] is False
    assert gpu_client.post("/api/benchmark/run", json={"suite_id": suite["id"]}).status_code == 503


def test_remote_benchmark_shares_failover_pool_state_and_tracks_missing_centroids(
    tmp_path: Path,
) -> None:
    import json

    from daedalus.ui import StudioConfig, create_studio_app

    registry = _make_registry(None)
    bench_cfg = _make_benchmark_config()

    # Write suite + registry to tmp_path so Benchmark router discovers them
    reg_path = tmp_path / "configs" / "registry.yaml"
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(
        Path("configs/registry.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    suite_path = tmp_path / "configs" / "benchmark_mini.yaml"
    suite_path.write_text(
        Path("configs/benchmark_styles.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    worker2_app = create_worker_app(
        registry=registry,
        token="tok-2",
        mock=True,
        worker_label="backup-worker",
    )
    worker2_client = TestClient(worker2_app)
    w1_hits: list[str] = []
    w2_hits: list[str] = []

    def _dispatch(request: httpx.Request) -> httpx.Response:
        if request.url.host == "w1.local":
            w1_hits.append(request.url.path)
            raise httpx.ConnectError("Worker 1 down", request=request)
        w2_hits.append(request.url.path)
        res = worker2_client.request(
            request.method,
            request.url.path,
            content=request.content,
            headers=dict(request.headers),
        )
        return httpx.Response(
            status_code=res.status_code,
            headers=dict(res.headers),
            content=res.content,
            request=request,
        )

    pool_state = WorkerPoolState(
        entries=(
            WorkerPoolEntry(endpoint=WorkerEndpoint("w1", "http://w1.local", "tok-1", "W1")),
            WorkerPoolEntry(endpoint=WorkerEndpoint("w2", "http://w2.local", "tok-2", "W2")),
        ),
        active_worker_id="w1",
    )
    with httpx.Client(transport=httpx.MockTransport(_dispatch)) as http_client:
        store = WorkerPoolStore(
            initial_state=pool_state,
            client=http_client,
        )

        app = create_studio_app(
            StudioConfig(
                mode="local",
                registry_path=reg_path,
                runs_dir=tmp_path / "runs",
                showcase_dir=tmp_path / "runs/showcase",
            ),
            registry=registry,
            worker_pool=store,
        )
        client = TestClient(app)
        resp = client.post(
            "/api/benchmark/run",
            json={"suite_id": "benchmark_mini", "max_prompts": 1},
        )
        assert resp.status_code == 200
        events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        assert events[-1]["event"] == "benchmark_saved"
        # Worker 1 was hit ONCE during first /v1/generate, then deprioritized before /v1/score
        assert w1_hits == ["/v1/generate"]
        assert "/v1/score" in w2_hits
        assert store.state.active_worker_id == "w2"

        # Missing centroid adapters recorded in outcome & manifest metadata
        assert set(events[0]["missing_centroid_adapters"]) == {
            "pokemon-sdxl-lora",
            "lol-splash-sdxl-lora",
        }
        saved_run = events[-1]["run"]
        assert "pokemon-sdxl-lora" in saved_run["parameters"]["extra"]["missing_centroid_adapters"]

        # Strength > 1.0 rejected consistently on /v1/score
        from daedalus.evaluation.worker_routes import parse_score_request_payload

        sample_b64 = encode_image_base64_png(Image.new("RGB", (16, 16), (10, 20, 30)))
        with pytest.raises(EvaluationError, match=r"\[0\.0, 1\.0\]"):
            parse_score_request_payload(
                {
                    "image_png_base64": sample_b64,
                    "prompt": "test",
                    "adapters": [{"adapter_id": "pokemon-sdxl-lora", "strength": 1.5}],
                },
                registry,
            )

        # Also verify RemoteWorkerClipScorer sets WorkerFailoverEvent.slot_index = None (never -1)
        score_failovers: list[WorkerFailoverEvent] = []
        scorer = RemoteWorkerClipScorer(
            pool_state,
            client=http_client,
            on_failover=score_failovers.append,
        )
        _ = scorer.score(
            ClipScoreRequest(
                image=Image.new("RGB", (16, 16), (10, 20, 30)),
                prompt=bench_cfg.prompts[0].prompt,
            )
        )
    assert len(score_failovers) == 1
    assert score_failovers[0].slot_index is None


def test_run_benchmark_loads_centroids_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_benchmark must not load Style Adapter centroids twice via run_benchmark_stream."""
    import daedalus.evaluation.engine as engine_mod

    registry = _make_registry(tmp_path)
    config = _make_benchmark_config()
    adapter = MockAdapter(canvas_size=64)
    scorer = MockClipScorer()

    original_loader = engine_mod.load_suite_centroids
    call_count = 0

    def _counting_loader(*args: Any, **kwargs: Any) -> dict[str, tuple[float, ...]]:
        nonlocal call_count
        call_count += 1
        return original_loader(*args, **kwargs)

    monkeypatch.setattr(engine_mod, "load_suite_centroids", _counting_loader)

    outcome = run_benchmark(config, registry, adapter, scorer, max_prompts=1)
    assert len(outcome.cells) == len(config.slots)
    assert call_count == 1


def test_studio_benchmark_persists_partial_cells_when_worker_pool_exhausted(
    tmp_path: Path,
) -> None:
    """ADR-0003: partial Benchmark cells + aggregates must be saved before error on exhaustion."""
    import json

    from daedalus.runs import list_runs
    from daedalus.ui import StudioConfig, create_studio_app

    registry = _make_registry(tmp_path)
    reg_path = tmp_path / "configs" / "registry.yaml"
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    reg_path.write_text(
        Path("configs/registry.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    suite_path = tmp_path / "configs" / "benchmark_partial.yaml"
    suite_path.write_text(
        Path("configs/benchmark_styles.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    worker_app = create_worker_app(
        registry=registry,
        token="tok-1",
        mock=True,
        worker_label="W1",
    )
    worker_client = TestClient(worker_app)
    gen_count = 0

    def _dispatch(request: httpx.Request) -> httpx.Response:
        nonlocal gen_count
        if request.url.path == "/v1/generate":
            gen_count += 1
            if gen_count >= 3:
                raise httpx.ConnectError("All Workers disconnected on cell 3", request=request)
        res = worker_client.request(
            request.method,
            request.url.path,
            content=request.content,
            headers=dict(request.headers),
        )
        return httpx.Response(
            status_code=res.status_code,
            headers=dict(res.headers),
            content=res.content,
            request=request,
        )

    pool_state = WorkerPoolState(
        entries=(
            WorkerPoolEntry(endpoint=WorkerEndpoint("w1", "http://w1.local", "tok-1", "W1")),
        ),
        active_worker_id="w1",
    )
    runs_dir = tmp_path / "runs"
    showcase_dir = runs_dir / "showcase"
    with httpx.Client(transport=httpx.MockTransport(_dispatch)) as http_client:
        store = WorkerPoolStore(
            initial_state=pool_state,
            client=http_client,
        )

        app = create_studio_app(
            StudioConfig(
                mode="local",
                registry_path=reg_path,
                runs_dir=runs_dir,
                showcase_dir=showcase_dir,
            ),
            registry=registry,
            worker_pool=store,
        )
        client = TestClient(app)

        resp = client.post(
            "/api/benchmark/run",
            json={"suite_id": "benchmark_partial", "max_prompts": 1},
        )
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    event_types = [ev["event"] for ev in events]

    assert event_types.count("cell_completed") == 2
    assert "benchmark_saved" in event_types
    assert "error" in event_types
    saved_idx = event_types.index("benchmark_saved")
    error_idx = event_types.index("error")
    assert saved_idx < error_idx

    saved_ev = events[saved_idx]
    error_ev = events[error_idx]
    assert saved_ev["partial"] is True
    assert saved_ev["completed_cells"] == 2
    assert saved_ev["total_cells"] == 4
    assert saved_ev["run"]["title"].startswith("[Partial]")
    assert len(saved_ev["aggregates"]) == 2
    assert error_ev["partial_saved"] is True
    assert error_ev["saved_run_id"] == saved_ev["run_id"]
    assert error_ev["completed_cells"] == 2

    # Partial Benchmark artifacts exist on disk (manifest, scores.csv, scores.json, cell PNGs)
    persisted = list_runs(runs_dir=runs_dir, showcase_dir=showcase_dir)
    assert len(persisted) == 1
    rec = persisted[0]
    assert rec.manifest.run_id == saved_ev["run_id"]
    assert rec.manifest.title.startswith("[Partial]")
    assert "Partial Benchmark (2/4 cells completed)" in rec.manifest.notes
    assert rec.manifest.benchmark is not None
    assert len(rec.manifest.benchmark.rows) == 2
    assert len(rec.manifest.benchmark.slot_summaries) == 2
    assert (rec.root_dir / "benchmark/scores.csv").is_file()
    assert (rec.root_dir / "benchmark/scores.json").is_file()
    assert (rec.root_dir / "slots/slot_00.png").is_file()
    assert (rec.root_dir / "slots/slot_01.png").is_file()


def test_select_benchmark_slots_unit_cli_and_studio_api(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    from daedalus.cli import main as cli_main
    from daedalus.evaluation import select_benchmark_slots
    from daedalus.registry import load_benchmark_config, load_registry
    from daedalus.ui import StudioConfig, create_studio_app

    registry = load_registry("configs/registry.yaml")
    bench_cfg = load_benchmark_config("configs/benchmark_styles.yaml")

    # Domain helper: filter by indices (dedup + preserve suite order)
    by_idx = select_benchmark_slots(bench_cfg, slot_indices=[2, 0, 2])
    assert [s.label for s in by_idx.slots] == ["SDXL Base", "LoL Splash (0.8)"]

    # Domain helper: filter by label (case-insensitive) and 0-based index string
    by_sel = select_benchmark_slots(bench_cfg, slot_selectors=["pokemon (0.8)", "0"])
    assert [s.label for s in by_sel.slots] == ["SDXL Base", "Pokemon (0.8)"]

    # Domain helper validation errors
    with pytest.raises(EvaluationError):
        select_benchmark_slots(bench_cfg, slot_indices=[])
    with pytest.raises(EvaluationError):
        select_benchmark_slots(bench_cfg, slot_indices=[99])
    with pytest.raises(EvaluationError):
        select_benchmark_slots(bench_cfg, slot_selectors=["Nonexistent Slot"])

    # Engine: run_benchmark with slot_indices evaluates only selected Slots
    outcome = run_benchmark(
        bench_cfg,
        registry,
        MockAdapter(),
        MockClipScorer(),
        max_prompts=2,
        slot_indices=[0, 1],
    )
    assert [s.label for s in outcome.slots] == ["SDXL Base", "Pokemon (0.8)"]
    assert len(outcome.cells) == 4
    assert len(outcome.aggregates) == 2

    # CLI: repeatable --slot filters the evaluated Slots and persists only those
    cli_runs = tmp_path / "cli_subset_runs"
    rc = cli_main(
        [
            "benchmark",
            "--config",
            "configs/benchmark_styles.yaml",
            "--registry",
            "configs/registry.yaml",
            "--mock",
            "--max-prompts",
            "2",
            "--slot",
            "SDXL Base",
            "--slot",
            "2",
            "--runs-dir",
            str(cli_runs),
        ]
    )
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert "slots=2" in out.out
    assert "LoL Splash (0.8)" in out.out
    assert "Pokemon (0.8)" not in out.out
    saved_dirs = [p for p in cli_runs.iterdir() if p.is_dir()]
    assert len(saved_dirs) == 1
    cli_run = load_run(saved_dirs[0])
    assert [s.slot.label for s in cli_run.manifest.slots] == ["SDXL Base", "LoL Splash (0.8)"]

    # Invalid CLI --slot returns non-zero with clear stderr message
    bad_rc = cli_main(
        [
            "benchmark",
            "--config",
            "configs/benchmark_styles.yaml",
            "--registry",
            "configs/registry.yaml",
            "--mock",
            "--slot",
            "Does Not Exist",
            "--runs-dir",
            str(cli_runs),
        ]
    )
    bad_out = capsys.readouterr()
    assert bad_rc == 1
    assert "Unknown Benchmark Slot" in bad_out.err

    # Studio API: selected_slot_indices filters execution and rejects invalid payloads cleanly
    ui_runs = tmp_path / "ui_subset_runs"
    app = create_studio_app(
        StudioConfig(
            mode="mock",
            registry_path=Path("configs/registry.yaml"),
            runs_dir=ui_runs,
            showcase_dir=ui_runs / "showcase",
        )
    )
    client = TestClient(app)

    bad_api = client.post(
        "/api/benchmark/run",
        json={"suite_id": "benchmark_styles", "selected_slot_indices": []},
    )
    assert bad_api.status_code == 400

    bad_api_oob = client.post(
        "/api/benchmark/run",
        json={"suite_id": "benchmark_styles", "selected_slot_indices": [0, 9]},
    )
    assert bad_api_oob.status_code == 400

    ok_api = client.post(
        "/api/benchmark/run",
        json={
            "suite_id": "benchmark_styles",
            "max_prompts": 2,
            "selected_slot_indices": [0, 3],
        },
    )
    assert ok_api.status_code == 200
    events = [json.loads(line) for line in ok_api.text.splitlines() if line.strip()]
    assert events[0]["event"] == "benchmark_started"
    assert events[0]["total_slots"] == 2
    assert events[0]["total_cells"] == 4
    assert sum(1 for ev in events if ev["event"] == "cell_completed") == 4
    saved_ev = events[-1]
    assert saved_ev["event"] == "benchmark_saved"
    assert sorted(a["slot_label"] for a in saved_ev["aggregates"]) == [
        "Pokemon + LoL Blend (0.5 / 0.5)",
        "SDXL Base",
    ]


def test_run_benchmark_injects_trigger_words_for_generation_but_scores_raw_prompt(
    tmp_path: Path,
) -> None:
    from daedalus.inference import SlotGenerationRequest, SlotGenerationResult

    registry = _make_registry(tmp_path)
    config = _make_benchmark_config()

    seen_gen_prompts: list[tuple[str, str]] = []
    seen_score_prompts: list[tuple[str, str]] = []

    def _spy_gen(req: SlotGenerationRequest) -> SlotGenerationResult:
        seen_gen_prompts.append((req.slot.label, req.prompt))
        return SlotGenerationResult(
            slot=req.slot,
            image=Image.new("RGB", (64, 64), (90, 120, 150)),
            worker_label="spy-gen",
        )

    class _SpyScorer(MockClipScorer):
        def score(self, request: ClipScoreRequest) -> Any:
            seen_score_prompts.append((request.slot_label, request.prompt))
            return super().score(request)

    outcome = run_benchmark(config, registry, _spy_gen, _SpyScorer(), max_prompts=1)
    assert len(outcome.cells) == 4
    raw_prompt = config.prompts[0].prompt
    by_label = dict(seen_gen_prompts)
    assert by_label["SDXL Base"] == raw_prompt
    assert by_label["Pokemon (0.8)"] == f"pokemon style illustration, {raw_prompt}"
    assert by_label["LoL Splash (0.8)"] == f"league champion splash art, {raw_prompt}"
    assert (
        by_label["Pokemon + LoL Blend (0.5 / 0.5)"]
        == f"pokemon style illustration, league champion splash art, {raw_prompt}"
    )
    # CLIP text adherence scores every Slot against the exact neutral benchmark prompt
    assert all(prompt == raw_prompt for _label, prompt in seen_score_prompts)


def test_stream_benchmark_and_save_run_complete_failover_vram_eviction_and_partial(
    tmp_path: Path,
) -> None:
    from daedalus.evaluation import (
        BenchmarkCellCompletedEvent,
        BenchmarkFailedEvent,
        BenchmarkFailoverEvent,
        BenchmarkRunSavedEvent,
        BenchmarkStartedEvent,
        ClipScoreResult,
        stream_benchmark_and_save_run,
    )
    from daedalus.inference import SdxlCudaAdapter, SlotGenerationRequest, SlotGenerationResult
    from daedalus.workers import GpuBackendCache, WorkerFailure

    registry = _make_registry(tmp_path)
    config = _make_benchmark_config()

    # 1. Complete run with GpuBackendCache VRAM eviction between SDXL generation and CLIP scoring
    #    plus failover event draining via WorkerPoolStore.
    lifecycle_trace: list[str] = []

    class _TrackingSdxlAdapter(SdxlCudaAdapter):
        def __init__(self, *, base_model: BaseModel) -> None:
            super().__init__(base_model=base_model, worker_label="gpu-track")
            self._loaded = False

        @property
        def is_loaded(self) -> bool:
            return self._loaded

        def unload_pipeline(self) -> None:
            if self._loaded:
                self._loaded = False
                lifecycle_trace.append("evict_sdxl")

        def generate_slot(self, request: SlotGenerationRequest) -> SlotGenerationResult:
            self._loaded = True
            lifecycle_trace.append(f"gen:{request.slot.slot_index}")
            return SlotGenerationResult(
                slot=request.slot,
                image=Image.new("RGB", (64, 64), (50 + request.slot.slot_index * 40, 100, 140)),
                worker_label=self.label,
            )

    class _TrackingClipScorer(OpenClipScorer):
        def __init__(self) -> None:
            super().__init__()
            self._loaded = False

        @property
        def is_loaded(self) -> bool:
            return self._loaded

        def unload(self) -> None:
            if self._loaded:
                self._loaded = False
                lifecycle_trace.append("evict_clip")

        def score(self, request: ClipScoreRequest) -> ClipScoreResult:
            self._loaded = True
            lifecycle_trace.append(f"score:{request.slot_label}")
            return ClipScoreResult(
                clip_text_score=0.32,
                clip_style_score=0.28,
                scorer_model="tracking-clip",
            )

    gpu_cache = GpuBackendCache(
        adapter_factory=lambda bm: _TrackingSdxlAdapter(base_model=bm),
        scorer_factory=_TrackingClipScorer,
    )
    tracking_adapter = gpu_cache.get_sdxl_adapter(registry.base_models[0])
    tracking_scorer = gpu_cache.get_clip_scorer()

    pool_store = WorkerPoolStore()
    failover_injected = False

    def _adapter_with_failover(req: SlotGenerationRequest) -> SlotGenerationResult:
        nonlocal failover_injected
        if not failover_injected and req.slot.slot_index == 1:
            failover_injected = True
            pool_store.record_failover(
                WorkerFailoverEvent(
                    from_worker_id="w1",
                    from_worker_label="Worker 1",
                    to_worker_id="w2",
                    to_worker_label="Worker 2",
                    reason="HTTP 502",
                    slot_index=None,
                )
            )
        return tracking_adapter.generate_slot(req)

    complete_dir = tmp_path / "bench_complete"
    complete_events = list(
        stream_benchmark_and_save_run(
            config,
            registry,
            _adapter_with_failover,
            tracking_scorer,
            runs_dir=complete_dir,
            max_prompts=1,
            slot_indices=[0, 1],
            execution_mode="gpu",
            worker_pool=pool_store,
            gpu_cache=gpu_cache,
        )
    )
    assert [type(ev) for ev in complete_events] == [
        BenchmarkStartedEvent,
        BenchmarkCellCompletedEvent,
        BenchmarkFailoverEvent,
        BenchmarkCellCompletedEvent,
        BenchmarkRunSavedEvent,
    ]
    # VRAM eviction interleaved cleanly: gen:0 -> evict_sdxl -> score -> evict_clip -> gen:1 ...
    assert lifecycle_trace == [
        "gen:0",
        "evict_sdxl",
        "score:SDXL Base",
        "evict_clip",
        "gen:1",
        "evict_sdxl",
        "score:Pokemon (0.8)",
    ]
    saved_complete = complete_events[-1]
    assert isinstance(saved_complete, BenchmarkRunSavedEvent)
    assert saved_complete.partial is False
    assert saved_complete.completed_cells == 2
    assert (saved_complete.record.root_dir / "benchmark/scores.csv").is_file()
    assert (saved_complete.record.root_dir / "benchmark/scores.json").is_file()

    # 2. Mid-suite WorkerPoolExhaustedError persists [Partial] Benchmark Run + scores before failure
    gen_calls = 0

    def _fail_on_third_cell(req: SlotGenerationRequest) -> SlotGenerationResult:
        nonlocal gen_calls
        gen_calls += 1
        if gen_calls >= 3:
            raise WorkerPoolExhaustedError(
                (WorkerFailure("w1", "Worker 1", "http://w1.local", "tunnel dropped"),),
                operation_label="Slot generation",
            )
        return SlotGenerationResult(
            slot=req.slot,
            image=Image.new("RGB", (64, 64), (70, 110, 150)),
            worker_label="Worker 1",
        )

    partial_dir = tmp_path / "bench_partial"
    partial_events = list(
        stream_benchmark_and_save_run(
            config,
            registry,
            _fail_on_third_cell,
            MockClipScorer(),
            runs_dir=partial_dir,
            max_prompts=2,
            slot_indices=[0, 1],
            execution_mode="remote",
        )
    )
    assert [type(ev) for ev in partial_events] == [
        BenchmarkStartedEvent,
        BenchmarkCellCompletedEvent,
        BenchmarkCellCompletedEvent,
        BenchmarkRunSavedEvent,
        BenchmarkFailedEvent,
    ]
    partial_saved = partial_events[-2]
    partial_failed = partial_events[-1]
    assert isinstance(partial_saved, BenchmarkRunSavedEvent)
    assert isinstance(partial_failed, BenchmarkFailedEvent)
    assert partial_saved.partial is True
    assert partial_saved.completed_cells == 2
    assert partial_saved.total_cells == 4
    assert partial_failed.partial_saved is True
    assert partial_failed.saved_run_id == partial_saved.record.manifest.run_id
    assert "tunnel dropped" in partial_failed.detail

    reloaded_partial = load_run(partial_saved.record.root_dir)
    assert reloaded_partial.manifest.title.startswith("[Partial]")
    assert reloaded_partial.manifest.benchmark is not None
    assert len(reloaded_partial.manifest.benchmark.rows) == 2
    assert (reloaded_partial.root_dir / "benchmark/scores.csv").is_file()
    assert (reloaded_partial.root_dir / "benchmark/scores.json").is_file()

    # 3. Immediate failure on cell 1 persists nothing (partial_saved=False)
    def _fail_cell_one(_req: SlotGenerationRequest) -> SlotGenerationResult:
        raise WorkerPoolExhaustedError(
            (WorkerFailure("w1", "Worker 1", "http://w1.local", "unreachable"),),
            operation_label="Slot generation",
        )

    zero_dir = tmp_path / "bench_zero"
    zero_events = list(
        stream_benchmark_and_save_run(
            config,
            registry,
            _fail_cell_one,
            MockClipScorer(),
            runs_dir=zero_dir,
            max_prompts=1,
            slot_indices=[0, 1],
            execution_mode="remote",
        )
    )
    assert [type(ev) for ev in zero_events] == [
        BenchmarkStartedEvent,
        BenchmarkFailedEvent,
    ]
    zero_failed = zero_events[-1]
    assert isinstance(zero_failed, BenchmarkFailedEvent)
    assert zero_failed.partial_saved is False
    assert zero_failed.saved_run_id is None
    assert zero_failed.completed_cells == 0
    assert not zero_dir.exists() or list(zero_dir.iterdir()) == []


def test_stream_benchmark_corrupt_centroid_emits_failed_event_cleanly(tmp_path: Path) -> None:
    """S5 regression: corrupt centroid JSON yields BenchmarkFailedEvent instead of crashing."""
    from daedalus.evaluation import BenchmarkFailedEvent, stream_benchmark_and_save_run

    registry = _make_registry(tmp_path)
    (tmp_path / "pokemon_centroid.json").write_text("{not valid json!!!", encoding="utf-8")
    config = _make_benchmark_config()

    events = list(
        stream_benchmark_and_save_run(
            config,
            registry,
            MockAdapter(canvas_size=64),
            MockClipScorer(),
            runs_dir=tmp_path / "runs",
            max_prompts=1,
            slot_indices=[0, 1],
            execution_mode="mock",
        )
    )
    assert len(events) == 1
    assert isinstance(events[0], BenchmarkFailedEvent)
    assert events[0].partial_saved is False
    assert events[0].completed_cells == 0
    assert events[0].detail


def test_plan_benchmark_and_stream_with_apply_trigger_words_toggle(tmp_path: Path) -> None:
    """plan_benchmark builds BenchmarkPlan consumed by stream/run with trigger toggle."""
    from daedalus.evaluation import (
        BenchmarkPlan,
        BenchmarkRunSavedEvent,
        BenchmarkStartedEvent,
        plan_benchmark,
        stream_benchmark_and_save_run,
    )
    from daedalus.inference import SlotGenerationRequest, SlotGenerationResult

    registry = _make_registry(tmp_path)
    config = _make_benchmark_config()

    plan_off = plan_benchmark(
        config,
        registry,
        max_prompts=1,
        slot_indices=[0, 1],
        centroid_base_dir=tmp_path,
        apply_trigger_words=False,
    )
    assert isinstance(plan_off, BenchmarkPlan)
    assert plan_off.apply_trigger_words is False
    assert plan_off.total_prompts == 1
    assert plan_off.total_slots == 2
    assert plan_off.total_cells == 2
    assert plan_off.missing_centroid_adapters == ()
    assert "pokemon-sdxl-lora" in plan_off.centroids_map
    assert [s.apply_trigger_words for s in plan_off.slots] == [False, False]

    seen_off: list[SlotGenerationRequest] = []

    def _capture_adapter(req: SlotGenerationRequest) -> SlotGenerationResult:
        seen_off.append(req)
        return SlotGenerationResult(
            slot=req.slot,
            image=Image.new("RGB", (64, 64), (30, 60, 90)),
            worker_label="capture-mock",
        )

    stream_events = list(run_benchmark_stream(plan_off, None, _capture_adapter, MockClipScorer()))
    assert len(stream_events) == 2
    assert len(seen_off) == 2
    assert all(req.apply_trigger_words is False for req in seen_off)
    # Trigger word must NOT be prepended when apply_trigger_words=False
    assert "pokemon style illustration" not in seen_off[1].prompt.lower()
    assert seen_off[1].prompt == config.prompts[0].prompt

    # Contrast: plan_benchmark with default apply_trigger_words=True DOES prepend trigger word
    plan_on = plan_benchmark(
        config,
        registry,
        max_prompts=1,
        slot_indices=[0, 1],
        centroid_base_dir=tmp_path,
    )
    seen_on: list[SlotGenerationRequest] = []

    def _capture_on(req: SlotGenerationRequest) -> SlotGenerationResult:
        seen_on.append(req)
        return SlotGenerationResult(
            slot=req.slot,
            image=Image.new("RGB", (64, 64), (60, 90, 120)),
            worker_label="capture-mock",
        )

    list(run_benchmark_stream(plan_on, None, _capture_on, MockClipScorer()))
    assert seen_on[1].apply_trigger_words is True
    assert seen_on[1].prompt.startswith("pokemon style illustration, ")

    # Streaming and saving a precomputed BenchmarkPlan persists apply_trigger_words=False
    saved_events = list(
        stream_benchmark_and_save_run(
            plan_off,
            None,
            MockAdapter(canvas_size=64),
            MockClipScorer(),
            runs_dir=tmp_path / "bench_runs",
            execution_mode="mock",
        )
    )
    started = next(ev for ev in saved_events if isinstance(ev, BenchmarkStartedEvent))
    saved = next(ev for ev in saved_events if isinstance(ev, BenchmarkRunSavedEvent))
    assert started.apply_trigger_words is False
    reloaded = load_run(saved.record.root_dir)
    assert reloaded.manifest.parameters.apply_trigger_words is False
    assert [s.slot.apply_trigger_words for s in reloaded.manifest.slots] == [False, False]


def test_stream_benchmark_raw_config_rejects_non_bool_apply_trigger_words(tmp_path: Path) -> None:
    """Raw BenchmarkConfig streaming preserves the boolean guard on apply_trigger_words."""
    from typing import Any, cast

    from daedalus.evaluation import stream_benchmark_and_save_run

    registry = _make_registry(tmp_path)
    config = _make_benchmark_config()
    with pytest.raises(EvaluationError, match="apply_trigger_words must be a boolean"):
        list(
            stream_benchmark_and_save_run(
                config,
                registry,
                MockAdapter(canvas_size=64),
                MockClipScorer(),
                runs_dir=tmp_path / "invalid_trigger_runs",
                max_prompts=1,
                slot_indices=[0],
                apply_trigger_words=cast(Any, "no"),
            )
        )
