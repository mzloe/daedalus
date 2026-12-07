"""Unit and integration tests for the unified daedalus.workers module (ADR-0001, ADR-0003)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from daedalus.cli.main import _setup_benchmark_backends
from daedalus.evaluation import (
    ClipScoreRequest,
    ClipScoreResult,
    OpenClipScorer,
    RemoteWorkerClipScorer,
)
from daedalus.inference import (
    RemoteWorkerAdapter,
    ResolvedSlot,
    SdxlCudaAdapter,
    SlotGenerationRequest,
    SlotGenerationResult,
    create_worker_app,
)
from daedalus.registry import ArtifactSource, BaseModel, Registry, StyleAdapter
from daedalus.workers import (
    GpuBackendCache,
    WorkerEndpoint,
    WorkerFailoverEvent,
    WorkerHealth,
    WorkerPoolEntry,
    WorkerPoolExhaustedError,
    WorkerPoolState,
    WorkerPoolStore,
    add_worker_to_pool,
    decode_image_base64_png,
    encode_image_base64_png,
    image_to_png_data_url,
    post_worker_json_with_failover,
)


def _sample_registry() -> Registry:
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
    adapter = StyleAdapter(
        id="pokemon-sdxl-lora",
        name="Pokemon Illustration Style",
        base_model_id="sdxl-base-a",
        default_strength=0.8,
        source=ArtifactSource(kind="local", location="checkpoints/pokemon.safetensors"),
    )
    return Registry(
        base_models=(base_a, base_b),
        style_adapters=(adapter,),
        scratch_checkpoints=(),
    )


def test_worker_pool_store_concurrency_and_failover_draining() -> None:
    store = WorkerPoolStore()
    worker_count = 16
    failover_count = 40

    def _register_worker(idx: int) -> None:
        ep = WorkerEndpoint(
            worker_id=f"w-{idx:02d}",
            url=f"https://w{idx:02d}.example",
            token=f"tok-{idx:02d}",
            label=f"Worker {idx}",
        )
        health = WorkerHealth(healthy=True, status_code=200, latency_ms=float(idx), mode="mock")
        store.mutate(lambda state: add_worker_to_pool(state, ep, health))

    def _emit_failover(idx: int) -> None:
        store.record_failover(
            WorkerFailoverEvent(
                from_worker_id=f"w-{idx % 4:02d}",
                from_worker_label=f"Worker {idx % 4}",
                to_worker_id=f"w-{(idx + 1) % 4:02d}",
                to_worker_label=f"Worker {(idx + 1) % 4}",
                reason=f"timeout-{idx}",
                slot_index=idx % 3,
            )
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        add_futs = [pool.submit(_register_worker, i) for i in range(worker_count)]
        fo_futs = [pool.submit(_emit_failover, i) for i in range(failover_count)]
        for fut in [*add_futs, *fo_futs]:
            fut.result()

    snap = store.snapshot()
    assert len(snap.entries) == worker_count
    assert snap.active_worker_id is not None

    drained = store.drain_failovers()
    assert len(drained) == failover_count
    assert {ev.reason for ev in drained} == {f"timeout-{i}" for i in range(failover_count)}
    # Second drain is cleanly empty
    assert store.drain_failovers() == ()


def test_shared_worker_pool_store_syncs_generate_and_score_without_closures() -> None:
    registry = _sample_registry()
    worker2_app = create_worker_app(
        registry=registry,
        token="tok-2",
        mock=True,
        worker_label="Backup T4",
    )
    worker2_client = TestClient(worker2_app)
    hits: list[tuple[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        hits.append((str(request.url.host), request.url.path))
        if request.url.host == "w1.example":
            raise httpx.ConnectError("Worker 1 disconnected", request=request)
        resp = worker2_client.request(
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

    endpoints = (
        WorkerEndpoint("w1", "http://w1.example", "tok-1", "Primary T4"),
        WorkerEndpoint("w2", "http://w2.example", "tok-2", "Backup T4"),
    )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as http_client:
        store = WorkerPoolStore(endpoints, client=http_client)
        gen_adapter = RemoteWorkerAdapter(store, timeout_seconds=30.0)
        clip_scorer = RemoteWorkerClipScorer(store, timeout_seconds=30.0)

        assert gen_adapter.pool_store is store
        assert clip_scorer.pool_store is store
        assert not hasattr(gen_adapter, "set_pool_state")
        assert not hasattr(clip_scorer, "set_pool_state")

        slot = ResolvedSlot(slot_index=0, label="SDXL Base A", base_model=registry.base_models[0])
        gen_result = gen_adapter.generate_slot(
            SlotGenerationRequest(
                slot=slot,
                prompt="a sunlit marble observatory",
                negative_prompt="",
                seed=42,
                steps=12,
                guidance_scale=7.5,
                resolution=768,
                capture_strip=False,
            )
        )
        score_result = clip_scorer.score(
            ClipScoreRequest(
                image=gen_result.image,
                prompt="a sunlit marble observatory",
            )
        )

    assert gen_result.worker_label == "Backup T4"
    assert -1.0 <= score_result.clip_text_score <= 1.0
    # Generate hit w1 (failed) -> w2 (ok); Score went straight to w2 with ZERO retry on w1!
    assert hits == [
        ("w1.example", "/v1/generate"),
        ("w2.example", "/v1/generate"),
        ("w2.example", "/v1/score"),
    ]
    assert store.state.active_worker_id == "w2"
    assert clip_scorer.pool_state.active_worker_id == "w2"

    drained = store.drain_failovers()
    assert len(drained) == 1
    assert drained[0].from_worker_id == "w1"
    assert drained[0].to_worker_id == "w2"
    assert drained[0].slot_index == 0
    assert store.drain_failovers() == ()


def test_post_worker_json_with_failover_three_workers_non_retriable_and_exhaustion() -> None:
    pool = WorkerPoolState(
        entries=(
            WorkerPoolEntry(WorkerEndpoint("w1", "https://w1.example", "tok-1", "W1")),
            WorkerPoolEntry(WorkerEndpoint("w2", "https://w2.example", "tok-2", "W2")),
            WorkerPoolEntry(WorkerEndpoint("w3", "https://w3.example", "tok-3", "W3")),
        ),
        active_worker_id="w1",
    )
    attempted: list[str] = []

    def _cascade_handler(request: httpx.Request) -> httpx.Response:
        attempted.append(str(request.url.host))
        if request.url.host == "w1.example":
            raise httpx.ReadTimeout("w1 slow", request=request)
        if request.url.host == "w2.example":
            return httpx.Response(503, json={"detail": "w2 busy"}, request=request)
        return httpx.Response(
            200,
            json={"ok": True, "worker_label": "W3"},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(_cascade_handler)) as client:
        resp = post_worker_json_with_failover(
            pool,
            path="/v1/test",
            payload={"x": 1},
            timeout_seconds=15.0,
            client=client,
            operation_label="Probe op",
        )

    assert attempted == ["w1.example", "w2.example", "w3.example"]
    assert resp.endpoint.worker_id == "w3"
    assert resp.data["ok"] is True
    assert resp.pool_state.active_worker_id == "w3"
    assert [(ev.from_worker_id, ev.to_worker_id) for ev in resp.failovers] == [
        ("w1", "w2"),
        ("w2", "w3"),
    ]

    # Non-retriable HTTP 400 fails immediately without failing over to w2/w3
    bad_attempts: list[str] = []

    def _bad_req_handler(request: httpx.Request) -> httpx.Response:
        bad_attempts.append(str(request.url.host))
        return httpx.Response(400, json={"detail": "bad prompt"}, request=request)

    with (
        httpx.Client(transport=httpx.MockTransport(_bad_req_handler)) as client,
        pytest.raises(ValueError, match="bad prompt"),
    ):
        post_worker_json_with_failover(
            pool,
            path="/v1/test",
            payload={},
            timeout_seconds=15.0,
            client=client,
            non_retriable_error=lambda _ep, _st, detail: ValueError(detail),
        )
    assert bad_attempts == ["w1.example"]

    # Unified WorkerPoolExhaustedError when all Workers fail or pool is empty
    def _all_fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"detail": "tunnel closed"}, request=request)

    with (
        httpx.Client(transport=httpx.MockTransport(_all_fail_handler)) as client,
        pytest.raises(WorkerPoolExhaustedError) as exc_info,
    ):
        post_worker_json_with_failover(
            pool,
            path="/v1/test",
            payload={},
            timeout_seconds=15.0,
            client=client,
            operation_label="CLIP score request",
        )
    assert len(exc_info.value.failures) == 3
    assert "CLIP score request" in str(exc_info.value)

    with pytest.raises(WorkerPoolExhaustedError, match="No remote GPU Workers"):
        post_worker_json_with_failover(
            WorkerPoolState(),
            path="/v1/test",
            payload={},
            timeout_seconds=15.0,
        )


def test_png_codec_roundtrip_data_url_and_invalid_inputs() -> None:
    rgb = Image.new("RGB", (24, 16), (34, 128, 220))
    rgb.putpixel((3, 5), (255, 10, 40))

    encoded = encode_image_base64_png(rgb)
    decoded = decode_image_base64_png(encoded)
    assert decoded.mode == "RGB"
    assert decoded.size == (24, 16)
    assert decoded.getpixel((0, 0)) == (34, 128, 220)
    assert decoded.getpixel((3, 5)) == (255, 10, 40)

    # Non-RGB source (RGBA) normalizes cleanly to RGB on decode
    rgba = Image.new("RGBA", (12, 12), (90, 100, 110, 255))
    decoded_rgba = decode_image_base64_png(encode_image_base64_png(rgba))
    assert decoded_rgba.mode == "RGB"
    assert decoded_rgba.getpixel((0, 0)) == (90, 100, 110)

    data_url = image_to_png_data_url(rgb)
    assert data_url.startswith("data:image/png;base64,")
    from_url = decode_image_base64_png(data_url.removeprefix("data:image/png;base64,"))
    assert from_url.getpixel((3, 5)) == (255, 10, 40)

    for bad in ("", "   ", "not-valid-base64!!!", "YWJjZGVm"):
        with pytest.raises(ValueError):
            decode_image_base64_png(bad)


def test_gpu_backend_cache_vram_eviction_across_sdxl_clip_and_cli_path() -> None:
    registry = _sample_registry()
    base_a, base_b = registry.base_models
    events: list[str] = []

    class _TrackingSdxlAdapter(SdxlCudaAdapter):
        def __init__(self, *, base_model: BaseModel) -> None:
            super().__init__(base_model=base_model, worker_label=f"gpu-{base_model.id}")
            self._loaded_flag = False

        @property
        def is_loaded(self) -> bool:
            return self._loaded_flag

        def preload(self) -> None:
            self._loaded_flag = True
            events.append(f"load:{self.config.base_model_id}")

        def unload_pipeline(self) -> None:
            if self._loaded_flag:
                self._loaded_flag = False
                events.append(f"unload_pipeline:{self.config.base_model_id}")

        def generate_slot(self, request: SlotGenerationRequest) -> SlotGenerationResult:
            if not self._loaded_flag:
                self._loaded_flag = True
                events.append(f"load:{self.config.base_model_id}")
            return SlotGenerationResult(
                slot=request.slot,
                image=Image.new("RGB", (64, 64), (20, 40, 60)),
                worker_label=self.label,
            )

    class _TrackingClipScorer(OpenClipScorer):
        def __init__(self) -> None:
            super().__init__()
            self._loaded_flag = False

        @property
        def is_loaded(self) -> bool:
            return self._loaded_flag

        def unload(self) -> None:
            if self._loaded_flag:
                self._loaded_flag = False
                events.append("unload_clip")

        def score(self, request: ClipScoreRequest) -> ClipScoreResult:
            if not self._loaded_flag:
                self._loaded_flag = True
                events.append("load_clip")
            return ClipScoreResult(clip_text_score=0.33, scorer_model=self.model_name)

    cache = GpuBackendCache(
        adapter_factory=lambda bm: _TrackingSdxlAdapter(base_model=bm),
        scorer_factory=_TrackingClipScorer,
    )

    # 1. Direct cache switching: SDXL Base A -> SDXL Base B -> CLIP -> SDXL Base A
    adapter_a = cache.get_sdxl_adapter(base_a)
    adapter_a.preload()
    assert adapter_a.is_loaded is True

    adapter_b = cache.get_sdxl_adapter(base_b)
    assert adapter_a.is_loaded is False
    adapter_b.preload()
    assert adapter_b.is_loaded is True

    clip = cache.get_clip_scorer()
    assert adapter_b.is_loaded is False  # unload_pipeline() evicted Base B before CLIP!
    clip.score(ClipScoreRequest(image=Image.new("RGB", (32, 32)), prompt="a castle"))
    assert clip.is_loaded is True

    _ = cache.get_sdxl_adapter(base_a)
    assert clip.is_loaded is False  # unload() evicted CLIP before switching back to SDXL!

    assert events == [
        "load:sdxl-base-a",
        "unload_pipeline:sdxl-base-a",
        "load:sdxl-base-b",
        "unload_pipeline:sdxl-base-b",
        "load_clip",
        "unload_clip",
    ]

    # 2. CLI path (`_setup_benchmark_backends`) shares GpuBackendCache and evicts VRAM cleanly
    events.clear()
    slot_a = ResolvedSlot(slot_index=0, label="Base A", base_model=base_a)
    slot_b = ResolvedSlot(slot_index=1, label="Base B", base_model=base_b)
    cli_args = argparse.Namespace(mock=False, mode="gpu", worker_url=None, worker_token=None)

    cli_adapter, cli_scorer, cli_mode = _setup_benchmark_backends(
        cli_args,
        registry,
        (slot_a, slot_b),
        gpu_cache=cache,
    )
    assert cli_mode == "gpu"
    assert callable(cli_adapter)

    req_a = SlotGenerationRequest(
        slot=slot_a,
        prompt="a fox",
        negative_prompt="",
        seed=1,
        steps=10,
        guidance_scale=7.5,
        resolution=768,
        capture_strip=False,
    )
    req_b = SlotGenerationRequest(
        slot=slot_b,
        prompt="a fox",
        negative_prompt="",
        seed=1,
        steps=10,
        guidance_scale=7.5,
        resolution=768,
        capture_strip=False,
    )
    res_a: Any = cli_adapter(req_a)
    res_b: Any = cli_adapter(req_b)
    assert res_a.worker_label == "gpu-sdxl-base-a"
    assert res_b.worker_label == "gpu-sdxl-base-b"

    # Switching from SDXL generation to CLIP scoring through the shared cache evicts Base B
    cache.get_clip_scorer().score(ClipScoreRequest(image=res_b.image, prompt="a fox"))
    assert cli_scorer.is_loaded is True
    cache.unload_all()
    assert cli_scorer.is_loaded is False

    assert events == [
        "load:sdxl-base-a",
        "unload_pipeline:sdxl-base-a",
        "load:sdxl-base-b",
        "unload_pipeline:sdxl-base-b",
        "load_clip",
        "unload_clip",
    ]


def test_gpu_cache_lazy_resolution_and_read_only_probes_do_not_evict_vram(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S1 regression: read-only probes and lazy backend resolution must not evict warm SDXL."""
    from daedalus.ui.records import StudioConfig
    from daedalus.ui.routers.common import (
        probe_benchmark_availability,
        probe_compare_availability,
        resolve_benchmark_backends,
    )

    registry = _sample_registry()
    base_a, base_b = registry.base_models
    evictions: list[str] = []

    class _WarmSdxl(SdxlCudaAdapter):
        def __init__(self, *, base_model: BaseModel) -> None:
            super().__init__(base_model=base_model, worker_label=f"gpu-{base_model.id}")
            self._loaded = False

        @property
        def is_loaded(self) -> bool:
            return self._loaded

        def preload(self) -> None:
            self._loaded = True

        def unload_pipeline(self) -> None:
            if self._loaded:
                self._loaded = False
                evictions.append(self.config.base_model_id)

    class _DummyClip(OpenClipScorer):
        pass

    cache = GpuBackendCache(
        adapter_factory=lambda bm: _WarmSdxl(base_model=bm),
        scorer_factory=_DummyClip,
    )
    adapter_a = cache.get_sdxl_adapter(base_a)
    adapter_a.preload()
    assert adapter_a.is_loaded is True

    monkeypatch.setattr(
        "daedalus.ui.routers.common.probe_cuda_sdxl_availability",
        lambda: (True, None),
    )
    monkeypatch.setattr(
        "daedalus.ui.routers.common.probe_openclip_availability",
        lambda: (True, None),
    )
    cfg = StudioConfig(
        mode="gpu",
        registry_path=tmp_path / "registry.yaml",
        runs_dir=tmp_path / "runs",
        showcase_dir=tmp_path / "runs/showcase",
    )

    # Read-only probes (used by /api/compare/plan and /api/benchmark/suites) never touch VRAM
    assert probe_compare_availability(cfg, registry)[0] is True
    assert probe_benchmark_availability(cfg, registry)[0] is True
    assert adapter_a.is_loaded is True
    assert evictions == []

    # Resolving multi-slot benchmark backends does NOT evict warm SDXL Base A before cell 1 runs
    slot_a = ResolvedSlot(slot_index=0, label="Base A", base_model=base_a)
    slot_b = ResolvedSlot(slot_index=1, label="Base B", base_model=base_b)
    _, _, mode, reason = resolve_benchmark_backends(
        cfg,
        registry,
        slots=(slot_a, slot_b),
        gpu_cache=cache,
    )
    assert mode == "gpu"
    assert reason is None
    assert adapter_a.is_loaded is True
    assert evictions == []


def test_remote_pool_delta_health_update_preserves_concurrent_worker_mutations() -> None:
    """S3 regression: concurrent add/remove during an in-flight POST must not be clobbered."""
    ep1 = WorkerEndpoint("w1", "http://w1.example", "tok-1", "W1")
    ep2 = WorkerEndpoint("w2", "http://w2.example", "tok-2", "W2")
    ep3 = WorkerEndpoint("w3", "http://w3.example", "tok-3", "W3")
    store = WorkerPoolStore((ep1, ep2))

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "w1.example":
            # Simulate concurrent user action while POST to w1 is in flight:
            # user removes w1 and adds brand-new w3 via /api/workers!
            store.remove_worker("w1")
            store.mutate(lambda s: add_worker_to_pool(s, ep3))
            return httpx.Response(503, json={"detail": "overloaded"}, request=request)
        if request.url.host == "w2.example":
            return httpx.Response(
                200,
                json={"worker_label": "W2", "ok": True},
                request=request,
            )
        raise AssertionError(f"Unexpected host {request.url.host}")

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        resp = post_worker_json_with_failover(
            store.state,
            path="/v1/test",
            payload={},
            timeout_seconds=10.0,
            client=client,
            on_health_update=store.apply_worker_health,
        )

    assert resp.endpoint.worker_id == "w2"
    live_ids = [entry.endpoint.worker_id for entry in store.state.entries]
    assert "w1" not in live_ids  # Removed worker was NOT resurrected!
    assert "w3" in live_ids  # Concurrently added worker was NOT deleted!
    assert store.state.active_worker_id == "w2"

