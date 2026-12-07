"""Seam #4 tests for the multi-Worker failover pool, RemoteWorkerAdapter, and `/api/workers`."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from daedalus.inference import (
    AdapterWeight,
    ComparisonRequest,
    RemoteWorkerAdapter,
    SlotSpec,
    create_worker_app,
    plan_comparison,
    run_comparison_stream,
)
from daedalus.registry import ArtifactSource, BaseModel, Registry, StyleAdapter
from daedalus.runs import list_runs
from daedalus.ui import StudioConfig, create_studio_app
from daedalus.workers import (
    WorkerEndpoint,
    WorkerFailoverEvent,
    WorkerHealth,
    WorkerPoolExhaustedError,
    WorkerPoolState,
    WorkerPoolStore,
    WorkerValidationError,
    activate_worker_in_pool,
    add_worker_to_pool,
    mask_worker_token,
    normalize_worker_url,
    order_workers_for_attempt,
    probe_worker_health,
    remove_worker_from_pool,
    update_worker_health,
    validate_worker_endpoint,
)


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
        ),
        style_adapters=(
            StyleAdapter(
                id="pokemon-sdxl-lora",
                name="Pokemon Illustration Style",
                base_model_id="sdxl-base-1.0",
                default_strength=0.8,
                source=ArtifactSource(kind="local", location="checkpoints/pokemon.safetensors"),
            ),
            StyleAdapter(
                id="lol-splash-sdxl-lora",
                name="League Champion Splash Style",
                base_model_id="sdxl-base-1.0",
                default_strength=0.8,
                source=ArtifactSource(kind="local", location="checkpoints/lol.safetensors"),
            ),
        ),
        scratch_checkpoints=(),
    )


def _three_slot_plan(registry: Registry, *, capture_strip: bool = False):  # type: ignore[no-untyped-def]
    return plan_comparison(
        ComparisonRequest(
            prompt="an armored storm knight in driving rain",
            negative_prompt="blurry",
            seed=2026,
            steps=20,
            guidance_scale=7.5,
            resolution=768,
            capture_strip=capture_strip,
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
        ),
        registry,
    )


def _write_registry_yaml(tmp_path: Path) -> Path:
    path = tmp_path / "registry.yaml"
    path.write_text(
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

scratch_checkpoints: []
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return path


def _multi_app_transport(
    routes: dict[str, object],
) -> httpx.MockTransport:
    """Route httpx requests by base URL to FastAPI ASGI apps or custom handlers."""
    asgi_clients: dict[str, TestClient] = {}
    for base_url, target in routes.items():
        if isinstance(target, FastAPI):
            asgi_clients[base_url.rstrip("/")] = TestClient(target)

    def _handler(request: httpx.Request) -> httpx.Response:
        origin = f"{request.url.scheme}://{request.url.netloc.decode('ascii')}"
        target = routes.get(origin)
        if target is None:
            raise httpx.ConnectError(f"Connection refused for {origin}", request=request)
        if origin in asgi_clients:
            tc = asgi_clients[origin]
            resp = tc.request(
                request.method,
                request.url.raw_path.decode("ascii"),
                headers=dict(request.headers),
                content=request.content,
            )
            return httpx.Response(
                status_code=resp.status_code,
                headers=dict(resp.headers),
                content=resp.content,
                request=request,
            )
        assert callable(target)
        return target(request)  # type: ignore[no-any-return]

    return httpx.MockTransport(_handler)


def test_worker_pool_pure_state_operations_and_boundary_validation() -> None:
    assert normalize_worker_url("https://demo.trycloudflare.com/") == "https://demo.trycloudflare.com"
    assert normalize_worker_url("http://127.0.0.1:8001///") == "http://127.0.0.1:8001"
    assert mask_worker_token("super-secret-token-9876") == "••••9876"
    assert "super-secret" not in mask_worker_token("super-secret-token-9876")

    bad_urls = (
        "",
        "ftp://example.com",
        "https://bad host.com",
        "https://a.com?x=1",
        "not-a-url",
    )
    for bad_url in bad_urls:
        with pytest.raises(WorkerValidationError):
            normalize_worker_url(bad_url)

    with pytest.raises(WorkerValidationError):
        validate_worker_endpoint("http://127.0.0.1:8001", "   ")

    w1 = validate_worker_endpoint(
        "http://127.0.0.1:8001", "tok-1", label="Worker 1", worker_id="w1"
    )
    w2 = validate_worker_endpoint(
        "http://127.0.0.1:8002", "tok-2", label="Worker 2", worker_id="w2"
    )
    ok_health = WorkerHealth(healthy=True, status_code=200, latency_ms=12.0, mode="mock")
    bad_health = WorkerHealth(healthy=False, status_code=503, latency_ms=5.0, error="HTTP 503")

    pool = WorkerPoolState()
    pool = add_worker_to_pool(pool, w1, ok_health)
    pool = add_worker_to_pool(pool, w2, ok_health)
    assert pool.active_worker_id == "w1"
    assert [ep.worker_id for ep in order_workers_for_attempt(pool)] == ["w1", "w2"]

    # Switch active primary to w2
    pool = activate_worker_in_pool(pool, "w2")
    assert [ep.worker_id for ep in order_workers_for_attempt(pool)] == ["w2", "w1"]

    # Marking active w2 unhealthy promotes healthy w1 and moves w2 to last
    pool = update_worker_health(pool, "w2", bad_health)
    assert pool.active_worker_id == "w1"
    assert [ep.worker_id for ep in order_workers_for_attempt(pool)] == ["w1", "w2"]

    # Removing w1 then w2 empties cleanly
    pool = remove_worker_from_pool(pool, "w1")
    assert pool.active_worker_id == "w2"
    pool = remove_worker_from_pool(pool, "w2")
    assert pool.entries == ()
    assert pool.active_worker_id is None


def test_probe_worker_health_handles_ok_unauthorized_5xx_and_disconnect() -> None:
    registry = _sample_registry()
    worker_app = create_worker_app(
        registry=registry,
        token="right-token",
        mock=True,
        worker_label="worker-health-test",
    )

    def _err_503(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "GPU busy"}, request=req)

    def _timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=req)

    transport = _multi_app_transport(
        {
            "http://w-ok.local": worker_app,
            "http://w-503.local": _err_503,
            "http://w-timeout.local": _timeout,
        }
    )

    with httpx.Client(transport=transport) as client:
        h_ok = probe_worker_health(
            WorkerEndpoint("w1", "http://w-ok.local", "right-token", "OK Worker"),
            client=client,
        )
        assert h_ok.healthy is True
        assert h_ok.status_code == 200
        assert h_ok.mode == "mock"
        assert h_ok.latency_ms is not None

        h_401 = probe_worker_health(
            WorkerEndpoint("w2", "http://w-ok.local", "wrong-token", "Bad Token"),
            client=client,
        )
        assert h_401.healthy is False
        assert h_401.status_code == 401
        assert "401" in (h_401.error or "")

        h_503 = probe_worker_health(
            WorkerEndpoint("w3", "http://w-503.local", "tok", "Busy"),
            client=client,
        )
        assert h_503.healthy is False
        assert h_503.status_code == 503

        h_to = probe_worker_health(
            WorkerEndpoint("w4", "http://w-timeout.local", "tok", "Slow"),
            client=client,
        )
        assert h_to.healthy is False
        assert "timed out" in (h_to.error or "").lower()

        h_down = probe_worker_health(
            WorkerEndpoint("w5", "http://w-down.local", "tok", "Offline"),
            client=client,
        )
        assert h_down.healthy is False
        assert "connection failed" in (h_down.error or "").lower()


@pytest.mark.parametrize("failure_kind", ["timeout", "disconnect", "http_502"])
def test_remote_colab_adapter_mid_comparison_failover_preserves_completed_slots(
    failure_kind: str,
) -> None:
    registry = _sample_registry()
    plan = _three_slot_plan(registry, capture_strip=True)

    app_w1 = create_worker_app(registry=registry, token="tok-1", mock=True, worker_label="Worker 1")
    app_w2 = create_worker_app(registry=registry, token="tok-2", mock=True, worker_label="Worker 2")
    tc_w1 = TestClient(app_w1)
    tc_w2 = TestClient(app_w2)

    w1_calls: list[int] = []
    w2_calls: list[int] = []

    def _w1_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        slot_idx = int(body["slot_index"])
        w1_calls.append(slot_idx)
        # Slot 0 succeeds on Worker 1; Worker 1 fails starting at Slot 1!
        if slot_idx == 0:
            resp = tc_w1.post(
                "/v1/generate",
                headers=dict(request.headers),
                content=request.content,
            )
            return httpx.Response(
                resp.status_code, content=resp.content, headers=dict(resp.headers)
            )
        if failure_kind == "timeout":
            raise httpx.ReadTimeout("simulated timeout", request=request)
        if failure_kind == "disconnect":
            raise httpx.ConnectError("simulated disconnect", request=request)
        return httpx.Response(502, json={"detail": "Cloudflare tunnel dropped"}, request=request)

    def _w2_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        w2_calls.append(int(body["slot_index"]))
        resp = tc_w2.post(
            "/v1/generate",
            headers=dict(request.headers),
            content=request.content,
        )
        return httpx.Response(resp.status_code, content=resp.content, headers=dict(resp.headers))

    transport = _multi_app_transport(
        {
            "http://worker1.local": _w1_handler,
            "http://worker2.local": _w2_handler,
        }
    )

    failovers: list[WorkerFailoverEvent] = []
    endpoints = (
        WorkerEndpoint("w1", "http://worker1.local", "tok-1", "Worker 1"),
        WorkerEndpoint("w2", "http://worker2.local", "tok-2", "Worker 2"),
    )

    with httpx.Client(transport=transport) as client:
        adapter = RemoteWorkerAdapter(
            endpoints,
            timeout_seconds=30.0,
            client=client,
            on_failover=failovers.append,
        )
        results = list(run_comparison_stream(plan, adapter))

    # All 3 Slots completed; Slot 0 preserved from Worker 1, Slots 1 & 2 ran on Worker 2!
    assert len(results) == 3
    assert [r.slot.slot_index for r in results] == [0, 1, 2]
    assert results[0].worker_label == "Worker 1"
    assert results[1].worker_label == "Worker 2"
    assert results[2].worker_label == "Worker 2"
    assert all(r.image.size == (768, 768) for r in results)
    assert all(r.strip_image is not None for r in results)

    # Worker 1 was tried on Slot 0 (ok) and Slot 1 (failed), NEVER retried on Slot 2
    assert w1_calls == [0, 1]
    assert w2_calls == [1, 2]
    assert len(failovers) == 1
    assert failovers[0].slot_index == 1
    assert failovers[0].from_worker_label == "Worker 1"
    assert failovers[0].to_worker_label == "Worker 2"
    assert adapter.pool_state.active_worker_id == "w2"


def test_remote_worker_adapter_raises_diagnostic_error_when_pool_exhausted() -> None:
    registry = _sample_registry()
    plan = _three_slot_plan(registry)

    def _fail_502(req: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"detail": "Bad gateway"}, request=req)

    def _fail_conn(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=req)

    transport = _multi_app_transport(
        {
            "http://w1.local": _fail_502,
            "http://w2.local": _fail_conn,
        }
    )
    endpoints = (
        WorkerEndpoint("w1", "http://w1.local", "tok-1", "Worker Primary"),
        WorkerEndpoint("w2", "http://w2.local", "tok-2", "Worker Backup"),
    )

    with httpx.Client(transport=transport) as client:
        adapter = RemoteWorkerAdapter(endpoints, timeout_seconds=30.0, client=client)
        with pytest.raises(WorkerPoolExhaustedError) as exc_info:
            list(run_comparison_stream(plan, adapter))

    err = exc_info.value
    assert len(err.failures) == 2
    msg = str(err)
    assert "Worker Primary" in msg
    assert "Worker Backup" in msg
    assert "502" in msg
    assert "Connection" in msg


def test_studio_workers_api_crud_and_remote_compare_failover(tmp_path: Path) -> None:
    registry_path = _write_registry_yaml(tmp_path)
    registry = _sample_registry()
    runs_dir = tmp_path / "runs"
    showcase_dir = runs_dir / "showcase"

    app_w1 = create_worker_app(registry=registry, token="tok-alpha", mock=True, worker_label="W1")
    app_w2 = create_worker_app(registry=registry, token="tok-beta", mock=True, worker_label="W2")
    tc_w1 = TestClient(app_w1)
    tc_w2 = TestClient(app_w2)

    w1_state = {"fail_from_slot": None}  # type: dict[str, int | None]

    def _w1_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/generate":
            body = json.loads(request.content.decode("utf-8"))
            fail_slot = w1_state["fail_from_slot"]
            if fail_slot is not None and int(body["slot_index"]) >= fail_slot:
                raise httpx.ConnectError("Worker 1 stopped mid-comparison", request=request)
        resp = tc_w1.request(
            request.method,
            request.url.raw_path.decode("ascii"),
            headers=dict(request.headers),
            content=request.content,
        )
        return httpx.Response(resp.status_code, content=resp.content, headers=dict(resp.headers))

    def _w2_handler(request: httpx.Request) -> httpx.Response:
        resp = tc_w2.request(
            request.method,
            request.url.raw_path.decode("ascii"),
            headers=dict(request.headers),
            content=request.content,
        )
        return httpx.Response(resp.status_code, content=resp.content, headers=dict(resp.headers))

    transport = _multi_app_transport(
        {
            "http://worker1.test": _w1_handler,
            "http://worker2.test": _w2_handler,
        }
    )

    http_client = httpx.Client(transport=transport)
    pool_store = WorkerPoolStore(client=http_client)
    config = StudioConfig(
        mode="local",  # Local CPU mode — remote Workers enable live Compare!
        registry_path=registry_path,
        runs_dir=runs_dir,
        showcase_dir=showcase_dir,
    )
    studio_app = create_studio_app(config, worker_pool=pool_store)
    client = TestClient(studio_app)

    # 1. Initially Local CPU with 0 workers
    init_resp = client.get("/api/workers")
    assert init_resp.status_code == 200
    init_data = init_resp.json()
    assert init_data["worker_status"]["kind"] == "local_cpu"
    assert init_data["total_workers"] == 0

    # Invalid URL rejected at boundary
    assert client.post("/api/workers", json={"url": "not-a-url", "token": "abc"}).status_code == 400

    # 2. Add Worker 1 & Worker 2
    add_w1 = client.post(
        "/api/workers",
        json={"url": "http://worker1.test", "token": "tok-alpha", "label": "Worker 1"},
    )
    assert add_w1.status_code == 200
    d1 = add_w1.json()
    w1_id = d1["worker"]["worker_id"]
    assert d1["worker"]["health"]["healthy"] is True
    assert d1["worker_status"]["kind"] == "connected"
    assert d1["worker_status"]["label"] == "Connected (1)"
    assert "tok-alpha" not in add_w1.text  # Raw token never leaked!

    add_w2 = client.post(
        "/api/workers",
        json={"url": "http://worker2.test", "token": "tok-beta", "label": "Worker 2"},
    )
    assert add_w2.status_code == 200
    d2 = add_w2.json()
    w2_id = d2["worker"]["worker_id"]
    assert d2["worker_status"]["label"] == "Connected (2)"
    assert d2["active_worker_id"] == w1_id  # Worker 1 remains primary

    # 3. Test & switch active primary
    tested = client.post(f"/api/workers/{w2_id}/test")
    assert tested.status_code == 200
    assert tested.json()["worker"]["health"]["healthy"] is True

    switched = client.post(f"/api/workers/{w2_id}/activate")
    assert switched.status_code == 200
    assert switched.json()["active_worker_id"] == w2_id
    client.post(f"/api/workers/{w1_id}/activate")

    # 4. Run live 3-Slot Comparison via Studio `/api/compare/run` (all on Worker 1)
    compare_payload = {
        "prompt": "a lantern-lit obsidian forge",
        "negative_prompt": "blurry",
        "seed": 42,
        "steps": 20,
        "guidance_scale": 7.5,
        "resolution": 768,
        "capture_strip": False,
        "blind_mode": False,
        "slots": [
            {"base_model_id": "sdxl-base-1.0", "adapters": []},
            {
                "base_model_id": "sdxl-base-1.0",
                "adapters": [{"adapter_id": "pokemon-sdxl-lora", "strength": 0.8}],
            },
            {
                "base_model_id": "sdxl-base-1.0",
                "adapters": [{"adapter_id": "lol-splash-sdxl-lora", "strength": 0.8}],
            },
        ],
    }
    run1_resp = client.post("/api/compare/run", json=compare_payload)
    assert run1_resp.status_code == 200
    events1 = [json.loads(line) for line in run1_resp.text.strip().splitlines() if line.strip()]
    completed1 = [e for e in events1 if e["event"] == "slot_completed"]
    assert len(completed1) == 3
    assert all(e["worker_label"] == "Worker 1" for e in completed1)
    saved1 = next(e for e in events1 if e["event"] == "run_saved")
    assert saved1["run"]["parameters"]["execution_mode"] == "remote"

    # 5. Simulate Worker 1 dropping mid-Comparison after Slot 0 -> automatic failover to Worker 2
    w1_state["fail_from_slot"] = 1
    run2_resp = client.post("/api/compare/run", json=compare_payload)
    assert run2_resp.status_code == 200
    events2 = [json.loads(line) for line in run2_resp.text.strip().splitlines() if line.strip()]
    failover_evts = [e for e in events2 if e["event"] == "worker_failover"]
    completed2 = [e for e in events2 if e["event"] == "slot_completed"]
    assert len(failover_evts) == 1
    assert failover_evts[0]["from_worker_label"] == "Worker 1"
    assert failover_evts[0]["to_worker_label"] == "Worker 2"
    assert [e["worker_label"] for e in completed2] == ["Worker 1", "Worker 2", "Worker 2"]
    assert any(e["event"] == "run_saved" for e in events2)
    assert len(list_runs(runs_dir=runs_dir, showcase_dir=showcase_dir)) == 2

    # 6. Delete both Workers -> cleanly reverts to Local CPU
    client.delete(f"/api/workers/{w1_id}")
    after_del = client.delete(f"/api/workers/{w2_id}").json()
    assert after_del["total_workers"] == 0
    assert after_del["worker_status"]["kind"] == "local_cpu"
    assert after_del["worker_status"]["label"] == "Local CPU"
    http_client.close()


def test_studio_compare_persists_partial_slots_when_worker_pool_exhausted(tmp_path: Path) -> None:
    """ADR-0003: completed Slots must be persisted on disk & emitted before error on exhaustion."""
    registry_path = _write_registry_yaml(tmp_path)
    registry = _sample_registry()
    runs_dir = tmp_path / "runs"
    showcase_dir = runs_dir / "showcase"

    app_w1 = create_worker_app(registry=registry, token="tok-1", mock=True, worker_label="W1")
    client_w1 = TestClient(app_w1)
    w1_gen_calls = 0

    def _w1_handler(req: httpx.Request) -> httpx.Response:
        nonlocal w1_gen_calls
        if req.url.path == "/v1/generate":
            w1_gen_calls += 1
            if w1_gen_calls >= 2:
                raise httpx.ConnectError("Worker 1 disconnected mid-comparison", request=req)
        res = client_w1.request(
            req.method,
            req.url.path,
            headers=dict(req.headers),
            content=req.content,
        )
        return httpx.Response(
            status_code=res.status_code,
            headers=dict(res.headers),
            content=res.content,
            request=req,
        )

    def _w2_dead_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "mode": "mock"}, request=req)
        return httpx.Response(503, json={"detail": "Worker 2 overloaded"}, request=req)

    transport = _multi_app_transport(
        {
            "http://w1.local": _w1_handler,
            "http://w2.local": _w2_dead_handler,
        }
    )
    with httpx.Client(transport=transport) as http_client:
        pool_store = WorkerPoolStore(client=http_client)
        studio = create_studio_app(
            StudioConfig(
                mode="local",
                registry_path=registry_path,
                runs_dir=runs_dir,
                showcase_dir=showcase_dir,
            ),
            registry=registry,
            worker_pool=pool_store,
        )
        client = TestClient(studio)

        client.post(
            "/api/workers",
            json={"url": "http://w1.local", "token": "tok-1", "label": "Worker 1"},
        )
        client.post(
            "/api/workers",
            json={"url": "http://w2.local", "token": "tok-2", "label": "Worker 2"},
        )

        payload = {
            "prompt": "partial progress storm castle",
            "seed": 77,
            "steps": 15,
            "resolution": 768,
            "blind_mode": True,
            "slots": [
                {"base_model_id": "sdxl-base-1.0", "adapters": []},
                {
                    "base_model_id": "sdxl-base-1.0",
                    "adapters": [{"adapter_id": "pokemon-sdxl-lora", "strength": 0.8}],
                },
                {
                    "base_model_id": "sdxl-base-1.0",
                    "adapters": [{"adapter_id": "lol-splash-sdxl-lora", "strength": 0.8}],
                },
            ],
        }

        resp = client.post("/api/compare/run", json=payload)
        runs_api = client.get("/api/runs").json()
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    event_types = [e["event"] for e in events]

    # Slot 0 succeeded, Slot 1 failed over W1 -> W2 and exhausted pool -> run_saved BEFORE error!
    assert event_types.count("slot_completed") == 1
    assert "run_saved" in event_types
    assert "error" in event_types
    saved_idx = event_types.index("run_saved")
    error_idx = event_types.index("error")
    assert saved_idx < error_idx

    saved_ev = events[saved_idx]
    error_ev = events[error_idx]
    assert saved_ev["partial"] is True
    assert saved_ev["completed_slots"] == 1
    assert saved_ev["total_slots"] == 3
    assert saved_ev["run"]["title"].startswith("[Partial]")
    assert len(saved_ev["run"]["slots"]) == 1
    assert saved_ev["run"]["blind_state"]["display_order"] == [0]
    assert error_ev["partial_saved"] is True
    assert error_ev["saved_run_id"] == saved_ev["run_id"]
    assert error_ev["failed_slot_index"] == 1
    assert error_ev["completed_slots"] == 1

    # Persisted on disk and visible via /api/runs!
    persisted = list_runs(runs_dir=runs_dir, showcase_dir=showcase_dir)
    assert len(persisted) == 1
    rec = persisted[0]
    assert rec.manifest.run_id == saved_ev["run_id"]
    assert rec.manifest.title.startswith("[Partial]")
    assert "Partial Comparison (1/3 Slots completed" in rec.manifest.notes
    assert len(rec.manifest.slots) == 1
    assert (rec.root_dir / "slots/slot_00.png").is_file()

    assert any(r["run_id"] == saved_ev["run_id"] for r in runs_api["runs"])
