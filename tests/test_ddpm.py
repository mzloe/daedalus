"""Seam #2 tests for Stage 1 from-scratch DDPM math, U-Net, trainer, DDIM sampler, and API."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from daedalus.ddpm import (
    DdpmError,
    DdpmUNet,
    build_ddim_timesteps,
    build_noise_schedule,
    count_parameters,
    ddim_reverse_step,
    q_sample,
)
from daedalus.registry import ArtifactSource, Registry, ScratchCheckpoint


def _append_local_only_checkpoint(registry: Registry) -> Registry:
    local_only = ScratchCheckpoint(
        id="ddpm-local-only-e01",
        name="Local Only Scratch (Epoch 1)",
        dataset="fashion_mnist",
        epoch=1,
        in_channels=1,
        image_size=32,
        noise_schedule="cosine",
        timesteps=1000,
        source=ArtifactSource(kind="local", location="checkpoints/local_only/epoch_001.pt"),
        description="Synthetic local-only checkpoint for routing tests.",
    )
    return replace(registry, scratch_checkpoints=(*registry.scratch_checkpoints, local_only))


def test_noise_schedules_linear_and_cosine_monotonic_bounds() -> None:
    for kind in ("linear", "cosine"):
        schedule = build_noise_schedule(kind, timesteps=1000)
        assert schedule.kind == kind
        assert schedule.timesteps == 1000
        assert len(schedule.betas) == 1000
        assert len(schedule.alphas) == 1000
        assert len(schedule.alpha_bars) == 1000

        # Betas strictly in (0, 1) and alphas = 1 - betas
        assert all(0.0 < b < 1.0 for b in schedule.betas)
        assert all(
            pytest.approx(1.0 - b) == a
            for b, a in zip(schedule.betas, schedule.alphas, strict=True)
        )

        # Alpha-bars strictly monotonically decreasing in (0, 1)
        assert schedule.alpha_bars[0] < 1.0
        assert schedule.alpha_bars[-1] > 0.0
        assert all(
            schedule.alpha_bars[i] > schedule.alpha_bars[i + 1]
            for i in range(schedule.timesteps - 1)
        )
        # Late timesteps carry almost pure noise
        assert schedule.alpha_bars[-1] < 0.01

    with pytest.raises(DdpmError):
        build_noise_schedule("linear", timesteps=1)
    with pytest.raises(DdpmError):
        build_noise_schedule("unknown", timesteps=100)  # type: ignore[arg-type]


def test_forward_q_sample_matches_expected_signal_and_noise_stats() -> None:
    schedule = build_noise_schedule("cosine", timesteps=1000)
    x0 = torch.ones((64, 3, 16, 16), dtype=torch.float32)

    gen_early = torch.Generator().manual_seed(123)
    t_early = torch.zeros((64,), dtype=torch.long)
    x_early, _ = q_sample(schedule, x0, t_early, noise=torch.randn(x0.shape, generator=gen_early))
    # At t=0, signal dominates: mean close to +1.0, small variance
    assert abs(float(x_early.mean()) - 1.0) < 0.05
    assert float(x_early.std()) < 0.15

    gen_late = torch.Generator().manual_seed(456)
    t_late = torch.full((64,), 999, dtype=torch.long)
    x_late, _ = q_sample(schedule, x0, t_late, noise=torch.randn(x0.shape, generator=gen_late))
    # At t=999, noise dominates: mean near 0.0, std near 1.0
    assert abs(float(x_late.mean())) < 0.1
    assert abs(float(x_late.std()) - 1.0) < 0.1


def test_ddim_timesteps_and_deterministic_reverse_step() -> None:
    steps = build_ddim_timesteps(1000, 50)
    assert len(steps) == 50
    assert steps[0] == 999
    assert steps[-1] == 0
    assert all(steps[i] > steps[i + 1] for i in range(len(steps) - 1))

    schedule = build_noise_schedule("cosine", timesteps=1000)
    x_t = torch.randn((2, 3, 16, 16), generator=torch.Generator().manual_seed(7))
    eps = torch.randn((2, 3, 16, 16), generator=torch.Generator().manual_seed(8))
    prev_a = ddim_reverse_step(schedule, x_t, eps, t_cur=500, t_prev=480, eta=0.0)
    prev_b = ddim_reverse_step(schedule, x_t, eps, t_cur=500, t_prev=480, eta=0.0)
    assert torch.equal(prev_a, prev_b)
    assert torch.isfinite(prev_a).all()

    with pytest.raises(DdpmError):
        build_ddim_timesteps(100, 0)
    with pytest.raises(DdpmError):
        build_ddim_timesteps(100, 101)


def test_unet_parameter_budget_and_channel_shapes() -> None:
    model_1ch = DdpmUNet(in_channels=1, base_channels=64)
    model_3ch = DdpmUNet(in_channels=3, base_channels=64)

    params_1ch = count_parameters(model_1ch)
    params_3ch = count_parameters(model_3ch)
    # Spec requires readable ~2-4M parameter U-Net at default channel width
    assert 2_000_000 <= params_1ch <= 4_000_000
    assert 2_000_000 <= params_3ch <= 4_000_000

    x1 = torch.randn((2, 1, 32, 32))
    t = torch.tensor([0, 500], dtype=torch.long)
    out1 = model_1ch(x1, t)
    assert out1.shape == (2, 1, 32, 32)
    assert torch.isfinite(out1).all()

    x3 = torch.randn((2, 3, 32, 32))
    out3 = model_3ch(x3, t)
    assert out3.shape == (2, 3, 32, 32)
    assert torch.isfinite(out3).all()

    # Tiny base_channels works cleanly for fast offline smoke tests
    tiny = DdpmUNet(in_channels=3, base_channels=16)
    out_tiny = tiny(x3, t)
    assert out_tiny.shape == (2, 3, 32, 32)
    assert count_parameters(tiny) < 400_000


def test_checkpoint_save_load_roundtrip_and_discovery(tmp_path: Path) -> None:
    from daedalus.ddpm import (
        ScratchCheckpointMeta,
        discover_checkpoints,
        load_scratch_checkpoint,
        save_scratch_checkpoint,
    )
    from daedalus.registry import ArtifactSource, Registry, ScratchCheckpoint

    model = DdpmUNet(in_channels=3, base_channels=16)
    meta = ScratchCheckpointMeta(
        in_channels=3,
        image_size=32,
        base_channels=16,
        noise_schedule="cosine",
        timesteps=1000,
        epoch=5,
        dataset="pixel_sprites",
        loss=0.1425,
        name="Pixel Sprites Smoke E5",
    )
    ckpt_path = tmp_path / "checkpoints" / "epoch_005.pt"
    saved_path = save_scratch_checkpoint(ckpt_path, model, meta)
    assert saved_path == ckpt_path
    assert ckpt_path.is_file()

    loaded_model, loaded_meta = load_scratch_checkpoint(ckpt_path, device="cpu")
    assert loaded_meta == meta

    x = torch.randn((2, 3, 32, 32), generator=torch.Generator().manual_seed(99))
    t = torch.tensor([10, 400], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x, t), loaded_model(x, t))

    registry = Registry(
        base_models=(),
        style_adapters=(),
        scratch_checkpoints=(
            ScratchCheckpoint(
                id="missing-remote",
                name="Missing Remote Checkpoint",
                dataset="pixel_sprites",
                epoch=50,
                in_channels=3,
                image_size=32,
                noise_schedule="cosine",
                timesteps=1000,
                source=ArtifactSource(kind="gdrive", location="/content/drive/missing.pt"),
            ),
        ),
    )
    discovered = discover_checkpoints(registry, checkpoints_dirs=[tmp_path / "checkpoints"])
    assert len(discovered) == 2
    by_avail = {c.available: c for c in discovered}
    assert by_avail[True].epoch == 5
    assert by_avail[True].resolved_path == ckpt_path.resolve()
    assert by_avail[False].id == "missing-remote"

    with pytest.raises(DdpmError):
        load_scratch_checkpoint(tmp_path / "nonexistent.pt")


def test_training_step_finite_loss_and_milestone_training(tmp_path: Path) -> None:
    from daedalus.ddpm import (
        load_scratch_checkpoint,
        make_synthetic_dataset,
        train_ddpm,
        train_ddpm_step,
    )
    from daedalus.registry import DdpmConfig

    ds = make_synthetic_dataset(in_channels=1, image_size=32, num_samples=16, seed=42)
    batch = torch.stack([ds[i] for i in range(4)], dim=0)
    assert batch.shape == (4, 1, 32, 32)
    assert float(batch.min()) >= -1.0 and float(batch.max()) <= 1.0

    schedule = build_noise_schedule("linear", timesteps=1000)
    model = DdpmUNet(in_channels=1, base_channels=16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = train_ddpm_step(
        model,
        opt,
        schedule,
        batch,
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(42),
    )
    assert loss > 0.0 and torch.isfinite(torch.tensor(loss))

    cfg = DdpmConfig(
        name="smoke-fashion",
        dataset="fashion_mnist",
        in_channels=1,
        image_size=32,
        noise_schedule="cosine",
        timesteps=1000,
        ddim_steps=10,
        epochs=2,
        batch_size=8,
        learning_rate=2e-4,
        milestone_epochs=(1, 2),
        output_dir=str(tmp_path / "out_ckpts"),
        base_channels=16,
        seed=42,
    )
    summary = train_ddpm(
        cfg,
        device="cpu",
        synthetic=True,
        synthetic_samples=16,
        max_batches_per_epoch=2,
    )
    assert summary.epochs_completed == 2
    assert len(summary.milestone_paths) == 2
    assert all(p.is_file() for p in summary.milestone_paths)
    assert summary.final_loss > 0.0

    _, meta1 = load_scratch_checkpoint(summary.milestone_paths[0])
    _, meta2 = load_scratch_checkpoint(summary.milestone_paths[1])
    assert (meta1.epoch, meta2.epoch) == (1, 2)
    assert meta1.noise_schedule == "cosine"


def test_ddim_fixed_seed_determinism_and_denoising_strip_capture(tmp_path: Path) -> None:
    from daedalus.ddpm import (
        ScratchCheckpointMeta,
        sample_checkpoint,
        save_scratch_checkpoint,
    )

    model = DdpmUNet(in_channels=3, base_channels=16)
    meta = ScratchCheckpointMeta(
        in_channels=3,
        image_size=32,
        base_channels=16,
        noise_schedule="cosine",
        timesteps=1000,
        epoch=10,
        dataset="pixel_sprites",
        loss=0.2,
    )
    ckpt_path = save_scratch_checkpoint(tmp_path / "epoch_010.pt", model, meta)

    res_a = sample_checkpoint(
        ckpt_path,
        ddim_steps=12,
        seed=1234,
        grid_rows=2,
        grid_cols=2,
        capture_strip=True,
        strip_frames=7,
    )
    res_b = sample_checkpoint(
        ckpt_path,
        ddim_steps=12,
        seed=1234,
        grid_rows=2,
        grid_cols=2,
        capture_strip=True,
        strip_frames=7,
    )
    res_diff = sample_checkpoint(
        ckpt_path,
        ddim_steps=12,
        seed=9999,
        grid_rows=2,
        grid_cols=2,
        capture_strip=False,
    )

    # Identical seeds produce byte-identical grid and strip images
    assert res_a.grid_image.tobytes() == res_b.grid_image.tobytes()
    assert res_a.strip_image is not None and res_b.strip_image is not None
    assert res_a.strip_image.tobytes() == res_b.strip_image.tobytes()
    assert res_a.grid_image.tobytes() != res_diff.grid_image.tobytes()

    # Strip is wide (horizontal multi-panel progression from noisy t to clean t=0)
    assert res_a.strip_image.width > res_a.strip_image.height * 3
    assert len(res_a.strip_timesteps) == 7
    assert res_a.strip_timesteps[0] == 999
    assert res_a.strip_timesteps[-1] == 0
    assert res_diff.strip_image is None


def test_image_folder_dataset_loads_rgb_sprites(tmp_path: Path) -> None:
    from PIL import Image

    from daedalus.ddpm import ImageFolderDataset

    sprites_dir = tmp_path / "sprites"
    sprites_dir.mkdir()
    for idx, rgb in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255))):
        Image.new("RGB", (16, 16), rgb).save(sprites_dir / f"sprite_{idx}.png")

    ds = ImageFolderDataset(sprites_dir, in_channels=3, image_size=32)
    assert len(ds) == 3
    sample = ds[0]
    assert sample.shape == (3, 32, 32)
    assert float(sample[0].mean()) == pytest.approx(1.0, abs=1e-4)
    assert float(sample[1].mean()) == pytest.approx(-1.0, abs=1e-4)


def test_cli_ddpm_train_and_sample_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daedalus.cli import main
    from daedalus.runs import list_runs, resolve_run_asset

    cfg_path = tmp_path / "ddpm_smoke.yaml"
    ckpt_dir = tmp_path / "ckpts"
    cfg_path.write_text(
        f"""
name: cli-smoke-sprites
dataset: pixel_sprites
in_channels: 3
image_size: 32
noise_schedule: cosine
timesteps: 1000
ddim_steps: 8
epochs: 2
batch_size: 8
learning_rate: 0.0002
milestone_epochs: [1, 2]
base_channels: 16
seed: 42
output_dir: {ckpt_dir}
""".strip()
        + "\n",
        encoding="utf-8",
    )

    train_rc = main(
        [
            "ddpm",
            "train",
            "--config",
            str(cfg_path),
            "--device",
            "cpu",
            "--synthetic",
            "--synthetic-samples",
            "16",
            "--max-batches",
            "2",
        ]
    )
    train_out = capsys.readouterr()
    assert train_rc == 0
    assert "[Epoch 01/02]" in train_out.out
    assert "[Epoch 02/02]" in train_out.out
    assert "saved " in train_out.out
    assert "OK ddpm train" in train_out.out
    e1 = ckpt_dir / "epoch_001.pt"
    e2 = ckpt_dir / "epoch_002.pt"
    assert e1.is_file() and e2.is_file()

    # Sample single checkpoint to explicit PNG + strip
    out_png = tmp_path / "out" / "sample.png"
    sample_rc = main(
        [
            "ddpm",
            "sample",
            "--checkpoint",
            str(e2),
            "--steps",
            "8",
            "--seed",
            "7",
            "--grid",
            "2x2",
            "--output",
            str(out_png),
        ]
    )
    sample_out = capsys.readouterr()
    assert sample_rc == 0
    assert "OK ddpm sample" in sample_out.out
    assert out_png.is_file()
    assert (tmp_path / "out" / "sample_strip.png").is_file()

    # Sample two checkpoints and persist canonical DDPM Run
    runs_dir = tmp_path / "runs"
    run_rc = main(
        [
            "ddpm",
            "sample",
            "--checkpoint",
            str(e1),
            "--checkpoint",
            str(e2),
            "--steps",
            "8",
            "--seed",
            "42",
            "--grid",
            "2x2",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    run_out = capsys.readouterr()
    assert run_rc == 0
    assert "saved Run" in run_out.out
    saved_runs = list_runs(runs_dir=runs_dir)
    assert len(saved_runs) == 1
    rec = saved_runs[0]
    assert rec.manifest.kind == "ddpm"
    assert len(rec.manifest.slots) == 2
    for slot_out in rec.manifest.slots:
        assert resolve_run_asset(rec, slot_out.image_relpath).is_file()
        assert slot_out.strip_relpath is not None
        assert resolve_run_asset(rec, slot_out.strip_relpath).is_file()


def test_api_ddpm_checkpoints_and_compare_persists_run(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from daedalus.ddpm import ScratchCheckpointMeta, save_scratch_checkpoint
    from daedalus.runs import list_runs
    from daedalus.ui import StudioConfig, create_studio_app

    ckpt_dir = tmp_path / "checkpoints"
    for epoch in (1, 3):
        model = DdpmUNet(in_channels=3, base_channels=16)
        meta = ScratchCheckpointMeta(
            in_channels=3,
            image_size=32,
            base_channels=16,
            noise_schedule="cosine",
            timesteps=1000,
            epoch=epoch,
            dataset="pixel_sprites",
            loss=0.5 / epoch,
            name=f"Pixel Sprites Smoke (Epoch {epoch})",
        )
        save_scratch_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", model, meta)

    reg_path = tmp_path / "registry.yaml"
    reg_path.write_text(
        """
base_models:
  - id: sdxl-base-1.0
    name: SDXL Base
    source:
      kind: huggingface
      location: stabilityai/stable-diffusion-xl-base-1.0
style_adapters: []
scratch_checkpoints:
  - id: remote-only-e50
    name: Remote Colab Checkpoint (Epoch 50)
    dataset: pixel_sprites
    epoch: 50
    in_channels: 3
    image_size: 32
    noise_schedule: cosine
    timesteps: 1000
    source:
      kind: gdrive
      location: /content/drive/missing.pt
""".strip()
        + "\n",
        encoding="utf-8",
    )

    runs_dir = tmp_path / "runs"
    showcase_dir = runs_dir / "showcase"
    config = StudioConfig(
        mode="local",
        registry_path=reg_path,
        runs_dir=runs_dir,
        showcase_dir=showcase_dir,
        checkpoints_dirs=(ckpt_dir,),
    )
    app = create_studio_app(config)
    client = TestClient(app)

    # 1. GET /api/ddpm/checkpoints discovers both local .pt files plus registry entry
    list_resp = client.get("/api/ddpm/checkpoints")
    assert list_resp.status_code == 200
    listing = list_resp.json()
    assert listing["available_count"] == 2
    assert listing["total_count"] == 3
    ready_ids = [c["id"] for c in listing["checkpoints"] if c["available"]]
    assert len(ready_ids) == 2

    # 2. Boundary checks reject empty list, duplicates, and unavailable checkpoints;
    #    1-checkpoint single sampling is supported for dedicated Generate workspace.
    assert (
        client.post("/api/ddpm/compare", json={"checkpoint_ids": []}).status_code
        == 422
    )
    single_resp = client.post(
        "/api/ddpm/compare",
        json={
            "checkpoint_ids": [ready_ids[0]],
            "seed": 42,
            "ddim_steps": 4,
            "grid_size": "2x2",
            "capture_strip": False,
        },
    )
    assert single_resp.status_code == 200
    assert len(single_resp.json()["slots"]) == 1
    assert (
        client.post(
            "/api/ddpm/compare",
            json={"checkpoint_ids": [ready_ids[0], ready_ids[0]]},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/ddpm/compare",
            json={"checkpoint_ids": [ready_ids[0], "remote-only-e50"]},
        ).status_code
        == 400
    )

    # 3. Valid 2-checkpoint comparison executes on CPU, persists Run, and serves PNGs + strips
    cmp_resp = client.post(
        "/api/ddpm/compare",
        json={
            "checkpoint_ids": ready_ids,
            "seed": 42,
            "ddim_steps": 8,
            "grid_size": "2x2",
            "capture_strip": True,
        },
    )
    assert cmp_resp.status_code == 200
    detail = cmp_resp.json()
    assert detail["kind"] == "ddpm"
    assert len(detail["slots"]) == 2
    assert len(detail["strips"]) == 2
    assert detail["parameters"]["seed"] == 42
    assert detail["parameters"]["steps"] == 8

    for slot in detail["slots"]:
        img_resp = client.get(slot["image_url"])
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"].startswith("image/png")

    for strip in detail["strips"]:
        strip_resp = client.get(strip["strip_url"])
        assert strip_resp.status_code == 200
        assert strip_resp.headers["content-type"].startswith("image/png")

    # Persisted on disk and immediately visible in /api/runs (1 single + 1 comparison)
    on_disk = list_runs(runs_dir=runs_dir, showcase_dir=showcase_dir)
    assert len(on_disk) == 2
    assert any(r.manifest.run_id == detail["run_id"] for r in on_disk)
    runs_api = client.get("/api/runs", params={"kind": "ddpm"}).json()
    assert runs_api["filtered_count"] == 2


def test_stage1_colab_notebook_is_valid_nbformat4() -> None:
    import json

    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "stage1_ddpm_training.ipynb"
    assert nb_path.is_file()
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 5
    joined_sources = "\n".join("".join(cell.get("source", [])) for cell in data["cells"])
    assert "daedalus ddpm train" in joined_sources
    assert "ddpm_{DATASET}.yaml" in joined_sources
    assert "CHECKPOINT_DIR" in joined_sources
    assert 'Path("checkpoints/ddpm_pixel_sprites")' not in joined_sources


def test_cross_dataset_ddpm_comparison_title_lists_all_datasets(tmp_path: Path) -> None:
    from daedalus.ddpm import (
        ScratchCheckpointMeta,
        compare_checkpoints_and_save_run,
        save_scratch_checkpoint,
    )

    fashion_ckpt = tmp_path / "fashion_e1.pt"
    sprites_ckpt = tmp_path / "sprites_e1.pt"

    m1 = DdpmUNet(in_channels=1, base_channels=8)
    save_scratch_checkpoint(
        fashion_ckpt,
        model=m1,
        meta=ScratchCheckpointMeta(
            name="Fashion E1",
            dataset="fashion_mnist",
            epoch=1,
            in_channels=1,
            image_size=16,
            noise_schedule="cosine",
            timesteps=20,
            base_channels=8,
            loss=0.1,
        ),
    )
    m2 = DdpmUNet(in_channels=3, base_channels=8)
    save_scratch_checkpoint(
        sprites_ckpt,
        model=m2,
        meta=ScratchCheckpointMeta(
            name="Sprites E1",
            dataset="pixel_sprites",
            epoch=1,
            in_channels=3,
            image_size=16,
            noise_schedule="cosine",
            timesteps=20,
            base_channels=8,
            loss=0.1,
        ),
    )

    record, _ = compare_checkpoints_and_save_run(
        [
            ("fashion-e1", "Fashion E1", fashion_ckpt),
            ("sprites-e1", "Sprites E1", sprites_ckpt),
        ],
        runs_dir=tmp_path / "runs",
        ddim_steps=4,
        seed=7,
        grid_size="1x1",
        capture_strip=False,
    )
    assert record.manifest.title == "Scratch DDPM Fashion-MNIST + Pixel Sprites (E1 vs E1)"


def test_full_fashion_mnist_config_validates() -> None:
    from daedalus.ddpm import DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS
    from daedalus.registry import load_ddpm_config

    full_cfg = load_ddpm_config("configs/ddpm_fashion_mnist_full.yaml")
    assert full_cfg.dataset == "fashion_mnist"
    assert full_cfg.in_channels == 1
    assert full_cfg.base_channels == 64
    assert full_cfg.epochs == 30
    assert full_cfg.max_batches_per_epoch is None
    assert full_cfg.milestone_epochs == (5, 10, 20, 30)
    # Must leave safe headroom below Cloudflare Quick Tunnel's 125s Error 524 limit (ADR-0003)
    assert DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS <= 110.0


def test_worker_ddpm_endpoint_auth_determinism_and_no_fabricated_loss() -> None:
    from fastapi.testclient import TestClient

    from daedalus.inference import create_worker_app
    from daedalus.registry import load_registry

    registry = load_registry("configs/registry.yaml")
    worker_app = create_worker_app(
        registry=registry,
        token="ddpm-secret-token",
        mock=True,
        worker_label="Backup T4",
    )
    worker_client = TestClient(worker_app)

    unauth = worker_client.post(
        "/v1/ddpm/sample",
        json={"checkpoint_id": "ddpm-sprites-e05"},
    )
    assert unauth.status_code == 401

    health = worker_client.get(
        "/health",
        headers={"Authorization": "Bearer ddpm-secret-token"},
    )
    assert health.status_code == 200
    assert "ddpm" in health.json()["capabilities"]

    req_body = {
        "checkpoint_id": "ddpm-sprites-e50",
        "ddim_steps": 10,
        "seed": 42,
        "grid_size": "2x2",
        "capture_strip": True,
    }
    first = worker_client.post(
        "/v1/ddpm/sample",
        headers={"Authorization": "Bearer ddpm-secret-token"},
        json=req_body,
    )
    second = worker_client.post(
        "/v1/ddpm/sample",
        headers={"Authorization": "Bearer ddpm-secret-token"},
        json=req_body,
    )
    assert first.status_code == 200 and second.status_code == 200
    body_a = first.json()
    body_b = second.json()
    assert body_a["checkpoint_id"] == "ddpm-sprites-e50"
    assert body_a["worker_label"] == "Backup T4"
    assert body_a["grid_png_b64"] == body_b["grid_png_b64"]
    # Both grid AND denoising strip must be strictly deterministic for identical seeds
    assert body_a["strip_png_b64"]
    assert body_a["strip_png_b64"] == body_b["strip_png_b64"]
    # Mock sampler must never fabricate fake numeric loss metrics
    assert body_a["metadata"]["loss"] is None


@pytest.mark.parametrize(
    ("meta_override", "expected_fragment"),
    [
        ({"in_channels": 2}, "in_channels"),
        ({"in_channels": True}, "in_channels"),
        ({"image_size": 4}, "image_size"),
        ({"base_channels": 2}, "base_channels"),
        ({"timesteps": 1}, "timesteps"),
        ({"epoch": -1}, "epoch"),
        ({"noise_schedule": "quad"}, "noise_schedule"),
        ({"dataset": "   "}, "dataset"),
        ({"loss": "nan"}, "loss"),
        ({"loss": True}, "loss"),
    ],
)
def test_parse_ddpm_sample_result_rejects_malformed_metadata(
    meta_override: dict[str, object],
    expected_fragment: str,
) -> None:
    from PIL import Image

    from daedalus.ddpm import parse_ddpm_sample_result
    from daedalus.workers import encode_image_base64_png

    png_b64 = encode_image_base64_png(Image.new("RGB", (16, 16), (10, 20, 30)))
    metadata: dict[str, object] = {
        "in_channels": 3,
        "image_size": 32,
        "base_channels": 64,
        "noise_schedule": "cosine",
        "timesteps": 1000,
        "epoch": 50,
        "dataset": "pixel_sprites",
        "loss": None,
        "name": "Pixel Sprites E50",
    }
    metadata.update(meta_override)
    payload = {
        "checkpoint_id": "ddpm-sprites-e50",
        "label": "Pixel Sprites E50",
        "grid_png_b64": png_b64,
        "strip_png_b64": None,
        "elapsed_seconds": 0.4,
        "worker_label": "T4",
        "device": "cuda",
        "metadata": metadata,
    }
    with pytest.raises(DdpmError, match=expected_fragment):
        parse_ddpm_sample_result(payload, fallback_worker_label="T4")


def test_resolve_worker_checkpoint_path_downloads_from_hf_and_prefers_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from daedalus.ddpm import resolve_worker_checkpoint_path
    from daedalus.registry import ArtifactSource, ScratchCheckpoint

    entry = ScratchCheckpoint(
        id="ddpm-sprites-e50",
        name="Pixel Sprites Cosine (Epoch 50)",
        dataset="pixel_sprites",
        epoch=50,
        in_channels=3,
        image_size=32,
        noise_schedule="cosine",
        timesteps=1000,
        source=ArtifactSource(
            kind="huggingface",
            location="mzloe/daedalus-models",
            weight_name="ddpm_pixel_sprites/epoch_050.pt",
        ),
    )

    downloaded_file = tmp_path / "hf_cache" / "epoch_050.pt"
    downloaded_file.parent.mkdir(parents=True)
    downloaded_file.write_bytes(b"stub-pt")
    calls: list[dict[str, object]] = []

    def _fake_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(downloaded_file)

    fake_hub = types.SimpleNamespace(hf_hub_download=_fake_download)
    monkeypatch.setattr("daedalus.ddpm.checkpoint.importlib.import_module", lambda name: fake_hub)

    resolved_hf = resolve_worker_checkpoint_path(entry, base_dir=tmp_path)
    assert resolved_hf == downloaded_file.resolve()
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "mzloe/daedalus-models"
    assert calls[0]["filename"] == "ddpm_pixel_sprites/epoch_050.pt"

    # When a local checkpoints/<weight_name> copy exists under base_dir, prefer it without HF IO
    local_copy = tmp_path / "checkpoints" / "ddpm_pixel_sprites" / "epoch_050.pt"
    local_copy.parent.mkdir(parents=True)
    local_copy.write_bytes(b"local-pt")
    resolved_local = resolve_worker_checkpoint_path(entry, base_dir=tmp_path)
    assert resolved_local == local_copy.resolve()
    assert len(calls) == 1


def test_ddpm_remote_available_excludes_local_kind_and_pure_routing_policy(tmp_path: Path) -> None:
    from daedalus.ddpm import discover_checkpoints, resolve_ddpm_execution_target
    from daedalus.registry import load_registry

    registry = _append_local_only_checkpoint(load_registry("configs/registry.yaml"))
    discovered = discover_checkpoints(registry, base_dir=tmp_path)
    by_id = {c.id: c for c in discovered}

    # Hugging Face entries (Pixel Sprites + Fashion-MNIST) are remotely sampleable; local is NOT
    assert by_id["ddpm-sprites-e50"].remote_available is True
    assert by_id["ddpm-fashion-e05"].remote_available is True
    assert by_id["ddpm-fashion-e30"].remote_available is True
    assert by_id["ddpm-local-only-e01"].remote_available is False

    # Pure routing policy enforces remote-only / local-only constraints without FastAPI or HTTP
    local_only_decision = resolve_ddpm_execution_target(
        [by_id["ddpm-local-only-e01"]],
        "remote",
        total_workers=1,
        healthy_workers=1,
    )
    assert local_only_decision.use_remote is False
    assert local_only_decision.error_kind == "local_only"
    assert local_only_decision.error_detail is not None

    no_worker_decision = resolve_ddpm_execution_target(
        [by_id["ddpm-sprites-e50"]],
        "remote",
        total_workers=0,
        healthy_workers=0,
    )
    assert no_worker_decision.error_kind == "no_worker"

    auto_remote = resolve_ddpm_execution_target(
        [by_id["ddpm-sprites-e50"]],
        "auto",
        total_workers=1,
        healthy_workers=1,
    )
    assert auto_remote.use_remote is True
    assert auto_remote.error_kind is None


def test_remote_worker_ddpm_failover_with_options_saves_run(tmp_path: Path) -> None:
    import httpx
    from fastapi.testclient import TestClient

    from daedalus.ddpm import (
        DdpmSampleOptions,
        RemoteDdpmSampler,
        sample_checkpoints_and_save_run,
    )
    from daedalus.inference import create_worker_app
    from daedalus.registry import load_registry
    from daedalus.runs import load_run
    from daedalus.workers import (
        WorkerEndpoint,
        WorkerFailoverEvent,
        WorkerPoolEntry,
        WorkerPoolState,
    )

    registry = load_registry("configs/registry.yaml")
    worker_app = create_worker_app(
        registry=registry,
        token="ddpm-secret-token",
        mock=True,
        worker_label="Backup T4",
    )
    worker_client = TestClient(worker_app)

    def _dispatch(request: httpx.Request) -> httpx.Response:
        if request.url.host == "dead-worker.local":
            raise httpx.ConnectError("simulated disconnect", request=request)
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

    pool = WorkerPoolState(
        entries=(
            WorkerPoolEntry(
                endpoint=WorkerEndpoint("w1", "http://dead-worker.local", "tok-1", "Primary T4")
            ),
            WorkerPoolEntry(
                endpoint=WorkerEndpoint(
                    "w2", "http://live-worker.local", "ddpm-secret-token", "Backup T4"
                )
            ),
        ),
        active_worker_id="w1",
    )
    failovers: list[WorkerFailoverEvent] = []
    opts = DdpmSampleOptions(ddim_steps=10, seed=42, grid_size="2x2", capture_strip=True)
    with httpx.Client(transport=httpx.MockTransport(_dispatch)) as http_client:
        remote_sampler = RemoteDdpmSampler(
            pool,
            client=http_client,
            on_failover=failovers.append,
        )
        record, results = sample_checkpoints_and_save_run(
            ["ddpm-sprites-e05", "ddpm-sprites-e50"],
            remote_sampler,
            runs_dir=tmp_path / "remote_runs",
            options=opts,
        )
        updated_pool = remote_sampler.pool_state

    assert len(failovers) == 1
    assert updated_pool.active_worker_id == "w2"
    assert len(results) == 2
    assert record.manifest.parameters.execution_mode == "remote"
    assert all(s.worker_label == "Backup T4" for s in record.manifest.slots)
    reloaded = load_run(record.root_dir)
    assert (reloaded.root_dir / "slots/slot_00.png").is_file()
    assert (reloaded.root_dir / "strips/slot_00_strip.png").is_file()


def test_studio_api_ddpm_remote_routing_and_healthy_worker_consistency(tmp_path: Path) -> None:
    import httpx
    from fastapi.testclient import TestClient

    from daedalus.inference import create_worker_app
    from daedalus.registry import load_registry
    from daedalus.ui import StudioConfig, create_studio_app
    from daedalus.workers import (
        WorkerEndpoint,
        WorkerHealth,
        WorkerPoolEntry,
        WorkerPoolState,
        WorkerPoolStore,
    )

    registry = load_registry("configs/registry.yaml")
    worker_app = create_worker_app(
        registry=registry,
        token="ddpm-secret-token",
        mock=True,
        worker_label="Backup T4",
    )
    worker_client = TestClient(worker_app)

    def _dispatch(request: httpx.Request) -> httpx.Response:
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

    # Unprobed Worker (health=None) must NOT be reported as healthy (consistent with /api/workers)
    unprobed_pool = WorkerPoolState(
        entries=(
            WorkerPoolEntry(
                endpoint=WorkerEndpoint(
                    "w-unprobed", "http://live-worker.local", "ddpm-secret-token", "Unprobed T4"
                ),
                health=None,
            ),
        ),
        active_worker_id="w-unprobed",
    )
    unprobed_client = TestClient(
        create_studio_app(
            StudioConfig(
                mode="local",
                registry_path=Path("configs/registry.yaml"),
                runs_dir=tmp_path / "unprobed_runs",
                showcase_dir=tmp_path / "unprobed_runs" / "showcase",
            ),
            registry=registry,
            worker_pool=WorkerPoolStore(initial_state=unprobed_pool),
        )
    )
    unprobed_ddpm = unprobed_client.get("/api/ddpm/checkpoints").json()
    unprobed_workers = unprobed_client.get("/api/workers").json()
    assert unprobed_ddpm["healthy_workers"] == unprobed_workers["healthy_workers"] == 0
    assert unprobed_ddpm["worker_connected"] is False

    # Probed healthy Worker routes HF checkpoints cleanly and rejects local-only entries
    registry_with_local = _append_local_only_checkpoint(registry)
    expected_hf_count = sum(
        1 for ckpt in registry.scratch_checkpoints if ckpt.source.kind == "huggingface"
    )
    healthy_pool = WorkerPoolState(
        entries=(
            WorkerPoolEntry(
                endpoint=WorkerEndpoint(
                    "w2", "http://live-worker.local", "ddpm-secret-token", "Backup T4"
                ),
                health=WorkerHealth(healthy=True, status_code=200, latency_ms=12.0, mode="mock"),
            ),
        ),
        active_worker_id="w2",
    )
    with httpx.Client(transport=httpx.MockTransport(_dispatch)) as http_client:
        store = WorkerPoolStore(
            initial_state=healthy_pool,
            client=http_client,
        )
        studio_app = create_studio_app(
            StudioConfig(
                mode="local",
                registry_path=Path("configs/registry.yaml"),
                runs_dir=tmp_path / "studio_runs",
                showcase_dir=tmp_path / "studio_runs" / "showcase",
            ),
            registry=registry_with_local,
            worker_pool=store,
        )
        studio_client = TestClient(studio_app)

        list_resp = studio_client.get("/api/ddpm/checkpoints")
        assert list_resp.status_code == 200
        list_data = list_resp.json()
        assert list_data["worker_connected"] is True
        assert list_data["remote_available_count"] == expected_hf_count
        by_id = {c["id"]: c for c in list_data["checkpoints"]}
        assert by_id["ddpm-fashion-e30"]["remote_available"] is True
        assert by_id["ddpm-fashion-e30"]["selectable_on_worker"] is True
        assert by_id["ddpm-local-only-e01"]["remote_available"] is False
        assert by_id["ddpm-local-only-e01"]["selectable_on_worker"] is False

        # Local-only checkpoint rejected on execution_target="remote" with 400
        local_on_remote = studio_client.post(
            "/api/ddpm/compare",
            json={
                "checkpoint_ids": ["ddpm-local-only-e01"],
                "execution_target": "remote",
            },
        )
        assert local_on_remote.status_code == 400

        # HF checkpoints succeed on execution_target="remote"
        cmp_resp = studio_client.post(
            "/api/ddpm/compare",
            json={
                "checkpoint_ids": ["ddpm-sprites-e05", "ddpm-sprites-e50"],
                "seed": 42,
                "ddim_steps": 10,
                "grid_size": "2x2",
                "capture_strip": True,
                "execution_target": "remote",
            },
        )
        assert cmp_resp.status_code == 200
        cmp_data = cmp_resp.json()
        assert cmp_data["parameters"]["execution_mode"] == "remote"
        assert len(cmp_data["slots"]) == 2
        assert all(s["worker_label"] == "Backup T4" for s in cmp_data["slots"])

    # Empty Worker Pool rejects execution_target="remote" cleanly with 503
    no_worker_client = TestClient(
        create_studio_app(
            StudioConfig(
                mode="local",
                registry_path=Path("configs/registry.yaml"),
                runs_dir=tmp_path / "studio_runs_empty",
                showcase_dir=tmp_path / "studio_runs_empty" / "showcase",
            ),
            registry=registry,
        )
    )
    no_worker_resp = no_worker_client.post(
        "/api/ddpm/compare",
        json={
            "checkpoint_ids": ["ddpm-sprites-e05", "ddpm-sprites-e50"],
            "execution_target": "remote",
        },
    )
    assert no_worker_resp.status_code == 503


def test_unified_ddpm_sampler_seam_local_mock_and_remote(tmp_path: Path) -> None:
    import httpx
    from fastapi.testclient import TestClient

    from daedalus.ddpm import (
        DdpmSampleOptions,
        DdpmSampler,
        LocalDdpmSampler,
        MockDdpmSampler,
        RemoteDdpmSampler,
        ScratchCheckpointMeta,
        resolve_checkpoint_base_dir,
        sample_checkpoints_and_save_run,
        save_scratch_checkpoint,
    )
    from daedalus.inference import create_worker_app
    from daedalus.registry import load_registry
    from daedalus.workers import WorkerEndpoint, WorkerPoolEntry, WorkerPoolState, WorkerPoolStore

    # resolve_checkpoint_base_dir resolves repo root from configs/registry.yaml or sibling dir
    configs_reg = tmp_path / "repo" / "configs" / "registry.yaml"
    configs_reg.parent.mkdir(parents=True)
    configs_reg.write_text("", encoding="utf-8")
    assert resolve_checkpoint_base_dir(configs_reg) == (tmp_path / "repo").resolve()
    custom_reg = tmp_path / "custom" / "registry.yaml"
    custom_reg.parent.mkdir(parents=True)
    custom_reg.write_text("", encoding="utf-8")
    assert resolve_checkpoint_base_dir(custom_reg) == (tmp_path / "custom").resolve()

    # 1. LocalDdpmSampler adapter over a real .pt Scratch Checkpoint
    ckpt_path = tmp_path / "local_e02.pt"
    model = DdpmUNet(in_channels=1, base_channels=8)
    save_scratch_checkpoint(
        ckpt_path,
        model=model,
        meta=ScratchCheckpointMeta(
            in_channels=1,
            image_size=16,
            base_channels=8,
            noise_schedule="cosine",
            timesteps=20,
            epoch=2,
            dataset="fashion_mnist",
            loss=0.12,
            name="Fashion Local E2",
        ),
    )
    local_sampler = LocalDdpmSampler(
        checkpoint_paths={"fashion-e02": ckpt_path},
        labels={"fashion-e02": "Fashion Local E2"},
        device="cpu",
    )
    assert isinstance(local_sampler, DdpmSampler)
    assert local_sampler.execution_mode == "local"

    opts = DdpmSampleOptions(ddim_steps=4, seed=77, grid_size="1x1", capture_strip=True)
    local_run, local_results = sample_checkpoints_and_save_run(
        ["fashion-e02"],
        local_sampler,
        runs_dir=tmp_path / "runs_local",
        options=opts,
    )
    assert len(local_results) == 1
    assert local_results[0].device == "cpu"
    assert local_results[0].worker_label == "local-cpu"
    assert local_results[0].strip_image is not None
    assert local_run.manifest.parameters.execution_mode == "local"

    # 2. MockDdpmSampler adapter over Registry entries (no weights required)
    registry = load_registry("configs/registry.yaml")
    mock_sampler = MockDdpmSampler(registry, worker_label="mock-seam")
    assert isinstance(mock_sampler, DdpmSampler)
    assert mock_sampler.execution_mode == "local"

    mock_run, mock_results = sample_checkpoints_and_save_run(
        ["ddpm-sprites-e05"],
        mock_sampler,
        runs_dir=tmp_path / "runs_mock",
        options=opts,
    )
    assert len(mock_results) == 1
    assert mock_results[0].device == "mock"
    assert mock_results[0].worker_label == "mock-seam"
    assert mock_results[0].meta.loss is None
    assert mock_run.manifest.parameters.execution_mode == "local"

    # 3. RemoteDdpmSampler adapter over WorkerPoolStore + explicit httpx.Client
    worker_app = create_worker_app(
        registry=registry,
        token="seam-token",
        mock=True,
        worker_label="Seam T4",
    )
    worker_client = TestClient(worker_app)

    def _dispatch(request: httpx.Request) -> httpx.Response:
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

    pool_store = WorkerPoolStore(
        initial_state=WorkerPoolState(
            entries=(
                WorkerPoolEntry(
                    endpoint=WorkerEndpoint(
                        "w-seam", "http://seam-worker.local", "seam-token", "Seam T4"
                    )
                ),
            ),
            active_worker_id="w-seam",
        )
    )
    with httpx.Client(transport=httpx.MockTransport(_dispatch)) as http_client:
        remote_sampler = RemoteDdpmSampler(pool_store, client=http_client)
        assert isinstance(remote_sampler, DdpmSampler)
        assert remote_sampler.execution_mode == "remote"

        remote_run, remote_results = sample_checkpoints_and_save_run(
            ["ddpm-sprites-e05"],
            remote_sampler,
            runs_dir=tmp_path / "runs_remote",
            options=opts,
        )
        assert len(remote_results) == 1
        assert remote_results[0].worker_label == "Seam T4"
        assert remote_run.manifest.parameters.execution_mode == "remote"
        assert ("compute_target", "remote") in remote_run.manifest.parameters.extra

    # Empty WorkerPoolStore surfaces DdpmError cleanly from RemoteDdpmSampler
    empty_remote = RemoteDdpmSampler(WorkerPoolStore())
    with pytest.raises(DdpmError, match="No remote GPU Workers"):
        empty_remote.sample("ddpm-sprites-e05", opts)

