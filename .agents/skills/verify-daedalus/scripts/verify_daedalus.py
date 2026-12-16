#!/usr/bin/env python3
"""Executable verification harness for Daedalus Studio UI and Run persistence.

Supports isolated ephemeral-port launch, read-only doctor checks, Playwright/Chromium
driving against system /usr/bin/chromium, disk side-effect verification, and PID-scoped
cleanup that always preserves proof artifacts.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from daedalus.runs import (
    DEFAULT_BENCHMARK_CSV_RELPATH,
    RunAdapterRef,
    RunBenchmarkRow,
    RunBenchmarkSlotSummary,
    RunBenchmarkSummary,
    RunBlindState,
    RunManifest,
    RunParameters,
    RunSlotConfig,
    RunSlotOutput,
    list_runs,
    load_run,
    resolve_run_asset,
    save_run,
)

CHROMIUM_PATH = "/usr/bin/chromium"


def _pick_ephemeral_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _daedalus_base_cmd() -> list[str]:
    daedalus_bin = Path(sys.executable).parent / "daedalus"
    return (
        [str(daedalus_bin)]
        if daedalus_bin.is_file()
        else [sys.executable, "-m", "daedalus.cli"]
    )


def _make_sample_image(
    size: tuple[int, int],
    *,
    top_rgb: tuple[int, int, int],
    bottom_rgb: tuple[int, int, int],
    accent_rgb: tuple[int, int, int],
    label: str,
) -> Image.Image:
    w, h = size
    img = Image.new("RGB", (w, h))
    px = img.load()
    assert px is not None
    for y in range(h):
        t = y / max(h - 1, 1)
        r = int(top_rgb[0] * (1 - t) + bottom_rgb[0] * t)
        g = int(top_rgb[1] * (1 - t) + bottom_rgb[1] * t)
        b = int(top_rgb[2] * (1 - t) + bottom_rgb[2] * t)
        for x in range(w):
            px[x, y] = (r, g, b)
    draw = ImageDraw.Draw(img)
    pad = max(w // 8, 8)
    draw.rounded_rectangle(
        [pad, pad, w - pad, h - pad],
        radius=max(w // 12, 6),
        outline=accent_rgb,
        width=max(w // 48, 2),
    )
    draw.ellipse(
        [w // 3, h // 3, (2 * w) // 3, (2 * h) // 3],
        fill=accent_rgb,
    )
    draw.text((pad + 8, pad + 8), label, fill=(248, 250, 252))
    return img


def _make_strip_image(
    panel_size: int,
    colors: list[tuple[int, int, int]],
) -> Image.Image:
    strip = Image.new("RGB", (panel_size * len(colors), panel_size))
    draw = ImageDraw.Draw(strip)
    for idx, rgb in enumerate(colors):
        x0 = idx * panel_size
        x1 = x0 + panel_size - 1
        draw.rectangle([x0, 0, x1, panel_size - 1], fill=rgb, outline=(30, 41, 59), width=2)
        draw.text((x0 + 8, 8), f"t={1000 - idx * 250}", fill=(248, 250, 252))
    return strip


def seed_sample_runs(runs_dir: Path, showcase_dir: Path) -> list[str]:
    """Seed realistic local and showcase Runs with PNGs, denoising strips, and Benchmark tables."""
    created_ids: list[str] = []

    # 1. Showcase Comparison Run with denoising strip and revealed Blind Mode
    showcase_manifest = RunManifest(
        run_id="20261203_140000_comparison_flame-fox",
        kind="comparison",
        title="Flame Fox: Base vs Pokemon Adapter",
        created_at="2026-12-03T14:00:00Z",
        parameters=RunParameters(
            prompt="a mystical flame-tailed fox crouching on a mossy cliff at twilight",
            negative_prompt="blurry, watermark, low contrast, deformed",
            seed=2026,
            steps=25,
            guidance_scale=7.5,
            resolution=768,
            capture_strip=True,
            execution_mode="mock",
            extra=(("preset", "fast-preview"),),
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
                elapsed_seconds=12.4,
                worker_label="colab-t4-01",
            ),
            RunSlotOutput(
                slot=RunSlotConfig(
                    slot_index=1,
                    label="Pokemon Style (0.8)",
                    base_model_id="sdxl-base-1.0",
                    adapters=(RunAdapterRef(adapter_id="pokemon-sdxl-lora", strength=0.8),),
                ),
                image_relpath="slots/slot_01.png",
                strip_relpath="strips/slot_01_strip.png",
                elapsed_seconds=14.1,
                worker_label="colab-t4-01",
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
        notes="Curated showcase comparison demonstrating Blind Mode reveal and denoising strips.",
    )
    save_run(
        showcase_manifest,
        runs_dir=showcase_dir,
        origin="showcase",
        slot_images={
            0: _make_sample_image(
                (256, 256),
                top_rgb=(18, 34, 66),
                bottom_rgb=(54, 88, 138),
                accent_rgb=(125, 211, 252),
                label="SDXL Base",
            ),
            1: _make_sample_image(
                (256, 256),
                top_rgb=(76, 29, 95),
                bottom_rgb=(194, 65, 12),
                accent_rgb=(251, 191, 36),
                label="Pokemon 0.8",
            ),
        },
        slot_strips={
            0: _make_strip_image(
                96, [(71, 85, 105), (51, 65, 85), (30, 58, 138), (14, 116, 144)]
            ),
            1: _make_strip_image(
                96, [(71, 85, 105), (107, 33, 168), (154, 52, 18), (217, 119, 6)]
            ),
        },
    )
    created_ids.append(showcase_manifest.run_id)

    # 2. Local Benchmark Run with CLIP scores + CSV/JSON tables
    bench_rows = (
        RunBenchmarkRow(
            prompt_id="flame-fox",
            prompt="a mystical flame-tailed fox crouching on a mossy cliff at twilight",
            slot_label="SDXL Base",
            clip_text_score=0.3182,
            clip_style_score=0.1420,
            image_relpath="slots/slot_00.png",
        ),
        RunBenchmarkRow(
            prompt_id="flame-fox",
            prompt="a mystical flame-tailed fox crouching on a mossy cliff at twilight",
            slot_label="LoL Splash (0.8)",
            clip_text_score=0.3045,
            clip_style_score=0.4285,
            image_relpath="slots/slot_01.png",
        ),
        RunBenchmarkRow(
            prompt_id="storm-knight",
            prompt="an armored storm knight wielding a glowing spear in driving rain",
            slot_label="SDXL Base",
            clip_text_score=0.3240,
            clip_style_score=0.1510,
            image_relpath="slots/slot_00.png",
        ),
        RunBenchmarkRow(
            prompt_id="storm-knight",
            prompt="an armored storm knight wielding a glowing spear in driving rain",
            slot_label="LoL Splash (0.8)",
            clip_text_score=0.3118,
            clip_style_score=0.4410,
            image_relpath="slots/slot_01.png",
        ),
    )
    bench_summaries = (
        RunBenchmarkSlotSummary(
            slot_label="SDXL Base",
            mean_clip_text=0.3211,
            std_clip_text=0.0029,
            sample_count=2,
            mean_clip_style=0.1465,
            std_clip_style=0.0045,
        ),
        RunBenchmarkSlotSummary(
            slot_label="LoL Splash (0.8)",
            mean_clip_text=0.3082,
            std_clip_text=0.0036,
            sample_count=2,
            mean_clip_style=0.4348,
            std_clip_style=0.0063,
        ),
    )
    bench_manifest = RunManifest(
        run_id="20261204_160000_benchmark_style-tradeoff",
        kind="benchmark",
        title="Style Tradeoff CLIP Benchmark",
        created_at="2026-12-04T16:00:00Z",
        parameters=RunParameters(
            prompt="Suite: style-tradeoff-suite-v1 (2 prompts x 2 slots)",
            negative_prompt="blurry, watermark",
            seed=2026,
            steps=25,
            guidance_scale=7.5,
            resolution=1024,
            capture_strip=False,
            execution_mode="mock",
            extra=(("suite", "style-tradeoff-suite-v1"),),
        ),
        slots=(
            RunSlotOutput(
                slot=RunSlotConfig(slot_index=0, label="SDXL Base", base_model_id="sdxl-base-1.0"),
                image_relpath="slots/slot_00.png",
                elapsed_seconds=9.8,
                worker_label="mock",
            ),
            RunSlotOutput(
                slot=RunSlotConfig(
                    slot_index=1,
                    label="LoL Splash (0.8)",
                    base_model_id="sdxl-base-1.0",
                    adapters=(RunAdapterRef(adapter_id="lol-splash-sdxl-lora", strength=0.8),),
                ),
                image_relpath="slots/slot_01.png",
                elapsed_seconds=10.2,
                worker_label="mock",
            ),
        ),
        benchmark=RunBenchmarkSummary(
            suite_name="style-tradeoff-suite-v1",
            rows=bench_rows,
            slot_summaries=bench_summaries,
        ),
        notes="Seeded quantitative CLIP benchmark run.",
    )
    save_run(
        bench_manifest,
        runs_dir=runs_dir,
        origin="local",
        slot_images={
            0: _make_sample_image(
                (256, 256),
                top_rgb=(15, 23, 42),
                bottom_rgb=(51, 65, 85),
                accent_rgb=(148, 163, 184),
                label="Bench Base",
            ),
            1: _make_sample_image(
                (256, 256),
                top_rgb=(17, 24, 39),
                bottom_rgb=(49, 46, 129),
                accent_rgb=(56, 189, 248),
                label="LoL Splash",
            ),
        },
    )
    created_ids.append(bench_manifest.run_id)

    # 3. Local Scratch DDPM Run (newest timestamp so it appears first initially)
    ddpm_manifest = RunManifest(
        run_id="20261204_193000_ddpm_sprites-sweep",
        kind="ddpm",
        title="Scratch DDPM Epoch 15 vs Epoch 50",
        created_at="2026-12-04T19:30:00Z",
        parameters=RunParameters(
            prompt="Unconditional 32x32 Pixel Sprites (Cosine DDIM 50 steps)",
            negative_prompt="",
            seed=42,
            steps=50,
            guidance_scale=1.0,
            resolution=32,
            capture_strip=True,
            execution_mode="local",
            extra=(("noise_schedule", "cosine"), ("dataset", "pixel_sprites")),
        ),
        slots=(
            RunSlotOutput(
                slot=RunSlotConfig(
                    slot_index=0,
                    label="Epoch 15 (Cosine)",
                    scratch_checkpoint_id="ddpm-sprites-e15",
                ),
                image_relpath="slots/slot_00.png",
                strip_relpath="strips/slot_00_strip.png",
                elapsed_seconds=1.2,
                worker_label="local-cpu",
            ),
            RunSlotOutput(
                slot=RunSlotConfig(
                    slot_index=1,
                    label="Epoch 50 (Cosine)",
                    scratch_checkpoint_id="ddpm-sprites-e50",
                ),
                image_relpath="slots/slot_01.png",
                strip_relpath="strips/slot_01_strip.png",
                elapsed_seconds=1.3,
                worker_label="local-cpu",
            ),
        ),
        notes="Seeded local CPU DDIM checkpoint comparison.",
    )
    save_run(
        ddpm_manifest,
        runs_dir=runs_dir,
        origin="local",
        slot_images={
            0: _make_sample_image(
                (128, 128),
                top_rgb=(30, 41, 59),
                bottom_rgb=(71, 85, 105),
                accent_rgb=(165, 180, 252),
                label="Epoch 15",
            ),
            1: _make_sample_image(
                (128, 128),
                top_rgb=(6, 78, 59),
                bottom_rgb=(16, 185, 129),
                accent_rgb=(110, 231, 183),
                label="Epoch 50",
            ),
        },
        slot_strips={
            0: _make_strip_image(64, [(51, 65, 85), (71, 85, 105), (99, 102, 241)]),
            1: _make_strip_image(64, [(51, 65, 85), (15, 118, 110), (16, 185, 129)]),
        },
    )
    created_ids.append(ddpm_manifest.run_id)
    return created_ids


def _wait_for_ready(
    url: str,
    *,
    proc: subprocess.Popen[bytes],
    log_path: Path,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = "unknown"
    while time.monotonic() < deadline:
        exit_code = proc.poll()
        if exit_code is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
            raise RuntimeError(
                f"Daedalus Studio exited early with code {exit_code}.\nLog output:\n{tail}"
            )
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=2.0) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    with urllib.request.urlopen(url, timeout=2.0) as root_resp:
                        if root_resp.status == 200 and payload.get("status") == "ok":
                            return dict(payload)
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            last_err = str(exc)
        time.sleep(0.25)
    raise RuntimeError(
        f"Daedalus Studio did not become ready at {url} within {timeout_s}s: {last_err}"
    )


def cmd_launch(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir).resolve()
    runs_dir = state_dir / "runs"
    showcase_dir = runs_dir / "showcase"
    proof_dir = state_dir / "proof"
    runs_dir.mkdir(parents=True, exist_ok=True)
    showcase_dir.mkdir(parents=True, exist_ok=True)
    proof_dir.mkdir(parents=True, exist_ok=True)

    seeded_ids: list[str] = []
    if args.seed:
        seeded_ids = seed_sample_runs(runs_dir, showcase_dir)

    port = args.port if args.port > 0 else _pick_ephemeral_port(args.host)
    url = f"http://{args.host}:{port}"
    log_path = state_dir / "server.log"

    cmd = [
        *_daedalus_base_cmd(),
        "ui",
        "--mode",
        args.mode,
        "--host",
        args.host,
        "--port",
        str(port),
        "--registry",
        str(Path(args.registry).resolve()),
        "--runs-dir",
        str(runs_dir),
        "--showcase-dir",
        str(showcase_dir),
    ]
    ckpt_dirs = [str(Path(p).resolve()) for p in (args.checkpoints_dir or [])]
    for ckpt_dir in ckpt_dirs:
        cmd.extend(["--checkpoints-dir", ckpt_dir])

    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    state_file = state_dir / "server.json"
    state_payload: dict[str, Any] = {
        "pid": proc.pid,
        "host": args.host,
        "port": port,
        "url": url,
        "mode": args.mode,
        "registry_path": str(Path(args.registry).resolve()),
        "runs_dir": str(runs_dir),
        "showcase_dir": str(showcase_dir),
        "checkpoints_dirs": ckpt_dirs,
        "proof_dir": str(proof_dir),
        "log_path": str(log_path),
        "seeded_run_ids": seeded_ids,
    }
    state_file.write_text(json.dumps(state_payload, indent=2) + "\n", encoding="utf-8")

    try:
        health_data = _wait_for_ready(url, proc=proc, log_path=log_path, timeout_s=args.timeout)
    except Exception:
        with contextlib.suppress(ProcessLookupError):
            os.kill(proc.pid, signal.SIGTERM)
        log_file.close()
        raise

    log_file.close()
    print(
        json.dumps(
            {
                "status": "ready",
                "pid": proc.pid,
                "url": url,
                "title": health_data.get("title"),
                "mode": health_data.get("mode"),
                "runs_count": health_data.get("runs_count"),
                "runs_dir": str(runs_dir),
                "showcase_dir": str(showcase_dir),
                "proof_dir": str(proof_dir),
                "seeded_runs": len(seeded_ids),
            },
            indent=2,
        )
    )
    return 0


def _load_state(state_dir: Path) -> dict[str, Any]:
    state_file = state_dir / "server.json"
    if not state_file.is_file():
        raise RuntimeError(f"State file not found: {state_file} (run 'launch' first)")
    return dict(json.loads(state_file.read_text(encoding="utf-8")))


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def cmd_doctor(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir).resolve()
    state = _load_state(state_dir)
    pid = int(state["pid"])
    url = str(state["url"])
    runs_dir = Path(state["runs_dir"])
    showcase_dir = Path(state["showcase_dir"])

    checks: dict[str, Any] = {
        "pid": pid,
        "pid_alive": _pid_alive(pid),
        "url": url,
        "chromium_present": Path(CHROMIUM_PATH).is_file(),
        "runs_dir_exists": runs_dir.is_dir(),
        "showcase_dir_exists": showcase_dir.is_dir(),
    }

    if not checks["pid_alive"]:
        print(json.dumps({"healthy": False, "checks": checks}, indent=2))
        return 1

    try:
        with urllib.request.urlopen(f"{url}/api/health", timeout=3.0) as resp:
            health = json.loads(resp.read().decode("utf-8"))
            checks["http_status"] = resp.status
            checks["api_status"] = health.get("status")
            checks["app_title"] = health.get("title")
            checks["api_runs_count"] = health.get("runs_count")
    except Exception as exc:
        checks["http_error"] = str(exc)
        print(json.dumps({"healthy": False, "checks": checks}, indent=2))
        return 1

    loaded_runs = list_runs(runs_dir=runs_dir, showcase_dir=showcase_dir)
    checks["persisted_runs_count"] = len(loaded_runs)
    checks["local_runs_count"] = sum(1 for r in loaded_runs if r.origin == "local")
    checks["showcase_runs_count"] = sum(1 for r in loaded_runs if r.origin == "showcase")

    healthy = bool(
        checks["pid_alive"]
        and checks["chromium_present"]
        and checks.get("http_status") == 200
        and checks.get("api_status") == "ok"
        and checks.get("app_title") == "Daedalus Studio"
    )
    print(json.dumps({"healthy": healthy, "checks": checks}, indent=2))
    return 0 if healthy else 1


def cmd_drive_gallery(args: argparse.Namespace) -> int:
    from playwright.sync_api import sync_playwright

    state_dir = Path(args.state_dir).resolve()
    state = _load_state(state_dir)
    url = str(state["url"])
    runs_dir = Path(state["runs_dir"])
    showcase_dir = Path(state["showcase_dir"])
    proof_dir = Path(args.proof_dir).resolve() if args.proof_dir else Path(state["proof_dir"])
    proof_dir.mkdir(parents=True, exist_ok=True)

    console_errors: list[str] = []
    page_errors: list[str] = []
    screenshots: list[str] = []
    assertions: dict[str, Any] = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROMIUM_PATH,
            headless=True,
            args=["--no-sandbox", "--disable-gpu"],
        )
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            color_scheme="dark",
        )
        page = context.new_page()

        def _on_console(msg: Any) -> None:
            if msg.type == "error":
                console_errors.append(str(msg.text))

        page.on("console", _on_console)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        # 0. Initial Generate Landing Hero & Full-Bleed Shell Geometry
        page.goto(url, wait_until="networkidle", timeout=30000)
        page.locator("#sidebar").wait_for(state="visible", timeout=15000)
        page.locator("#view-generate.is-active").wait_for(state="visible", timeout=15000)
        page.locator("#generate-model-btn").wait_for(state="visible", timeout=15000)
        page.locator("#sidebar-recent-runs .recent-run-item").first.wait_for(
            state="visible", timeout=15000
        )
        page.wait_for_timeout(250)

        shot_0 = proof_dir / "00_generate_hero_initial.png"
        page.screenshot(path=str(shot_0))
        screenshots.append(str(shot_0))

        # 1. Navigate to Compare Hero State & verify Full-Bleed Shell Geometry
        page.locator("#nav-compare").click()
        page.locator("#composer-box").wait_for(state="visible", timeout=15000)
        page.locator("#header-slot-bar .slot-pill").first.wait_for(state="visible", timeout=15000)
        page.wait_for_timeout(300)

        sidebar_box = page.locator("#sidebar").bounding_box()
        canvas_box = page.locator("#workspace-canvas").bounding_box()
        assert sidebar_box is not None and canvas_box is not None
        canvas_ratio = canvas_box["width"] / (sidebar_box["width"] + canvas_box["width"])

        assertions["sidebar_width_px"] = round(sidebar_box["width"], 1)
        assertions["canvas_width_ratio"] = round(canvas_ratio, 3)
        assertions["initial_slot_pills_count"] = page.locator(
            "#header-slot-bar .slot-pill"
        ).count()
        assertions["recent_runs_count_initial"] = page.locator(
            "#sidebar-recent-runs .recent-run-item"
        ).count()
        assertions["settings_popover_collapsed_initially"] = not page.locator(
            "#composer-settings-popover"
        ).is_visible()

        shot_1 = proof_dir / "01_compare_hero_initial.png"
        page.screenshot(path=str(shot_1))
        screenshots.append(str(shot_1))

        # 2. Blind Mode Toggle + Parameters Popover (progressive disclosure)
        page.locator("#composer-blind-toggle").click()
        page.locator("#composer-settings-btn").click()
        page.locator("#composer-settings-popover").wait_for(state="visible", timeout=10000)
        page.wait_for_timeout(200)

        blind_hero_pressed = page.locator("#composer-blind-toggle").get_attribute("aria-pressed")
        blind_pill_pressed = page.locator("#composer-blind-pill").get_attribute("aria-pressed")
        pop_box = page.locator("#composer-settings-popover").bounding_box()
        assert pop_box is not None
        assertions["blind_toggle_synced"] = (
            blind_hero_pressed == "true" and blind_pill_pressed == "true"
        )
        assertions["settings_popover_in_viewport"] = (
            pop_box["y"] >= 0 and pop_box["y"] + pop_box["height"] <= 900
        )

        shot_2 = proof_dir / "02_compare_blind_and_params_popover.png"
        page.screenshot(path=str(shot_2))
        screenshots.append(str(shot_2))

        # Close settings popover via Escape and turn Blind Mode back off before modal
        page.keyboard.press("Escape")
        page.locator("#composer-blind-toggle").click()
        page.wait_for_timeout(150)

        # 3. Worker Pool Modal from pinned sidebar footer
        page.locator("#worker-status-btn").click()
        page.locator("#worker-modal").wait_for(state="visible", timeout=10000)
        page.wait_for_timeout(200)
        worker_modal_text = page.locator("#worker-modal").inner_text()
        assertions["worker_modal_opens_cleanly"] = (
            "Worker Pool" in worker_modal_text and "Local CPU" in worker_modal_text
        )

        shot_3 = proof_dir / "03_worker_pool_modal.png"
        page.screenshot(path=str(shot_3))
        screenshots.append(str(shot_3))

        page.locator("#worker-modal-close").click()
        page.wait_for_timeout(150)

        # 4. Runs Gallery Visual Grid (newest-first)
        page.locator("#nav-gallery").click()
        page.locator("#gallery-grid .run-card").first.wait_for(state="visible", timeout=15000)
        page.wait_for_timeout(300)

        first_card_title = (
            page.locator("#gallery-grid .run-card .run-card-title").first.inner_text()
        )
        gallery_count_text = page.locator("#gallery-count-status").inner_text()
        assertions["gallery_initial_run_is_newest"] = (
            "Scratch DDPM Epoch 15 vs Epoch 50" in first_card_title
        )
        assertions["gallery_initial_count_status"] = gallery_count_text.strip()
        assertions["gallery_grid_images_loaded"] = page.evaluate(
            """() => {
                const imgs = Array.from(document.querySelectorAll('#gallery-grid img'));
                return imgs.length >= 3 && imgs.every(i => i.complete && i.naturalWidth > 0);
            }"""
        )

        shot_4 = proof_dir / "04_runs_gallery_grid.png"
        page.screenshot(path=str(shot_4))
        screenshots.append(str(shot_4))

        # 5. Filter Origin -> Showcase & open Run Inspector with wide Denoising Strips
        page.locator("#gallery-origin-filter").get_by_text("Showcase", exact=True).click()
        page.locator("#gallery-grid .run-card").get_by_text(
            "Flame Fox: Base vs Pokemon Adapter"
        ).wait_for(state="visible", timeout=10000)
        page.locator("#gallery-grid .run-card").first.click()
        page.locator("#run-inspector").wait_for(state="visible", timeout=15000)
        page.locator("#run-strips img").first.wait_for(state="visible", timeout=15000)
        page.wait_for_timeout(350)

        assertions["inspector_slot_images_loaded"] = page.evaluate(
            """() => {
                const imgs = Array.from(document.querySelectorAll('#run-slot-grid img'));
                return imgs.length === 2 && imgs.every(i => i.complete && i.naturalWidth > 0);
            }"""
        )
        assertions["inspector_strips_loaded_unclipped"] = page.evaluate(
            """() => {
                const imgs = Array.from(document.querySelectorAll('#run-strips img'));
                return imgs.length === 2 && imgs.every(i => {
                    const r = i.getBoundingClientRect();
                    return i.complete && i.naturalWidth > 0 && r.width > 120 && r.height > 20;
                });
            }"""
        )
        assertions["manifest_collapsed_initially"] = not page.locator(
            "#run-manifest-pre"
        ).is_visible()

        shot_5 = proof_dir / "05_run_inspector_showcase_strips.png"
        page.locator("#run-strips-section").scroll_into_view_if_needed()
        page.wait_for_timeout(150)
        page.screenshot(path=str(shot_5))
        screenshots.append(str(shot_5))

        # 6. Lightbox Zoom Modal on Slot Image
        page.locator("#run-slot-grid .slot-image-trigger").first.scroll_into_view_if_needed()
        page.locator("#run-slot-grid .slot-image-trigger").first.click()
        page.locator("#lightbox-modal").wait_for(state="visible", timeout=10000)
        page.wait_for_timeout(200)
        assertions["lightbox_image_loaded"] = page.evaluate(
            """() => {
                const img = document.querySelector('#lightbox-img');
                return Boolean(img && img.complete && img.naturalWidth > 0);
            }"""
        )

        shot_6 = proof_dir / "06_run_inspector_lightbox.png"
        page.screenshot(path=str(shot_6))
        screenshots.append(str(shot_6))

        page.keyboard.press("Escape")
        page.wait_for_timeout(150)

        # 7. Reload into Compare -> Docked Compare Arena + Synced Composer Parameters
        page.locator("#gallery-reload-btn").click()
        page.locator("#view-compare.is-active").wait_for(state="visible", timeout=10000)
        page.locator("#compare-feed .arena-grid").wait_for(state="visible", timeout=10000)
        page.wait_for_timeout(300)

        compare_prompt_val = page.locator("#composer-prompt").input_value()
        compare_seed_val = page.locator("#param-seed").input_value()
        reloaded_run_id = page.locator(
            "#compare-feed [data-reloaded-run-id]"
        ).get_attribute("data-reloaded-run-id")
        assertions["reloaded_run_id"] = reloaded_run_id
        assertions["compare_prompt_reloaded"] = (
            compare_prompt_val
            == "a mystical flame-tailed fox crouching on a mossy cliff at twilight"
        )
        assertions["compare_seed_reloaded"] = compare_seed_val == "2026"
        assertions["compare_docked_mode_active"] = not page.locator(
            "#view-compare"
        ).evaluate("el => el.classList.contains('is-hero')")

        shot_7 = proof_dir / "07_compare_reloaded_arena.png"
        page.screenshot(path=str(shot_7))
        screenshots.append(str(shot_7))

        # 8. Runs Gallery -> Filter Benchmark -> Inspect CLIP Summary & Per-Prompt Tables
        page.locator("#nav-gallery").click()
        page.locator("#gallery-origin-filter").get_by_text("All", exact=True).click()
        page.locator("#gallery-kind-filter").get_by_text("Benchmark", exact=True).click()
        page.locator("#gallery-grid .run-card").get_by_text(
            "Style Tradeoff CLIP Benchmark"
        ).wait_for(state="visible", timeout=10000)
        page.locator("#gallery-grid .run-card").first.click()
        page.locator("#run-benchmark-section").wait_for(state="visible", timeout=10000)
        page.wait_for_timeout(300)

        bench_table_text = page.locator("#run-benchmark-summary-table").inner_text()
        assertions["benchmark_table_has_scores"] = (
            "0.3211" in bench_table_text and "0.4348" in bench_table_text
        )

        shot_8 = proof_dir / "08_run_inspector_benchmark_scores.png"
        page.locator("#run-benchmark-section").scroll_into_view_if_needed()
        page.wait_for_timeout(150)
        page.screenshot(path=str(shot_8))
        screenshots.append(str(shot_8))

        # 9. Real Disk Side-Effect: Save 4th Run on disk & Refresh Gallery
        live_manifest = RunManifest(
            run_id="20261204_210000_comparison_live-disk-check",
            kind="comparison",
            title="Live Disk Refresh Verification",
            created_at="2026-12-04T21:00:00Z",
            parameters=RunParameters(
                prompt="a lantern-lit obsidian forge overlooking misty mountains",
                seed=777,
                steps=20,
                guidance_scale=7.0,
                resolution=1024,
                execution_mode="mock",
            ),
            slots=(
                RunSlotOutput(
                    slot=RunSlotConfig(
                        slot_index=0, label="SDXL Base", base_model_id="sdxl-base-1.0"
                    ),
                    image_relpath="slots/slot_00.png",
                    elapsed_seconds=8.5,
                    worker_label="mock",
                ),
            ),
        )
        live_saved = save_run(
            live_manifest,
            runs_dir=runs_dir,
            origin="local",
            slot_images={
                0: _make_sample_image(
                    (256, 256),
                    top_rgb=(30, 27, 75),
                    bottom_rgb=(88, 28, 135),
                    accent_rgb=(244, 114, 182),
                    label="Live Refresh",
                )
            },
        )
        page.locator("#inspector-back-btn").click()
        page.locator("#gallery-kind-filter").get_by_text("All", exact=True).click()
        page.locator("#gallery-refresh-btn").click()
        page.locator("#gallery-grid .run-card").get_by_text(
            "Live Disk Refresh Verification"
        ).wait_for(state="visible", timeout=15000)
        page.wait_for_timeout(300)

        refresh_count_text = page.locator("#gallery-count-status").inner_text()
        assertions["live_disk_refresh_discovered_4th_run"] = "4 of 4 Runs" in refresh_count_text
        assertions["sidebar_recent_runs_updated_to_4"] = (
            page.locator("#sidebar-recent-runs .recent-run-item").count() == 4
        )

        # Verify #sidebar-run-search filters Recent Runs live and Escape restores all 4
        sidebar_search = page.locator("#sidebar-run-search")
        sidebar_search.fill("Flame Fox")
        page.wait_for_timeout(120)
        matched_count = page.locator("#sidebar-recent-runs .recent-run-item").count()
        matched_text = page.locator("#sidebar-recent-runs").inner_text()
        sidebar_search.fill("zzzz-no-match-999")
        page.wait_for_timeout(120)
        empty_count = page.locator("#sidebar-recent-runs .recent-run-item").count()
        empty_text = page.locator("#sidebar-recent-runs").inner_text()
        sidebar_search.press("Escape")
        page.wait_for_timeout(120)
        restored_count = page.locator("#sidebar-recent-runs .recent-run-item").count()
        assertions["sidebar_run_search_filters_and_clears"] = (
            matched_count == 1
            and "Flame Fox" in matched_text
            and empty_count == 0
            and "No matching runs" in empty_text
            and sidebar_search.input_value() == ""
            and restored_count == 4
        )

        shot_9 = proof_dir / "09_runs_gallery_after_disk_refresh.png"
        page.screenshot(path=str(shot_9))
        screenshots.append(str(shot_9))

        # Smoke-check Benchmark & Scratch DDPM workspace tabs too (zero errors)
        page.locator("#nav-benchmark").click()
        page.locator("#benchmark-workspace").wait_for(state="visible", timeout=10000)
        page.locator("#nav-ddpm").click()
        page.locator("#ddpm-workspace").wait_for(state="visible", timeout=10000)
        page.locator("#ddpm-checkpoint-cards").wait_for(state="visible", timeout=10000)
        ddpm_text = page.locator("#ddpm-workspace").inner_text()
        assertions["ddpm_workspace_shows_checkpoints"] = "Pixel Sprites" in ddpm_text
        assertions["ddpm_no_not_on_disk_placeholder_cards"] = (
            "Not on Disk" not in page.locator("#ddpm-checkpoint-cards").inner_text()
        )

        browser.close()

    # Verify disk side effects directly (manifest, PNG, Benchmark CSV)
    all_on_disk = list_runs(runs_dir=runs_dir, showcase_dir=showcase_dir)
    bench_rec = load_run(runs_dir / "20261204_160000_benchmark_style-tradeoff", origin="local")
    bench_csv = resolve_run_asset(bench_rec, DEFAULT_BENCHMARK_CSV_RELPATH)
    live_png = resolve_run_asset(live_saved, "slots/slot_00.png")

    disk_checks = {
        "total_runs_on_disk": len(all_on_disk),
        "newest_run_id_on_disk": all_on_disk[0].manifest.run_id if all_on_disk else None,
        "benchmark_csv_exists": bench_csv.is_file(),
        "live_run_png_exists": live_png.is_file(),
        "live_run_manifest_exists": (live_saved.root_dir / "manifest.json").is_file(),
    }

    all_passed = (
        len(console_errors) == 0
        and len(page_errors) == 0
        and 220 <= assertions["sidebar_width_px"] <= 270
        and assertions["canvas_width_ratio"] >= 0.78
        and assertions["initial_slot_pills_count"] == 3
        and assertions["recent_runs_count_initial"] == 3
        and assertions["settings_popover_collapsed_initially"]
        and assertions["blind_toggle_synced"]
        and assertions["settings_popover_in_viewport"]
        and assertions["worker_modal_opens_cleanly"]
        and assertions["gallery_initial_run_is_newest"]
        and assertions["gallery_grid_images_loaded"]
        and assertions["inspector_slot_images_loaded"]
        and assertions["inspector_strips_loaded_unclipped"]
        and assertions["manifest_collapsed_initially"]
        and assertions["lightbox_image_loaded"]
        and assertions["reloaded_run_id"] == "20261203_140000_comparison_flame-fox"
        and assertions["compare_prompt_reloaded"]
        and assertions["compare_seed_reloaded"]
        and assertions["compare_docked_mode_active"]
        and assertions["benchmark_table_has_scores"]
        and assertions["live_disk_refresh_discovered_4th_run"]
        and assertions["sidebar_recent_runs_updated_to_4"]
        and assertions["sidebar_run_search_filters_and_clears"]
        and assertions["ddpm_workspace_shows_checkpoints"]
        and assertions["ddpm_no_not_on_disk_placeholder_cards"]
        and disk_checks["total_runs_on_disk"] == 4
        and disk_checks["benchmark_csv_exists"]
        and disk_checks["live_run_png_exists"]
    )

    report = {
        "passed": all_passed,
        "url": url,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "assertions": assertions,
        "disk_checks": disk_checks,
        "screenshots": screenshots,
    }
    report_path = proof_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


def cmd_drive_ddpm(args: argparse.Namespace) -> int:
    from playwright.sync_api import sync_playwright

    state_dir = Path(args.state_dir).resolve()
    state = _load_state(state_dir)
    url = str(state["url"])
    registry_path = Path(state["registry_path"])
    runs_dir = Path(state["runs_dir"])
    showcase_dir = Path(state["showcase_dir"])
    proof_dir = Path(args.proof_dir).resolve() if args.proof_dir else Path(state["proof_dir"])
    proof_dir.mkdir(parents=True, exist_ok=True)

    before_ids = {
        r.manifest.run_id for r in list_runs(runs_dir=runs_dir, showcase_dir=showcase_dir)
    }

    console_errors: list[str] = []
    page_errors: list[str] = []
    screenshots: list[str] = []
    assertions: dict[str, Any] = {}
    worker_proc: subprocess.Popen[bytes] | None = None

    try:
        worker_tok = "verify-ddpm-worker-token-01"
        worker_proc, worker_url, _, _ = _launch_local_mock_worker(
            state_dir=state_dir,
            registry_path=registry_path,
            host="127.0.0.1",
            label="DDPM Remote Worker",
            token=worker_tok,
            slug="ddpm_worker",
        )

        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=CHROMIUM_PATH,
                headless=True,
                args=["--no-sandbox", "--disable-gpu"],
            )
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                color_scheme="dark",
            )
            page = context.new_page()

            def _on_console(msg: Any) -> None:
                if msg.type == "error":
                    console_errors.append(str(msg.text))

            page.on("console", _on_console)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            # 1. Navigate to Scratch DDPM Workspace
            page.goto(url, wait_until="networkidle", timeout=30000)
            page.locator("#nav-ddpm").click()
            page.locator("#view-ddpm.is-active").wait_for(state="visible", timeout=15000)
            page.locator("#ddpm-checkpoint-bar .ddpm-ckpt-pill.is-available").first.wait_for(
                state="visible", timeout=15000
            )
            page.wait_for_timeout(300)

            avail_pills = page.locator("#ddpm-checkpoint-bar .ddpm-ckpt-pill.is-available").count()
            selected_pills = page.locator(
                "#ddpm-checkpoint-bar .ddpm-ckpt-pill.is-selected"
            ).count()
            assertions["available_checkpoint_pills"] = avail_pills
            assertions["initial_selected_pills"] = selected_pills
            assertions["control_bar_visible"] = page.locator("#ddpm-control-bar").is_visible()
            assertions["no_not_on_disk_placeholder_cards"] = (
                "Not on Disk" not in page.locator("#ddpm-checkpoint-cards").inner_text()
            )

            shot_1 = proof_dir / "ddpm_01_workspace_initial.png"
            page.screenshot(path=str(shot_1))
            screenshots.append(str(shot_1))

            # 2. Configure shared seed, DDIM steps, grid size, and denoising strip, then run on CPU
            page.locator("#ddpm-seed").fill(str(args.seed))
            page.locator("#ddpm-steps").evaluate(
                f"""(el) => {{
                    el.value = "{int(args.steps)}";
                    el.dispatchEvent(new Event("input", {{ bubbles: true }}));
                }}"""
            )
            page.locator('#ddpm-grid-size [data-grid="2x2"]').click()
            if not page.locator("#ddpm-capture-strip").is_checked():
                page.locator("#ddpm-capture-strip").check()
            page.wait_for_timeout(150)

            page.locator("#ddpm-run-btn").click()
            page.locator("#ddpm-results-grid img").first.wait_for(state="visible", timeout=60000)
            page.locator("#ddpm-strips img").first.wait_for(state="visible", timeout=60000)
            page.wait_for_timeout(350)

            saved_run_id = page.locator("#ddpm-run-header").get_attribute("data-ddpm-run-id")
            assertions["saved_run_id"] = saved_run_id
            assertions["ddpm_grids_loaded"] = page.evaluate(
                """() => {
                    const imgs = Array.from(document.querySelectorAll('#ddpm-results-grid img'));
                    return imgs.length >= 2 && imgs.every(i => i.complete && i.naturalWidth > 0);
                }"""
            )
            assertions["ddpm_strips_loaded_unclipped"] = page.evaluate(
                """() => {
                    const imgs = Array.from(document.querySelectorAll('#ddpm-strips img'));
                    return imgs.length >= 2 && imgs.every(i => {
                        const r = i.getBoundingClientRect();
                        return (
                            i.complete
                            && i.naturalWidth > 0
                            && r.width > r.height * 2
                            && r.height > 40
                        );
                    });
                }"""
            )

            shot_2 = proof_dir / "ddpm_02_live_comparison.png"
            page.screenshot(path=str(shot_2))
            screenshots.append(str(shot_2))

            # Scroll down to capture full denoising strips clearly
            page.locator("#ddpm-strips-section").scroll_into_view_if_needed()
            page.wait_for_timeout(200)
            shot_2b = proof_dir / "ddpm_03_denoising_strips.png"
            page.screenshot(path=str(shot_2b))
            screenshots.append(str(shot_2b))

            # 3. Click first denoising strip to verify Lightbox zoom
            page.locator("#ddpm-strips .ddpm-strip-trigger").first.click()
            page.locator("#lightbox-modal").wait_for(state="visible", timeout=10000)
            page.wait_for_timeout(200)
            assertions["ddpm_lightbox_loaded"] = page.evaluate(
                """() => {
                    const img = document.querySelector('#lightbox-img');
                    return Boolean(img && img.complete && img.naturalWidth > 0);
                }"""
            )
            shot_3 = proof_dir / "ddpm_04_strip_lightbox.png"
            page.screenshot(path=str(shot_3))
            screenshots.append(str(shot_3))
            page.keyboard.press("Escape")
            page.wait_for_timeout(150)

            # 4. Attach a real Remote Worker and sample HF-hosted checkpoints via Remote Worker
            page.locator("#worker-status-btn").click()
            page.locator("#worker-modal").wait_for(state="visible", timeout=10000)
            page.locator("#worker-url-input").fill(worker_url)
            page.locator("#worker-token-input").fill(worker_tok)
            page.locator("#worker-label-input").fill("DDPM Remote Worker")
            page.locator("#worker-add-btn").click()
            page.locator("#worker-endpoints-list [data-worker-id]").first.wait_for(
                state="visible", timeout=10000
            )
            page.wait_for_timeout(250)
            page.locator("#worker-modal-close").click()
            page.wait_for_timeout(200)

            # Switch back to all checkpoints and select Remote Worker compute target
            if page.locator("#ddpm-reset-btn").is_visible():
                page.locator("#ddpm-reset-btn").click()
                page.wait_for_timeout(200)
            page.locator('#ddpm-compute-target [data-target="remote"]').click()
            page.wait_for_timeout(250)
            assertions["ddpm_remote_target_active"] = (
                "is-active"
                in (
                    page.locator('#ddpm-compute-target [data-target="remote"]').get_attribute(
                        "class"
                    )
                    or ""
                )
            )
            page.locator("#ddpm-run-btn").click()
            page.locator("#ddpm-run-header").wait_for(state="visible", timeout=30000)
            page.wait_for_timeout(350)
            remote_run_id = page.locator("#ddpm-run-header").get_attribute("data-ddpm-run-id")
            assertions["remote_saved_run_id"] = remote_run_id
            assertions["remote_ddpm_grids_loaded"] = page.evaluate(
                """() => {
                    const imgs = Array.from(document.querySelectorAll('#ddpm-results-grid img'));
                    return imgs.length >= 2 && imgs.every(i => i.complete && i.naturalWidth > 0);
                }"""
            )
            shot_remote = proof_dir / "ddpm_05_remote_worker_sampling.png"
            page.screenshot(path=str(shot_remote))
            screenshots.append(str(shot_remote))

            # 5. Verify saved DDPM Runs appear in Sidebar Recent Runs and Runs Gallery
            sidebar_has_run = (
                page.locator(
                    f'#sidebar-recent-runs [data-recent-run-id="{saved_run_id}"]'
                ).count()
                == 1
            )
            assertions["sidebar_updated_with_ddpm_run"] = sidebar_has_run

            page.locator("#nav-gallery").click()
            page.locator("#gallery-kind-filter").get_by_text("DDPM", exact=True).click()
            page.locator(f'#gallery-grid [data-run-id="{saved_run_id}"]').wait_for(
                state="visible", timeout=15000
            )
            page.wait_for_timeout(250)
            assertions["gallery_shows_saved_ddpm_run"] = True

            shot_4 = proof_dir / "ddpm_06_saved_in_gallery.png"
            page.screenshot(path=str(shot_4))
            screenshots.append(str(shot_4))

            browser.close()
    finally:
        if worker_proc is not None:
            _stop_pid_group(worker_proc.pid, worker_proc)

    after_runs = list_runs(runs_dir=runs_dir, showcase_dir=showcase_dir)
    new_runs = [r for r in after_runs if r.manifest.run_id not in before_ids]
    matched_run = next(
        (r for r in after_runs if r.manifest.run_id == assertions.get("saved_run_id")), None
    )
    remote_run = next(
        (r for r in after_runs if r.manifest.run_id == assertions.get("remote_saved_run_id")),
        None,
    )

    disk_checks: dict[str, Any] = {
        "new_runs_count": len(new_runs),
        "saved_run_found_on_disk": matched_run is not None,
        "remote_run_found_on_disk": remote_run is not None,
        "remote_run_execution_mode_remote": (
            remote_run is not None and remote_run.manifest.parameters.execution_mode == "remote"
        ),
        "manifest_exists": False,
        "slot_pngs_exist": False,
        "strip_pngs_exist": False,
    }
    if matched_run is not None:
        disk_checks["manifest_exists"] = (matched_run.root_dir / "manifest.json").is_file()
        disk_checks["slot_pngs_exist"] = len(matched_run.manifest.slots) >= 2 and all(
            resolve_run_asset(matched_run, s.image_relpath).is_file()
            for s in matched_run.manifest.slots
        )
        disk_checks["strip_pngs_exist"] = len(matched_run.manifest.slots) >= 2 and all(
            s.strip_relpath is not None
            and resolve_run_asset(matched_run, s.strip_relpath).is_file()
            for s in matched_run.manifest.slots
        )

    all_passed = (
        len(console_errors) == 0
        and len(page_errors) == 0
        and assertions["available_checkpoint_pills"] >= 2
        and assertions["initial_selected_pills"] >= 2
        and assertions["control_bar_visible"]
        and assertions["no_not_on_disk_placeholder_cards"]
        and bool(assertions.get("saved_run_id"))
        and assertions["ddpm_grids_loaded"]
        and assertions["ddpm_strips_loaded_unclipped"]
        and assertions["ddpm_lightbox_loaded"]
        and assertions["ddpm_remote_target_active"]
        and bool(assertions.get("remote_saved_run_id"))
        and assertions["remote_ddpm_grids_loaded"]
        and assertions["sidebar_updated_with_ddpm_run"]
        and assertions["gallery_shows_saved_ddpm_run"]
        and disk_checks["saved_run_found_on_disk"]
        and disk_checks["remote_run_found_on_disk"]
        and disk_checks["remote_run_execution_mode_remote"]
        and disk_checks["manifest_exists"]
        and disk_checks["slot_pngs_exist"]
        and disk_checks["strip_pngs_exist"]
    )

    report = {
        "passed": all_passed,
        "url": url,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "assertions": assertions,
        "disk_checks": disk_checks,
        "screenshots": screenshots,
    }
    report_path = proof_dir / "ddpm_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


def cmd_drive_generate(args: argparse.Namespace) -> int:
    """Drive dedicated single-image Generate workspace (SDXL 1-Slot + unconditional DDPM)."""
    from playwright.sync_api import sync_playwright

    state_dir = Path(args.state_dir).resolve()
    state = _load_state(state_dir)
    url = str(state["url"])
    runs_dir = Path(state["runs_dir"])
    showcase_dir = Path(state["showcase_dir"])
    proof_dir = Path(args.proof_dir).resolve() if args.proof_dir else Path(state["proof_dir"])
    proof_dir.mkdir(parents=True, exist_ok=True)

    console_errors: list[str] = []
    page_errors: list[str] = []
    screenshots: list[str] = []
    assertions: dict[str, Any] = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROMIUM_PATH,
            headless=True,
            args=["--no-sandbox", "--disable-gpu"],
        )
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            color_scheme="dark",
        )
        page = context.new_page()

        def _on_console(msg: Any) -> None:
            if msg.type == "error":
                console_errors.append(str(msg.text))

        page.on("console", _on_console)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        # 1. Load Generate workspace (default landing view) & open unified model picker
        page.goto(url, wait_until="networkidle", timeout=30000)
        page.locator("#view-generate.is-active").wait_for(state="visible", timeout=15000)
        page.locator("#generate-model-btn").wait_for(state="visible", timeout=15000)
        page.wait_for_timeout(300)

        page.locator("#generate-model-btn").click()
        page.locator("#generate-model-popover").wait_for(state="visible", timeout=10000)
        page.wait_for_timeout(200)

        picker_text = page.locator("#generate-model-popover").inner_text()
        assertions["picker_has_sdxl_and_ddpm_groups"] = (
            "SDXL 1.0" in picker_text and "FROM-SCRATCH DDPM" in picker_text.upper()
        )
        assertions["picker_has_no_not_on_disk_placeholders"] = "Not on Disk" not in picker_text

        shot_1 = proof_dir / "gen_01_hero_and_model_picker.png"
        page.screenshot(path=str(shot_1))
        screenshots.append(str(shot_1))

        # 2. Choose Pokemon Style Adapter and generate 1 single SDXL image with denoising strip
        page.locator('#generate-model-popover [data-pick-sdxl-adapter="pokemon-sdxl-lora"]').click()
        page.wait_for_timeout(150)
        page.locator("#generate-model-popover-close").click()
        page.locator("#generate-settings-btn").click()
        page.locator("#generate-settings-popover").wait_for(state="visible", timeout=10000)
        assertions["generate_trigger_words_default_checked"] = (
            page.locator("#generate-trigger-words").is_visible()
            and page.locator("#generate-trigger-words").is_checked()
        )
        page.locator("#gen-param-seed").fill("303")
        page.locator("#gen-param-denoising-strip").check()
        page.locator("#generate-close-settings-btn").click()

        page.locator("#generate-prompt").fill(
            "a luminous crystal fox sitting beside a dark obsidian lantern at dusk"
        )
        page.locator("#generate-submit").click()
        page.locator("#generate-result-img").wait_for(state="visible", timeout=20000)
        page.locator("#generate-strips-section img").wait_for(state="visible", timeout=15000)
        page.wait_for_timeout(350)

        sdxl_run_id = page.locator(
            "#generate-feed [data-generated-run-id]"
        ).get_attribute("data-generated-run-id")
        assertions["sdxl_single_run_id"] = sdxl_run_id
        assertions["sdxl_single_image_loaded"] = page.evaluate(
            """() => {
                const img = document.querySelector('#generate-result-img');
                return Boolean(img && img.complete && img.naturalWidth >= 768);
            }"""
        )
        assertions["generate_micro_actions_visible"] = (
            page.locator("#generate-copy-prompt-btn").is_visible()
            and page.locator("#generate-copy-seed-btn").is_visible()
            and page.locator("#generate-expand-btn").is_visible()
        )

        shot_2 = proof_dir / "gen_02_sdxl_single_result.png"
        page.screenshot(path=str(shot_2))
        screenshots.append(str(shot_2))

        # 3. Switch to an unconditional Scratch DDPM checkpoint in the model picker
        page.locator("#generate-reset-btn").click()
        page.locator("#generate-model-btn").click()
        page.locator("#generate-model-popover").wait_for(state="visible", timeout=10000)
        local_ddpm_items = page.locator('#generate-model-popover [data-pick-ddpm]')
        assertions["picker_lists_ddpm_checkpoints"] = local_ddpm_items.count() >= 1
        local_ddpm_items.first.click()
        page.locator("#generate-ddpm-composer").wait_for(state="visible", timeout=10000)
        page.wait_for_timeout(200)

        assertions["sdxl_prompt_hidden_for_ddpm"] = not page.locator(
            "#generate-sdxl-composer"
        ).is_visible()
        assertions["ddpm_unconditional_composer_visible"] = page.locator(
            "#generate-ddpm-composer"
        ).is_visible()

        shot_3 = proof_dir / "gen_03_ddpm_unconditional_composer.png"
        page.screenshot(path=str(shot_3))
        screenshots.append(str(shot_3))

        # 4. Run 1-Checkpoint Scratch DDPM sampling from Generate page
        page.locator("#gen-ddpm-steps").evaluate(
            """(el) => {
                el.value = "8";
                el.dispatchEvent(new Event("input", { bubbles: true }));
            }"""
        )
        page.locator("#generate-ddpm-submit").click()
        page.locator("#generate-result-img").wait_for(state="visible", timeout=60000)
        page.locator("#generate-strips-section img").wait_for(state="visible", timeout=60000)
        page.wait_for_timeout(350)

        ddpm_run_id = page.locator(
            "#generate-feed [data-generated-run-id]"
        ).get_attribute("data-generated-run-id")
        assertions["ddpm_single_run_id"] = ddpm_run_id
        assertions["ddpm_single_image_loaded"] = page.evaluate(
            """() => {
                const img = document.querySelector('#generate-result-img');
                return Boolean(img && img.complete && img.naturalWidth > 0);
            }"""
        )

        shot_4 = proof_dir / "gen_04_ddpm_single_result.png"
        page.screenshot(path=str(shot_4))
        screenshots.append(str(shot_4))

        browser.close()

    all_on_disk = list_runs(runs_dir=runs_dir, showcase_dir=showcase_dir)
    sdxl_rec = next(
        (r for r in all_on_disk if r.manifest.run_id == assertions.get("sdxl_single_run_id")),
        None,
    )
    ddpm_rec = next(
        (r for r in all_on_disk if r.manifest.run_id == assertions.get("ddpm_single_run_id")),
        None,
    )
    disk_checks = {
        "sdxl_single_run_exists": sdxl_rec is not None,
        "sdxl_single_slot_count": len(sdxl_rec.manifest.slots) if sdxl_rec else 0,
        "ddpm_single_run_exists": ddpm_rec is not None,
        "ddpm_single_slot_count": len(ddpm_rec.manifest.slots) if ddpm_rec else 0,
    }

    all_passed = (
        len(console_errors) == 0
        and len(page_errors) == 0
        and assertions["picker_has_sdxl_and_ddpm_groups"]
        and assertions["picker_has_no_not_on_disk_placeholders"]
        and assertions["generate_trigger_words_default_checked"]
        and assertions["sdxl_single_image_loaded"]
        and assertions["generate_micro_actions_visible"]
        and assertions["picker_lists_ddpm_checkpoints"]
        and assertions["sdxl_prompt_hidden_for_ddpm"]
        and assertions["ddpm_unconditional_composer_visible"]
        and assertions["ddpm_single_image_loaded"]
        and disk_checks["sdxl_single_run_exists"]
        and disk_checks["sdxl_single_slot_count"] == 1
        and disk_checks["ddpm_single_run_exists"]
        and disk_checks["ddpm_single_slot_count"] == 1
    )

    report = {
        "passed": all_passed,
        "url": url,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "assertions": assertions,
        "disk_checks": disk_checks,
        "screenshots": screenshots,
    }
    report_path = proof_dir / "generate_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


def cmd_drive_compare(args: argparse.Namespace) -> int:
    """Drive live Compare workspace (normal 3-Slot + 2-adapter blend + strips + Blind Mode)."""
    from playwright.sync_api import sync_playwright

    state_dir = Path(args.state_dir).resolve()
    state = _load_state(state_dir)
    url = str(state["url"])
    runs_dir = Path(state["runs_dir"])
    showcase_dir = Path(state["showcase_dir"])
    proof_dir = Path(args.proof_dir).resolve() if args.proof_dir else Path(state["proof_dir"])
    proof_dir.mkdir(parents=True, exist_ok=True)

    console_errors: list[str] = []
    page_errors: list[str] = []
    screenshots: list[str] = []
    assertions: dict[str, Any] = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROMIUM_PATH,
            headless=True,
            args=["--no-sandbox", "--disable-gpu"],
        )
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            color_scheme="dark",
        )
        page = context.new_page()

        def _on_console(msg: Any) -> None:
            if msg.type == "error":
                console_errors.append(str(msg.text))

        page.on("console", _on_console)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        # 1. Load Compare Hero in mock mode
        page.goto(url, wait_until="networkidle", timeout=30000)
        page.locator("#nav-compare").click()
        page.locator("#header-slot-bar .slot-pill").first.wait_for(state="visible", timeout=15000)
        page.wait_for_timeout(250)

        assertions["worker_status_is_mock"] = (
            page.locator("#worker-status-label").inner_text().strip() == "Mock"
        )
        initial_recent_count = page.locator("#sidebar-recent-runs .recent-run-item").count()
        assertions["initial_recent_runs_count"] = initial_recent_count

        # 2. Configure Slot 3 as a 2-Style-Adapter Blend (Pokemon 0.6 + LoL Splash 0.5)
        page.locator("#header-slot-bar .slot-pill").nth(2).click()
        page.locator("#slot-editor-popover").wait_for(state="visible", timeout=10000)
        page.locator("#slot-edit-adapter-1").select_option("pokemon-sdxl-lora")
        page.locator("#slot-edit-strength-1").fill("0.6")
        page.locator("#slot-edit-strength-1").dispatch_event("input")
        page.locator("#slot-blend-toggle").click()
        page.locator("#slot-edit-adapter-2").select_option("lol-splash-sdxl-lora")
        page.locator("#slot-edit-strength-2").fill("0.5")
        page.locator("#slot-edit-strength-2").dispatch_event("input")
        page.wait_for_timeout(200)

        slot_trig = page.locator("#slot-popover-trigger-toggle")
        slot_trig.wait_for(state="visible", timeout=10000)
        slot_trig_default_on = slot_trig.is_checked()
        slot_trig.uncheck()
        page.wait_for_timeout(120)
        slot_trig_off = not page.locator("#slot-popover-trigger-toggle").is_checked()
        page.locator("#slot-popover-trigger-toggle").check()
        page.wait_for_timeout(120)
        slot_trig_restored = page.locator("#slot-popover-trigger-toggle").is_checked()
        assertions["slot_popover_trigger_toggle_works"] = (
            slot_trig_default_on and slot_trig_off and slot_trig_restored
        )

        pop_box = page.locator("#slot-editor-popover").bounding_box()
        slot_pill_box = page.locator("#header-slot-bar .slot-pill").nth(2).bounding_box()
        assert pop_box is not None and slot_pill_box is not None
        assertions["slot_editor_anchored_below_pill"] = (
            pop_box["y"] >= slot_pill_box["y"] + slot_pill_box["height"]
            and abs(pop_box["x"] - slot_pill_box["x"]) < 80
        )

        shot_1 = proof_dir / "01_compare_slot_blend_editor.png"
        page.screenshot(path=str(shot_1))
        screenshots.append(str(shot_1))

        page.locator("#slot-edit-done").click()
        page.wait_for_timeout(150)

        slot_3_label = page.locator("#header-slot-bar .slot-pill").nth(2).inner_text()
        assertions["slot_3_blend_configured"] = (
            "Pokemon" in slot_3_label and "LoL Splash" in slot_3_label
        )

        # 3. Open Parameters popover, verify Auto trigger words, set seed 2026 & Denoising Strip
        page.locator("#composer-settings-btn").click()
        page.locator("#composer-settings-popover").wait_for(state="visible", timeout=10000)
        assertions["composer_trigger_words_default_checked"] = (
            page.locator("#composer-trigger-words").is_visible()
            and page.locator("#composer-trigger-words").is_checked()
        )
        page.locator("#param-seed").fill("2026")
        page.locator("#param-denoising-strip").check()
        page.wait_for_timeout(150)
        page.locator("#close-settings-btn").click()

        # Submit normal 3-Slot Comparison
        prompt_normal = (
            "a flame-tailed fox crouching on a mossy cliff at twilight, volumetric light"
        )
        page.locator("#composer-prompt").fill(prompt_normal)
        page.locator("#composer-submit").click()

        # Wait until all 3 Slot images + denoising strips render and Run saves
        page.locator("#compare-arena-grid .arena-pane[data-slot-status='done']").nth(2).wait_for(
            state="visible", timeout=20000
        )
        page.locator("#compare-strips-section img").nth(2).wait_for(
            state="visible", timeout=15000
        )
        page.wait_for_timeout(400)

        normal_run_id = page.locator("#compare-feed [data-reloaded-run-id]").get_attribute(
            "data-reloaded-run-id"
        )
        assertions["normal_run_id"] = normal_run_id
        assertions["normal_3_slot_images_loaded"] = page.evaluate(
            """() => {
                const imgs = Array.from(document.querySelectorAll('#compare-arena-grid img'));
                return imgs.length === 3 && imgs.every(i => i.complete && i.naturalWidth >= 768);
            }"""
        )
        assertions["normal_3_strips_loaded"] = page.evaluate(
            """() => {
                const imgs = Array.from(document.querySelectorAll('#compare-strips-section img'));
                return imgs.length === 3 && imgs.every(i => i.complete && i.naturalWidth > 400);
            }"""
        )
        assertions["compare_pane_micro_actions_rendered"] = (
            page.locator("#compare-arena-grid [data-pane-copy-seed]").count() == 3
            and page.locator("#compare-arena-grid [data-pane-copy-prompt]").count() == 3
            and page.locator("#compare-arena-grid [data-pane-expand]").count() == 3
        )

        shot_2 = proof_dir / "02_compare_normal_3slot_arena.png"
        page.screenshot(path=str(shot_2))
        screenshots.append(str(shot_2))

        # Scroll down to capture Denoising Progression Strips clearly
        page.locator("#compare-strips-section").scroll_into_view_if_needed()
        page.wait_for_timeout(200)
        shot_3 = proof_dir / "03_compare_normal_denoising_strips.png"
        page.screenshot(path=str(shot_3))
        screenshots.append(str(shot_3))

        # Verify sidebar refreshed immediately with the new Run
        assertions["sidebar_updated_after_normal_run"] = (
            page.locator("#sidebar-recent-runs .recent-run-item").count()
            == initial_recent_count + 1
        )

        # 4. Blind Mode Comparison: reset to Hero, enable Blind Mode, run 3-Slot Comparison
        page.locator("#arena-reset-btn").click()
        page.locator("#compare-hero").wait_for(state="visible", timeout=10000)
        page.locator("#composer-blind-toggle").click()
        page.wait_for_timeout(150)

        prompt_blind = "an armored storm knight wielding a glowing halberd in driving rain"
        page.locator("#composer-prompt").fill(prompt_blind)
        page.locator("#composer-submit").click()

        page.locator("#compare-arena-grid .arena-pane[data-slot-status='done']").nth(2).wait_for(
            state="visible", timeout=20000
        )
        page.locator("#arena-vote-btn-0").wait_for(state="visible", timeout=10000)
        page.wait_for_timeout(400)

        blind_run_id = page.locator("#compare-feed [data-reloaded-run-id]").get_attribute(
            "data-reloaded-run-id"
        )
        assertions["blind_run_id"] = blind_run_id

        # Verify BEFORE REVEAL: anonymous Model A / B / C only — ZERO real adapter names leaked!
        arena_text_before = page.locator("#compare-feed").inner_text()
        pane_titles_before = [
            page.locator("#compare-arena-grid .arena-pane-title").nth(i).inner_text().strip()
            for i in range(3)
        ]
        assertions["blind_before_titles"] = pane_titles_before
        assertions["blind_before_labels_anonymous"] = pane_titles_before == [
            "Model A",
            "Model B",
            "Model C",
        ]
        leaked_tokens = ["SDXL Base", "Pokemon", "LoL Splash", "pokemon-sdxl-lora", "lol-splash"]
        assertions["blind_before_no_label_leak"] = not any(
            tok.lower() in arena_text_before.lower() for tok in leaked_tokens
        )

        # Vote Model A while staying masked
        page.locator("#arena-vote-btn-0").click()
        page.wait_for_timeout(300)
        vote_btn_text = page.locator("#arena-vote-btn-0").inner_text().strip()
        assertions["blind_vote_recorded_while_masked"] = (
            "Picked Model A" in vote_btn_text
            and page.locator("#compare-feed [data-blind-masked]").get_attribute(
                "data-blind-masked"
            )
            == "true"
        )

        # Scroll back to top of feed/canvas so full Arena + Vote buttons + Tie/Reveal bar show
        page.evaluate(
            """() => {
                for (const id of ['compare-feed', 'workspace-canvas']) {
                    const el = document.getElementById(id);
                    if (el) el.scrollTop = 0;
                }
            }"""
        )
        page.wait_for_timeout(200)
        shot_4 = proof_dir / "04_compare_blind_before_reveal.png"
        page.screenshot(path=str(shot_4))
        screenshots.append(str(shot_4))

        # 5. Click Reveal -> verify true Slot identities + Winner highlight + persistence!
        page.locator("#arena-reveal-btn").click()
        page.locator("#compare-arena-grid .arena-pane.is-winner").wait_for(
            state="visible", timeout=10000
        )
        page.wait_for_timeout(350)

        pane_titles_after = [
            page.locator("#compare-arena-grid .arena-pane-title").nth(i).inner_text().strip()
            for i in range(3)
        ]
        assertions["blind_after_titles"] = pane_titles_after
        assertions["blind_after_reveals_true_identities"] = (
            "SDXL Base" in pane_titles_after
            and any("Pokemon" in t and "LoL Splash" in t for t in pane_titles_after)
            and any(t.startswith("Pokemon · 0.8") for t in pane_titles_after)
        )
        assertions["blind_after_winner_highlighted"] = (
            page.locator("#compare-arena-grid .arena-pane.is-winner").count() == 1
        )
        assertions["blind_after_reveal_button_confirmed"] = (
            "Revealed" in page.locator("#arena-reveal-btn").inner_text()
        )

        page.evaluate(
            """() => {
                for (const id of ['compare-feed', 'workspace-canvas']) {
                    const el = document.getElementById(id);
                    if (el) el.scrollTop = 0;
                }
            }"""
        )
        page.wait_for_timeout(200)
        shot_5 = proof_dir / "05_compare_blind_after_reveal.png"
        page.screenshot(path=str(shot_5))
        screenshots.append(str(shot_5))

        # 6. Open Runs Gallery and confirm both new Runs appear immediately with thumbnails
        page.locator("#nav-gallery").click()
        page.locator("#gallery-grid .run-card").first.wait_for(state="visible", timeout=15000)
        page.wait_for_timeout(300)
        gallery_text = page.locator("#gallery-grid").inner_text()
        assertions["gallery_shows_both_new_comparisons"] = (
            "flame-tailed fox" in gallery_text.lower()
            and "armored storm knight" in gallery_text.lower()
            and "Blind Revealed" in gallery_text
        )

        shot_6 = proof_dir / "06_runs_gallery_with_live_comparisons.png"
        page.screenshot(path=str(shot_6))
        screenshots.append(str(shot_6))

        browser.close()

    # Verify disk side effects for both Runs directly
    assert normal_run_id and blind_run_id
    normal_manifest_path = runs_dir / normal_run_id / "manifest.json"
    blind_manifest_path = runs_dir / blind_run_id / "manifest.json"
    normal_manifest = json.loads(normal_manifest_path.read_text(encoding="utf-8"))
    blind_manifest = json.loads(blind_manifest_path.read_text(encoding="utf-8"))

    all_on_disk = list_runs(runs_dir=runs_dir, showcase_dir=showcase_dir)
    disk_checks = {
        "normal_manifest_exists": normal_manifest_path.is_file(),
        "normal_slots_count": len(normal_manifest.get("slots", [])),
        "normal_pngs_and_strips_exist": all(
            (runs_dir / normal_run_id / s["image_relpath"]).is_file()
            and s.get("strip_relpath")
            and (runs_dir / normal_run_id / s["strip_relpath"]).is_file()
            for s in normal_manifest.get("slots", [])
        ),
        "blind_manifest_exists": blind_manifest_path.is_file(),
        "blind_state_persisted_revealed": bool(
            blind_manifest.get("blind_state", {}).get("revealed") is True
        ),
        "blind_state_winner_label": blind_manifest.get("blind_state", {}).get(
            "winner_anonymous_label"
        ),
        "blind_state_display_order": blind_manifest.get("blind_state", {}).get("display_order"),
        "total_runs_on_disk": len(all_on_disk),
    }

    all_passed = (
        len(console_errors) == 0
        and len(page_errors) == 0
        and assertions["worker_status_is_mock"]
        and assertions["slot_editor_anchored_below_pill"]
        and assertions["slot_popover_trigger_toggle_works"]
        and assertions["composer_trigger_words_default_checked"]
        and assertions["slot_3_blend_configured"]
        and assertions["normal_3_slot_images_loaded"]
        and assertions["normal_3_strips_loaded"]
        and assertions["compare_pane_micro_actions_rendered"]
        and assertions["sidebar_updated_after_normal_run"]
        and assertions["blind_before_labels_anonymous"]
        and assertions["blind_before_no_label_leak"]
        and assertions["blind_vote_recorded_while_masked"]
        and assertions["blind_after_reveals_true_identities"]
        and assertions["blind_after_winner_highlighted"]
        and assertions["blind_after_reveal_button_confirmed"]
        and assertions["gallery_shows_both_new_comparisons"]
        and disk_checks["normal_manifest_exists"]
        and disk_checks["normal_slots_count"] == 3
        and disk_checks["normal_pngs_and_strips_exist"]
        and disk_checks["blind_manifest_exists"]
        and disk_checks["blind_state_persisted_revealed"]
        and disk_checks["blind_state_winner_label"] == "Model A"
        and len(disk_checks["blind_state_display_order"] or []) == 3
    )

    report = {
        "passed": all_passed,
        "url": url,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "assertions": assertions,
        "disk_checks": disk_checks,
        "screenshots": screenshots,
    }
    report_path = proof_dir / "compare_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


def _stop_pid_group(pid: int, proc: subprocess.Popen[bytes] | None = None) -> None:
    if proc is not None and proc.poll() is not None:
        return
    if not _pid_alive(pid):
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    if proc is not None:
        try:
            proc.wait(timeout=5.0)
            return
        except subprocess.TimeoutExpired:
            pass
    else:
        deadline = time.monotonic() + 5.0
        while _pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.15)
    if _pid_alive(pid):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        if proc is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2.0)


def _wait_for_worker_ready(
    url: str,
    token: str,
    *,
    proc: subprocess.Popen[bytes],
    log_path: Path,
    timeout_s: float = 25.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = "unknown"
    while time.monotonic() < deadline:
        exit_code = proc.poll()
        if exit_code is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
            raise RuntimeError(
                f"daedalus worker exited early with code {exit_code}.\nLog output:\n{tail}"
            )
        try:
            req = urllib.request.Request(
                f"{url}/health",
                headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    if payload.get("status") == "ok":
                        return dict(payload)
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            last_err = str(exc)
        time.sleep(0.2)
    raise RuntimeError(
        f"daedalus worker did not become ready at {url} within {timeout_s}s: {last_err}"
    )


def _launch_local_mock_worker(
    *,
    state_dir: Path,
    registry_path: Path,
    host: str,
    label: str,
    token: str,
    slug: str,
) -> tuple[subprocess.Popen[bytes], str, int, Path]:
    port = _pick_ephemeral_port(host)
    url = f"http://{host}:{port}"
    log_path = state_dir / f"{slug}.log"
    cmd = [
        *_daedalus_base_cmd(),
        "worker",
        "--mock",
        "--host",
        host,
        "--port",
        str(port),
        "--registry",
        str(registry_path),
        "--token",
        token,
        "--label",
        label,
    ]
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        _wait_for_worker_ready(url, token, proc=proc, log_path=log_path)
    except Exception:
        _stop_pid_group(proc.pid)
        log_file.close()
        raise
    log_file.close()
    return proc, url, port, log_path


def cmd_drive_worker(args: argparse.Namespace) -> int:
    """Drive real 2-Worker pool registration, live HTTP Compare, and real disconnect failover."""
    from playwright.sync_api import sync_playwright

    state_dir = Path(args.state_dir).resolve()
    state = _load_state(state_dir)
    studio_url = str(state["url"])
    registry_path = Path(state["registry_path"])
    runs_dir = Path(state["runs_dir"])
    showcase_dir = Path(state["showcase_dir"])
    proof_dir = Path(args.proof_dir).resolve() if args.proof_dir else Path(state["proof_dir"])
    proof_dir.mkdir(parents=True, exist_ok=True)

    host = "127.0.0.1"
    tok1 = "verify-worker-token-primary-01"
    tok2 = "verify-worker-token-backup-02"
    workers_file = state_dir / "workers.json"

    proc1: subprocess.Popen[bytes] | None = None
    proc2: subprocess.Popen[bytes] | None = None
    console_errors: list[str] = []
    page_errors: list[str] = []
    screenshots: list[str] = []
    assertions: dict[str, Any] = {}

    try:
        proc1, w1_url, w1_port, _ = _launch_local_mock_worker(
            state_dir=state_dir,
            registry_path=registry_path,
            host=host,
            label="Worker 1",
            token=tok1,
            slug="worker1",
        )
        proc2, w2_url, w2_port, _ = _launch_local_mock_worker(
            state_dir=state_dir,
            registry_path=registry_path,
            host=host,
            label="Worker 2",
            token=tok2,
            slug="worker2",
        )
        workers_file.write_text(
            json.dumps(
                {
                    "worker1": {"pid": proc1.pid, "url": w1_url, "port": w1_port},
                    "worker2": {"pid": proc2.pid, "url": w2_url, "port": w2_port},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        # Verify real Worker HTTP 401 auth boundary directly before driving UI
        unauth_status: int | None = None
        try:
            urllib.request.urlopen(f"{w1_url}/health", timeout=3.0)
        except urllib.error.HTTPError as exc:
            unauth_status = exc.code
        assertions["worker1_rejects_unauthenticated_401"] = unauth_status == 401

        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=CHROMIUM_PATH,
                headless=True,
                args=["--no-sandbox", "--disable-gpu"],
            )
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                color_scheme="dark",
            )
            page = context.new_page()

            def _on_console(msg: Any) -> None:
                if msg.type == "error":
                    console_errors.append(str(msg.text))

            page.on("console", _on_console)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            # 1. Open Studio in Local CPU mode (NOT --mock!)
            page.goto(studio_url, wait_until="networkidle", timeout=30000)
            page.locator("#worker-status-btn").wait_for(state="visible", timeout=15000)
            page.wait_for_timeout(200)
            assertions["initial_status_is_local_cpu"] = (
                page.locator("#worker-status-label").inner_text().strip() == "Local CPU"
            )

            # 2. Open Worker Pool modal, add Worker 1 & Worker 2, test both
            page.locator("#worker-status-btn").click()
            page.locator("#worker-modal").wait_for(state="visible", timeout=10000)
            page.locator("#worker-url-input").fill(w1_url)
            page.locator("#worker-token-input").fill(tok1)
            page.locator("#worker-label-input").fill("Worker 1")
            page.locator("#worker-add-btn").click()
            page.locator("#worker-endpoints-list [data-worker-id]").first.wait_for(
                state="visible", timeout=10000
            )
            page.wait_for_timeout(250)

            assertions["sidebar_connected_1_after_w1"] = (
                page.locator("#worker-status-label").inner_text().strip() == "Connected (1)"
            )

            page.locator("#worker-url-input").fill(w2_url)
            page.locator("#worker-token-input").fill(tok2)
            page.locator("#worker-label-input").fill("Worker 2")
            page.locator("#worker-add-btn").click()
            page.locator("#worker-endpoints-list [data-worker-id]").nth(1).wait_for(
                state="visible", timeout=10000
            )
            page.wait_for_timeout(250)

            # Click Test on both configured Workers
            page.locator("#worker-endpoints-list [data-worker-test]").nth(0).click()
            page.wait_for_timeout(300)
            page.locator("#worker-endpoints-list [data-worker-test]").nth(1).click()
            page.wait_for_timeout(300)

            assertions["sidebar_connected_2_after_w2"] = (
                page.locator("#worker-status-label").inner_text().strip() == "Connected (2)"
            )
            assertions["both_workers_healthy_in_modal"] = (
                page.locator('#worker-endpoints-list [data-worker-healthy="true"]').count() == 2
            )

            shot_1 = proof_dir / "worker_01_modal_two_connected.png"
            page.screenshot(path=str(shot_1))
            screenshots.append(str(shot_1))

            page.locator("#worker-modal-close").click()
            page.wait_for_timeout(150)

            # 3. Navigate to Compare & run live 3-Slot Comparison over real HTTP to Worker 1
            page.locator("#nav-compare").click()
            page.locator("#composer-prompt").wait_for(state="visible", timeout=10000)
            prompt_1 = "a glowing crystal phoenix soaring over an obsidian canyon at dusk"
            page.locator("#composer-prompt").fill(prompt_1)
            page.locator("#composer-submit").click()
            page.locator("#compare-arena-grid .arena-pane[data-slot-status='done']").nth(
                2
            ).wait_for(state="visible", timeout=30000)
            page.wait_for_timeout(450)

            run1_id = page.locator("#compare-feed [data-reloaded-run-id]").get_attribute(
                "data-reloaded-run-id"
            )
            assertions["run1_id"] = run1_id
            worker_tags_1 = [
                page.locator("#compare-arena-grid .arena-worker-tag").nth(i).inner_text().strip()
                for i in range(page.locator("#compare-arena-grid .arena-worker-tag").count())
            ]
            assertions["run1_worker_tags"] = worker_tags_1
            assertions["run1_all_slots_on_worker1"] = worker_tags_1 == [
                "Worker 1",
                "Worker 1",
                "Worker 1",
            ]
            assertions["run1_images_loaded"] = page.evaluate(
                """() => {
                    const imgs = Array.from(document.querySelectorAll('#compare-arena-grid img'));
                    return imgs.length === 3 && imgs.every(
                        i => i.complete && i.naturalWidth >= 768
                    );
                }"""
            )

            shot_2 = proof_dir / "worker_02_live_comparison_worker1.png"
            page.screenshot(path=str(shot_2))
            screenshots.append(str(shot_2))

            # 4. Real disconnect: kill Worker 1's actual process!
            _stop_pid_group(proc1.pid, proc=proc1)
            assertions["worker1_process_stopped"] = (
                proc1.poll() is not None and not _pid_alive(proc1.pid)
            )

            # Reset Compare and submit a 2nd 3-Slot Comparison -> automatic failover to Worker 2!
            page.locator("#arena-reset-btn").click()
            page.locator("#compare-hero").wait_for(state="visible", timeout=10000)
            prompt_2 = "a floating botanical conservatory illuminated by warm amber lanterns"
            page.locator("#composer-prompt").fill(prompt_2)
            page.locator("#composer-submit").click()

            page.locator("#compare-arena-grid .arena-pane[data-slot-status='done']").nth(
                2
            ).wait_for(state="visible", timeout=30000)
            page.wait_for_timeout(500)

            run2_id = page.locator("#compare-feed [data-reloaded-run-id]").get_attribute(
                "data-reloaded-run-id"
            )
            assertions["run2_id"] = run2_id
            notice_text = page.locator("#compare-notice-banner").inner_text()
            assertions["failover_banner_visible"] = page.locator(
                "#compare-notice-banner"
            ).is_visible()
            assertions["failover_banner_mentions_workers"] = (
                "Worker 1" in notice_text and "Worker 2" in notice_text
            )
            worker_tags_2 = [
                page.locator("#compare-arena-grid .arena-worker-tag").nth(i).inner_text().strip()
                for i in range(page.locator("#compare-arena-grid .arena-worker-tag").count())
            ]
            assertions["run2_worker_tags"] = worker_tags_2
            assertions["run2_failed_over_to_worker2"] = worker_tags_2 == [
                "Worker 2",
                "Worker 2",
                "Worker 2",
            ]
            assertions["sidebar_updated_to_connected_1"] = (
                page.locator("#worker-status-label").inner_text().strip() == "Connected (1)"
            )

            shot_3 = proof_dir / "worker_03_failover_to_worker2.png"
            page.screenshot(path=str(shot_3))
            screenshots.append(str(shot_3))

            # 5. Open Worker Pool modal to inspect updated Offline / Primary badges
            page.locator("#worker-status-btn").click()
            page.locator("#worker-modal").wait_for(state="visible", timeout=10000)
            page.wait_for_timeout(300)
            assertions["modal_shows_1_healthy_1_offline"] = (
                page.locator('#worker-endpoints-list [data-worker-healthy="true"]').count() == 1
                and page.locator('#worker-endpoints-list [data-worker-healthy="false"]').count()
                == 1
            )

            shot_4 = proof_dir / "worker_04_modal_after_failover.png"
            page.screenshot(path=str(shot_4))
            screenshots.append(str(shot_4))

            browser.close()
    finally:
        if proc1 is not None:
            _stop_pid_group(proc1.pid, proc=proc1)
        if proc2 is not None:
            _stop_pid_group(proc2.pid, proc=proc2)
        workers_file.unlink(missing_ok=True)

    # Verify disk side effects for both remote Runs
    assert assertions.get("run1_id") and assertions.get("run2_id")
    r1_dir = runs_dir / str(assertions["run1_id"])
    r2_dir = runs_dir / str(assertions["run2_id"])
    m1 = json.loads((r1_dir / "manifest.json").read_text(encoding="utf-8"))
    m2 = json.loads((r2_dir / "manifest.json").read_text(encoding="utf-8"))

    disk_checks = {
        "run1_execution_mode": m1.get("parameters", {}).get("execution_mode"),
        "run2_execution_mode": m2.get("parameters", {}).get("execution_mode"),
        "run1_worker_labels": [s.get("worker_label") for s in m1.get("slots", [])],
        "run2_worker_labels": [s.get("worker_label") for s in m2.get("slots", [])],
        "run1_pngs_exist": all(
            (r1_dir / s["image_relpath"]).is_file() for s in m1.get("slots", [])
        ),
        "run2_pngs_exist": all(
            (r2_dir / s["image_relpath"]).is_file() for s in m2.get("slots", [])
        ),
        "total_runs_on_disk": len(list_runs(runs_dir=runs_dir, showcase_dir=showcase_dir)),
    }

    all_passed = (
        len(console_errors) == 0
        and len(page_errors) == 0
        and assertions["worker1_rejects_unauthenticated_401"]
        and assertions["initial_status_is_local_cpu"]
        and assertions["sidebar_connected_1_after_w1"]
        and assertions["sidebar_connected_2_after_w2"]
        and assertions["both_workers_healthy_in_modal"]
        and assertions["run1_all_slots_on_worker1"]
        and assertions["run1_images_loaded"]
        and assertions["worker1_process_stopped"]
        and assertions["failover_banner_visible"]
        and assertions["failover_banner_mentions_workers"]
        and assertions["run2_failed_over_to_worker2"]
        and assertions["sidebar_updated_to_connected_1"]
        and assertions["modal_shows_1_healthy_1_offline"]
        and disk_checks["run1_execution_mode"] == "remote"
        and disk_checks["run2_execution_mode"] == "remote"
        and disk_checks["run1_worker_labels"] == ["Worker 1", "Worker 1", "Worker 1"]
        and disk_checks["run2_worker_labels"] == ["Worker 2", "Worker 2", "Worker 2"]
        and disk_checks["run1_pngs_exist"]
        and disk_checks["run2_pngs_exist"]
    )

    report = {
        "passed": all_passed,
        "url": studio_url,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "assertions": assertions,
        "disk_checks": disk_checks,
        "screenshots": screenshots,
    }
    report_path = proof_dir / "worker_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


def cmd_cleanup(args: argparse.Namespace) -> int:
    state_dir = Path(args.state_dir).resolve()
    state_file = state_dir / "server.json"
    workers_file = state_dir / "workers.json"
    proof_dir = state_dir / "proof"

    killed_pid: int | None = None
    if state_file.is_file():
        state = json.loads(state_file.read_text(encoding="utf-8"))
        pid = int(state["pid"])
        proof_dir = Path(state.get("proof_dir", proof_dir))
        if _pid_alive(pid):
            _stop_pid_group(pid)
            killed_pid = pid
        state_file.unlink(missing_ok=True)

    stopped_worker_pids: list[int] = []
    if workers_file.is_file():
        workers_meta = json.loads(workers_file.read_text(encoding="utf-8"))
        for info in workers_meta.values():
            w_pid = int(info["pid"])
            if _pid_alive(w_pid):
                _stop_pid_group(w_pid)
                stopped_worker_pids.append(w_pid)
        workers_file.unlink(missing_ok=True)

    surviving_proof = sorted(str(p) for p in proof_dir.glob("*")) if proof_dir.is_dir() else []
    print(
        json.dumps(
            {
                "cleaned": True,
                "stopped_pid": killed_pid,
                "stopped_worker_pids": stopped_worker_pids,
                "proof_dir": str(proof_dir),
                "surviving_proof_files": surviving_proof,
            },
            indent=2,
        )
    )
    return 0


def cmd_drive_benchmark(args: argparse.Namespace) -> int:
    """Drive the CLIP Benchmark workspace (suite, Plotly chart, tables, disk persistence)."""
    state_dir = Path(args.state_dir).resolve()
    info = _load_state(state_dir)
    url = str(info["url"])
    runs_dir = Path(str(info["runs_dir"]))
    proof_dir = Path(args.proof_dir).resolve() if args.proof_dir else Path(str(info["proof_dir"]))
    proof_dir.mkdir(parents=True, exist_ok=True)

    from playwright.sync_api import sync_playwright

    console_errors: list[str] = []
    page_errors: list[str] = []
    assertions: dict[str, Any] = {}
    screenshots: list[str] = []

    def capture(page: Any, name: str) -> str:
        path = proof_dir / name
        page.screenshot(path=str(path), full_page=False)
        screenshots.append(str(path))
        return str(path)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=CHROMIUM_PATH,
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        page.on(
            "console",
            lambda msg: console_errors.append(f"[{msg.type}] {msg.text}")
            if msg.type == "error"
            else None,
        )
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        page.goto(url, wait_until="networkidle", timeout=30_000)
        page.wait_for_selector("#nav-benchmark", state="visible", timeout=15_000)
        page.click("#nav-benchmark")
        page.wait_for_selector("#benchmark-suite-select option", state="attached", timeout=15_000)
        page.wait_for_selector(
            "#benchmark-overview .workspace-intro-card", state="visible", timeout=15_000
        )
        capture(page, "bench_01_overview.png")

        suite_options = page.locator("#benchmark-suite-select option").count()
        assertions["suite_options_loaded"] = suite_options >= 1
        assertions["benchmark_trigger_words_default_checked"] = (
            page.locator("#benchmark-trigger-words").is_visible()
            and page.locator("#benchmark-trigger-words").is_checked()
        )

        # Verify subset Slot selection toggles cleanly in Overview, then restore all Slots
        slot_toggle_count = page.locator("[data-benchmark-slot-index]").count()
        assertions["slot_toggles_rendered"] = slot_toggle_count == 4
        page.click("#benchmark-slot-toggle-3")
        page.wait_for_selector("#benchmark-select-all-slots", state="visible", timeout=5_000)
        subset_pills_text = page.locator("#benchmark-suite-pills").inner_text()
        assertions["subset_slot_toggle_updates_header"] = "3/4 slots" in subset_pills_text
        # Restore full 4-Slot suite so the Benchmark verifies all 4 Slots + blend on the chart
        page.click("#benchmark-select-all-slots")
        page.wait_for_timeout(150)
        restored_pills_text = page.locator("#benchmark-suite-pills").inner_text()
        assertions["select_all_slots_restores_full_suite"] = "4 slots" in restored_pills_text

        # Trigger live CLIP Benchmark run in mock mode
        page.click("#benchmark-run-btn")
        page.wait_for_selector("#benchmark-results:not([hidden])", state="visible", timeout=30_000)
        page.wait_for_selector(
            "#benchmark-progress-bar.is-complete", state="attached", timeout=60_000
        )
        page.wait_for_selector(
            "#benchmark-plotly-chart.js-plotly-plot svg.main-svg",
            state="visible",
            timeout=20_000,
        )
        page.wait_for_timeout(350)
        capture(page, "bench_02_plotly_and_ranking.png")

        plotly_box = page.locator("#benchmark-plotly-chart.js-plotly-plot").bounding_box()
        ranking_rows = page.locator("#benchmark-ranking-table tbody tr").count()
        per_prompt_rows = page.locator("#benchmark-per-prompt-table tbody tr").count()
        assertions["plotly_chart_visible_and_sized"] = bool(
            plotly_box and plotly_box["width"] >= 400 and plotly_box["height"] >= 260
        )
        assertions["ranking_rows_count"] = ranking_rows
        assertions["per_prompt_rows_count"] = per_prompt_rows
        assertions["has_export_links"] = (
            page.locator("#benchmark-csv-link").count() == 1
            and page.locator("#benchmark-json-link").count() == 1
        )

        # Scroll down to capture Per-Prompt Breakdown with thumbnails
        page.locator("#benchmark-per-prompt-table").scroll_into_view_if_needed()
        page.wait_for_timeout(200)
        capture(page, "bench_03_per_prompt_table.png")

        # Click first generated thumbnail to confirm Lightbox zoom works
        page.locator(".benchmark-thumb-btn").first.click()
        page.wait_for_selector("#lightbox-modal:not([hidden])", state="visible", timeout=10_000)
        capture(page, "bench_04_thumbnail_lightbox.png")
        page.keyboard.press("Escape")
        page.wait_for_selector("#lightbox-modal[hidden]", state="attached", timeout=10_000)

        # Inspect saved Benchmark Run in Runs Gallery
        page.locator("#benchmark-inspect-saved-btn").scroll_into_view_if_needed()
        page.click("#benchmark-inspect-saved-btn")
        page.wait_for_selector("#run-inspector:not([hidden])", state="visible", timeout=15_000)
        page.wait_for_selector(
            "#run-benchmark-section:not([hidden])", state="visible", timeout=15_000
        )
        page.wait_for_timeout(250)
        assertions["saved_inspector_prompt_groups_count"] = page.locator(
            "#run-slot-grid.is-benchmark-matrix .bench-prompt-group"
        ).count()
        assertions["saved_inspector_shows_all_cells"] = (
            page.locator("#run-slot-grid.is-benchmark-matrix .slot-output-card").count()
            >= 20
        )
        assertions["saved_inspector_detail_table_thumbnails"] = (
            page.locator("#run-benchmark-detail-table .benchmark-thumb-btn img").count() >= 20
        )
        capture(page, "bench_05_saved_in_gallery.png")

        browser.close()

    # Verify disk artifacts for the persisted Benchmark Run
    bench_manifests = sorted(
        (
            p
            for p in runs_dir.glob("*/manifest.json")
            if p.parent.name != "showcase"
            and json.loads(p.read_text(encoding="utf-8")).get("kind") == "benchmark"
            and "style-tradeoff-suite" in p.parent.name
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    assertions["saved_benchmark_run_found"] = len(bench_manifests) >= 1
    if bench_manifests:
        run_dir = bench_manifests[0].parent
        assertions["saved_run_id"] = run_dir.name
        assertions["scores_csv_exists"] = (run_dir / "benchmark" / "scores.csv").is_file()
        assertions["scores_json_exists"] = (run_dir / "benchmark" / "scores.json").is_file()
        bench_pngs = list((run_dir / "benchmark" / "images").glob("*.png"))
        assertions["saved_benchmark_png_count"] = len(bench_pngs)
    else:
        assertions["scores_csv_exists"] = False
        assertions["scores_json_exists"] = False
        assertions["saved_benchmark_png_count"] = 0

    passed = (
        not console_errors
        and not page_errors
        and bool(assertions["suite_options_loaded"])
        and bool(assertions["benchmark_trigger_words_default_checked"])
        and bool(assertions["slot_toggles_rendered"])
        and bool(assertions["subset_slot_toggle_updates_header"])
        and bool(assertions["select_all_slots_restores_full_suite"])
        and bool(assertions["plotly_chart_visible_and_sized"])
        and int(assertions["ranking_rows_count"]) >= 2
        and int(assertions["per_prompt_rows_count"]) >= 4
        and bool(assertions["has_export_links"])
        and int(assertions["saved_inspector_prompt_groups_count"]) >= 5
        and bool(assertions["saved_inspector_shows_all_cells"])
        and bool(assertions["saved_inspector_detail_table_thumbnails"])
        and bool(assertions["saved_benchmark_run_found"])
        and bool(assertions["scores_csv_exists"])
        and bool(assertions["scores_json_exists"])
        and int(assertions["saved_benchmark_png_count"]) >= 4
    )

    report = {
        "passed": passed,
        "url": url,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "assertions": assertions,
        "screenshots": screenshots,
    }
    report_path = proof_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


def _generate_synthetic_ddpm_checkpoints(
    checkpoints_dir: Path,
    *,
    config_path: Path,
) -> list[Path]:
    """Train tiny deterministic synthetic Stage 1 Scratch Checkpoints inside a disposable dir."""
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        *_daedalus_base_cmd(),
        "ddpm",
        "train",
        "--config",
        str(config_path),
        "--device",
        "cpu",
        "--synthetic",
        "--epochs",
        "3",
        "--base-channels",
        "16",
        "--max-batches",
        "2",
        "--output-dir",
        str(checkpoints_dir),
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        tail = (result.stdout + "\n" + result.stderr)[-1200:]
        raise RuntimeError(
            f"Synthetic DDPM checkpoint generation failed (exit {result.returncode}):\n{tail}"
        )
    ckpts = sorted(checkpoints_dir.rglob("*.pt"))
    if len(ckpts) < 2:
        raise RuntimeError(
            f"Expected >= 2 synthetic .pt checkpoints in {checkpoints_dir}, found {len(ckpts)}."
        )
    return ckpts


def _clear_worker_pool(studio_url: str) -> None:
    """Remove any Workers registered in a running Studio server so subsequent drives start clean."""
    with urllib.request.urlopen(f"{studio_url}/api/workers", timeout=5.0) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    for worker in payload.get("workers", []):
        worker_id = worker.get("worker_id")
        if not worker_id:
            continue
        req = urllib.request.Request(
            f"{studio_url}/api/workers/{worker_id}",
            method="DELETE",
        )
        with contextlib.suppress(urllib.error.URLError, OSError):
            urllib.request.urlopen(req, timeout=5.0).close()


def _start_flaky_worker_proxy(
    *,
    target_url: str,
    token: str,
    label: str = "Flaky Worker",
    fail_after: int = 1,
) -> tuple[ThreadingHTTPServer, str]:
    """Start an ephemeral local HTTP proxy that succeeds for `fail_after` generations, then 503s."""
    lock = threading.Lock()
    generate_calls = 0
    expected_auth = f"Bearer {token}"

    class _FlakyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _write_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if self.headers.get("Authorization") != expected_auth:
                self._write_json(401, {"detail": "Unauthorized"})
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path != "/health":
                self._write_json(404, {"detail": "Not found"})
                return
            req = urllib.request.Request(
                f"{target_url}/health",
                headers={"Authorization": expected_auth, "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=10.0) as upstream:
                data = json.loads(upstream.read().decode("utf-8"))
                data["worker_label"] = label
                self._write_json(upstream.status, data)

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b""
            if self.path == "/v1/generate":
                nonlocal generate_calls
                with lock:
                    generate_calls += 1
                    call_num = generate_calls
                if call_num > fail_after:
                    self._write_json(
                        503,
                        {"detail": "Simulated mid-comparison Worker disconnect (flaky proxy)."},
                    )
                    return
            req = urllib.request.Request(
                f"{target_url}{self.path}",
                data=raw_body,
                headers={
                    "Authorization": expected_auth,
                    "Content-Type": self.headers.get("Content-Type", "application/json"),
                    "Accept": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=30.0) as upstream:
                    resp_bytes = upstream.read()
                    try:
                        parsed = json.loads(resp_bytes.decode("utf-8"))
                        if isinstance(parsed, dict) and "worker_label" in parsed:
                            parsed["worker_label"] = label
                        self._write_json(upstream.status, parsed)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        self.send_response(upstream.status)
                        self.send_header("Content-Length", str(len(resp_bytes)))
                        self.end_headers()
                        self.wfile.write(resp_bytes)
            except urllib.error.HTTPError as exc:
                self._write_json(exc.code, {"detail": str(exc)})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FlakyHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def _drive_flaky_worker(args: argparse.Namespace) -> int:
    """Drive flaky-Worker partial Comparison persistence + recovery clearing stale banners."""
    from playwright.sync_api import sync_playwright

    state_dir = Path(args.state_dir).resolve()
    state = _load_state(state_dir)
    studio_url = str(state["url"])
    registry_path = Path(state["registry_path"])
    runs_dir = Path(state["runs_dir"])
    proof_dir = Path(args.proof_dir).resolve() if args.proof_dir else Path(state["proof_dir"])
    proof_dir.mkdir(parents=True, exist_ok=True)

    flaky_tok = "verify-flaky-worker-token-01"
    healthy_tok = "verify-recovery-worker-token-02"
    backing_proc: subprocess.Popen[bytes] | None = None
    healthy_proc: subprocess.Popen[bytes] | None = None
    flaky_server: ThreadingHTTPServer | None = None

    console_errors: list[str] = []
    page_errors: list[str] = []
    screenshots: list[str] = []
    assertions: dict[str, Any] = {}

    try:
        backing_proc, backing_url, _, _ = _launch_local_mock_worker(
            state_dir=state_dir,
            registry_path=registry_path,
            host="127.0.0.1",
            label="Flaky Backing Worker",
            token=flaky_tok,
            slug="flaky_backing_worker",
        )
        healthy_proc, healthy_url, _, _ = _launch_local_mock_worker(
            state_dir=state_dir,
            registry_path=registry_path,
            host="127.0.0.1",
            label="Recovery Worker",
            token=healthy_tok,
            slug="recovery_worker",
        )
        flaky_server, flaky_url = _start_flaky_worker_proxy(
            target_url=backing_url,
            token=flaky_tok,
            label="Flaky Worker",
            fail_after=1,
        )

        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=CHROMIUM_PATH,
                headless=True,
                args=["--no-sandbox", "--disable-gpu"],
            )
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                color_scheme="dark",
            )
            page = context.new_page()
            page.on(
                "console",
                lambda msg: console_errors.append(str(msg.text))
                if msg.type == "error"
                else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            # 1. Attach Flaky Worker (succeeds on Slot 0, HTTP 503 on Slot 1)
            page.goto(studio_url, wait_until="networkidle", timeout=30000)
            page.locator("#worker-status-btn").click()
            page.locator("#worker-modal").wait_for(state="visible", timeout=10000)
            page.locator("#worker-url-input").fill(flaky_url)
            page.locator("#worker-token-input").fill(flaky_tok)
            page.locator("#worker-label-input").fill("Flaky Worker")
            page.locator("#worker-add-btn").click()
            page.locator("#worker-endpoints-list [data-worker-id]").first.wait_for(
                state="visible", timeout=10000
            )
            page.wait_for_timeout(200)
            page.locator("#worker-modal-close").click()
            page.wait_for_timeout(150)

            # 2. Run 3-Slot Comparison -> Slot 0 completes, Slot 1 fails, Partial Run saved
            page.locator("#nav-compare").click()
            page.locator("#composer-prompt").wait_for(state="visible", timeout=10000)
            page.locator("#composer-prompt").fill(
                "a glowing clockwork lighthouse in stormy northern seas"
            )
            page.locator("#composer-submit").click()
            page.locator("#compare-arena-grid .arena-pane[data-slot-status='done']").first.wait_for(
                state="visible", timeout=30000
            )
            page.locator("#compare-notice-banner").wait_for(state="visible", timeout=30000)
            page.wait_for_timeout(400)

            partial_run_id = page.locator("#compare-feed [data-reloaded-run-id]").get_attribute(
                "data-reloaded-run-id"
            )
            notice_text = page.locator("#compare-notice-banner").inner_text()
            assertions["partial_run_id"] = partial_run_id
            assertions["partial_banner_visible"] = page.locator(
                "#compare-notice-banner"
            ).is_visible()
            assertions["partial_banner_mentions_saved"] = (
                "partial" in notice_text.lower() or "1/3" in notice_text
            )
            assertions["partial_done_slots_count"] = page.locator(
                "#compare-arena-grid .arena-pane[data-slot-status='done']"
            ).count()

            shot_1 = proof_dir / "flaky_01_partial_completion.png"
            page.screenshot(path=str(shot_1))
            screenshots.append(str(shot_1))

            # 3. Swap Flaky Worker for healthy Recovery Worker and re-run cleanly
            page.locator("#worker-status-btn").click()
            page.locator("#worker-modal").wait_for(state="visible", timeout=10000)
            page.locator("#worker-endpoints-list [data-worker-remove]").first.click()
            page.wait_for_timeout(250)
            page.locator("#worker-url-input").fill(healthy_url)
            page.locator("#worker-token-input").fill(healthy_tok)
            page.locator("#worker-label-input").fill("Recovery Worker")
            page.locator("#worker-add-btn").click()
            page.locator("#worker-endpoints-list [data-worker-id]").first.wait_for(
                state="visible", timeout=10000
            )
            page.wait_for_timeout(200)
            page.locator("#worker-modal-close").click()
            page.wait_for_timeout(150)

            page.locator("#arena-reset-btn").click()
            page.locator("#compare-hero").wait_for(state="visible", timeout=10000)
            page.locator("#composer-prompt").fill(
                "a sunlit glass greenhouse filled with bioluminescent orchids"
            )
            page.locator("#composer-submit").click()
            page.locator("#compare-arena-grid .arena-pane[data-slot-status='done']").nth(
                2
            ).wait_for(state="visible", timeout=30000)
            page.wait_for_timeout(400)

            recovered_run_id = page.locator("#compare-feed [data-reloaded-run-id]").get_attribute(
                "data-reloaded-run-id"
            )
            assertions["recovered_run_id"] = recovered_run_id
            assertions["recovery_all_3_slots_done"] = (
                page.locator("#compare-arena-grid .arena-pane[data-slot-status='done']").count()
                == 3
            )
            assertions["stale_banner_cleared_on_recovery"] = not page.locator(
                "#compare-notice-banner"
            ).is_visible()

            shot_2 = proof_dir / "flaky_02_recovered_clean_banner.png"
            page.screenshot(path=str(shot_2))
            screenshots.append(str(shot_2))

            browser.close()
    finally:
        if flaky_server is not None:
            flaky_server.shutdown()
            flaky_server.server_close()
        if backing_proc is not None:
            _stop_pid_group(backing_proc.pid, proc=backing_proc)
        if healthy_proc is not None:
            _stop_pid_group(healthy_proc.pid, proc=healthy_proc)
        _clear_worker_pool(studio_url)

    partial_manifest_ok = False
    partial_slots_count = 0
    if assertions.get("partial_run_id"):
        p_manifest_path = runs_dir / str(assertions["partial_run_id"]) / "manifest.json"
        if p_manifest_path.is_file():
            p_manifest = json.loads(p_manifest_path.read_text(encoding="utf-8"))
            partial_slots_count = len(p_manifest.get("slots", []))
            partial_manifest_ok = partial_slots_count == 1

    recovered_manifest_ok = False
    if assertions.get("recovered_run_id"):
        r_manifest_path = runs_dir / str(assertions["recovered_run_id"]) / "manifest.json"
        if r_manifest_path.is_file():
            r_manifest = json.loads(r_manifest_path.read_text(encoding="utf-8"))
            recovered_manifest_ok = len(r_manifest.get("slots", [])) == 3

    disk_checks = {
        "partial_manifest_has_1_slot": partial_manifest_ok,
        "partial_slots_count": partial_slots_count,
        "recovered_manifest_has_3_slots": recovered_manifest_ok,
    }
    passed = (
        len(console_errors) == 0
        and len(page_errors) == 0
        and bool(assertions.get("partial_banner_visible"))
        and bool(assertions.get("partial_banner_mentions_saved"))
        and assertions.get("partial_done_slots_count") == 1
        and bool(assertions.get("recovery_all_3_slots_done"))
        and bool(assertions.get("stale_banner_cleared_on_recovery"))
        and disk_checks["partial_manifest_has_1_slot"]
        and disk_checks["recovered_manifest_has_3_slots"]
    )
    report = {
        "passed": passed,
        "url": studio_url,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "assertions": assertions,
        "disk_checks": disk_checks,
        "screenshots": screenshots,
    }
    report_path = proof_dir / "flaky_worker_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


def _run_quiet_cmd(
    fn: Callable[[argparse.Namespace], int],
    ns: argparse.Namespace,
) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = int(fn(ns))
    return rc, buf.getvalue()


def cmd_drive_all(args: argparse.Namespace) -> int:
    """Launch isolated local + mock Studio servers, run all drives, tear down PIDs cleanly."""
    t_start = time.monotonic()
    root_dir = Path(args.state_dir).resolve()
    local_dir = root_dir / "local"
    mock_dir = root_dir / "mock"
    checkpoints_dir = root_dir / "checkpoints"
    proof_dir = root_dir / "proof"
    proof_dir.mkdir(parents=True, exist_ok=True)

    registry_path = Path(args.registry).resolve()
    ddpm_config_path = Path(args.ddpm_config).resolve()

    launched_dirs: list[Path] = []
    servers_summary: dict[str, dict[str, Any]] = {}
    drives_summary: dict[str, dict[str, Any]] = {}
    synthetic_ckpts: list[str] = []
    stopped_pids: list[int] = []
    setup_error: str | None = None

    def _execute_drive(
        *,
        name: str,
        server_key: str,
        fn: Callable[[argparse.Namespace], int],
        ns: argparse.Namespace,
        report_path: Path,
    ) -> None:
        print(f"[drive-all] Running {name} ({server_key})...", file=sys.stderr, flush=True)
        d_start = time.monotonic()
        error_msg: str | None = None
        try:
            rc, _ = _run_quiet_cmd(fn, ns)
        except Exception as exc:
            rc = 1
            error_msg = f"{type(exc).__name__}: {exc}"

        report_data: dict[str, Any] = {}
        if report_path.is_file():
            with contextlib.suppress(json.JSONDecodeError, OSError):
                report_data = json.loads(report_path.read_text(encoding="utf-8"))

        c_errors = list(report_data.get("console_errors", []))
        p_errors = list(report_data.get("page_errors", []))
        shots = list(report_data.get("screenshots", []))
        passed = (
            rc == 0
            and error_msg is None
            and bool(report_data.get("passed", False))
            and len(c_errors) == 0
            and len(p_errors) == 0
        )
        entry: dict[str, Any] = {
            "server": server_key,
            "passed": passed,
            "exit_code": rc,
            "console_errors": c_errors,
            "page_errors": p_errors,
            "screenshot_count": len(shots),
            "report_path": str(report_path),
            "duration_seconds": round(time.monotonic() - d_start, 2),
        }
        if error_msg is not None:
            entry["error"] = error_msg
        drives_summary[name] = entry

    try:
        # 1. Generate synthetic Stage 1 Scratch Checkpoints inside disposable state dir
        print(
            f"[drive-all] Generating synthetic DDPM checkpoints in {checkpoints_dir}...",
            file=sys.stderr,
            flush=True,
        )
        ckpt_paths = _generate_synthetic_ddpm_checkpoints(
            checkpoints_dir,
            config_path=ddpm_config_path,
        )
        synthetic_ckpts = [str(p) for p in ckpt_paths]

        # 2. Launch isolated local + mock Studio servers on ephemeral ports
        for server_key, server_dir, mode in (
            ("local", local_dir, "local"),
            ("mock", mock_dir, "mock"),
        ):
            print(
                f"[drive-all] Launching isolated {mode} Studio in {server_dir}...",
                file=sys.stderr,
                flush=True,
            )
            launch_ns = argparse.Namespace(
                state_dir=str(server_dir),
                mode=mode,
                host=args.host,
                port=0,
                registry=str(registry_path),
                checkpoints_dir=[str(checkpoints_dir)],
                seed=True,
                timeout=args.timeout,
            )
            rc, out = _run_quiet_cmd(cmd_launch, launch_ns)
            launched_dirs.append(server_dir)
            launch_info = json.loads(out) if out.strip() else {}
            doc_rc, doc_out = _run_quiet_cmd(
                cmd_doctor, argparse.Namespace(state_dir=str(server_dir))
            )
            doc_info = json.loads(doc_out) if doc_out.strip() else {}
            servers_summary[server_key] = {
                "mode": mode,
                "state_dir": str(server_dir),
                "url": launch_info.get("url"),
                "pid": launch_info.get("pid"),
                "launch_exit_code": rc,
                "doctor_passed": bool(doc_rc == 0 and doc_info.get("healthy")),
            }

        # 3. Run local-mode drives (gallery -> ddpm -> worker [+ optional flaky-worker])
        if servers_summary.get("local", {}).get("doctor_passed"):
            local_url = str(servers_summary["local"]["url"])

            gallery_proof = proof_dir / "gallery"
            _execute_drive(
                name="drive-gallery",
                server_key="local",
                fn=cmd_drive_gallery,
                ns=argparse.Namespace(state_dir=str(local_dir), proof_dir=str(gallery_proof)),
                report_path=gallery_proof / "report.json",
            )

            ddpm_proof = proof_dir / "ddpm"
            _execute_drive(
                name="drive-ddpm",
                server_key="local",
                fn=cmd_drive_ddpm,
                ns=argparse.Namespace(
                    state_dir=str(local_dir),
                    proof_dir=str(ddpm_proof),
                    steps=args.ddpm_steps,
                    seed=args.ddpm_seed,
                ),
                report_path=ddpm_proof / "ddpm_report.json",
            )
            _clear_worker_pool(local_url)

            worker_proof = proof_dir / "worker"
            _execute_drive(
                name="drive-worker",
                server_key="local",
                fn=cmd_drive_worker,
                ns=argparse.Namespace(state_dir=str(local_dir), proof_dir=str(worker_proof)),
                report_path=worker_proof / "worker_report.json",
            )
            _clear_worker_pool(local_url)

            if args.include_flaky_worker:
                flaky_proof = proof_dir / "flaky-worker"
                _execute_drive(
                    name="drive-flaky-worker",
                    server_key="local",
                    fn=_drive_flaky_worker,
                    ns=argparse.Namespace(state_dir=str(local_dir), proof_dir=str(flaky_proof)),
                    report_path=flaky_proof / "flaky_worker_report.json",
                )

        # 4. Run mock-mode drives (generate -> compare -> benchmark)
        if servers_summary.get("mock", {}).get("doctor_passed"):
            gen_proof = proof_dir / "generate"
            _execute_drive(
                name="drive-generate",
                server_key="mock",
                fn=cmd_drive_generate,
                ns=argparse.Namespace(state_dir=str(mock_dir), proof_dir=str(gen_proof)),
                report_path=gen_proof / "generate_report.json",
            )

            cmp_proof = proof_dir / "compare"
            _execute_drive(
                name="drive-compare",
                server_key="mock",
                fn=cmd_drive_compare,
                ns=argparse.Namespace(state_dir=str(mock_dir), proof_dir=str(cmp_proof)),
                report_path=cmp_proof / "compare_report.json",
            )

            bench_proof = proof_dir / "benchmark"
            _execute_drive(
                name="drive-benchmark",
                server_key="mock",
                fn=cmd_drive_benchmark,
                ns=argparse.Namespace(state_dir=str(mock_dir), proof_dir=str(bench_proof)),
                report_path=bench_proof / "benchmark_report.json",
            )
    except Exception as exc:
        setup_error = f"{type(exc).__name__}: {exc}"
    finally:
        # Always tear down ONLY the PIDs launched by this drive-all invocation; preserve proof/
        for sdir in reversed(launched_dirs):
            with contextlib.suppress(Exception):
                _, clean_out = _run_quiet_cmd(
                    cmd_cleanup, argparse.Namespace(state_dir=str(sdir))
                )
                if clean_out.strip():
                    clean_info = json.loads(clean_out)
                    pid = clean_info.get("stopped_pid")
                    if isinstance(pid, int):
                        stopped_pids.append(pid)
                    for wpid in clean_info.get("stopped_worker_pids", []):
                        if isinstance(wpid, int):
                            stopped_pids.append(wpid)

    expected_drives = 7 if args.include_flaky_worker else 6
    total_console_errors = sum(len(d["console_errors"]) for d in drives_summary.values())
    total_page_errors = sum(len(d["page_errors"]) for d in drives_summary.values())
    total_screenshots = sum(int(d["screenshot_count"]) for d in drives_summary.values())
    passed_drives = sum(1 for d in drives_summary.values() if d["passed"])
    all_doctors_ok = (
        len(servers_summary) == 2
        and all(bool(s.get("doctor_passed")) for s in servers_summary.values())
    )
    overall_passed = (
        setup_error is None
        and all_doctors_ok
        and len(drives_summary) == expected_drives
        and passed_drives == expected_drives
        and total_console_errors == 0
        and total_page_errors == 0
    )

    summary: dict[str, Any] = {
        "passed": overall_passed,
        "state_dir": str(root_dir),
        "proof_dir": str(proof_dir),
        "checkpoints_dir": str(checkpoints_dir),
        "synthetic_checkpoints": synthetic_ckpts,
        "include_flaky_worker": bool(args.include_flaky_worker),
        "duration_seconds": round(time.monotonic() - t_start, 2),
        "servers": servers_summary,
        "drives": drives_summary,
        "totals": {
            "drives_expected": expected_drives,
            "drives_executed": len(drives_summary),
            "drives_passed": passed_drives,
            "console_errors": total_console_errors,
            "page_errors": total_page_errors,
            "screenshots": total_screenshots,
        },
        "cleanup": {
            "stopped_pids": stopped_pids,
            "proof_png_count": len(list(proof_dir.rglob("*.png"))),
            "proof_preserved": any(proof_dir.rglob("*.png")),
        },
    }
    if setup_error is not None:
        summary["setup_error"] = setup_error

    summary_path = proof_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if overall_passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify Daedalus Studio UI and Run persistence.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_launch = sub.add_parser("launch", help="Seed isolated runs and launch Daedalus Studio.")
    p_launch.add_argument("--state-dir", required=True)
    p_launch.add_argument("--mode", choices=("local", "mock", "remote", "gpu"), default="local")
    p_launch.add_argument("--host", default="127.0.0.1")
    p_launch.add_argument("--port", type=int, default=0, help="0 chooses an ephemeral free port.")
    p_launch.add_argument("--registry", default="configs/registry.yaml")
    p_launch.add_argument(
        "--checkpoints-dir",
        action="append",
        default=None,
        help="Optional directory to scan for local Stage 1 Scratch Checkpoints (.pt).",
    )
    p_launch.add_argument("--seed", action="store_true")
    p_launch.add_argument("--timeout", type=float, default=30.0)
    p_launch.set_defaults(func=cmd_launch)

    p_doctor = sub.add_parser("doctor", help="Read-only health check on a Studio instance.")
    p_doctor.add_argument("--state-dir", required=True)
    p_doctor.set_defaults(func=cmd_doctor)

    p_gen = sub.add_parser(
        "drive-generate",
        help="Drive dedicated single-image Generate workspace (SDXL + Scratch DDPM).",
    )
    p_gen.add_argument("--state-dir", required=True)
    p_gen.add_argument("--proof-dir", default=None)
    p_gen.set_defaults(func=cmd_drive_generate)

    p_drive = sub.add_parser("drive-gallery", help="Drive Runs Gallery & Shell via Playwright.")
    p_drive.add_argument("--state-dir", required=True)
    p_drive.add_argument("--proof-dir", default=None)
    p_drive.set_defaults(func=cmd_drive_gallery)

    p_ddpm = sub.add_parser(
        "drive-ddpm",
        help="Drive live Scratch DDPM Local CPU + Remote Worker workflow via Playwright.",
    )
    p_ddpm.add_argument("--state-dir", required=True)
    p_ddpm.add_argument("--proof-dir", default=None)
    p_ddpm.add_argument("--steps", type=int, default=16)
    p_ddpm.add_argument("--seed", type=int, default=42)
    p_ddpm.set_defaults(func=cmd_drive_ddpm)

    p_drive_cmp = sub.add_parser(
        "drive-compare",
        help="Drive live Compare workspace (3-Slot blend, strips, Blind Mode) via Playwright.",
    )
    p_drive_cmp.add_argument("--state-dir", required=True)
    p_drive_cmp.add_argument("--proof-dir", default=None)
    p_drive_cmp.set_defaults(func=cmd_drive_compare)

    p_drive_wrk = sub.add_parser(
        "drive-worker",
        help="Launch two real local Workers and drive Pool registration + disconnect failover.",
    )
    p_drive_wrk.add_argument("--state-dir", required=True)
    p_drive_wrk.add_argument("--proof-dir", default=None)
    p_drive_wrk.set_defaults(func=cmd_drive_worker)

    p_drive_bench = sub.add_parser(
        "drive-benchmark",
        help="Drive live CLIP Benchmark workspace (Plotly chart, tables, disk artifacts).",
    )
    p_drive_bench.add_argument("--state-dir", required=True)
    p_drive_bench.add_argument("--proof-dir", default=None)
    p_drive_bench.set_defaults(func=cmd_drive_benchmark)

    p_drive_all = sub.add_parser(
        "drive-all",
        help=(
            "Launch isolated local + mock Studio servers with synthetic DDPM checkpoints, "
            "run doctor + all 6 drives, write proof/summary.json, and tear down cleanly."
        ),
    )
    p_drive_all.add_argument("--state-dir", required=True)
    p_drive_all.add_argument(
        "--include-flaky-worker",
        action="store_true",
        help="Also run flaky-Worker partial-completion + recovery banner clearing drive.",
    )
    p_drive_all.add_argument("--host", default="127.0.0.1")
    p_drive_all.add_argument("--registry", default="configs/registry.yaml")
    p_drive_all.add_argument(
        "--ddpm-config",
        default="configs/ddpm_fashion_mnist.yaml",
        help="DDPM config used to train disposable synthetic checkpoints inside --state-dir.",
    )
    p_drive_all.add_argument("--ddpm-steps", type=int, default=16)
    p_drive_all.add_argument("--ddpm-seed", type=int, default=42)
    p_drive_all.add_argument("--timeout", type=float, default=30.0)
    p_drive_all.set_defaults(func=cmd_drive_all)

    p_clean = sub.add_parser("cleanup", help="Stop only the launched PID; preserve proof files.")
    p_clean.add_argument("--state-dir", required=True)
    p_clean.set_defaults(func=cmd_cleanup)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
