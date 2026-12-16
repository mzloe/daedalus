"""Seam #6 tests for Run persistence, asset integrity, and unified local/showcase listing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from daedalus.runs import (
    DEFAULT_BENCHMARK_CSV_RELPATH,
    DEFAULT_BENCHMARK_JSON_RELPATH,
    RunAdapterRef,
    RunBenchmarkRow,
    RunBenchmarkSlotSummary,
    RunBenchmarkSummary,
    RunBlindState,
    RunManifest,
    RunParameters,
    RunPersistenceError,
    RunSlotConfig,
    RunSlotOutput,
    filter_runs,
    list_runs,
    load_run,
    load_run_image,
    parse_benchmark_csv,
    resolve_run_asset,
    save_run,
    update_run_blind_state,
)


def _solid_image(size: tuple[int, int], color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", size, color)


def test_save_and_reload_comparison_run_preserves_manifest_pngs_strips_and_blind_state(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / "runs"

    manifest = RunManifest(
        run_id="20261204_180000_comparison_fox",
        kind="comparison",
        title="Flame Fox Style Comparison",
        created_at="2026-12-04T18:00:00Z",
        parameters=RunParameters(
            prompt="a mystical flame-tailed fox crouching on a mossy cliff at twilight",
            negative_prompt="blurry, watermark",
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
                    adapters=(),
                ),
                image_relpath="slots/slot_00.png",
                strip_relpath="strips/slot_00_strip.png",
                elapsed_seconds=11.4,
                worker_label="worker-colab-1",
            ),
            RunSlotOutput(
                slot=RunSlotConfig(
                    slot_index=1,
                    label="Pokemon + LoL Blend",
                    base_model_id="sdxl-base-1.0",
                    adapters=(
                        RunAdapterRef(adapter_id="pokemon-sdxl-lora", strength=0.5),
                        RunAdapterRef(adapter_id="lol-splash-sdxl-lora", strength=0.5),
                    ),
                ),
                image_relpath="slots/slot_01.png",
                strip_relpath=None,
                elapsed_seconds=14.2,
                worker_label="worker-colab-1",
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
        notes="Blind comparison test run.",
    )

    slot_0_img = _solid_image((64, 64), (20, 120, 220))
    slot_1_img = _solid_image((64, 64), (240, 90, 40))
    slot_0_strip = _solid_image((256, 64), (80, 180, 110))

    saved = save_run(
        manifest,
        runs_dir=runs_dir,
        slot_images={0: slot_0_img, 1: slot_1_img},
        slot_strips={0: slot_0_strip},
    )

    assert saved.origin == "local"
    assert saved.root_dir == runs_dir / "20261204_180000_comparison_fox"
    assert (saved.root_dir / "manifest.json").is_file()
    assert (saved.root_dir / "slots" / "slot_00.png").is_file()
    assert (saved.root_dir / "slots" / "slot_01.png").is_file()
    assert (saved.root_dir / "strips" / "slot_00_strip.png").is_file()

    reloaded = load_run(saved.root_dir)
    assert reloaded.manifest == manifest
    assert reloaded.origin == "local"

    reloaded_img_0 = load_run_image(reloaded, reloaded.manifest.slots[0].image_relpath)
    reloaded_img_1 = load_run_image(reloaded, reloaded.manifest.slots[1].image_relpath)
    assert reloaded_img_0.size == (64, 64)
    assert reloaded_img_0.getpixel((10, 10)) == (20, 120, 220)
    assert reloaded_img_1.getpixel((10, 10)) == (240, 90, 40)

    strip_relpath = reloaded.manifest.slots[0].strip_relpath
    assert strip_relpath is not None
    reloaded_strip = load_run_image(reloaded, strip_relpath)
    assert reloaded_strip.size == (256, 64)
    assert reloaded_strip.getpixel((0, 0)) == (80, 180, 110)


def test_save_and_reload_benchmark_run_writes_csv_and_json_tables(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"

    rows = (
        RunBenchmarkRow(
            prompt_id="flame-fox",
            prompt="a flame-tailed fox at twilight",
            slot_label="SDXL Base",
            clip_text_score=0.3125,
            clip_style_score=0.145,
            image_relpath="slots/slot_00.png",
        ),
        RunBenchmarkRow(
            prompt_id="flame-fox",
            prompt="a flame-tailed fox at twilight",
            slot_label="Pokemon (0.8)",
            clip_text_score=0.298,
            clip_style_score=0.412,
            image_relpath="slots/slot_01.png",
        ),
    )
    summaries = (
        RunBenchmarkSlotSummary(
            slot_label="SDXL Base",
            mean_clip_text=0.3125,
            std_clip_text=0.0,
            sample_count=1,
            mean_clip_style=0.145,
            std_clip_style=0.0,
        ),
        RunBenchmarkSlotSummary(
            slot_label="Pokemon (0.8)",
            mean_clip_text=0.298,
            std_clip_text=0.0,
            sample_count=1,
            mean_clip_style=0.412,
            std_clip_style=0.0,
        ),
    )
    manifest = RunManifest(
        run_id="20261204_190000_benchmark_styles",
        kind="benchmark",
        title="Style Tradeoff Benchmark",
        created_at="2026-12-04T19:00:00Z",
        parameters=RunParameters(
            prompt="Suite: style-tradeoff-suite-v1",
            seed=2026,
            steps=25,
            guidance_scale=7.5,
            resolution=1024,
            execution_mode="mock",
        ),
        slots=(
            RunSlotOutput(
                slot=RunSlotConfig(slot_index=0, label="SDXL Base", base_model_id="sdxl-base-1.0"),
                image_relpath="slots/slot_00.png",
            ),
            RunSlotOutput(
                slot=RunSlotConfig(
                    slot_index=1,
                    label="Pokemon (0.8)",
                    base_model_id="sdxl-base-1.0",
                    adapters=(RunAdapterRef(adapter_id="pokemon-sdxl-lora", strength=0.8),),
                ),
                image_relpath="slots/slot_01.png",
            ),
        ),
        benchmark=RunBenchmarkSummary(
            suite_name="style-tradeoff-suite-v1",
            rows=rows,
            slot_summaries=summaries,
        ),
    )

    saved = save_run(
        manifest,
        runs_dir=runs_dir,
        slot_images={
            0: _solid_image((32, 32), (10, 20, 30)),
            1: _solid_image((32, 32), (200, 180, 40)),
        },
    )

    assert saved.manifest.benchmark is not None
    assert saved.manifest.benchmark.table_csv_relpath == DEFAULT_BENCHMARK_CSV_RELPATH
    assert saved.manifest.benchmark.table_json_relpath == DEFAULT_BENCHMARK_JSON_RELPATH

    csv_path = resolve_run_asset(saved, DEFAULT_BENCHMARK_CSV_RELPATH)
    json_path = resolve_run_asset(saved, DEFAULT_BENCHMARK_JSON_RELPATH)
    assert csv_path.is_file()
    assert json_path.is_file()

    parsed_rows = parse_benchmark_csv(csv_path.read_text(encoding="utf-8"))
    assert parsed_rows == rows

    raw_bench_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert raw_bench_json["suite_name"] == "style-tradeoff-suite-v1"
    assert len(raw_bench_json["slot_summaries"]) == 2

    reloaded = load_run(saved.root_dir)
    assert reloaded.manifest.benchmark == saved.manifest.benchmark


def test_list_runs_unifies_local_and_nested_showcase_newest_first(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    showcase_dir = runs_dir / "showcase"
    (runs_dir / "scratch_junk_folder").mkdir(parents=True)
    (runs_dir / "not_a_dir.txt").write_text("ignore me", encoding="utf-8")

    oldest_local = RunManifest(
        run_id="run_01_oldest_local",
        kind="ddpm",
        title="Fashion DDPM Epoch Sweep",
        created_at="2026-12-01T10:00:00Z",
        parameters=RunParameters(prompt="32x32 Fashion-MNIST", seed=7, steps=50, resolution=32),
        slots=(
            RunSlotOutput(
                slot=RunSlotConfig(
                    slot_index=0,
                    label="Epoch 15",
                    scratch_checkpoint_id="ddpm-fashion-e15",
                ),
                image_relpath="slots/slot_00.png",
            ),
        ),
    )
    middle_showcase = RunManifest(
        run_id="run_02_middle_showcase",
        kind="comparison",
        title="Showcase Pokemon vs LoL",
        created_at="2026-12-03T12:30:00Z",
        parameters=RunParameters(prompt="a glowing dragon", seed=42),
    )
    newest_local = RunManifest(
        run_id="run_03_newest_local",
        kind="benchmark",
        title="Latest Style Benchmark",
        created_at="2026-12-04T20:15:00+02:00",
        parameters=RunParameters(prompt="style suite", seed=2026),
    )

    save_run(oldest_local, runs_dir=runs_dir, origin="local")
    save_run(middle_showcase, runs_dir=showcase_dir, origin="showcase")
    save_run(newest_local, runs_dir=runs_dir, origin="local")

    listed = list_runs(runs_dir=runs_dir, showcase_dir=showcase_dir)
    assert [r.manifest.run_id for r in listed] == [
        "run_03_newest_local",
        "run_02_middle_showcase",
        "run_01_oldest_local",
    ]
    assert [r.origin for r in listed] == ["local", "showcase", "local"]

    showcase_only = filter_runs(listed, origin="showcase")
    assert [r.manifest.run_id for r in showcase_only] == ["run_02_middle_showcase"]

    ddpm_only = filter_runs(listed, kind="ddpm")
    assert [r.manifest.run_id for r in ddpm_only] == ["run_01_oldest_local"]

    search_match = filter_runs(listed, query="DRAGON")
    assert [r.manifest.run_id for r in search_match] == ["run_02_middle_showcase"]


def test_update_run_blind_state_persists_reveal_and_winner(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    manifest = RunManifest(
        run_id="20261204_blind_run",
        kind="comparison",
        title="Blind Reveal Test",
        created_at="2026-12-04T15:00:00Z",
        parameters=RunParameters(prompt="sunset citadel", seed=99),
        blind_state=RunBlindState(
            enabled=True,
            display_order=(1, 0),
            anonymous_labels=("Model A", "Model B"),
            revealed=False,
        ),
    )
    saved = save_run(manifest, runs_dir=runs_dir)

    revealed_state = RunBlindState(
        enabled=True,
        display_order=(1, 0),
        anonymous_labels=("Model A", "Model B"),
        winner_anonymous_label="Model B",
        winner_slot_index=0,
        revealed=True,
    )
    updated = update_run_blind_state(saved, revealed_state)
    assert updated.manifest.blind_state == revealed_state

    reloaded = load_run(saved.root_dir)
    assert reloaded.manifest.blind_state == revealed_state


def test_runs_boundary_rejects_path_traversal_and_corrupt_manifests(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"

    bad_id_manifest = RunManifest(
        run_id="../escape",
        kind="comparison",
        title="Bad Run ID",
        created_at="2026-12-04T10:00:00Z",
        parameters=RunParameters(),
    )
    with pytest.raises(RunPersistenceError, match="Invalid run_id"):
        save_run(bad_id_manifest, runs_dir=runs_dir)

    traversal_slot_manifest = RunManifest(
        run_id="safe_id_bad_asset",
        kind="comparison",
        title="Bad Asset Path",
        created_at="2026-12-04T10:00:00Z",
        parameters=RunParameters(),
        slots=(
            RunSlotOutput(
                slot=RunSlotConfig(slot_index=0, label="Evil"),
                image_relpath="../../etc/passwd",
            ),
        ),
    )
    with pytest.raises(RunPersistenceError, match="unsafe asset path"):
        save_run(traversal_slot_manifest, runs_dir=runs_dir)

    corrupt_dir = runs_dir / "corrupt_run"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "manifest.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(RunPersistenceError, match="Cannot read Run manifest"):
        load_run(corrupt_dir)

    valid = save_run(
        RunManifest(
            run_id="valid_run",
            kind="comparison",
            title="Valid",
            created_at="2026-12-04T10:00:00Z",
            parameters=RunParameters(),
        ),
        runs_dir=runs_dir,
    )
    with pytest.raises(RunPersistenceError, match="unsafe asset path"):
        resolve_run_asset(valid, "../outside.png")


def test_run_manifest_apply_trigger_words_roundtrip_and_legacy_defaults(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    manifest = RunManifest(
        run_id="20261216_trigger_ab_run",
        kind="comparison",
        title="Trigger Word A/B Check",
        created_at="2026-12-16T12:00:00Z",
        parameters=RunParameters(
            prompt="a crystal fox on obsidian",
            seed=42,
            steps=20,
            resolution=768,
            apply_trigger_words=False,
            execution_mode="mock",
        ),
        slots=(
            RunSlotOutput(
                slot=RunSlotConfig(
                    slot_index=0,
                    label="Pokemon · 0.8",
                    base_model_id="sdxl-base-1.0",
                    adapters=(RunAdapterRef("pokemon-sdxl-lora", 0.8),),
                    apply_trigger_words=True,
                ),
                image_relpath="slots/slot_00.png",
            ),
            RunSlotOutput(
                slot=RunSlotConfig(
                    slot_index=1,
                    label="Pokemon · 0.8 (no trigger)",
                    base_model_id="sdxl-base-1.0",
                    adapters=(RunAdapterRef("pokemon-sdxl-lora", 0.8),),
                    apply_trigger_words=False,
                ),
                image_relpath="slots/slot_01.png",
            ),
        ),
    )

    saved = save_run(
        manifest,
        runs_dir=runs_dir,
        slot_images={
            0: _solid_image((32, 32), (40, 80, 120)),
            1: _solid_image((32, 32), (120, 80, 40)),
        },
    )
    reloaded = load_run(saved.root_dir)
    assert reloaded.manifest == manifest
    assert reloaded.manifest.parameters.apply_trigger_words is False
    assert [s.slot.apply_trigger_words for s in reloaded.manifest.slots] == [True, False]

    # Backward compatibility: legacy manifests missing apply_trigger_words default to True
    manifest_path = saved.root_dir / "manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["parameters"].pop("apply_trigger_words")
    for slot_item in raw["slots"]:
        slot_item["slot"].pop("apply_trigger_words")
    manifest_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    legacy_reloaded = load_run(saved.root_dir)
    assert legacy_reloaded.manifest.parameters.apply_trigger_words is True
    assert [s.slot.apply_trigger_words for s in legacy_reloaded.manifest.slots] == [True, True]

