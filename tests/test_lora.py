"""Seam #7 tests for Stage 2 SDXL LoRA dataset prep, centroids, and training plans."""

from __future__ import annotations

import io
import json
import math
from collections.abc import Sequence
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from daedalus.cli import main as cli_main
from daedalus.lora import (
    DEFAULT_SDXL_FP16_VAE,
    SDXL_UNET_LORA_TARGETS,
    DataDragonParseError,
    LoraPipelineError,
    MissingGpuDependenciesError,
    SplashArtSpec,
    apply_trigger_word,
    build_metadata_jsonl,
    build_style_centroid,
    build_training_plan,
    compute_normalized_centroid,
    format_lol_caption,
    inspect_local_dataset_dir,
    load_centroid,
    parse_ddragon_champions,
    prepare_lol_dataset,
    resolve_dataset_spec,
    run_lora_training,
    save_centroid,
    select_reference_images,
    validate_t4_recipe_warnings,
)
from daedalus.registry import (
    LoraConfig,
    load_lora_config,
    load_registry,
    validate_lora_against_registry,
)

_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "ddragon_champions_sample.json"


def _make_sample_jpeg_bytes(color: tuple[int, int, int] = (48, 96, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="JPEG")
    return buf.getvalue()


def test_parse_ddragon_champions_extracts_metadata_and_splash_urls() -> None:
    payload = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))

    specs = parse_ddragon_champions(payload)

    assert len(specs) == 8
    assert specs[0] == SplashArtSpec(
        champion_id="Ahri",
        champion_name="Ahri",
        title="the Nine-Tailed Fox",
        tags=("Mage", "Assassin"),
        skin_num=0,
        skin_name="default",
        splash_url="https://ddragon.leagueoflegends.com/cdn/img/champion/splash/Ahri_0.jpg",
        file_name="Ahri_0.jpg",
    )
    assert specs[2].skin_num == 15
    assert specs[2].skin_name == "Spirit Blossom Ahri"
    assert (
        specs[2].splash_url
        == "https://ddragon.leagueoflegends.com/cdn/img/champion/splash/Ahri_15.jpg"
    )
    # Sorted deterministically by champion_id then skin_num.
    assert [spec.file_name for spec in specs] == [
        "Ahri_0.jpg",
        "Ahri_1.jpg",
        "Ahri_15.jpg",
        "Jinx_0.jpg",
        "Jinx_4.jpg",
        "Thresh_0.jpg",
        "Yasuo_0.jpg",
        "Yasuo_2.jpg",
    ]

    with pytest.raises(FrozenInstanceError):
        specs[0].skin_name = "Other"  # type: ignore[misc]


def test_parse_ddragon_champions_supports_default_skin_only_and_summary_payload() -> None:
    payload = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))

    default_only = parse_ddragon_champions(payload, include_skins=False)
    assert [spec.file_name for spec in default_only] == [
        "Ahri_0.jpg",
        "Jinx_0.jpg",
        "Thresh_0.jpg",
        "Yasuo_0.jpg",
    ]

    summary_payload = {
        "version": "14.23.1",
        "data": {
            "Lux": {
                "id": "Lux",
                "name": "Lux",
                "title": "the Lady of Luminosity",
                "tags": ["Mage", "Support"],
            }
        },
    }
    summary_specs = parse_ddragon_champions(summary_payload)
    assert len(summary_specs) == 1
    assert summary_specs[0].file_name == "Lux_0.jpg"
    assert summary_specs[0].skin_name == "default"


@pytest.mark.parametrize(
    ("bad_payload", "expected_fragment"),
    [
        ("not-a-dict", "mapping"),
        ({}, "data"),
        ({"data": []}, "data"),
        ({"data": {}}, "at least one champion"),
        ({"data": {"Ahri": "broken"}}, "Ahri"),
        (
            {"data": {"Ahri": {"id": "Ahri", "name": "Ahri", "tags": ["Mage"]}}},
            "title",
        ),
        (
            {
                "data": {
                    "Ahri": {
                        "id": "Ahri",
                        "name": "Ahri",
                        "title": "the Nine-Tailed Fox",
                        "tags": "Mage",
                    }
                }
            },
            "tags",
        ),
        (
            {
                "data": {
                    "Ahri": {
                        "id": "Ahri",
                        "name": "Ahri",
                        "title": "the Nine-Tailed Fox",
                        "tags": ["Mage"],
                        "skins": [{"num": -1, "name": "Bad"}],
                    }
                }
            },
            "num",
        ),
    ],
)
def test_parse_ddragon_champions_rejects_malformed_payloads(
    bad_payload: object,
    expected_fragment: str,
) -> None:
    with pytest.raises(DataDragonParseError) as exc_info:
        parse_ddragon_champions(bad_payload)
    assert expected_fragment.lower() in str(exc_info.value).lower()


def test_prepare_lol_dataset_fetches_images_and_writes_diffusers_metadata_jsonl(
    tmp_path: Path,
) -> None:
    payload = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    requested_urls: list[str] = []
    sample_jpeg = _make_sample_jpeg_bytes((120, 40, 200))

    def fake_fetcher(url: str) -> bytes:
        requested_urls.append(url)
        return sample_jpeg

    summary = prepare_lol_dataset(
        output_dir=tmp_path / "lol_dataset",
        payload=payload,
        fetcher=fake_fetcher,
        limit=3,
        trigger_word="league champion splash art",
    )

    assert summary.sample_count == 3
    assert summary.manifest_path == tmp_path / "lol_dataset" / "metadata.jsonl"
    assert summary.manifest_path.is_file()
    assert len(requested_urls) == 3
    assert requested_urls == [
        "https://ddragon.leagueoflegends.com/cdn/img/champion/splash/Ahri_0.jpg",
        "https://ddragon.leagueoflegends.com/cdn/img/champion/splash/Ahri_1.jpg",
        "https://ddragon.leagueoflegends.com/cdn/img/champion/splash/Ahri_15.jpg",
    ]

    lines = summary.manifest_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    rows = [json.loads(line) for line in lines]
    assert [row["file_name"] for row in rows] == ["Ahri_0.jpg", "Ahri_1.jpg", "Ahri_15.jpg"]

    for row in rows:
        img_path = summary.output_dir / row["file_name"]
        assert img_path.is_file()
        assert row["text"].startswith("league champion splash art")
        assert "Ahri" in row["text"]
        assert "the Nine-Tailed Fox" in row["text"]

    # Non-default skin includes skin name; default skin does not literally say 'default skin'.
    assert "default skin" not in rows[0]["text"].lower()
    assert "Dynasty Ahri" in rows[1]["text"]
    assert "Spirit Blossom Ahri" in rows[2]["text"]

    # Direct check on format_lol_caption and build_metadata_jsonl purity.
    specs = parse_ddragon_champions(payload)
    assert "PROJECT: Yasuo" in format_lol_caption(specs[-1], trigger_word="lol splash")
    jsonl_text = build_metadata_jsonl(())
    assert jsonl_text == ""


def test_dataset_loaders_support_pokemon_lol_and_anime_configs(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    registry = load_registry(repo_root / "configs" / "registry.yaml")

    pokemon_cfg = load_lora_config(repo_root / "configs" / "lora_pokemon.yaml")
    lol_cfg = load_lora_config(repo_root / "configs" / "lora_lol.yaml")
    anime_cfg = load_lora_config(repo_root / "configs" / "lora_anime.yaml")

    validate_lora_against_registry(pokemon_cfg, registry)
    validate_lora_against_registry(lol_cfg, registry)
    validate_lora_against_registry(anime_cfg, registry)

    pokemon_spec = resolve_dataset_spec(pokemon_cfg)
    assert pokemon_spec.preset == "pokemon"
    assert pokemon_spec.dataset_kind == "huggingface"
    assert pokemon_spec.image_column == "image"
    assert pokemon_spec.caption_column == "text"

    lol_spec = resolve_dataset_spec(lol_cfg)
    assert lol_spec.preset == "lol_ddragon"
    assert lol_spec.dataset_kind == "lol_ddragon"

    anime_spec = resolve_dataset_spec(anime_cfg)
    assert anime_spec.preset == "anime"
    assert anime_spec.dataset_kind == "huggingface"

    assert (
        apply_trigger_word("a yellow electric mouse", "pokemon style illustration")
        == "pokemon style illustration, a yellow electric mouse"
    )
    assert (
        apply_trigger_word(
            "Pokemon Style Illustration, a dragon breathing fire",
            "pokemon style illustration",
        )
        == "Pokemon Style Illustration, a dragon breathing fire"
    )

    # Local folder inspection loads prepared metadata.jsonl and verifies images exist.
    payload = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    sample_jpeg = _make_sample_jpeg_bytes((80, 140, 220))
    summary = prepare_lol_dataset(
        output_dir=tmp_path / "lol_ready",
        payload=payload,
        fetcher=lambda _url: sample_jpeg,
        limit=2,
        trigger_word="league champion splash art",
    )
    refs = inspect_local_dataset_dir(
        summary.output_dir,
        trigger_word="league champion splash art",
    )
    assert len(refs) == 2
    assert refs[0].image_path == summary.output_dir / "Ahri_0.jpg"
    assert refs[0].caption.startswith("league champion splash art")

    # Missing image referenced in metadata.jsonl fails loudly.
    (summary.output_dir / "Ahri_1.jpg").unlink()
    with pytest.raises(LoraPipelineError, match=r"Ahri_1\.jpg"):
        inspect_local_dataset_dir(summary.output_dir, trigger_word="league champion splash art")


def test_select_reference_images_and_compute_normalized_centroid_math() -> None:
    paths = [Path(f"img_{idx:03d}.png") for idx in range(40)]
    selected_a = select_reference_images(paths, sample_count=24)
    selected_b = select_reference_images(list(reversed(paths)), sample_count=24)

    assert len(selected_a) == 24
    assert selected_a == selected_b
    assert selected_a[0] == Path("img_000.png")
    assert selected_a[-1] == Path("img_039.png")
    assert len(set(selected_a)) == 24

    # Worked mathematical example: orthogonal vectors [3, 0] and [0, 4].
    # Normalized individually -> [1, 0] and [0, 1]; mean -> [0.5, 0.5];
    # normalized centroid -> [1/sqrt(2), 1/sqrt(2)], cosine to centroid = 1/sqrt(2).
    centroid_vec, norm, mean_cos, std_cos = compute_normalized_centroid(
        np.array([[3.0, 0.0], [0.0, 4.0]], dtype=np.float32)
    )
    expected = math.sqrt(0.5)
    assert norm == pytest.approx(1.0, abs=1e-6)
    assert centroid_vec.tolist() == pytest.approx([expected, expected], abs=1e-6)
    assert mean_cos == pytest.approx(expected, abs=1e-6)
    assert std_cos == pytest.approx(0.0, abs=1e-6)

    with pytest.raises(LoraPipelineError):
        compute_normalized_centroid(np.zeros((2, 4), dtype=np.float32))


def test_build_save_and_load_clip_style_centroid_round_trip(tmp_path: Path) -> None:
    images_dir = tmp_path / "ref_images"
    images_dir.mkdir()
    for idx in range(20):
        img = Image.new("RGB", (32, 32), color=(idx * 10, 80, 255 - idx * 8))
        img.save(images_dir / f"sample_{idx:02d}.png")

    centroid_a = build_style_centroid(images_dir, sample_count=16, mock=True, mock_dim=64)
    centroid_b = build_style_centroid(images_dir, sample_count=16, mock=True, mock_dim=64)

    assert centroid_a == centroid_b
    assert centroid_a.sample_count == 16
    assert centroid_a.embedding_dim == 64
    assert centroid_a.norm == pytest.approx(1.0, abs=1e-6)
    assert len(centroid_a.image_files) == 16
    assert len(centroid_a.vector) == 64
    assert float(np.linalg.norm(np.asarray(centroid_a.vector))) == pytest.approx(1.0, abs=1e-6)

    # JSON persistence round-trip
    json_path = save_centroid(centroid_a, tmp_path / "out" / "style_centroid.json")
    loaded_json = load_centroid(json_path)
    assert loaded_json == centroid_a

    # NPZ persistence round-trip
    npz_path = save_centroid(centroid_a, tmp_path / "out" / "style_centroid.npz")
    loaded_npz = load_centroid(npz_path)
    assert loaded_npz.sample_count == centroid_a.sample_count
    assert loaded_npz.model_name == centroid_a.model_name
    assert loaded_npz.image_files == centroid_a.image_files
    assert loaded_npz.vector == pytest.approx(centroid_a.vector, abs=1e-6)

    # Replaceable embedder seam check
    def custom_embedder(selected: Sequence[Path]) -> npt.NDArray[np.float32]:
        return np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(selected), 1))

    custom_centroid = build_style_centroid(
        images_dir,
        sample_count=16,
        embedder=custom_embedder,
        model_name="custom-clip",
        pretrained="unit-test",
    )
    assert custom_centroid.vector == pytest.approx((1.0, 0.0, 0.0), abs=1e-6)
    assert custom_centroid.mean_cosine_to_centroid == pytest.approx(1.0, abs=1e-6)


def test_build_training_plan_and_dry_run_validate_t4_recipe(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    registry = load_registry(repo_root / "configs" / "registry.yaml")
    pokemon_cfg = load_lora_config(repo_root / "configs" / "lora_pokemon.yaml")

    plan = build_training_plan(
        pokemon_cfg,
        registry=registry,
        output_dir_override=tmp_path / "pokemon_out",
    )

    assert plan.base_model_location == "stabilityai/stable-diffusion-xl-base-1.0"
    assert plan.vae_location == DEFAULT_SDXL_FP16_VAE
    assert plan.mixed_precision == "fp16"
    assert plan.use_8bit_adam is True
    assert plan.gradient_checkpointing is True
    assert plan.unet_only is True
    assert plan.resolution == 768
    assert plan.effective_batch_size == 4
    assert plan.target_modules == SDXL_UNET_LORA_TARGETS
    assert plan.adapter_output_path.suffix == ".safetensors"
    assert plan.t4_warnings == ()
    assert plan.dataset_ready is True

    result = run_lora_training(
        pokemon_cfg,
        registry=registry,
        dry_run=True,
        output_dir_override=tmp_path / "pokemon_out",
    )
    assert result.dry_run is True
    assert result.steps_completed == 0
    assert result.adapter_path is None
    assert result.plan_path.is_file()

    saved_plan = json.loads(result.plan_path.read_text(encoding="utf-8"))
    assert saved_plan["adapter_id"] == "pokemon-sdxl-lora"
    assert saved_plan["vae_location"] == "madebyollin/sdxl-vae-fp16-fix"
    assert saved_plan["optimizer"] == "bitsandbytes.optim.AdamW8bit"
    assert saved_plan["resolution"] == 768
    assert saved_plan["unet_only"] is True
    assert saved_plan["adapter_output_path"].endswith(".safetensors")


def test_t4_recipe_warnings_flag_memory_heavy_overrides_and_non_dry_run_requires_gpu(
    tmp_path: Path,
) -> None:
    heavy_cfg = LoraConfig(
        name="heavy-test",
        adapter_id="heavy-lora",
        base_model_id="sdxl-base-1.0",
        dataset_kind="local_folder",
        dataset_source=str(tmp_path / "missing_dir"),
        trigger_word="heavy style",
        resolution=1024,
        rank=32,
        alpha=32,
        train_steps=100,
        batch_size=4,
        gradient_accumulation_steps=1,
        learning_rate=1e-4,
        mixed_precision="no",
        use_8bit_adam=False,
        gradient_checkpointing=False,
        unet_only=False,
        centroid_sample_count=16,
        seed=42,
        output_dir=str(tmp_path / "out"),
    )

    warnings = validate_t4_recipe_warnings(heavy_cfg)
    joined = "\n".join(warnings).lower()
    assert "resolution" in joined
    assert "8-bit adam" in joined
    assert "gradient checkpointing" in joined
    assert "unet-only" in joined
    assert "mixed_precision" in joined

    plan = build_training_plan(heavy_cfg)
    assert plan.dataset_ready is False
    assert "not found" in plan.dataset_status.lower() or "missing" in plan.dataset_status.lower()

    with pytest.raises(MissingGpuDependenciesError) as exc_info:
        run_lora_training(heavy_cfg, dry_run=False)
    assert exc_info.value.missing_packages


def test_cli_lora_prepare_lol_train_dry_run_and_centroid_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixture_img = tmp_path / "fixture_splash.jpg"
    fixture_img.write_bytes(_make_sample_jpeg_bytes((30, 120, 180)))
    lol_out = tmp_path / "lol_cli_out"

    prep_code = cli_main(
        [
            "lora",
            "prepare-lol",
            "--output-dir",
            str(lol_out),
            "--metadata-json",
            str(_FIXTURE_PATH),
            "--fixture-image",
            str(fixture_img),
            "--limit",
            "4",
        ]
    )
    prep_io = capsys.readouterr()
    assert prep_code == 0
    assert prep_io.err == ""
    assert "4" in prep_io.out
    assert (lol_out / "metadata.jsonl").is_file()
    assert len((lol_out / "metadata.jsonl").read_text(encoding="utf-8").strip().splitlines()) == 4

    # Train dry-run with Pokemon and LoL configs
    repo_root = Path(__file__).resolve().parent.parent
    train_out = tmp_path / "train_dry_run"
    train_code = cli_main(
        [
            "lora",
            "train",
            "--config",
            str(repo_root / "configs" / "lora_pokemon.yaml"),
            "--registry",
            str(repo_root / "configs" / "registry.yaml"),
            "--output-dir",
            str(train_out),
            "--dry-run",
        ]
    )
    train_io = capsys.readouterr()
    assert train_code == 0
    assert train_io.err == ""
    assert "dry-run" in train_io.out.lower()
    assert (train_out / "training_plan.json").is_file()

    # Centroid with --mock on the prepared LoL images
    centroid_out = tmp_path / "centroids" / "lol_centroid.json"
    centroid_code = cli_main(
        [
            "lora",
            "centroid",
            "--images-dir",
            str(lol_out),
            "--output",
            str(centroid_out),
            "--sample-count",
            "4",
            "--mock",
        ]
    )
    centroid_io = capsys.readouterr()
    assert centroid_code == 0
    assert centroid_io.err == ""
    assert centroid_out.is_file()

    loaded = load_centroid(centroid_out)
    assert loaded.sample_count == 4
    assert loaded.norm == pytest.approx(1.0, abs=1e-6)

    # Error handling: nonexistent metadata JSON returns non-zero cleanly
    bad_code = cli_main(
        [
            "lora",
            "prepare-lol",
            "--output-dir",
            str(tmp_path / "bad_out"),
            "--metadata-json",
            str(tmp_path / "missing.json"),
        ]
    )
    bad_io = capsys.readouterr()
    assert bad_code == 1
    assert bad_io.err != ""


def test_colab_stage2_notebooks_are_valid_thin_cli_launchers() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    notebooks = [
        (repo_root / "notebooks" / "stage2_lora_training.ipynb", "daedalus lora train"),
        (
            repo_root / "notebooks" / "stage2_prepare_lol_dataset.ipynb",
            "daedalus lora prepare-lol",
        ),
    ]

    for nb_path, expected_cli in notebooks:
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        cells = data["cells"]
        assert isinstance(cells, list) and len(cells) >= 4
        joined_source = "\n".join(
            "".join(cell.get("source", [])) for cell in cells if isinstance(cell, dict)
        )
        assert expected_cli in joined_source
        assert "daedalus lora centroid" in joined_source
        assert "git clone" in joined_source
        assert ".[gpu]" in joined_source
        assert ".json" in joined_source


def test_cast_trainable_params_to_fp32_promotes_only_trainable_weights() -> None:
    import torch

    from daedalus.lora import cast_trainable_params_to_fp32

    class _ToyPeftNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = torch.nn.Linear(4, 4, bias=False).to(torch.float16)
            self.base.requires_grad_(False)
            self.lora_a = torch.nn.Linear(4, 2, bias=False).to(torch.float16)
            self.lora_b = torch.nn.Linear(2, 4, bias=False).to(torch.float16)

    net = _ToyPeftNet()
    trainable = cast_trainable_params_to_fp32(net)
    assert len(trainable) == 2
    assert all(p.dtype == torch.float32 for p in trainable)
    assert net.base.weight.dtype == torch.float16


def test_build_style_centroid_from_hf_dataset_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from types import SimpleNamespace

    from PIL import Image

    from daedalus.lora import load_hf_reference_images

    fake_rows: list[dict[str, object]] = [
        {"image": Image.new("RGB", (32, 32), (20 * i, 80, 200 - 10 * i))}
        for i in range(10)
    ]

    def _loader(dataset_id: str, split: str) -> list[dict[str, object]]:
        assert dataset_id == "lambdalabs/pokemon-blip-captions"
        assert split == "train"
        return fake_rows

    refs = load_hf_reference_images(
        "lambdalabs/pokemon-blip-captions",
        sample_count=4,
        dataset_loader=_loader,
    )
    assert len(refs) == 4
    assert refs[0][0] == "lambdalabs/pokemon-blip-captions:train[0]"
    assert refs[-1][0] == "lambdalabs/pokemon-blip-captions:train[9]"

    centroid = build_style_centroid(
        dataset_id="lambdalabs/pokemon-blip-captions",
        sample_count=4,
        dataset_loader=_loader,
        mock=True,
        mock_dim=64,
    )
    assert centroid.sample_count == 4
    assert centroid.embedding_dim == 64
    assert centroid.norm == pytest.approx(1.0, abs=1e-6)

    # CLI --dataset-id path with mocked datasets.load_dataset
    fake_datasets_mod = SimpleNamespace(
        load_dataset=lambda ds_id, split="train": fake_rows
    )
    monkeypatch.setattr(
        "daedalus.lora.centroid.importlib.import_module",
        lambda name: fake_datasets_mod if name == "datasets" else __import__(name),
    )
    out_path = tmp_path / "pokemon_clip_centroid.json"
    rc = cli_main(
        [
            "lora",
            "centroid",
            "--dataset-id",
            "lambdalabs/pokemon-blip-captions",
            "--output",
            str(out_path),
            "--sample-count",
            "4",
            "--mock",
            "--dim",
            "64",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    assert out_path.is_file()
    loaded = load_centroid(out_path)
    assert loaded.sample_count == 4
    assert loaded.vector == pytest.approx(centroid.vector, abs=1e-6)


def test_ddragon_skips_chroma_parent_skins_and_unavailable_403_splashes(tmp_path: Path) -> None:
    from daedalus.lora import SplashImageNotFoundError

    payload = {
        "version": "16.23.1",
        "data": {
            "Aatrox": {
                "id": "Aatrox",
                "name": "Aatrox",
                "title": "the Darkin Blade",
                "tags": ["Fighter"],
                "skins": [
                    {"id": "266000", "num": 0, "name": "default", "chromas": False},
                    {"id": "266001", "num": 1, "name": "Justicar Aatrox", "chromas": False},
                    {"id": "266002", "num": 2, "name": "Mecha Aatrox", "chromas": True},
                    {
                        "id": "266004",
                        "num": 4,
                        "name": "Mecha Aatrox (Obsidian)",
                        "chromas": False,
                        "parentSkin": 2,
                    },
                    {"id": "266007", "num": 7, "name": "Blood Moon Aatrox", "chromas": True},
                ],
            }
        },
    }

    # Chroma with parentSkin=2 is excluded cleanly at parse time
    specs = parse_ddragon_champions(payload)
    assert [s.file_name for s in specs] == [
        "Aatrox_0.jpg",
        "Aatrox_1.jpg",
        "Aatrox_2.jpg",
        "Aatrox_7.jpg",
    ]

    # When a non-chroma splash returns 403/404, prepare_lol_dataset skips it and still hits limit
    sample_jpeg = _make_sample_jpeg_bytes((180, 50, 60))

    def flaky_fetcher(url: str) -> bytes:
        if url.endswith("Aatrox_1.jpg"):
            raise SplashImageNotFoundError(f"403 Forbidden for {url}")
        return sample_jpeg

    summary = prepare_lol_dataset(
        output_dir=tmp_path / "lol_clean",
        payload=payload,
        fetcher=flaky_fetcher,
        limit=3,
    )
    assert summary.sample_count == 3
    assert summary.image_files == ("Aatrox_0.jpg", "Aatrox_2.jpg", "Aatrox_7.jpg")
    rows = [
        json.loads(line)
        for line in summary.manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["file_name"] for r in rows] == ["Aatrox_0.jpg", "Aatrox_2.jpg", "Aatrox_7.jpg"]


def test_normalize_peft_unet_lora_state_dict_strips_base_model_prefix() -> None:
    from daedalus.lora.trainer import normalize_peft_unet_lora_state_dict

    k_down = "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k.lora.down.weight"
    k_up = "up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.lora.up.weight"
    k_clean = "down_blocks.2.attentions.0.transformer_blocks.0.attn1.to_v.lora.down.weight"
    raw = {
        f"base_model.model.{k_down}": "t1",
        f"unet.base_model.model.{k_up}": "t2",
        k_clean: "t3",
    }
    cleaned = normalize_peft_unet_lora_state_dict(raw)
    assert cleaned == {
        k_down: "t1",
        k_up: "t2",
        k_clean: "t3",
    }
    assert all("base_model.model." not in k for k in cleaned)

