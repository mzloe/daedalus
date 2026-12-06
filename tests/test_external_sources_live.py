"""Opt-in live external data-source smoke tests (`uv run pytest -m live -v`)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from daedalus.lora.ddragon import (
    DEFAULT_DDRAGON_CDN,
    fetch_latest_ddragon_version,
    parse_ddragon_champions,
)
from daedalus.registry import load_lora_config

pytestmark = pytest.mark.live

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
_HF_DATASET_API_TEMPLATE = "https://huggingface.co/api/datasets/{dataset_id}"
_SAMPLE_DDRAGON_CHAMPIONS = ("Ahri", "Yasuo")


def test_huggingface_lora_datasets_are_public_and_ungated() -> None:
    """Every `dataset_kind == 'huggingface'` in `configs/lora_*.yaml` is HTTP 200 and ungated."""
    lora_paths = sorted(CONFIGS_DIR.glob("lora_*.yaml"))
    assert lora_paths, f"Expected lora_*.yaml configs under {CONFIGS_DIR}"

    hf_configs = [
        (path.name, cfg)
        for path in lora_paths
        if (cfg := load_lora_config(path)).dataset_kind == "huggingface"
    ]
    assert hf_configs, "Expected at least one huggingface LoRA dataset config"

    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        for filename, cfg in hf_configs:
            url = _HF_DATASET_API_TEMPLATE.format(dataset_id=cfg.dataset_source)
            response = client.get(url)
            assert response.status_code == 200, (
                f"{filename}: HF dataset metadata request failed for '{cfg.dataset_source}' "
                f"with HTTP {response.status_code} ({url})"
            )
            payload = response.json()
            assert isinstance(payload, dict), (
                f"{filename}: expected JSON object from {url}, got {type(payload).__name__}"
            )
            assert not payload.get("gated"), (
                f"{filename}: HF dataset '{cfg.dataset_source}' is gated: "
                f"{payload.get('gated')!r}"
            )
            assert not payload.get("private"), (
                f"{filename}: HF dataset '{cfg.dataset_source}' is private"
            )
            assert not payload.get("disabled"), (
                f"{filename}: HF dataset '{cfg.dataset_source}' is disabled"
            )


def test_riot_ddragon_latest_version_and_non_chroma_splash_urls_return_200() -> None:
    """Riot Data Dragon latest version + sample champion JSON yield HTTP 200 non-chroma splashes."""
    version = fetch_latest_ddragon_version(timeout=20.0)
    assert version and "." in version, f"Unexpected Data Dragon version: {version!r}"

    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        checked_urls = 0
        for champ_id in _SAMPLE_DDRAGON_CHAMPIONS:
            champ_url = f"{DEFAULT_DDRAGON_CDN}/{version}/data/en_US/champion/{champ_id}.json"
            champ_resp = client.get(champ_url)
            assert champ_resp.status_code == 200, (
                f"Riot Data Dragon champion JSON failed ({champ_resp.status_code}): {champ_url}"
            )
            specs = parse_ddragon_champions(champ_resp.json(), include_skins=True)
            assert len(specs) >= 2, (
                f"Expected multiple non-chroma skins for {champ_id}, got {len(specs)}"
            )

            # Check default skin + first two non-default skins per sample champion.
            for spec in specs[:3]:
                head_resp = client.head(spec.splash_url)
                status = head_resp.status_code
                if status == 405:
                    with client.stream("GET", spec.splash_url) as get_resp:
                        status = get_resp.status_code
                assert status == 200, (
                    f"Non-chroma splash URL returned HTTP {status}: {spec.splash_url}"
                )
                checked_urls += 1

        assert checked_urls >= 4
