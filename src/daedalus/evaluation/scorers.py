"""Replaceable CLIP scorers: MockClipScorer, lazy OpenClipScorer, and RemoteWorkerClipScorer."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx
import numpy as np

from daedalus.evaluation.metrics import cosine_similarity
from daedalus.evaluation.records import (
    ClipScoreRequest,
    ClipScoreResult,
    EvaluationError,
)
from daedalus.lora.centroid import DEFAULT_CLIP_MODEL, DEFAULT_CLIP_PRETRAINED
from daedalus.workers import (
    WorkerEndpoint,
    WorkerFailoverEvent,
    WorkerPoolState,
    WorkerPoolStore,
    post_worker_json_with_failover,
    validate_worker_timeout,
)

DEFAULT_SCORE_TIMEOUT_SECONDS = 60.0


def _deterministic_unit_scalar(*parts: object) -> float:
    """Map arbitrary hashable parts deterministically onto [-1.0, 1.0]."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big") / float((1 << 64) - 1)
    return val * 2.0 - 1.0


def _image_signature_features(request: ClipScoreRequest) -> tuple[str, float, float]:
    """Extract a deterministic pixel digest plus color saturation/contrast statistics."""
    thumb = request.image.convert("RGB").resize((32, 32))
    raw_bytes = thumb.tobytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]

    arr = np.asarray(thumb, dtype=np.float64) / 255.0
    channel_max = np.max(arr, axis=2)
    channel_min = np.min(arr, axis=2)
    saturation = float(np.mean(channel_max - channel_min))
    contrast = float(np.std(arr))
    return digest, saturation, contrast


def _style_profile_bias(adapter_id: str) -> tuple[float, float]:
    """Return subtle (text_bias, style_bias) for recognizable Style Adapter families."""
    hay = adapter_id.lower()
    if "pokemon" in hay:
        return (-0.012, 0.032)
    if "lol" in hay or "league" in hay or "splash" in hay:
        return (-0.006, 0.048)
    if "anime" in hay or "cel" in hay:
        return (-0.010, 0.038)
    return (-0.008, 0.025)


class MockClipScorer:
    """Deterministic zero-GPU CLIP scorer modeling realistic alignment-vs-style trade-offs."""

    def __init__(self, *, model_name: str = "mock-clip-ViT-B-32") -> None:
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def score(self, request: ClipScoreRequest) -> ClipScoreResult:
        """Compute deterministic, bounded CLIP text & optional style-centroid cosine scores."""
        prompt = request.prompt.strip()
        if not prompt:
            raise EvaluationError("ClipScoreRequest.prompt must be a non-empty string.")

        started = time.perf_counter()
        img_digest, saturation, contrast = _image_signature_features(request)

        # Prompt-level jitter gives realistic non-zero variance across prompts in a suite
        prompt_text_jitter = _deterministic_unit_scalar("text", prompt, img_digest) * 0.018
        prompt_style_jitter = _deterministic_unit_scalar("style", prompt, img_digest) * 0.022

        total_strength = sum(max(0.0, float(w)) for w in request.adapter_strengths)
        capped_strength = min(1.2, total_strength)
        is_blend = len([w for w in request.adapter_strengths if w > 0.0]) >= 2

        # Realistic CLIP ViT-B/32 alignment-vs-style trade-off:
        # - Base Model (strength=0): high prompt alignment (~0.32-0.35), low style (~0.17-0.24)
        # - Single Style Adapter (~0.8): strong style (~0.42-0.51), mild text trade-off (~0.29-0.32)
        # - Two-adapter Blend (0.5/0.5): balanced Pareto (~0.305-0.33 text, ~0.37-0.44 style)
        adapter_text_delta = 0.0
        adapter_style_delta = 0.0
        if request.adapter_ids:
            for adapter_id, weight in zip(
                request.adapter_ids,
                request.adapter_strengths or (0.8,) * len(request.adapter_ids),
                strict=False,
            ):
                if weight <= 0.0:
                    continue
                t_bias, s_bias = _style_profile_bias(adapter_id)
                adapter_text_delta += t_bias * weight
                adapter_style_delta += s_bias * weight

        if capped_strength > 0.0:
            base_text = 0.334 - 0.024 * capped_strength + adapter_text_delta * 0.45
            if is_blend:
                base_text += 0.012
        else:
            # Pure pixel fallback when called without adapter metadata (e.g. direct /v1/score)
            base_text = 0.334 - 0.028 * max(0.0, saturation - 0.25)

        clip_text = max(-1.0, min(1.0, base_text + prompt_text_jitter))

        clip_style: float | None = None
        has_style_target = (
            request.style_centroid is not None or request.style_adapter_id is not None
        )
        if has_style_target:
            # Validate centroid vector mathematically whenever supplied so bad vectors fail loudly
            centroid_tie = 0.0
            if request.style_centroid is not None:
                # Build deterministic unit image embedding matching centroid dimension
                dim = len(request.style_centroid)
                seed_bytes = hashlib.sha256(f"mock-emb|{img_digest}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "big"))
                img_vec = rng.standard_normal(dim)
                # Validates finiteness, non-zero norm, and 1D shape via cosine_similarity
                centroid_tie = cosine_similarity(img_vec, request.style_centroid) * 0.025

            if capped_strength > 0.0:
                if is_blend:
                    # Blended slots sit between pure base and single-adapter peaks
                    base_style = (
                        0.215
                        + 0.205 * min(1.0, capped_strength)
                        + adapter_style_delta * 0.55
                    )
                else:
                    base_style = 0.210 + 0.275 * min(1.0, capped_strength) + adapter_style_delta
                # Slight bonus if the slot's adapter directly matches the requested style_adapter_id
                if (
                    request.style_adapter_id is not None
                    and request.style_adapter_id in request.adapter_ids
                ):
                    base_style += 0.025
            else:
                # Base Model or metadata-free image scored against target style
                # Higher saturation/contrast stylized images score higher than neutral Base renders
                stylization_signal = (
                    max(0.0, saturation - 0.20) * 0.48
                    + max(0.0, contrast - 0.18) * 0.22
                )
                base_style = 0.165 + min(0.32, stylization_signal)

            clip_style = max(-1.0, min(1.0, base_style + centroid_tie + prompt_style_jitter))

        elapsed = round(time.perf_counter() - started, 4)
        return ClipScoreResult(
            clip_text_score=round(clip_text, 6),
            clip_style_score=None if clip_style is None else round(clip_style, 6),
            scorer_model=self._model_name,
            elapsed_seconds=elapsed,
            worker_label="mock-local",
        )


def probe_openclip_availability() -> tuple[bool, str | None]:
    """Check whether `[gpu]` OpenCLIP dependency is installed locally."""
    if importlib.util.find_spec("open_clip") is None:
        return (
            False,
            "Local GPU CLIP scoring requires `[gpu]` package 'open-clip-torch'. "
            "Install with `uv sync --extra gpu`, attach a remote GPU Worker in Worker Pool, "
            "or launch with 'daedalus ui --mock'.",
        )
    return True, None


class OpenClipScorer:
    """Lazy `[gpu]` OpenCLIP scorer computing real L2-normalized CLIP cosine similarities."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_CLIP_MODEL,
        pretrained: str = DEFAULT_CLIP_PRETRAINED,
        device: str | None = None,
    ) -> None:
        self._clip_model_name = model_name
        self._pretrained = pretrained
        self._requested_device = device
        self._lock = threading.Lock()
        self._model: Any = None
        self._preprocess: Any = None
        self._tokenizer: Any = None
        self._device: str | None = None

    @property
    def model_name(self) -> str:
        return f"{self._clip_model_name}/{self._pretrained}"

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    def unload(self) -> None:
        """Release the loaded OpenCLIP model from GPU VRAM."""
        with self._lock:
            self._model = None
            self._preprocess = None
            self._tokenizer = None
            self._device = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _ensure_loaded_locked(self) -> None:
        if self._model is not None:
            return
        try:
            import torch

            open_clip_mod = importlib.import_module("open_clip")
        except ImportError as exc:
            raise EvaluationError(
                "Missing required GPU dependency 'open-clip-torch' to run OpenCLIP scoring. "
                "Install with: uv sync --extra gpu (or use --mock / a remote GPU Worker)."
            ) from exc

        resolved_device = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, _, preprocess = open_clip_mod.create_model_and_transforms(
            self._clip_model_name,
            pretrained=self._pretrained,
            device=resolved_device,
        )
        model.eval()
        tokenizer = open_clip_mod.get_tokenizer(self._clip_model_name)

        self._model = model
        self._preprocess = preprocess
        self._tokenizer = tokenizer
        self._device = resolved_device

    def _ensure_loaded(self) -> None:
        with self._lock:
            self._ensure_loaded_locked()

    def score(self, request: ClipScoreRequest) -> ClipScoreResult:
        """Encode image & prompt with OpenCLIP and compute cosine similarities."""
        prompt = request.prompt.strip()
        if not prompt:
            raise EvaluationError("ClipScoreRequest.prompt must be a non-empty string.")

        with self._lock:
            self._ensure_loaded_locked()
            import torch

            started = time.perf_counter()
            if self._device is None:
                raise EvaluationError("OpenCLIP device was not initialized.")
            image_tensor = (
                self._preprocess(request.image.convert("RGB")).unsqueeze(0).to(self._device)
            )
            text_tokens = self._tokenizer([prompt]).to(self._device)

            with torch.no_grad():
                image_features = self._model.encode_image(image_tensor)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features = self._model.encode_text(text_tokens)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            image_vec = image_features[0].detach().cpu().numpy().astype(np.float64)
            text_vec = text_features[0].detach().cpu().numpy().astype(np.float64)

            clip_text = cosine_similarity(image_vec, text_vec)
            clip_style: float | None = None
            if request.style_centroid is not None:
                clip_style = cosine_similarity(image_vec, request.style_centroid)

            elapsed = round(time.perf_counter() - started, 4)
            return ClipScoreResult(
                clip_text_score=round(clip_text, 6),
                clip_style_score=None if clip_style is None else round(clip_style, 6),
                scorer_model=self.model_name,
                elapsed_seconds=elapsed,
                worker_label=f"openclip-{self._device}",
            )


class RemoteWorkerClipScorer:
    """ClipScorer sending one authenticated HTTP POST /v1/score per image via WorkerPoolStore."""

    def __init__(
        self,
        pool: WorkerPoolStore | WorkerPoolState | Sequence[WorkerEndpoint],
        *,
        timeout_seconds: float = DEFAULT_SCORE_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
        on_failover: Callable[[WorkerFailoverEvent], None] | None = None,
    ) -> None:
        self._timeout_seconds = validate_worker_timeout(timeout_seconds)
        self._pool_store = (
            pool if isinstance(pool, WorkerPoolStore) else WorkerPoolStore(pool, client=client)
        )
        self._client = client
        self._on_failover = on_failover
        self._last_scorer_model = "remote-worker-clip"

    @property
    def pool_store(self) -> WorkerPoolStore:
        """Return the shared WorkerPoolStore backing this scorer."""
        return self._pool_store

    @property
    def pool_state(self) -> WorkerPoolState:
        """Return the current immutable WorkerPoolState snapshot from the shared store."""
        return self._pool_store.state

    @property
    def model_name(self) -> str:
        return self._last_scorer_model

    def _handle_failover(self, event: WorkerFailoverEvent) -> None:
        self._pool_store.record_failover(event)
        if self._on_failover is not None:
            self._on_failover(event)

    def score(self, request: ClipScoreRequest) -> ClipScoreResult:
        """Dispatch one short authenticated `POST /v1/score` with automatic Worker failover."""
        from daedalus.evaluation.worker_routes import (
            parse_score_result_payload,
            serialize_score_request,
        )

        payload = serialize_score_request(request)
        resolved_client = self._client if self._client is not None else self._pool_store.client
        resp = post_worker_json_with_failover(
            self._pool_store.state,
            path="/v1/score",
            payload=payload,
            timeout_seconds=self._timeout_seconds,
            client=resolved_client,
            on_failover=self._handle_failover,
            on_health_update=self._pool_store.apply_worker_health,
            slot_index=None,
            operation_label="CLIP score request",
            non_retriable_error=lambda ep, status, detail: EvaluationError(
                f"Worker '{ep.label}' rejected CLIP score request (HTTP {status}): {detail}"
            ),
        )
        result = parse_score_result_payload(resp.data, fallback_worker_label=resp.endpoint.label)
        self._last_scorer_model = result.scorer_model
        return result
