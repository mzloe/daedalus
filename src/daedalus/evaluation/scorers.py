"""Replaceable CLIP scorers: MockClipScorer, lazy OpenClipScorer, and RemoteWorkerClipScorer."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np

from daedalus.evaluation.metrics import cosine_similarity
from daedalus.evaluation.records import (
    ClipScoreRequest,
    ClipScoreResult,
    EvaluationError,
    ScoreWorkerPoolExhaustedError,
)
from daedalus.inference.remote import (
    MAX_WORKER_TIMEOUT_SECONDS,
    WorkerEndpoint,
    WorkerFailoverEvent,
    WorkerFailure,
    WorkerHealth,
    WorkerPoolEntry,
    WorkerPoolState,
    WorkerValidationError,
    activate_worker_in_pool,
    find_worker_entry,
    order_workers_for_attempt,
    should_failover_http_status,
    update_worker_health,
)
from daedalus.lora.centroid import DEFAULT_CLIP_MODEL, DEFAULT_CLIP_PRETRAINED

DEFAULT_SCORE_TIMEOUT_SECONDS = 60.0


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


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
        self._model: Any = None
        self._preprocess: Any = None
        self._tokenizer: Any = None
        self._device: str | None = None

    @property
    def model_name(self) -> str:
        return f"{self._clip_model_name}/{self._pretrained}"

    def _ensure_loaded(self) -> None:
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

    def score(self, request: ClipScoreRequest) -> ClipScoreResult:
        """Encode image & prompt with OpenCLIP and compute cosine similarities."""
        prompt = request.prompt.strip()
        if not prompt:
            raise EvaluationError("ClipScoreRequest.prompt must be a non-empty string.")

        self._ensure_loaded()
        import torch

        started = time.perf_counter()
        assert self._device is not None
        image_tensor = self._preprocess(request.image.convert("RGB")).unsqueeze(0).to(self._device)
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


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
        if (
            isinstance(data, dict)
            and isinstance(data.get("detail"), str)
            and data["detail"].strip()
        ):
            return str(data["detail"]).strip()
    except Exception:
        pass
    text = response.text.strip()
    if text:
        return text[:220]
    return f"HTTP {response.status_code}"


class RemoteWorkerClipScorer:
    """ClipScorer sending one authenticated HTTP POST /v1/score per image across a Worker pool."""

    def __init__(
        self,
        pool: WorkerPoolState | Sequence[WorkerEndpoint],
        *,
        timeout_seconds: float = DEFAULT_SCORE_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
        client_factory: Callable[[float], httpx.Client] | None = None,
        on_failover: Callable[[WorkerFailoverEvent], None] | None = None,
        on_state_change: Callable[[WorkerPoolState], None] | None = None,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not (0.0 < float(timeout_seconds) <= MAX_WORKER_TIMEOUT_SECONDS)
        ):
            raise WorkerValidationError(
                f"timeout_seconds must be within (0, {MAX_WORKER_TIMEOUT_SECONDS}] "
                "(safely below Cloudflare Quick Tunnel's 125s Error 524 limit)."
            )

        if isinstance(pool, WorkerPoolState):
            self._pool_state = pool
        else:
            entries = tuple(WorkerPoolEntry(endpoint=ep) for ep in pool)
            active_id = entries[0].endpoint.worker_id if entries else None
            self._pool_state = WorkerPoolState(entries=entries, active_worker_id=active_id)

        self._timeout_seconds = float(timeout_seconds)
        self._client = client
        self._client_factory = client_factory
        self._on_failover = on_failover
        self._on_state_change = on_state_change
        self._last_scorer_model = "remote-worker-clip"

    @property
    def pool_state(self) -> WorkerPoolState:
        return self._pool_state

    def set_pool_state(self, new_state: WorkerPoolState) -> None:
        """Synchronize the scorer's pool snapshot from a shared coordinator or peer adapter."""
        self._pool_state = new_state

    @property
    def model_name(self) -> str:
        return self._last_scorer_model

    def _update_state(self, new_state: WorkerPoolState) -> None:
        self._pool_state = new_state
        if self._on_state_change is not None:
            self._on_state_change(new_state)

    def _post_score(
        self,
        endpoint: WorkerEndpoint,
        payload: dict[str, object],
    ) -> httpx.Response:
        headers = {
            "Authorization": f"Bearer {endpoint.token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        url = f"{endpoint.url}/v1/score"
        if self._client is not None:
            return self._client.post(
                url,
                json=payload,
                headers=headers,
                timeout=self._timeout_seconds,
            )
        if self._client_factory is not None:
            with self._client_factory(self._timeout_seconds) as custom_client:
                return custom_client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self._timeout_seconds,
                )
        with httpx.Client(timeout=self._timeout_seconds) as owned_client:
            return owned_client.post(
                url,
                json=payload,
                headers=headers,
                timeout=self._timeout_seconds,
            )

    def score(self, request: ClipScoreRequest) -> ClipScoreResult:
        """Dispatch one short authenticated `POST /v1/score` with automatic Worker failover."""
        from daedalus.evaluation.worker_routes import (
            parse_score_result_payload,
            serialize_score_request,
        )

        candidates = order_workers_for_attempt(self._pool_state)
        if not candidates:
            raise ScoreWorkerPoolExhaustedError(())

        payload = serialize_score_request(request)
        failures: list[WorkerFailure] = []

        for idx, endpoint in enumerate(candidates):
            started = time.perf_counter()
            next_endpoint = candidates[idx + 1] if idx + 1 < len(candidates) else None
            try:
                response = self._post_score(endpoint, payload)
            except httpx.TimeoutException:
                reason = f"CLIP score request timed out after {self._timeout_seconds:.1f}s"
                failures.append(
                    WorkerFailure(
                        worker_id=endpoint.worker_id,
                        worker_label=endpoint.label,
                        url=endpoint.url,
                        reason=reason,
                        status_code=None,
                    )
                )
                self._record_failure(
                    endpoint=endpoint,
                    next_endpoint=next_endpoint,
                    reason=reason,
                    status_code=None,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                )
                continue
            except httpx.RequestError as exc:
                reason = f"Connection error: {exc}"
                failures.append(
                    WorkerFailure(
                        worker_id=endpoint.worker_id,
                        worker_label=endpoint.label,
                        url=endpoint.url,
                        reason=reason,
                        status_code=None,
                    )
                )
                self._record_failure(
                    endpoint=endpoint,
                    next_endpoint=next_endpoint,
                    reason=reason,
                    status_code=None,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                )
                continue

            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

            if response.status_code == 200:
                try:
                    data = response.json()
                except ValueError as exc:
                    reason = f"Malformed JSON response from /v1/score: {exc}"
                    failures.append(
                        WorkerFailure(
                            worker_id=endpoint.worker_id,
                            worker_label=endpoint.label,
                            url=endpoint.url,
                            reason=reason,
                            status_code=200,
                        )
                    )
                    self._record_failure(
                        endpoint=endpoint,
                        next_endpoint=next_endpoint,
                        reason=reason,
                        status_code=200,
                        elapsed_ms=elapsed_ms,
                    )
                    continue

                result = parse_score_result_payload(data, fallback_worker_label=endpoint.label)
                self._last_scorer_model = result.scorer_model

                existing = find_worker_entry(self._pool_state, endpoint.worker_id)
                prev_health = existing.health if existing is not None else None
                updated_health = WorkerHealth(
                    healthy=True,
                    status_code=200,
                    latency_ms=elapsed_ms,
                    mode=prev_health.mode if prev_health is not None else None,
                    version=prev_health.version if prev_health is not None else None,
                    loaded_base_model=(
                        prev_health.loaded_base_model if prev_health is not None else None
                    ),
                    capabilities=prev_health.capabilities if prev_health is not None else (),
                    worker_label=result.worker_label or endpoint.label,
                    error=None,
                    checked_at=_utc_now_iso(),
                )
                next_state = update_worker_health(
                    self._pool_state,
                    endpoint.worker_id,
                    updated_health,
                )
                next_state = activate_worker_in_pool(next_state, endpoint.worker_id)
                self._update_state(next_state)
                return result

            detail = _extract_error_detail(response)
            if should_failover_http_status(response.status_code):
                reason = f"HTTP {response.status_code}: {detail}"
                failures.append(
                    WorkerFailure(
                        worker_id=endpoint.worker_id,
                        worker_label=endpoint.label,
                        url=endpoint.url,
                        reason=reason,
                        status_code=response.status_code,
                    )
                )
                self._record_failure(
                    endpoint=endpoint,
                    next_endpoint=next_endpoint,
                    reason=reason,
                    status_code=response.status_code,
                    elapsed_ms=elapsed_ms,
                )
                continue

            raise EvaluationError(
                f"Worker '{endpoint.label}' rejected CLIP score request "
                f"(HTTP {response.status_code}): {detail}"
            )

        raise ScoreWorkerPoolExhaustedError(failures)

    def _record_failure(
        self,
        *,
        endpoint: WorkerEndpoint,
        next_endpoint: WorkerEndpoint | None,
        reason: str,
        status_code: int | None,
        elapsed_ms: float,
    ) -> None:
        existing = find_worker_entry(self._pool_state, endpoint.worker_id)
        prev_health = existing.health if existing is not None else None
        unhealthy = WorkerHealth(
            healthy=False,
            status_code=status_code,
            latency_ms=round(elapsed_ms, 1),
            mode=prev_health.mode if prev_health is not None else None,
            version=prev_health.version if prev_health is not None else None,
            loaded_base_model=prev_health.loaded_base_model if prev_health is not None else None,
            capabilities=prev_health.capabilities if prev_health is not None else (),
            worker_label=prev_health.worker_label if prev_health is not None else endpoint.label,
            error=reason,
            checked_at=_utc_now_iso(),
        )
        next_state = update_worker_health(self._pool_state, endpoint.worker_id, unhealthy)
        if next_endpoint is not None:
            next_state = activate_worker_in_pool(next_state, next_endpoint.worker_id)
        self._update_state(next_state)

        if next_endpoint is not None and self._on_failover is not None:
            self._on_failover(
                WorkerFailoverEvent(
                    slot_index=None,
                    from_worker_id=endpoint.worker_id,
                    from_worker_label=endpoint.label,
                    to_worker_id=next_endpoint.worker_id,
                    to_worker_label=next_endpoint.label,
                    reason=reason,
                )
            )
