"""Precomputed CLIP reference style centroid builder (ADR-0002).

Pure deterministic reference selection and L2-normalized mean-embedding math are
strictly separated from replaceable CLIP embedder adapters (OpenCLIP for `[gpu]`
or deterministic pixel-hash mock embedder for CPU tests and offline development).
"""

from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
from PIL import Image, UnidentifiedImageError

from daedalus.lora.errors import LoraPipelineError, MissingGpuDependenciesError

DEFAULT_CLIP_MODEL = "ViT-B-32"
DEFAULT_CLIP_PRETRAINED = "laion2b_s34b_b79k"
DEFAULT_CENTROID_SAMPLES = 24
SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})

FloatArray = npt.NDArray[np.float32]
FloatMatrix = npt.NDArray[np.float32] | npt.NDArray[np.float64]
ImageEmbedder = Callable[[Sequence[Path]], FloatMatrix]


@dataclass(frozen=True)
class StyleCentroid:
    """Compact unit-norm CLIP style centroid artifact and provenance metadata."""

    model_name: str
    pretrained: str
    embedding_dim: int
    sample_count: int
    norm: float
    mean_cosine_to_centroid: float
    std_cosine_to_centroid: float
    image_files: tuple[str, ...]
    vector: tuple[float, ...]


def list_image_files(images_dir: Path | str) -> tuple[Path, ...]:
    """Return all supported image files inside a directory in deterministic sorted order."""
    root = Path(images_dir)
    if not root.is_dir():
        raise LoraPipelineError(f"Images directory does not exist: {root}")
    found = [
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    found.sort(key=lambda p: p.name)
    if not found:
        raise LoraPipelineError(
            f"No supported image files ({', '.join(sorted(SUPPORTED_IMAGE_EXTENSIONS))}) "
            f"found in {root}"
        )
    return tuple(found)


def select_reference_images(
    image_paths: Sequence[Path],
    sample_count: int = DEFAULT_CENTROID_SAMPLES,
) -> tuple[Path, ...]:
    """Deterministically select up to `sample_count` evenly spaced reference images."""
    if sample_count < 1:
        raise LoraPipelineError(f"sample_count must be >= 1, got {sample_count}")
    if not image_paths:
        raise LoraPipelineError("At least one reference image path is required")

    sorted_paths = sorted(image_paths, key=lambda p: p.as_posix())
    total = len(sorted_paths)
    if total <= sample_count:
        return tuple(sorted_paths)
    if sample_count == 1:
        return (sorted_paths[0],)

    # Evenly spaced integer indices spanning [0, total - 1] deterministically.
    indices = [round(i * (total - 1) / (sample_count - 1)) for i in range(sample_count)]
    return tuple(sorted_paths[idx] for idx in indices)


def compute_normalized_centroid(
    embeddings: FloatMatrix,
) -> tuple[FloatArray, float, float, float]:
    """Compute an L2-normalized mean embedding and per-sample cosine cohesion stats.

    Each input row is first L2-normalized to unit length so every reference image
    contributes equally on the CLIP hypersphere. Returns `(centroid, norm,
    mean_cosine_to_centroid, std_cosine_to_centroid)`.
    """
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise LoraPipelineError(
            f"Embeddings must be a non-empty 2D array (N, D), got shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise LoraPipelineError("Embeddings contain NaN or infinite values")

    row_norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(row_norms <= 0.0):
        raise LoraPipelineError("Cannot normalize zero-norm image embedding vector")

    unit_rows = arr / row_norms
    mean_vec = np.mean(unit_rows, axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    if mean_norm <= 0.0 or not np.isfinite(mean_norm):
        raise LoraPipelineError("Mean image embedding collapsed to zero norm")

    centroid = (mean_vec / mean_norm).astype(np.float32)
    centroid_norm = float(np.linalg.norm(centroid.astype(np.float64)))
    cosines = unit_rows @ centroid.astype(np.float64)
    mean_cosine = float(np.mean(cosines))
    std_cosine = float(np.std(cosines))
    return centroid, centroid_norm, mean_cosine, std_cosine


def embed_images_mock(
    image_paths: Sequence[Path],
    *,
    dim: int = 512,
) -> FloatArray:
    """Deterministic zero-GPU mock CLIP image embedder seeded from real RGB image bytes."""
    if dim < 1:
        raise LoraPipelineError(f"Mock embedding dim must be >= 1, got {dim}")
    if not image_paths:
        raise LoraPipelineError("At least one image is required for mock CLIP embedding")

    rows: list[FloatArray] = []
    for path in image_paths:
        try:
            with Image.open(path) as img:
                thumb = img.convert("RGB").resize((32, 32))
                pixel_bytes = thumb.tobytes()
        except (UnidentifiedImageError, OSError) as exc:
            raise LoraPipelineError(f"Cannot read image '{path}' for CLIP centroid: {exc}") from exc

        digest = hashlib.sha256(pixel_bytes).digest()
        seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(dim).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            vec[0] = 1.0
            norm = 1.0
        rows.append((vec / norm).astype(np.float32))

    return np.stack(rows, axis=0).astype(np.float32)


def embed_images_openclip(
    image_paths: Sequence[Path],
    *,
    model_name: str = DEFAULT_CLIP_MODEL,
    pretrained: str = DEFAULT_CLIP_PRETRAINED,
    device: str | None = None,
    batch_size: int = 16,
) -> FloatArray:
    """Encode reference images with OpenCLIP (lazy `[gpu]` dependency)."""
    if not image_paths:
        raise LoraPipelineError("At least one image is required for OpenCLIP embedding")
    try:
        import torch

        open_clip_mod = importlib.import_module("open_clip")
    except ImportError as exc:
        raise MissingGpuDependenciesError(
            ("open-clip-torch",),
            action="compute real OpenCLIP style centroids",
        ) from exc

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _, preprocess = open_clip_mod.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
        device=resolved_device,
    )
    model.eval()

    chunks: list[FloatArray] = []
    for start in range(0, len(image_paths), max(1, batch_size)):
        batch_paths = image_paths[start : start + max(1, batch_size)]
        tensors = []
        for path in batch_paths:
            try:
                with Image.open(path) as img:
                    tensors.append(preprocess(img.convert("RGB")))
            except (UnidentifiedImageError, OSError) as exc:
                raise LoraPipelineError(
                    f"Cannot read image '{path}' for OpenCLIP centroid: {exc}"
                ) from exc
        batch_tensor = torch.stack(tensors, dim=0).to(resolved_device)
        with torch.no_grad():
            features = model.encode_image(batch_tensor)
            features = features / features.norm(dim=-1, keepdim=True)
        chunks.append(features.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(chunks, axis=0).astype(np.float32)


def build_style_centroid(
    images_dir: Path | str,
    *,
    sample_count: int = DEFAULT_CENTROID_SAMPLES,
    embedder: ImageEmbedder | None = None,
    model_name: str = DEFAULT_CLIP_MODEL,
    pretrained: str = DEFAULT_CLIP_PRETRAINED,
    mock: bool = False,
    mock_dim: int = 512,
) -> StyleCentroid:
    """Select reference images from `images_dir` and compute their L2-normalized CLIP centroid."""
    all_images = list_image_files(images_dir)
    selected = select_reference_images(all_images, sample_count=sample_count)

    resolved_model = model_name
    resolved_pretrained = pretrained
    raw_embeddings: FloatMatrix
    if embedder is not None:
        raw_embeddings = embedder(selected)
    elif mock:
        resolved_model = f"mock-clip-{mock_dim}"
        resolved_pretrained = "deterministic-pixel-hash"
        raw_embeddings = embed_images_mock(selected, dim=mock_dim)
    else:
        raw_embeddings = embed_images_openclip(
            selected,
            model_name=model_name,
            pretrained=pretrained,
        )

    centroid_vec, norm, mean_cos, std_cos = compute_normalized_centroid(raw_embeddings)
    return StyleCentroid(
        model_name=resolved_model,
        pretrained=resolved_pretrained,
        embedding_dim=int(centroid_vec.shape[0]),
        sample_count=len(selected),
        norm=norm,
        mean_cosine_to_centroid=mean_cos,
        std_cosine_to_centroid=std_cos,
        image_files=tuple(path.name for path in selected),
        vector=tuple(float(x) for x in centroid_vec.tolist()),
    )


def centroid_to_dict(centroid: StyleCentroid) -> dict[str, object]:
    """Serialize a StyleCentroid record into a JSON-compatible dictionary."""
    return {
        "model_name": centroid.model_name,
        "pretrained": centroid.pretrained,
        "embedding_dim": centroid.embedding_dim,
        "sample_count": centroid.sample_count,
        "norm": centroid.norm,
        "mean_cosine_to_centroid": centroid.mean_cosine_to_centroid,
        "std_cosine_to_centroid": centroid.std_cosine_to_centroid,
        "image_files": list(centroid.image_files),
        "vector": list(centroid.vector),
    }


def parse_centroid_dict(data: object, *, source: str | None = None) -> StyleCentroid:
    """Validate and parse a JSON centroid mapping into an immutable StyleCentroid."""
    origin = source or "centroid"
    if not isinstance(data, Mapping) or not all(isinstance(k, str) for k in data):
        raise LoraPipelineError(f"Invalid centroid payload in {origin}: expected a JSON object")
    root = cast(Mapping[str, object], data)

    model_name = root.get("model_name")
    pretrained = root.get("pretrained")
    embedding_dim = root.get("embedding_dim")
    sample_count = root.get("sample_count")
    norm = root.get("norm")
    mean_cos = root.get("mean_cosine_to_centroid")
    std_cos = root.get("std_cosine_to_centroid")
    image_files = root.get("image_files")
    vector = root.get("vector")

    if not isinstance(model_name, str) or not model_name.strip():
        raise LoraPipelineError(f"Invalid 'model_name' in {origin}")
    if not isinstance(pretrained, str):
        raise LoraPipelineError(f"Invalid 'pretrained' in {origin}")
    if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim < 1:
        raise LoraPipelineError(f"Invalid 'embedding_dim' in {origin}")
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 1:
        raise LoraPipelineError(f"Invalid 'sample_count' in {origin}")
    if isinstance(norm, bool) or not isinstance(norm, (int, float)):
        raise LoraPipelineError(f"Invalid 'norm' in {origin}")
    if isinstance(mean_cos, bool) or not isinstance(mean_cos, (int, float)):
        raise LoraPipelineError(f"Invalid 'mean_cosine_to_centroid' in {origin}")
    if isinstance(std_cos, bool) or not isinstance(std_cos, (int, float)):
        raise LoraPipelineError(f"Invalid 'std_cosine_to_centroid' in {origin}")
    if not isinstance(image_files, list) or not all(isinstance(f, str) for f in image_files):
        raise LoraPipelineError(f"Invalid 'image_files' list in {origin}")
    if not isinstance(vector, list) or not all(
        not isinstance(x, bool) and isinstance(x, (int, float)) for x in vector
    ):
        raise LoraPipelineError(f"Invalid 'vector' list in {origin}")
    if len(vector) != embedding_dim:
        raise LoraPipelineError(
            f"Vector length ({len(vector)}) does not match embedding_dim ({embedding_dim}) "
            f"in {origin}"
        )

    return StyleCentroid(
        model_name=model_name,
        pretrained=pretrained,
        embedding_dim=embedding_dim,
        sample_count=sample_count,
        norm=float(norm),
        mean_cosine_to_centroid=float(mean_cos),
        std_cosine_to_centroid=float(std_cos),
        image_files=tuple(image_files),
        vector=tuple(float(x) for x in vector),
    )


def save_centroid(centroid: StyleCentroid, output_path: Path | str) -> Path:
    """Persist a StyleCentroid artifact to disk as `.json`, `.npz`, or `.npy`."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    suffix = dest.suffix.lower()

    if suffix == ".json":
        dest.write_text(
            json.dumps(centroid_to_dict(centroid), indent=2) + "\n",
            encoding="utf-8",
        )
        return dest

    if suffix == ".npz":
        meta = centroid_to_dict(centroid)
        meta.pop("vector", None)
        np.savez_compressed(
            dest,
            vector=np.asarray(centroid.vector, dtype=np.float32),
            metadata_json=np.asarray(json.dumps(meta)),
        )
        return dest

    if suffix == ".npy":
        np.save(dest, np.asarray(centroid.vector, dtype=np.float32))
        sidecar = dest.with_suffix(".json")
        sidecar.write_text(
            json.dumps(centroid_to_dict(centroid), indent=2) + "\n",
            encoding="utf-8",
        )
        return dest

    raise LoraPipelineError(
        f"Unsupported centroid output format '{dest.suffix}'; use '.json', '.npz', or '.npy'"
    )


def load_centroid(path: Path | str) -> StyleCentroid:
    """Load a persisted StyleCentroid from `.json`, `.npz`, or `.npy` (with sidecar)."""
    src = Path(path)
    if not src.is_file():
        raise LoraPipelineError(f"Centroid artifact not found: {src}")
    suffix = src.suffix.lower()

    if suffix == ".json":
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LoraPipelineError(f"Failed to read centroid JSON '{src}': {exc}") from exc
        return parse_centroid_dict(data, source=str(src))

    if suffix == ".npz":
        with np.load(src, allow_pickle=False) as archive:
            if "vector" not in archive or "metadata_json" not in archive:
                raise LoraPipelineError(
                    f"Centroid NPZ '{src}' must contain 'vector' and 'metadata_json' arrays"
                )
            vec = archive["vector"].astype(np.float32).tolist()
            meta = json.loads(str(archive["metadata_json"].item()))
            if not isinstance(meta, dict):
                raise LoraPipelineError(f"Centroid NPZ '{src}' has malformed metadata_json")
            meta["vector"] = vec
        return parse_centroid_dict(meta, source=str(src))

    if suffix == ".npy":
        sidecar = src.with_suffix(".json")
        if sidecar.is_file():
            return load_centroid(sidecar)
        vec_arr = np.load(src, allow_pickle=False).astype(np.float32)
        if vec_arr.ndim != 1:
            raise LoraPipelineError(f"Centroid NPY '{src}' must be 1D, got shape {vec_arr.shape}")
        return StyleCentroid(
            model_name="unknown",
            pretrained="unknown",
            embedding_dim=int(vec_arr.shape[0]),
            sample_count=1,
            norm=float(np.linalg.norm(vec_arr.astype(np.float64))),
            mean_cosine_to_centroid=1.0,
            std_cosine_to_centroid=0.0,
            image_files=(),
            vector=tuple(float(x) for x in vec_arr.tolist()),
        )

    raise LoraPipelineError(
        f"Unsupported centroid artifact format '{src.suffix}'; expected '.json', '.npz', or '.npy'"
    )
