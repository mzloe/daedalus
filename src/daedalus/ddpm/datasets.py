"""Dataset loaders and deterministic synthetic sprite generator for Stage 1 DDPM."""

from __future__ import annotations

import math
from collections.abc import Sized
from pathlib import Path
from typing import cast

import torch
from PIL import Image
from torch.utils.data import Dataset

from daedalus.ddpm.records import DdpmError
from daedalus.registry import ChannelCount, DdpmDatasetKind

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})


class TensorImageDataset(Dataset[torch.Tensor]):
    """Simple tensor-backed image dataset yielding (C, H, W) float32 tensors in [-1, 1]."""

    def __init__(self, tensors: torch.Tensor) -> None:
        if tensors.ndim != 4:
            raise DdpmError(f"Expected 4D tensor (N, C, H, W), got shape {tuple(tensors.shape)}")
        self._tensors = tensors

    def __len__(self) -> int:
        return int(self._tensors.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return self._tensors[index]


class ImageFolderDataset(Dataset[torch.Tensor]):
    """Local image directory dataset normalized to [-1, 1] for Pixel Sprites or custom images."""

    def __init__(
        self,
        root_dir: Path,
        *,
        in_channels: ChannelCount,
        image_size: int,
    ) -> None:
        if not root_dir.is_dir():
            raise DdpmError(f"Dataset directory does not exist: {root_dir}")
        paths = sorted(
            p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        )
        if not paths:
            raise DdpmError(f"No image files found under dataset directory: {root_dir}")
        self._paths = paths
        self._in_channels = in_channels
        self._image_size = image_size

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        mode = "L" if self._in_channels == 1 else "RGB"
        with Image.open(self._paths[index]) as raw:
            img = raw.convert(mode).resize(
                (self._image_size, self._image_size), Image.Resampling.NEAREST
            )
            byte_tensor = torch.ByteTensor(list(img.tobytes()))
            if self._in_channels == 1:
                tensor = byte_tensor.view(1, self._image_size, self._image_size).float()
            else:
                tensor = (
                    byte_tensor.view(self._image_size, self._image_size, 3)
                    .permute(2, 0, 1)
                    .float()
                )
        return (tensor / 127.5) - 1.0


class _TorchvisionImageAdapter(Dataset[torch.Tensor]):
    """Wrap a torchvision dataset to yield normalized (C, H, W) tensors in [-1, 1]."""

    def __init__(
        self,
        inner: Dataset[tuple[Image.Image, int]],
        *,
        in_channels: ChannelCount,
        image_size: int,
    ) -> None:
        self._inner = inner
        self._in_channels = in_channels
        self._image_size = image_size

    def __len__(self) -> int:
        return len(cast(Sized, self._inner))

    def __getitem__(self, index: int) -> torch.Tensor:
        pil_img, _ = self._inner[index]
        mode = "L" if self._in_channels == 1 else "RGB"
        resized = pil_img.convert(mode).resize(
            (self._image_size, self._image_size), Image.Resampling.BILINEAR
        )
        byte_tensor = torch.ByteTensor(list(resized.tobytes()))
        if self._in_channels == 1:
            tensor = byte_tensor.view(1, self._image_size, self._image_size).float()
        else:
            tensor = (
                byte_tensor.view(self._image_size, self._image_size, 3)
                .permute(2, 0, 1)
                .float()
            )
        return (tensor / 127.5) - 1.0


def make_synthetic_dataset(
    in_channels: ChannelCount,
    image_size: int = 32,
    num_samples: int = 128,
    seed: int = 42,
) -> TensorImageDataset:
    """Create a deterministic offline dataset of crisp geometric sprites normalized to [-1, 1]."""
    if in_channels not in (1, 3):
        raise DdpmError(f"in_channels must be 1 or 3, got {in_channels}")
    if image_size < 8:
        raise DdpmError(f"image_size must be >= 8, got {image_size}")
    if num_samples < 1:
        raise DdpmError(f"num_samples must be >= 1, got {num_samples}")

    gen = torch.Generator().manual_seed(seed)
    ys = torch.linspace(-1.0, 1.0, image_size).view(image_size, 1).expand(image_size, image_size)
    xs = torch.linspace(-1.0, 1.0, image_size).view(1, image_size).expand(image_size, image_size)

    palette = torch.tensor(
        [
            [0.88, 0.35, 0.35],
            [0.30, 0.78, 0.55],
            [0.38, 0.62, 0.95],
            [0.95, 0.72, 0.30],
            [0.72, 0.45, 0.92],
        ],
        dtype=torch.float32,
    )

    samples = torch.full(
        (num_samples, in_channels, image_size, image_size),
        -0.85,
        dtype=torch.float32,
    )

    for idx in range(num_samples):
        shape_kind = idx % 3
        cx = float(torch.empty(()).uniform_(-0.25, 0.25, generator=gen))
        cy = float(torch.empty(()).uniform_(-0.25, 0.25, generator=gen))
        radius = float(torch.empty(()).uniform_(0.35, 0.62, generator=gen))

        if shape_kind == 0:
            # Filled circle / badge
            mask = ((xs - cx) ** 2 + (ys - cy) ** 2) <= (radius**2)
        elif shape_kind == 1:
            # Diamond / crystal
            mask = ((xs - cx).abs() + (ys - cy).abs()) <= radius * 1.15
        else:
            # Pixel-art symmetric sprite (mirrored horizontal blocks)
            half_w = image_size // 2
            grid = torch.rand((image_size // 4, half_w // 4), generator=gen) > 0.45
            full_small = torch.cat((grid, torch.flip(grid, dims=[1])), dim=1)
            up = (
                full_small.float()
                .unsqueeze(0)
                .unsqueeze(0)
                .repeat_interleave(4, dim=2)
                .repeat_interleave(4, dim=3)
            )
            mask = up[0, 0, :image_size, :image_size] > 0.5

        if in_channels == 1:
            intensity = 0.65 + 0.25 * math.sin(idx)
            samples[idx, 0][mask] = intensity
        else:
            color = palette[idx % len(palette)] * 2.0 - 1.0
            for c in range(3):
                samples[idx, c][mask] = float(color[c])

    return TensorImageDataset(samples.clamp(-1.0, 1.0))


def _load_hf_pixel_sprites(
    *,
    in_channels: ChannelCount,
    image_size: int,
    max_samples: int | None = None,
) -> TensorImageDataset:
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise DdpmError(
            "Loading 'pixel_sprites' from Hugging Face requires the optional 'datasets' package "
            "(install with `pip install -e '.[gpu]'`), or supply a local image directory via "
            "--dataset-dir / use --synthetic for offline smoke tests."
        ) from exc

    ds = load_dataset("jiovine/pixel-art-nouns", split="train")
    limit = len(ds) if max_samples is None else min(len(ds), max_samples)
    mode = "L" if in_channels == 1 else "RGB"
    tensors: list[torch.Tensor] = []
    for i in range(limit):
        item = ds[i]
        pil_img = item["image"]
        resized = pil_img.convert(mode).resize((image_size, image_size), Image.Resampling.NEAREST)
        byte_tensor = torch.ByteTensor(list(resized.tobytes()))
        if in_channels == 1:
            t = byte_tensor.view(1, image_size, image_size).float()
        else:
            t = byte_tensor.view(image_size, image_size, 3).permute(2, 0, 1).float()
        tensors.append((t / 127.5) - 1.0)
    if not tensors:
        raise DdpmError("Hugging Face pixel_sprites dataset returned zero images.")
    return TensorImageDataset(torch.stack(tensors, dim=0))


def load_ddpm_dataset(
    dataset: DdpmDatasetKind,
    *,
    in_channels: ChannelCount,
    image_size: int = 32,
    data_dir: Path | str = "data",
    dataset_dir: Path | str | None = None,
    synthetic: bool = False,
    synthetic_samples: int = 128,
    seed: int = 42,
) -> Dataset[torch.Tensor]:
    """Load Fashion-MNIST, local/HF Pixel Sprites, or a deterministic synthetic dataset."""
    if synthetic:
        return make_synthetic_dataset(
            in_channels=in_channels,
            image_size=image_size,
            num_samples=synthetic_samples,
            seed=seed,
        )

    if dataset_dir is not None:
        return ImageFolderDataset(
            Path(dataset_dir),
            in_channels=in_channels,
            image_size=image_size,
        )

    if dataset == "fashion_mnist":
        from torchvision.datasets import FashionMNIST  # type: ignore[import-untyped]

        try:
            raw_ds = FashionMNIST(
                root=str(Path(data_dir) / "fashion_mnist"),
                train=True,
                download=True,
            )
        except Exception as exc:
            raise DdpmError(
                f"Failed to load Fashion-MNIST under '{data_dir}': {exc}. "
                "Pass --synthetic for offline CPU smoke tests."
            ) from exc
        return _TorchvisionImageAdapter(
            cast(Dataset[tuple[Image.Image, int]], raw_ds),
            in_channels=in_channels,
            image_size=image_size,
        )

    if dataset == "pixel_sprites":
        local_sprites = Path(data_dir) / "pixel_sprites"
        if local_sprites.is_dir():
            return ImageFolderDataset(
                local_sprites,
                in_channels=in_channels,
                image_size=image_size,
            )
        return _load_hf_pixel_sprites(in_channels=in_channels, image_size=image_size)

    raise DdpmError(f"Unsupported DDPM dataset '{dataset}'")
