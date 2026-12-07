"""Pure PNG <-> base64 codecs shared across Worker routes, clients, and Studio streams."""

from __future__ import annotations

import base64
import binascii
import io

from PIL import Image


def encode_image_base64_png(image: Image.Image) -> str:
    """Encode a PIL Image as a base64 PNG string for JSON transport."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_image_base64_png(encoded: str) -> Image.Image:
    """Decode a base64 PNG string back into an RGB PIL Image, raising ValueError on bad data."""
    if not isinstance(encoded, str) or not encoded.strip():
        raise ValueError("Worker image payload must be a non-empty base64 string.")
    try:
        raw_bytes = base64.b64decode(encoded.encode("ascii"), validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError(f"Invalid base64 PNG image payload from Worker: {exc}") from exc
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return img.convert("RGB")
    except Exception as exc:
        raise ValueError(f"Failed to decode PNG image from Worker: {exc}") from exc


def image_to_png_data_url(image: Image.Image) -> str:
    """Encode a PIL Image as an inline `data:image/png;base64,...` URL."""
    return f"data:image/png;base64,{encode_image_base64_png(image)}"
