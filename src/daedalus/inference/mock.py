"""Deterministic zero-GPU MockAdapter rendering stylized artwork and denoising strips."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from daedalus.inference.records import ResolvedAdapter, SlotGenerationRequest, SlotGenerationResult

_STRIP_TIMESTEPS: tuple[int, ...] = (1000, 750, 500, 250, 0)


@dataclass(frozen=True)
class _StylePalette:
    sky_top: tuple[float, float, float]
    sky_bottom: tuple[float, float, float]
    horizon_glow: tuple[float, float, float]
    mountain_far: tuple[float, float, float]
    mountain_near: tuple[float, float, float]
    focal_primary: tuple[float, float, float]
    focal_secondary: tuple[float, float, float]
    outline_rgb: tuple[float, float, float]
    outline_weight: float
    cel_bands: int
    ribbon_strength: float
    sparkle_strength: float


_BASE_PALETTE = _StylePalette(
    sky_top=(18.0, 28.0, 52.0),
    sky_bottom=(56.0, 82.0, 114.0),
    horizon_glow=(125.0, 178.0, 206.0),
    mountain_far=(30.0, 44.0, 68.0),
    mountain_near=(17.0, 24.0, 38.0),
    focal_primary=(196.0, 224.0, 242.0),
    focal_secondary=(110.0, 165.0, 212.0),
    outline_rgb=(20.0, 26.0, 36.0),
    outline_weight=0.0,
    cel_bands=0,
    ribbon_strength=0.0,
    sparkle_strength=0.15,
)

_POKEMON_PALETTE = _StylePalette(
    sky_top=(38.0, 108.0, 198.0),
    sky_bottom=(250.0, 196.0, 102.0),
    horizon_glow=(255.0, 238.0, 168.0),
    mountain_far=(72.0, 148.0, 108.0),
    mountain_near=(46.0, 112.0, 74.0),
    focal_primary=(255.0, 112.0, 64.0),
    focal_secondary=(255.0, 220.0, 72.0),
    outline_rgb=(28.0, 22.0, 34.0),
    outline_weight=1.0,
    cel_bands=6,
    ribbon_strength=0.0,
    sparkle_strength=0.55,
)

_LOL_SPLASH_PALETTE = _StylePalette(
    sky_top=(14.0, 16.0, 42.0),
    sky_bottom=(74.0, 24.0, 62.0),
    horizon_glow=(234.0, 148.0, 62.0),
    mountain_far=(28.0, 24.0, 58.0),
    mountain_near=(14.0, 14.0, 28.0),
    focal_primary=(56.0, 208.0, 255.0),
    focal_secondary=(248.0, 178.0, 66.0),
    outline_rgb=(10.0, 12.0, 22.0),
    outline_weight=0.35,
    cel_bands=0,
    ribbon_strength=1.0,
    sparkle_strength=0.45,
)

_ANIME_PALETTE = _StylePalette(
    sky_top=(46.0, 24.0, 92.0),
    sky_bottom=(228.0, 112.0, 166.0),
    horizon_glow=(128.0, 232.0, 255.0),
    mountain_far=(64.0, 44.0, 118.0),
    mountain_near=(30.0, 22.0, 62.0),
    focal_primary=(255.0, 142.0, 212.0),
    focal_secondary=(110.0, 236.0, 255.0),
    outline_rgb=(36.0, 20.0, 56.0),
    outline_weight=0.75,
    cel_bands=8,
    ribbon_strength=0.4,
    sparkle_strength=1.0,
)


def _seed_int(*parts: object) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _rgb(color: tuple[float, float, float]) -> tuple[int, int, int]:
    return (
        max(0, min(255, round(color[0]))),
        max(0, min(255, round(color[1]))),
        max(0, min(255, round(color[2]))),
    )


def _lerp_rgb(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    clamped = max(0.0, min(1.0, t))
    return (
        a[0] * (1.0 - clamped) + b[0] * clamped,
        a[1] * (1.0 - clamped) + b[1] * clamped,
        a[2] * (1.0 - clamped) + b[2] * clamped,
    )


def _palette_for_adapter(adapter_id: str, adapter_name: str) -> _StylePalette:
    hay = f"{adapter_id} {adapter_name}".lower()
    if "pokemon" in hay:
        return _POKEMON_PALETTE
    if "lol" in hay or "league" in hay or "splash" in hay:
        return _LOL_SPLASH_PALETTE
    if "anime" in hay or "cel" in hay:
        return _ANIME_PALETTE

    # Deterministic distinct palette for any user-registered Style Adapter
    rng = np.random.default_rng(_seed_int("custom-adapter", adapter_id))
    hue_shift = float(rng.uniform(0.0, 2.0 * math.pi))

    def _from_angle(angle: float, base: float, amp: float) -> tuple[float, float, float]:
        return (
            base + amp * math.sin(angle),
            base + amp * math.sin(angle + 2.094),
            base + amp * math.sin(angle + 4.188),
        )

    return _StylePalette(
        sky_top=_from_angle(hue_shift, 44.0, 28.0),
        sky_bottom=_from_angle(hue_shift + 0.9, 138.0, 62.0),
        horizon_glow=_from_angle(hue_shift + 1.5, 200.0, 48.0),
        mountain_far=_from_angle(hue_shift + 0.3, 62.0, 32.0),
        mountain_near=_from_angle(hue_shift + 0.5, 32.0, 18.0),
        focal_primary=_from_angle(hue_shift + 2.4, 175.0, 72.0),
        focal_secondary=_from_angle(hue_shift + 3.2, 185.0, 65.0),
        outline_rgb=(18.0, 20.0, 30.0),
        outline_weight=0.55,
        cel_bands=7,
        ribbon_strength=0.5,
        sparkle_strength=0.65,
    )


def _blend_palettes(
    base_model_id: str,
    adapters: tuple[ResolvedAdapter, ...],
) -> _StylePalette:
    # Slight deterministic tint if a non-default Base Model is chosen
    if base_model_id == "sdxl-base-1.0":
        current = _BASE_PALETTE
    else:
        base_tint = _palette_for_adapter(base_model_id, base_model_id)
        current = _StylePalette(
            sky_top=_lerp_rgb(_BASE_PALETTE.sky_top, base_tint.sky_top, 0.35),
            sky_bottom=_lerp_rgb(_BASE_PALETTE.sky_bottom, base_tint.sky_bottom, 0.35),
            horizon_glow=_lerp_rgb(_BASE_PALETTE.horizon_glow, base_tint.horizon_glow, 0.35),
            mountain_far=_lerp_rgb(_BASE_PALETTE.mountain_far, base_tint.mountain_far, 0.35),
            mountain_near=_lerp_rgb(_BASE_PALETTE.mountain_near, base_tint.mountain_near, 0.35),
            focal_primary=_lerp_rgb(_BASE_PALETTE.focal_primary, base_tint.focal_primary, 0.35),
            focal_secondary=_lerp_rgb(
                _BASE_PALETTE.focal_secondary, base_tint.focal_secondary, 0.35
            ),
            outline_rgb=_BASE_PALETTE.outline_rgb,
            outline_weight=0.1,
            cel_bands=0,
            ribbon_strength=0.0,
            sparkle_strength=0.2,
        )

    if not adapters:
        return current

    active = [(a, float(a.strength)) for a in adapters if a.strength > 0.0]
    if not active:
        return current

    total_w = sum(w for _, w in active)
    # Effective blend influence scales cleanly with strength in [0.0, 1.0]
    overall_alpha = min(1.0, total_w)

    def _mix_vec(getter: str) -> tuple[float, float, float]:
        acc = [0.0, 0.0, 0.0]
        for resolved, w in active:
            pal = _palette_for_adapter(resolved.adapter.id, resolved.adapter.name)
            vec = getattr(pal, getter)
            norm_w = w / total_w
            acc[0] += vec[0] * norm_w
            acc[1] += vec[1] * norm_w
            acc[2] += vec[2] * norm_w
        return _lerp_rgb(getattr(current, getter), (acc[0], acc[1], acc[2]), overall_alpha)

    def _mix_scalar(getter: str) -> float:
        acc = 0.0
        for resolved, w in active:
            pal = _palette_for_adapter(resolved.adapter.id, resolved.adapter.name)
            acc += float(getattr(pal, getter)) * (w / total_w)
        base_val = float(getattr(current, getter))
        return base_val * (1.0 - overall_alpha) + acc * overall_alpha

    max_cel = max(
        (
            _palette_for_adapter(resolved.adapter.id, resolved.adapter.name).cel_bands
            for resolved, _ in active
        ),
        default=0,
    )
    cel_bands = round(max_cel) if overall_alpha >= 0.25 and max_cel > 0 else 0

    return _StylePalette(
        sky_top=_mix_vec("sky_top"),
        sky_bottom=_mix_vec("sky_bottom"),
        horizon_glow=_mix_vec("horizon_glow"),
        mountain_far=_mix_vec("mountain_far"),
        mountain_near=_mix_vec("mountain_near"),
        focal_primary=_mix_vec("focal_primary"),
        focal_secondary=_mix_vec("focal_secondary"),
        outline_rgb=_mix_vec("outline_rgb"),
        outline_weight=_mix_scalar("outline_weight"),
        cel_bands=cel_bands,
        ribbon_strength=_mix_scalar("ribbon_strength"),
        sparkle_strength=_mix_scalar("sparkle_strength"),
    )


def _render_artwork(request: SlotGenerationRequest, *, canvas_size: int = 512) -> Image.Image:
    """Render deterministic, visually distinct stylized artwork with zero identifying text."""
    # Shared scene geometry is keyed ONLY by (prompt, negative_prompt, seed) so all Slots
    # depict the same composition rendered in different visual styles.
    scene_rng = np.random.default_rng(
        _seed_int("scene", request.prompt, request.negative_prompt, request.seed)
    )
    style_rng = np.random.default_rng(
        _seed_int(
            "style",
            request.slot.base_model.id,
            tuple((a.adapter.id, round(a.strength, 3)) for a in request.slot.adapters),
            request.seed,
            request.steps,
            round(request.guidance_scale, 2),
        )
    )

    palette = _blend_palettes(request.slot.base_model.id, request.slot.adapters)

    n = canvas_size
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    u = xx / max(n - 1, 1)
    v = yy / max(n - 1, 1)

    horizon_y = float(scene_rng.uniform(0.56, 0.68))
    sun_x = float(scene_rng.uniform(0.28, 0.72))
    sun_y = float(scene_rng.uniform(0.24, horizon_y - 0.10))
    sun_r = float(scene_rng.uniform(0.11, 0.17))

    # 1. Atmospheric sky gradient + radial horizon glow
    sky_t = np.clip(v / max(horizon_y, 0.1), 0.0, 1.0)[..., None]
    top_arr = np.array(palette.sky_top, dtype=np.float32)
    bot_arr = np.array(palette.sky_bottom, dtype=np.float32)
    glow_arr = np.array(palette.horizon_glow, dtype=np.float32)

    img_arr = top_arr * (1.0 - sky_t) + bot_arr * sky_t

    dist_sun = np.sqrt((u - sun_x) ** 2 + (v - sun_y) ** 2)
    glow_factor = np.exp(-((dist_sun / (sun_r * 2.5)) ** 2))[..., None]
    horizon_band = np.exp(-(((v - horizon_y) / 0.12) ** 2))[..., None] * 0.42
    glow_mix = np.clip(glow_factor * 0.72 + horizon_band, 0.0, 0.85)
    img_arr = img_arr * (1.0 - glow_mix) + glow_arr * glow_mix

    # Subtle diagonal light rays influenced by guidance_scale
    cfg_boost = min(1.3, max(0.5, request.guidance_scale / 7.5))
    ray_angle = float(scene_rng.uniform(-0.45, 0.45))
    ray_coord = (u - sun_x) * math.cos(ray_angle) + (v - sun_y) * math.sin(ray_angle)
    rays = (0.5 + 0.5 * np.sin(ray_coord * 26.0)) * np.exp(-dist_sun * 2.4) * 0.16 * cfg_boost
    img_arr = np.clip(img_arr + glow_arr * rays[..., None], 0.0, 255.0)

    # Water / ground reflection below horizon
    below = v > horizon_y
    if np.any(below):
        refl_t = np.clip((v - horizon_y) / max(1.0 - horizon_y, 0.1), 0.0, 1.0)
        ripple = np.sin(v * 95.0 + u * 18.0) * 0.045
        water_col = (
            np.array(palette.sky_bottom, dtype=np.float32) * (1.0 - refl_t[..., None] * 0.55)
            + np.array(palette.mountain_near, dtype=np.float32) * (refl_t[..., None] * 0.55)
        )
        shimmer = np.exp(-(((u - sun_x + ripple) / (sun_r * 1.3)) ** 2)) * (1.0 - refl_t * 0.45)
        water_col = water_col * (1.0 - shimmer[..., None] * 0.52) + glow_arr * (
            shimmer[..., None] * 0.52
        )
        img_arr = np.where(below[..., None], water_col, img_arr)

    canvas = Image.fromarray(np.clip(img_arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(canvas, "RGBA")

    # 2. Celestial orb / halo + focal silhouette
    cx = int(sun_x * n)
    cy = int(sun_y * n)
    cr = int(sun_r * n)
    outline_px = max(2, round(palette.outline_weight * 5.0))

    # Outer halo ring
    halo_r = int(cr * 1.28)
    draw.ellipse(
        [cx - halo_r, cy - halo_r, cx + halo_r, cy + halo_r],
        fill=(*_rgb(palette.focal_secondary), 52),
        outline=(*_rgb(palette.focal_secondary), 130),
        width=max(2, outline_px // 2),
    )
    # Main orb
    draw.ellipse(
        [cx - cr, cy - cr, cx + cr, cy + cr],
        fill=(*_rgb(palette.focal_primary), 245),
        outline=(*_rgb(palette.outline_rgb), 220) if palette.outline_weight > 0.2 else None,
        width=outline_px if palette.outline_weight > 0.2 else 0,
    )
    # Inner crescent highlight
    hl_r = int(cr * 0.58)
    draw.ellipse(
        [cx - hl_r - cr // 6, cy - hl_r - cr // 6, cx + hl_r - cr // 6, cy + hl_r - cr // 6],
        fill=(*_rgb(palette.focal_secondary), 155),
    )

    # 3. Layered ridges / crystalline silhouette shared across Slots
    ridge_count = 11
    xs = np.linspace(0, n, ridge_count)
    far_offsets = scene_rng.uniform(-0.14, 0.04, size=ridge_count)
    far_pts = [
        (float(x), float((horizon_y + off) * n)) for x, off in zip(xs, far_offsets, strict=True)
    ]
    far_poly = [(0.0, float(n)), *far_pts, (float(n), float(n))]
    draw.polygon(far_poly, fill=(*_rgb(palette.mountain_far), 242))
    if palette.outline_weight > 0.25:
        draw.line(far_pts, fill=(*_rgb(palette.outline_rgb), 235), width=outline_px)

    near_offsets = scene_rng.uniform(-0.04, 0.11, size=ridge_count)
    near_pts = [
        (float(x), float((horizon_y + 0.06 + off) * n))
        for x, off in zip(xs, near_offsets, strict=True)
    ]
    near_poly = [(0.0, float(n)), *near_pts, (float(n), float(n))]
    draw.polygon(near_poly, fill=(*_rgb(palette.mountain_near), 252))
    if palette.outline_weight > 0.25:
        draw.line(near_pts, fill=(*_rgb(palette.outline_rgb), 245), width=outline_px + 1)

    # 4. Central stylized spire / subject motif (prompt-dependent silhouette)
    motif_kind = int(scene_rng.integers(0, 3))
    base_y = int((horizon_y + 0.26) * n)
    peak_y = int((horizon_y - 0.14) * n)
    mid_x = int(float(scene_rng.uniform(0.40, 0.60)) * n)
    span = int(n * 0.14)

    if motif_kind == 0:
        # Twin angular silhouette (creature / crest)
        poly = [
            (mid_x - span, base_y),
            (mid_x - int(span * 0.55), peak_y + int(span * 0.35)),
            (mid_x - int(span * 0.25), peak_y + int(span * 0.9)),
            (mid_x, peak_y),
            (mid_x + int(span * 0.35), peak_y + int(span * 0.85)),
            (mid_x + int(span * 0.7), peak_y + int(span * 0.25)),
            (mid_x + span, base_y),
        ]
    elif motif_kind == 1:
        # Crystalline obelisk & flanking shards
        poly = [
            (mid_x - span, base_y),
            (mid_x - int(span * 0.6), base_y - int(span * 1.1)),
            (mid_x - int(span * 0.2), base_y - int(span * 0.7)),
            (mid_x, peak_y),
            (mid_x + int(span * 0.25), base_y - int(span * 0.75)),
            (mid_x + int(span * 0.65), base_y - int(span * 1.2)),
            (mid_x + span, base_y),
        ]
    else:
        # Sweeping arch / pavilion silhouette
        poly = [
            (mid_x - int(span * 1.1), base_y),
            (mid_x - int(span * 0.9), peak_y + int(span * 0.55)),
            (mid_x - int(span * 0.4), peak_y + int(span * 0.2)),
            (mid_x, peak_y),
            (mid_x + int(span * 0.4), peak_y + int(span * 0.2)),
            (mid_x + int(span * 0.9), peak_y + int(span * 0.55)),
            (mid_x + int(span * 1.1), base_y),
        ]

    draw.polygon(
        poly,
        fill=(*_rgb(_lerp_rgb(palette.mountain_near, palette.focal_primary, 0.22)), 250),
        outline=(*_rgb(palette.focal_secondary), 230),
    )
    if palette.outline_weight > 0.2:
        draw.line([*poly, poly[0]], fill=(*_rgb(palette.outline_rgb), 245), width=outline_px)

    # 5. Adapter-specific visual signatures (energy ribbons, cel-banding, anime sparkles)
    if palette.ribbon_strength > 0.15:
        ribbon_count = max(2, round(palette.ribbon_strength * 5))
        for idx in range(ribbon_count):
            y0 = float(style_rng.uniform(0.12, 0.85)) * n
            y1 = float(style_rng.uniform(0.12, 0.85)) * n
            ctrl_y = float(style_rng.uniform(0.05, 0.95)) * n
            pts: list[tuple[float, float]] = []
            for step_i in range(28):
                t = step_i / 27.0
                px = t * n
                py = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * ctrl_y + t**2 * y1
                pts.append((px, py))
            col = palette.focal_primary if idx % 2 == 0 else palette.focal_secondary
            alpha = int(115 + 110 * palette.ribbon_strength)
            draw.line(pts, fill=(*_rgb(col), alpha), width=max(3, int(6 * palette.ribbon_strength)))

    if palette.sparkle_strength > 0.1:
        star_count = int(12 + palette.sparkle_strength * 34)
        for _ in range(star_count):
            sx = int(style_rng.uniform(0.05, 0.95) * n)
            sy = int(style_rng.uniform(0.04, horizon_y) * n)
            sr = int(style_rng.uniform(2, 4 + 5 * palette.sparkle_strength))
            col = palette.focal_secondary if style_rng.random() > 0.35 else palette.horizon_glow
            alpha = int(150 + 95 * palette.sparkle_strength)
            draw.line([(sx - sr, sy), (sx + sr, sy)], fill=(*_rgb(col), alpha), width=2)
            draw.line([(sx, sy - sr), (sx, sy + sr)], fill=(*_rgb(col), alpha), width=2)

    # Optional cel-shading posterization for Pokemon / Anime Style Adapters
    if palette.cel_bands >= 4:
        arr = np.asarray(canvas, dtype=np.float32)
        step_val = 255.0 / float(palette.cel_bands)
        posterized = np.round(arr / step_val) * step_val
        mix = min(0.72, 0.32 + 0.4 * palette.outline_weight)
        blended = arr * (1.0 - mix) + posterized * mix
        canvas = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")

    # Subtle framing vignette for photographic depth
    vignette_arr = np.asarray(canvas, dtype=np.float32)
    radial = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
    vig = np.clip(1.0 - 0.36 * np.maximum(0.0, radial - 0.34) ** 1.7, 0.68, 1.0)
    vignette_arr = np.clip(vignette_arr * vig[..., None], 0.0, 255.0)
    final_canvas = Image.fromarray(vignette_arr.astype(np.uint8), mode="RGB")

    if request.resolution != canvas_size:
        final_canvas = final_canvas.resize(
            (request.resolution, request.resolution),
            resample=Image.Resampling.LANCZOS,
        )
    return final_canvas


def _render_denoising_strip(
    final_image: Image.Image,
    request: SlotGenerationRequest,
    *,
    panel_size: int = 160,
) -> Image.Image:
    """Build a 5-frame horizontal denoising progression strip from t=1000 to t=0."""
    base_frame = final_image.resize((panel_size, panel_size), resample=Image.Resampling.LANCZOS)
    noise_rng = np.random.default_rng(
        _seed_int("strip-noise", request.seed, request.slot.slot_index, request.prompt)
    )
    noise = noise_rng.integers(0, 256, size=(panel_size, panel_size, 3), dtype=np.uint8).astype(
        np.float32
    )

    # Cosine-like progressive signal weights matching timesteps (1000 -> 0)
    signal_weights = (0.04, 0.28, 0.58, 0.84, 1.0)
    blur_radii = (6.0, 3.6, 1.8, 0.7, 0.0)

    strip = Image.new("RGB", (panel_size * len(_STRIP_TIMESTEPS), panel_size), (12, 13, 16))
    draw = ImageDraw.Draw(strip)

    for idx, (timestep, signal_w, blur_r) in enumerate(
        zip(_STRIP_TIMESTEPS, signal_weights, blur_radii, strict=True)
    ):
        source = (
            base_frame.filter(ImageFilter.GaussianBlur(radius=blur_r))
            if blur_r > 0.0
            else base_frame
        )
        src_arr = np.asarray(source, dtype=np.float32)
        mixed = src_arr * signal_w + noise * (1.0 - signal_w)
        frame = Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8), mode="RGB")
        x0 = idx * panel_size
        strip.paste(frame, (x0, 0))

        # Subtle frame separator + neutral timestep badge (never leaks Slot identity)
        if idx > 0:
            draw.line([(x0, 0), (x0, panel_size)], fill=(26, 29, 38), width=2)
        badge_text = f"t={timestep}"
        draw.rounded_rectangle(
            [x0 + 6, 6, x0 + 58, 24],
            radius=4,
            fill=(12, 13, 16),
            outline=(56, 62, 76),
            width=1,
        )
        draw.text((x0 + 11, 9), badge_text, fill=(228, 232, 240))

    return strip


class MockAdapter:
    """Fast, deterministic zero-GPU InferenceAdapter for local development and testing."""

    def __init__(
        self,
        *,
        canvas_size: int = 512,
        strip_panel_size: int = 160,
        simulated_delay_seconds: float = 0.0,
        worker_label: str = "mock-local",
    ) -> None:
        self._canvas_size = canvas_size
        self._strip_panel_size = strip_panel_size
        self._simulated_delay_seconds = max(0.0, simulated_delay_seconds)
        self._worker_label = worker_label

    @property
    def label(self) -> str:
        return self._worker_label

    def generate_slot(self, request: SlotGenerationRequest) -> SlotGenerationResult:
        """Render a deterministic stylized PNG and optional denoising strip for one Slot."""
        started = time.perf_counter()
        if self._simulated_delay_seconds > 0.0:
            time.sleep(self._simulated_delay_seconds)

        image = _render_artwork(request, canvas_size=self._canvas_size)
        strip_image = (
            _render_denoising_strip(image, request, panel_size=self._strip_panel_size)
            if request.capture_strip
            else None
        )
        elapsed = round(time.perf_counter() - started, 3)

        return SlotGenerationResult(
            slot=request.slot,
            image=image,
            strip_image=strip_image,
            elapsed_seconds=elapsed,
            worker_label=self.label,
        )
