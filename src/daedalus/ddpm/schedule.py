"""Pure Noise Schedule, forward diffusion, and deterministic DDIM reverse math."""

from __future__ import annotations

import math

import torch

from daedalus.ddpm.records import DdpmError, NoiseSchedule
from daedalus.registry import NoiseScheduleKind

_VALID_SCHEDULES: frozenset[str] = frozenset({"linear", "cosine"})


def build_noise_schedule(
    kind: NoiseScheduleKind,
    timesteps: int = 1000,
    *,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
    cosine_s: float = 0.008,
) -> NoiseSchedule:
    """Construct an immutable linear or cosine Noise Schedule with strictly bounded alpha_bars."""
    if kind not in _VALID_SCHEDULES:
        allowed = ", ".join(sorted(_VALID_SCHEDULES))
        raise DdpmError(f"Unsupported Noise Schedule '{kind}': expected one of {allowed}")
    if timesteps < 2:
        raise DdpmError(f"timesteps must be >= 2, got {timesteps}")

    if kind == "linear":
        if not (0.0 < beta_start < beta_end < 1.0):
            raise DdpmError(
                f"Linear schedule requires 0 < beta_start < beta_end < 1 "
                f"(got {beta_start}, {beta_end})"
            )
        step = (beta_end - beta_start) / (timesteps - 1)
        betas_list = [beta_start + i * step for i in range(timesteps)]
    else:
        # Nichol & Dhariwal (2021) cosine variance schedule
        def _f(step_idx: int) -> float:
            frac = (step_idx / timesteps + cosine_s) / (1.0 + cosine_s)
            return math.cos(frac * math.pi * 0.5) ** 2

        f0 = _f(0)
        raw_alpha_bars = [_f(i) / f0 for i in range(timesteps + 1)]
        betas_list = []
        for t in range(timesteps):
            ratio = raw_alpha_bars[t + 1] / max(raw_alpha_bars[t], 1e-12)
            beta = min(max(1.0 - ratio, 1e-5), 0.999)
            betas_list.append(beta)

    alphas_list: list[float] = []
    alpha_bars_list: list[float] = []
    sqrt_alpha_bars_list: list[float] = []
    sqrt_one_minus_list: list[float] = []

    running_bar = 1.0
    for beta in betas_list:
        alpha = 1.0 - beta
        running_bar *= alpha
        # Clamp strictly inside (0, 1) to guarantee numerical stability in float32
        running_bar = min(max(running_bar, 1e-12), 1.0 - 1e-12)
        alphas_list.append(alpha)
        alpha_bars_list.append(running_bar)
        sqrt_alpha_bars_list.append(math.sqrt(running_bar))
        sqrt_one_minus_list.append(math.sqrt(1.0 - running_bar))

    return NoiseSchedule(
        kind=kind,
        timesteps=timesteps,
        betas=tuple(betas_list),
        alphas=tuple(alphas_list),
        alpha_bars=tuple(alpha_bars_list),
        sqrt_alpha_bars=tuple(sqrt_alpha_bars_list),
        sqrt_one_minus_alpha_bars=tuple(sqrt_one_minus_list),
    )


def q_sample(
    schedule: NoiseSchedule,
    x0: torch.Tensor,
    t: torch.Tensor,
    noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward diffusion q(x_t | x_0): returns (x_t, noise) matching x0's shape and device."""
    if t.ndim != 1 or t.shape[0] != x0.shape[0]:
        raise DdpmError(
            f"Timestep tensor t must have shape ({x0.shape[0]},), got {tuple(t.shape)}"
        )

    eps = torch.randn_like(x0) if noise is None else noise.to(device=x0.device, dtype=x0.dtype)

    t_cpu = t.detach().to("cpu", dtype=torch.long).tolist()
    sqrt_ab = torch.tensor(
        [schedule.sqrt_alpha_bars[int(idx)] for idx in t_cpu],
        device=x0.device,
        dtype=x0.dtype,
    ).view(-1, 1, 1, 1)
    sqrt_omab = torch.tensor(
        [schedule.sqrt_one_minus_alpha_bars[int(idx)] for idx in t_cpu],
        device=x0.device,
        dtype=x0.dtype,
    ).view(-1, 1, 1, 1)

    x_t = sqrt_ab * x0 + sqrt_omab * eps
    return x_t, eps


def build_ddim_timesteps(total_timesteps: int, ddim_steps: int) -> tuple[int, ...]:
    """Return a strictly descending deterministic DDIM timestep subsequence from T-1 down to 0."""
    if total_timesteps < 2:
        raise DdpmError(f"total_timesteps must be >= 2, got {total_timesteps}")
    if not (1 <= ddim_steps <= total_timesteps):
        raise DdpmError(
            f"ddim_steps must be between 1 and {total_timesteps}, got {ddim_steps}"
        )
    if ddim_steps == 1:
        return (total_timesteps - 1,)

    # Evenly spaced indices from 0 to total_timesteps - 1, reversed to descend from T-1 to 0
    ascending: list[int] = []
    for i in range(ddim_steps):
        idx = round(i * (total_timesteps - 1) / (ddim_steps - 1))
        if ascending and idx <= ascending[-1]:
            idx = ascending[-1] + 1
        ascending.append(idx)
    ascending[-1] = total_timesteps - 1
    return tuple(reversed(ascending))


def ddim_reverse_step(
    schedule: NoiseSchedule,
    x_t: torch.Tensor,
    predicted_noise: torch.Tensor,
    t_cur: int,
    t_prev: int,
    *,
    eta: float = 0.0,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one DDIM reverse update from timestep t_cur to t_prev (deterministic when eta=0)."""
    if not (0 <= t_cur < schedule.timesteps):
        raise DdpmError(f"t_cur={t_cur} out of range [0, {schedule.timesteps})")
    if t_prev >= t_cur or t_prev < -1:
        raise DdpmError(f"t_prev={t_prev} must be in [-1, {t_cur - 1}]")

    alpha_bar_t = schedule.alpha_bars[t_cur]
    alpha_bar_prev = schedule.alpha_bars[t_prev] if t_prev >= 0 else 1.0

    sqrt_ab_t = math.sqrt(alpha_bar_t)
    sqrt_one_minus_ab_t = math.sqrt(1.0 - alpha_bar_t)

    # Predict clean x0 and clamp to valid normalized pixel domain [-1, 1]
    x0_pred = (x_t - sqrt_one_minus_ab_t * predicted_noise) / max(sqrt_ab_t, 1e-8)
    x0_pred = x0_pred.clamp(-1.0, 1.0)

    if t_prev < 0:
        return x0_pred

    sigma_sq = 0.0
    if eta > 0.0:
        ratio_one_minus = (1.0 - alpha_bar_prev) / max(1.0 - alpha_bar_t, 1e-12)
        ratio_alpha = 1.0 - alpha_bar_t / max(alpha_bar_prev, 1e-12)
        sigma_sq = (eta**2) * max(ratio_one_minus * ratio_alpha, 0.0)

    dir_coeff = math.sqrt(max(1.0 - alpha_bar_prev - sigma_sq, 0.0))
    x_prev = math.sqrt(alpha_bar_prev) * x0_pred + dir_coeff * predicted_noise

    if sigma_sq > 0.0:
        z = torch.randn_like(x_t) if noise is None else noise.to(device=x_t.device, dtype=x_t.dtype)
        x_prev = x_prev + math.sqrt(sigma_sq) * z

    return x_prev


def select_strip_step_indices(total_steps: int, num_intermediate: int = 6) -> frozenset[int]:
    """Select evenly spaced DDIM step indices to capture for a denoising progression strip.

    Always includes the final step index (`total_steps - 1`). Combined with the initial
    pure-noise frame captured before step 0, this yields `num_intermediate + 1` frames.
    """
    if total_steps <= 0 or num_intermediate <= 0:
        return frozenset()
    if total_steps <= num_intermediate:
        return frozenset(range(total_steps))

    chosen: set[int] = set()
    for i in range(1, num_intermediate + 1):
        idx = round(i * (total_steps - 1) / num_intermediate)
        chosen.add(min(max(idx, 0), total_steps - 1))
    chosen.add(total_steps - 1)
    return frozenset(chosen)
