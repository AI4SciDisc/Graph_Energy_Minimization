"""Noise schedules and forward-noising helpers of the method.

``cosine_abar`` (torch float32) is the schedule used for training and sampling. A float64 numpy evaluation of the
same formula differs from it by up to 8.1e-6 (n=100) / 2.4e-5 (n=1000) relative, so it is kept as the NAMED variant
``cosine_abar_np64`` (a torch-free reference), never merged into ``cosine_abar``.

``import gem.diffusion`` loads neither torch nor taichi: torch is imported inside the functions that build or noise
tensors, so the simulator-side environments can import this module for ``SCHEDULES`` / ``cosine_abar_np64``.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "SCHEDULES", "cosine_abar", "cosine_abar_np64", "logsnr_abar", "make_abar", "level_coeffs", "tau_of",
    "noise_window", "noise_gamma", "noise_x", "noise_z", "renorm_cos_sin",
]

SCHEDULES: Tuple[str, ...] = ("cosine", "logsnr")


# ----------------------------------------------------------------------------------------------------------- #
# schedules  (abar[0] = 1 = clean, abar[lvl] for lvl in 1..n_steps)
# ----------------------------------------------------------------------------------------------------------- #
def cosine_abar(n_steps: int):
    """Cosine abar schedule, torch float32, [n_steps + 1]."""
    import torch
    t = torch.linspace(0, 1, n_steps + 1)
    f = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    return (f / f[0]).clamp(1e-5, 1.0)


def cosine_abar_np64(n_steps: int) -> np.ndarray:
    """NAMED VARIANT (not the training / sampling schedule): the same formula in float64 numpy. Differs from
    ``cosine_abar`` by the float32 rounding of the torch copy (max rel 8.1e-6 at n=100, 2.4e-5 at n=1000) -- use
    only where torch is absent and bit-compatibility is not required."""
    t = np.linspace(0.0, 1.0, int(n_steps) + 1, dtype=np.float64)
    f = np.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    return np.clip(f / f[0], 1e-5, 1.0)


def logsnr_abar(n_steps: int, sigma_min: float = 1e-3, sigma_max: float = 10.0):
    """VP abar = 1 / (1 + sigma^2) with sigma log-spaced over levels 1..n_steps (level 0 clean). Note that
    gem.train.TrainConfig defaults to sigma_min 2e-4, sigma_max 10.0, while a call without sigmas here uses
    1e-3 / 10.0."""
    import torch
    s = torch.logspace(math.log10(sigma_min), math.log10(sigma_max), n_steps, dtype=torch.float64)
    ab = 1.0 / (1.0 + s * s)
    return torch.cat([torch.ones(1, dtype=torch.float64), ab]).float()


def make_abar(schedule: str, n_steps: int, sigma_min: Optional[float] = None, sigma_max: Optional[float] = None):
    """``cosine_abar(n)`` or ``logsnr_abar(n, sigma_min, sigma_max)``, with
    ``None`` sigmas meaning that function's defaults. Unknown schedule -> ValueError."""
    if schedule == "cosine":
        return cosine_abar(n_steps)
    if schedule == "logsnr":
        kw = {}
        if sigma_min is not None:
            kw["sigma_min"] = float(sigma_min)
        if sigma_max is not None:
            kw["sigma_max"] = float(sigma_max)
        return logsnr_abar(n_steps, **kw)
    raise ValueError(f"unknown schedule {schedule!r} (choose one of {SCHEDULES})")


def level_coeffs(abar, lvl: int):
    """``(sqrt_a, sigma)`` of level ``lvl``: ``a = abar[lvl]; a.sqrt(), (1 - a).sqrt()``.
    0-d tensors on abar's device."""
    a = abar[lvl]
    return a.sqrt(), (1.0 - a).sqrt()


def tau_of(lvl: int, n_levels: int, device=None):
    """``torch.tensor(lvl / n_levels, dtype=float32, device)`` -- the continuous time the energy is conditioned
    on."""
    import torch
    return torch.tensor(lvl / n_levels, dtype=torch.float32, device=device)


# ----------------------------------------------------------------------------------------------------------- #
# noising  (PtV behaviour = the defaults; the generalised forms take the Window fields, gem.benchmark.TrainHooks)
# ----------------------------------------------------------------------------------------------------------- #
def noise_x(X, x_noised, sqrt_a, sigma, eps):
    """``sqrt(abar) X + sigma eps`` on the rows where ``x_noised`` ([H, N] bool) is True; the other rows stay clean
    (PtV: not-yet-spawned particles are conditioning). Same ops as ``noise_window``."""
    import torch
    x_tau = sqrt_a * X + sigma * eps
    return torch.where(x_noised[..., None], x_tau, X)


def noise_window(Xw, act_full, sqrt_a, sigma, eps_x):
    """PtV trajectory noising: sqrt(abar) X + sigma eps; not-yet-active rows frozen to
    clean X (spawn conditioning, never noised -- boundary/terrain live in StaticCtx)."""
    import torch
    x_tau = sqrt_a * Xw + sigma * eps_x
    return torch.where(act_full[..., None], x_tau, Xw)


def renorm_cos_sin(g, cols: Tuple[int, int] = (2, 4)):
    """Renormalise the (cos, sin) pair at columns ``cols[0]:cols[1]`` (PtV row = x_hat, y_hat, cos, sin, len_hat ->
    (2, 4))."""
    import torch
    lo, hi = int(cols[0]), int(cols[1])
    cs = g[:, lo:hi]
    cs = cs / cs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.cat([g[:, :lo], cs, g[:, hi:]], dim=-1)


def noise_z(z, zmask, sqrt_a, sigma, eps, *, noised_cols: Optional[Sequence[int]] = None,
            renorm: Optional[Callable[[Any], Any]] = None):
    """Generalised design-row noising: ``sqrt(abar) z + sigma eps`` on ``noised_cols`` (None = every column; see
    DesignSpace.noised_cols), then ``renorm`` (e.g. ``renorm_cos_sin``), then the
    padded rows (``zmask`` False) are zeroed. With ``noised_cols=None, renorm=renorm_cos_sin`` the ops are exactly
    ``noise_gamma``'s."""
    import torch
    g = sqrt_a * z + sigma * eps
    if noised_cols is not None:
        keep = torch.ones(z.shape[-1], dtype=torch.bool, device=z.device)
        keep[list(int(c) for c in noised_cols)] = False
        if bool(keep.any()):
            g = torch.where(keep[None, :], z, g)
    if renorm is not None:
        g = renorm(g)
    return torch.where(zmask[:, None], g, torch.zeros_like(g))


def noise_gamma(gz, gmask, sqrt_a, sigma, eps_g):
    """PtV design-row noising: sqrt(abar) gamma + sigma eps; (cos,sin) renormalized;
    padded rows 0."""
    import torch
    g = sqrt_a * gz + sigma * eps_g
    cs = g[:, 2:4]
    cs = cs / cs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    g = torch.cat([g[:, :2], cs, g[:, 4:]], dim=-1)
    return torch.where(gmask[:, None], g, torch.zeros_like(g))
