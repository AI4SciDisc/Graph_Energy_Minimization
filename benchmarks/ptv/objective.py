"""Differentiable design-time objectives for ProtectTheVillage (torch only).

``J_soft`` is the soft relaxation of the benchmark objective (soft guidance,
hard evaluation: these functions steer the sampler; every reported number
comes from the true-simulator rerun in the taichi env; docs/method.md §4).
``R`` is the soft design regularizer added as ``rho * R(gamma)``; the HARD
constraints stay projections (``DesignSpace.project``), never energies.

Water axes (parts / time / scale)
    J_soft = soft village fraction: product of per-axis sigmoids over the
    village box (sharpness beta ~ 1/cell = 64), per-frame active-weighted
    mean, aggregated over frames by either
      * ``tail_mean``  — mean over the last 25% of frames (DEFAULT: the storm
        axes peak AT the horizon by construction, so the
        tail mean tracks peak/final/integral at once and is the smoothest
        target), or
      * ``peak_lse``   — (1/kappa) logsumexp(kappa * v_t) over ALL frames,
        the smooth peak proxy (provided for the dam-break axis where the
        peak precedes the horizon; selected with ``design.py --j-mode``).

MATERIAL axis (in the liquid regime, routing composes
— objectives live on DESTINATION FLUXES, not centres of mass)
    J_soft = weighted sum of per-material soft destination fluxes:
    penalize the water village skim (the ternary failure mode, 23.8% of
    water particles), penalize rock/snow village entry at half weight, and
    REWARD the slush -> basin route (its signature destination, 34.0%).
    Fluxes are tail-mean box fractions per material (the hard metrics are
    final-frame; the tail mean is their smooth stand-in).

``R(gamma)`` (diffusion-space rows, differentiable through the decode)
    * budget-usage penalty: relu(sum_k 2*len_k - B)   (B = 0.58)
    * segment-overlap soft penalty: fraction of one wall's centreline
      sample points lying inside another wall's CORE rectangle (90% of its
      half-length x 3 half-thicknesses). Tip-over-tail overlap of
      neighbouring walls puts at most an end sample in the
      neighbour's core (tiny penalty); coincident/redundant walls are hit
      hard.

All functions are pure torch (fp32), C^1 in every argument, and mask-aware:
padded design rows and not-yet-active particles contribute exactly zero.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from .design_space import BUDGET, LEN_RANGE, X_RANGE, Y_RANGE, world

# ----------------------------------------------------------------------- #
# world constants (read once from benchmarks/ptv/world.py)
# ----------------------------------------------------------------------- #
_BOXES: Optional[Dict[str, Tuple[Tuple[float, ...], Tuple[float, ...]]]] = None

# engine material code -> role (matches gem_v2.py):
# 0 water(liquid), 1 goop -> snow/slush role, 2 sand -> rock/debris role
ROLE_CODE = {"water": 0, "snow": 1, "rock": 2}

BETA_DEFAULT = 64.0        # sigmoid sharpness ~ 1/grid-cell (n_grid = 64)
TAIL_FRAC = 0.25           # last 25% of frames
PEAK_LSE_KAPPA = 50.0      # smooth-max temperature for the peak proxy

# destination-flux weights of the material axis (design-time defaults;
# ``material_weights`` overrides): village entry is penalized for every material — water at
# full weight (the dominant skim), the others at half — and the slush->basin
# route is rewarded.
MATERIAL_WEIGHTS = {
    "village": {"water": 1.0, "rock": 0.5, "snow": 0.5},
    "basin": {"water": 0.0, "rock": 0.0, "snow": -0.5},
}


def _boxes() -> Dict[str, Tuple[Tuple[float, ...], Tuple[float, ...]]]:
    global _BOXES
    if _BOXES is None:
        W = world()
        _BOXES = {"village": (tuple(W.VILLAGE_REGION[0]),
                              tuple(W.VILLAGE_REGION[1])),
                  "basin": (tuple(W.BASIN_REGION[0]),
                            tuple(W.BASIN_REGION[1]))}
    return _BOXES


def _barrier_half_th() -> float:
    return float(world().BARRIER_HALF_TH)


# ----------------------------------------------------------------------- #
# soft region membership
# ----------------------------------------------------------------------- #
def soft_inside_box(pos: torch.Tensor, box, beta: float = BETA_DEFAULT
                    ) -> torch.Tensor:
    """Product of axis sigmoids: ``pos [..., 3] -> [...]`` in (0, 1)."""
    lo = pos.new_tensor(box[0])
    hi = pos.new_tensor(box[1])
    g = torch.sigmoid(beta * (pos - lo)) * torch.sigmoid(beta * (hi - pos))
    return g.prod(dim=-1)


def soft_region_series(X: torch.Tensor, box, weights: torch.Tensor,
                       beta: float = BETA_DEFAULT) -> torch.Tensor:
    """Per-frame weighted soft fraction inside ``box``.

    X [Tw, N, 3]; weights [Tw, N] (>=0; the active mask, optionally times a
    per-particle selector). Returns [Tw]; frames with zero weight give 0.
    """
    inside = soft_inside_box(X, box, beta)                      # [Tw, N]
    denom = weights.sum(dim=1).clamp_min(1.0)
    return (inside * weights).sum(dim=1) / denom


def _aggregate(series: torch.Tensor, mode: str,
               tail_frac: float = TAIL_FRAC,
               kappa: float = PEAK_LSE_KAPPA) -> torch.Tensor:
    """Aggregate a per-frame series to a scalar (see module docstring)."""
    Tw = series.shape[0]
    if mode == "tail_mean":
        k = max(int(round((1.0 - tail_frac) * Tw)), 0)
        k = min(k, Tw - 1)
        return series[k:].mean()
    if mode == "peak_lse":
        return torch.logsumexp(kappa * series, dim=0) / kappa
    raise ValueError(f"unknown aggregation mode {mode!r} "
                     f"(choose 'tail_mean' or 'peak_lse')")


# ----------------------------------------------------------------------- #
# J_soft
# ----------------------------------------------------------------------- #
def j_soft_water(X: torch.Tensor, act_w: torch.Tensor, *,
                 mode: str = "tail_mean", beta: float = BETA_DEFAULT,
                 tail_frac: float = TAIL_FRAC,
                 kappa: float = PEAK_LSE_KAPPA) -> torch.Tensor:
    """Water-axes soft objective (lower better): aggregated soft village
    fraction. X [Tw, N, 3]; act_w [Tw, N] active weights in {0, 1}."""
    series = soft_region_series(X, _boxes()["village"], act_w, beta)
    return _aggregate(series, mode, tail_frac, kappa)


def j_soft_material(X: torch.Tensor, act_w: torch.Tensor,
                    mat_codes: torch.Tensor, *,
                    weights: Optional[Dict[str, Dict[str, float]]] = None,
                    mode: str = "tail_mean", beta: float = BETA_DEFAULT,
                    tail_frac: float = TAIL_FRAC,
                    kappa: float = PEAK_LSE_KAPPA) -> torch.Tensor:
    """MATERIAL-axis soft objective: weighted per-material
    destination fluxes. ``mat_codes`` [N] int (0 water / 1 snow / 2 rock
    engine codes). Materials absent from the scene contribute zero (their
    weight row multiplies an empty selector)."""
    weights = weights or MATERIAL_WEIGHTS
    boxes = _boxes()
    total = X.new_zeros(())
    for role, code in ROLE_CODE.items():
        sel = (mat_codes == code).to(X.dtype)                   # [N]
        if float(sel.sum()) == 0.0:
            continue
        w_role = act_w * sel[None, :]
        for region in ("village", "basin"):
            wgt = float(weights.get(region, {}).get(role, 0.0))
            if wgt == 0.0:
                continue
            series = soft_region_series(X, boxes[region], w_role, beta)
            total = total + wgt * _aggregate(series, mode, tail_frac, kappa)
    return total


def j_soft(axis: str, X: torch.Tensor, act_w: torch.Tensor,
           mat_codes: Optional[torch.Tensor] = None, *,
           mode: str = "tail_mean", beta: float = BETA_DEFAULT,
           tail_frac: float = TAIL_FRAC,
           kappa: float = PEAK_LSE_KAPPA,
           material_weights: Optional[Dict] = None) -> torch.Tensor:
    """Axis dispatch. ``mat_codes`` is required for the material axis."""
    if axis == "material":
        if mat_codes is None:
            raise ValueError("material axis J_soft needs mat_codes [N]")
        return j_soft_material(X, act_w, mat_codes, weights=material_weights,
                               mode=mode, beta=beta, tail_frac=tail_frac,
                               kappa=kappa)
    return j_soft_water(X, act_w, mode=mode, beta=beta, tail_frac=tail_frac,
                        kappa=kappa)


# ----------------------------------------------------------------------- #
# R(gamma) — soft design regularizer (diffusion-space rows)
# ----------------------------------------------------------------------- #
def _from_unit(u: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return (u + 1.0) * 0.5 * (hi - lo) + lo


def decode_rows(gamma_z: torch.Tensor, gmask: torch.Tensor, axis: str):
    """Differentiable decode of the ACTIVE rows: (cx, cy, cos, sin, hl).

    Mirrors ``DesignSpace.decode`` without clipping (clipping kills the
    boundary gradient the penalty needs); (cos, sin) renormalized. Returns
    K = gmask.sum() rows.
    """
    rows = gamma_z[gmask.bool()]
    cx = _from_unit(rows[:, 0], *X_RANGE)
    cy = _from_unit(rows[:, 1], *Y_RANGE)
    c, s = rows[:, 2], rows[:, 3]
    norm = torch.sqrt(c * c + s * s + 1e-8)
    c, s = c / norm, s / norm
    lo, hi = LEN_RANGE[axis]
    hl = _from_unit(rows[:, 4], lo, hi)
    return cx, cy, c, s, hl


def budget_penalty(gamma_z: torch.Tensor, gmask: torch.Tensor, axis: str
                   ) -> torch.Tensor:
    """relu(sum_k 2*len_k - B); zero for any budget-feasible design."""
    if not bool(gmask.any()):
        return gamma_z.sum() * 0.0
    *_xy, hl = decode_rows(gamma_z, gmask, axis)
    return torch.relu((2.0 * hl).sum() - BUDGET)


def overlap_penalty(gamma_z: torch.Tensor, gmask: torch.Tensor, axis: str, *,
                    n_samples: int = 7, core_frac: float = 0.9,
                    th_mult: float = 3.0, kappa: float = 200.0
                    ) -> torch.Tensor:
    """Soft pairwise deep-overlap penalty over the active walls.

    For each ordered pair (i, j): the mean over ``n_samples`` centreline
    points of wall i of a smooth indicator that the point lies inside wall
    j's core (|along| < core_frac * hl_j, |across| < th_mult * half_th).
    Sum over ordered pairs (symmetric by construction). C^1 via the smooth
    |.| = sqrt(.^2 + eps).
    """
    if int(gmask.sum()) < 2:
        return gamma_z.sum() * 0.0
    cx, cy, c, s, hl = decode_rows(gamma_z, gmask, axis)
    K = cx.shape[0]
    th = _barrier_half_th()
    t = torch.linspace(-1.0, 1.0, n_samples, device=gamma_z.device,
                       dtype=gamma_z.dtype)
    px = cx[:, None] + t[None, :] * hl[:, None] * c[:, None]     # [K, S]
    py = cy[:, None] + t[None, :] * hl[:, None] * s[:, None]

    def sabs(v):
        return torch.sqrt(v * v + 1e-8)

    dx = px[:, None, :] - cx[None, :, None]                      # [K, K, S]
    dy = py[:, None, :] - cy[None, :, None]
    u = c[None, :, None] * dx + s[None, :, None] * dy            # along j
    v = -s[None, :, None] * dx + c[None, :, None] * dy           # across j
    inside = (torch.sigmoid(kappa * (core_frac * hl[None, :, None] - sabs(u)))
              * torch.sigmoid(kappa * (th_mult * th - sabs(v))))
    olap = inside.mean(dim=-1)                                   # [K, K]
    off = 1.0 - torch.eye(K, device=olap.device, dtype=olap.dtype)
    return (olap * off).sum()


def design_penalty(gamma_z: torch.Tensor, gmask: torch.Tensor, axis: str, *,
                   w_budget: float = 1.0, w_overlap: float = 1.0
                   ) -> torch.Tensor:
    """R(gamma) = w_b * budget-usage penalty + w_o * overlap soft penalty."""
    return (w_budget * budget_penalty(gamma_z, gmask, axis)
            + w_overlap * overlap_penalty(gamma_z, gmask, axis))
