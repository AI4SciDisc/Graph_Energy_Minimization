"""Smooth primitives of the factor-graph energy.

The benchmark-agnostic helpers, with the same bodies as the private ``_``-prefixed ones of
``benchmarks/ptv/gem_v2.py``:

    smootherstep     quintic C^2 step, S(t) + S(1-t) = 1
    pou_1d           partition-of-unity ramp of a half-overlapping patch
    window_1d        oriented unit-window profile (plateau + C^2 falloff)
    window_coverage  exact temporal overlap multiplicity of 2-slot windows
    gate             smooth occupancy gate of a set factor
    tau_embedding    sinusoidal embedding of the noise level
    from_unit_t      (-1, 1) -> (lo, hi)
    smooth_relu      C^inf max(x, 0)
    bilinear         smoothstep-blended heightfield sample (C^2 in the query)

plus three pieces that are inline code in GEMv2, generalised to D dimensions: ``lattice_geometry`` /
``lattice_coverage`` (GEMv2.build_static) and ``n_windows`` (GEMv2._n_windows); and the input layout that
``gem.energy.FactorGraphEnergy`` and ``models/heads.py`` share (``relation_io_dims``), which is the only reason
this torch module is imported by ``models/`` (models may import gem.graph and gem.primitives).

Layering: torch, numpy, gem.graph only. Parses under the py3.9 grammar; importing it loads torch, so the pure
modules (gem.graph / verify / paths / registry) never import it.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np
import torch

from gem.graph import RELATIONS, FactorGraphSpec

__all__ = [
    "smootherstep", "pou_1d", "window_1d", "window_coverage", "gate", "tau_embedding", "from_unit_t", "smooth_relu",
    "bilinear", "lattice_geometry", "lattice_coverage", "n_windows",
    "SET_EXTRA_COLS", "SUPPORTED_KIND_OF", "global_pool_dim", "relation_io_dims",
]


# ----------------------------------------------------------------------- #
# smooth primitives
# ----------------------------------------------------------------------- #
def smootherstep(t: torch.Tensor) -> torch.Tensor:
    """Quintic smootherstep on [0,1]: C^2, S(0)=0, S(1)=1, S(t)+S(1-t)=1."""
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def pou_1d(xi: torch.Tensor) -> torch.Tensor:
    """Partition-of-unity ramp for a patch covering xi in [0, 2] stride units.

    phi(xi) = S(xi) on [0,1], S(2-xi) on [1,2], 0 outside; adjacent patches
    (offset 1 stride) sum to exactly 1. C^2 everywhere (S' = S'' = 0 at the
    knots).
    """
    return smootherstep(torch.clamp(1.0 - (xi - 1.0).abs(), 0.0, 1.0))


def window_1d(xi: torch.Tensor, plateau: float) -> torch.Tensor:
    """Oriented module window profile: 1 on |xi|<=plateau, C^2 falloff to 0
    at |xi|=1."""
    a = (xi.abs() - plateau) / max(1.0 - plateau, 1e-6)
    return 1.0 - smootherstep(torch.clamp(a, 0.0, 1.0))


def window_coverage(M: int, device, dtype) -> torch.Tensor:
    """Exact temporal overlap multiplicity of each half-overlapping window.

    With stride = win_h/2 every frame lies in 2 windows except the first and
    last half-windows (1 each), so the per-window mean coverage is 1.5 at the
    ends, 2 in the interior, and exactly 1 when a single window is
    instantiated (the training regime). Shared by E_flow and E_mod so their
    per-coordinate score scales are calibrated identically.
    """
    m = torch.arange(M, device=device, dtype=dtype)
    return 0.5 * ((1.0 + (m > 0).to(dtype)) + (1.0 + (m < M - 1).to(dtype)))


def gate(mass: torch.Tensor, gate_mass: float) -> torch.Tensor:
    """Smooth occupancy gate: 0 at zero mass, saturates at ~gate_mass."""
    return smootherstep(torch.clamp(mass / gate_mass, 0.0, 1.0))


def tau_embedding(tau: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of a scalar tau in [0,1] -> [dim]."""
    half = dim // 2
    freqs = torch.exp(
        torch.linspace(0.0, math.log(1000.0), half,
                       device=tau.device, dtype=torch.float32))
    ang = tau.reshape(1).to(torch.float32) * freqs * math.pi
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=0)


def from_unit_t(u: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return (u + 1.0) * 0.5 * (hi - lo) + lo


def smooth_relu(x: torch.Tensor, eps: float = 1e-2) -> torch.Tensor:
    """Smooth max(x, 0): 0.5*(x + sqrt(x^2 + eps^2)). C^inf."""
    return 0.5 * (x + torch.sqrt(x * x + eps * eps))


def bilinear(hf: torch.Tensor, lo: float, hi: float,
             q: torch.Tensor) -> torch.Tensor:
    """Smoothstep-blended heightfield sample. hf [G,G] over [lo,hi]^2;
    q [...,2] -> [...].

    Bilinear weights with the cell fractions passed through the quintic
    smootherstep, i.e. C^2 in q: plain bilinear has a piecewise-CONSTANT
    first derivative and therefore jump discontinuities in ``grad_gamma E``
    on every grid line, which the DSM-through-``grad E`` contract and the
    PEM design descent both forbid (the energy must be smooth in both arguments).
    S'(0) = S'(1) = S''(0) = S''(1) = 0 makes the derivative vanish at the
    knots, so the interpolant matches exactly at grid nodes and joins C^2
    across cells. Clamped flat outside the extent.
    """
    G = hf.shape[0]
    u = (q - lo) / (hi - lo) * (G - 1)
    u = u.clamp(0.0, G - 1 - 1e-4)
    i0f = u.floor()
    f = smootherstep(u - i0f.detach())
    i0 = i0f.detach().long()
    i1 = (i0 + 1).clamp(max=G - 1)
    fx, fy = f[..., 0], f[..., 1]
    h00 = hf[i0[..., 0], i0[..., 1]]
    h10 = hf[i1[..., 0], i0[..., 1]]
    h01 = hf[i0[..., 0], i1[..., 1]]
    h11 = hf[i1[..., 0], i1[..., 1]]
    return (h00 * (1 - fx) * (1 - fy) + h10 * fx * (1 - fy)
            + h01 * (1 - fx) * fy + h11 * fx * fy)


# ----------------------------------------------------------------------- #
# lattice and windows (GEMv2.build_static / _n_windows, generalised to D dims)
# ----------------------------------------------------------------------- #
def lattice_geometry(patch_size: float, pad_slots: int) -> Tuple[float, int, int]:
    """``(stride, jmin, n_slots)`` of the PoU lattice over the unit box [0, 1]^D, with
    ``stride = patch_size / 2`` (as in GEMv2.build_static).

    Slots jmin .. jmax per dimension, jmin = -1 - pad_slots, jmax = floor(1 / stride) + pad_slots: the lattice
    extends ``pad_slots`` patches beyond the box so noisy particles keep flow gradients.
    """
    s = float(patch_size) / 2.0
    jmin = -1 - int(pad_slots)
    jmax = int(math.floor(1.0 / s)) + int(pad_slots)
    return s, jmin, jmax - jmin + 1


def lattice_coverage(n_slots: int, dim: int) -> torch.Tensor:
    """``[n_slots ** dim]`` f32: exact per-dimension spatial overlap multiplicity of every lattice slot, the mean
    over the slot's support of the number of covering slots (2 in the interior, 1.5 at the lattice ends), multiplied
    over the dimensions; flat cell id = row-major over the dims (numpy fp64 arithmetic, cast to f32 at the end)."""
    idx = np.arange(int(n_slots))
    cov1 = 0.5 * ((1.0 + (idx > 0)) + (1.0 + (idx < n_slots - 1)))
    cov = cov1
    for _ in range(int(dim) - 1):
        cov = cov[..., None] * cov1
    return torch.from_numpy(cov.reshape(-1).astype(np.float32))


def n_windows(Tw: int, win_h: int, win_stride: int) -> int:
    """Number of temporal windows instantiated over ``Tw`` frames (as GEMv2._n_windows)."""
    return 0 if Tw < win_h else (Tw - win_h) // win_stride + 1


# ----------------------------------------------------------------------- #
# FactorGraphEnergy input layout, shared with models/heads.py
# ----------------------------------------------------------------------- #
SET_EXTRA_COLS = 2     # every set element gets [membership weight w, temporal phase tph] appended by the method
SUPPORTED_KIND_OF: Dict[str, str] = {"flow": "set", "unit": "set", "pair": "vector", "global": "vector"}
# FactorGraphEnergy realises each relation NAME with one KIND: flow and unit are
# pooled over smooth-membership elements, pair and global are fixed-feature vectors. Other combinations, kind "graph",
# form "residual" and folds_into raise NotImplementedError.


def global_pool_dim(dim: int) -> int:
    """Width of the trajectory summary the method prepends to the global features: mean and std of the active
    positions over the window (2 D) plus the fill ratio (1)."""
    return 2 * int(dim) + 1


def relation_io_dims(spec: FactorGraphSpec, tau_emb: int) -> Dict[str, Dict[str, Any]]:
    """Input widths of every relation module, keyed by ``RelationSpec.module_attr`` (flow_enc / mod_enc / pair_head /
    glob_head), in RELATIONS order. This is the contract between ``FactorGraphEnergy`` (which builds the tensors) and
    ``models.heads.build_relation_modules`` (which sizes the layers):

    set relations (flow, unit)   element = [local coordinates (D) | featurizer base features (F) | w | tph]
                                 -> ``elem_in`` = spec elem_dim = D + F + SET_EXTRA_COLS, ``base_dim`` = F
                                 conditioning = [log1p(mass) | featurizer cond (cond_dim) | tau_e (tau_emb)]
                                 -> ``cond_in`` = 1 + cond_dim + tau_emb
    pair (vector)                input = [featurizer pair features (cond_dim) | tau_e]           -> ``in``
    global (vector)              input = [trajectory summary (global_pool_dim(D)) | featurizer global features
                                          (cond_dim) | tau_e]                                     -> ``in``
    """
    dim = int(spec.dim)
    te = int(tau_emb)
    if te <= 0 or te % 2:
        raise ValueError("tau_emb must be a positive even number, got %r" % (tau_emb,))
    out: Dict[str, Dict[str, Any]] = {}
    for name in RELATIONS:
        try:
            r = spec.relation(name)
        except KeyError:
            continue
        want = SUPPORTED_KIND_OF[name]
        if r.kind != want:
            raise NotImplementedError("FactorGraphEnergy realises relation %r as kind %r only (got %r); other "
                                      "combinations are not supported" % (name, want, r.kind))
        if want == "set":
            if r.elem_dim is None:
                raise ValueError("relation %r (kind set) needs elem_dim = D + F + %d" % (name, SET_EXTRA_COLS))
            base = int(r.elem_dim) - dim - SET_EXTRA_COLS
            if base < 0:
                raise ValueError("relation %r: elem_dim %d < D + %d (D=%d): the local coordinates and [w, tph] alone "
                                 "need %d columns" % (name, r.elem_dim, SET_EXTRA_COLS, dim, dim + SET_EXTRA_COLS))
            out[r.module_attr] = {"kind": "set", "elem_in": int(r.elem_dim), "base_dim": base,
                                  "cond_in": 1 + int(r.cond_dim) + te, "cond_dim": int(r.cond_dim)}
        else:
            extra = global_pool_dim(dim) if name == "global" else 0
            out[r.module_attr] = {"kind": "vector", "in": extra + int(r.cond_dim) + te, "cond_dim": int(r.cond_dim),
                                  "pool_dim": extra}
    return out
