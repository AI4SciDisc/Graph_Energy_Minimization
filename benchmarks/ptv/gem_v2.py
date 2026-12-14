"""GEM v2 — the bipartite slice factor-graph energy (docs/method.md §1–2).

The composition unit is the SLICE, not the particle pair. Four factor types,
each with one shared encoder (the sharing is what makes factors reusable
subroutines), wired to variables by deterministic, differentiable GEOMETRIC
MEMBERSHIP — no neighbor search anywhere:

    E_flow  fixed space-time lattice (spatial stride = patch/2, temporal
            windows H = win_h, stride win_h/2). Assignment is a P2G-style
            coordinate-lookup stencil with PARTITION-OF-UNITY per-dimension
            weights: quintic smootherstep ramps (the C^2 smooth analogue of
            trilinear hats; exact PoU, w -> 0 with zero slope at patch edges,
            twice differentiable as DSM-through-grad-E requires). Only
            OCCUPIED (patch, window) instances are evaluated.
    E_mod   one slice per (design unit, temporal window): oriented smootherstep
            window in the unit's LOCAL frame; membership w(x_i, gamma_k) is
            smooth in both arguments, so design gradients also flow through
            membership (and through the local-terrain conditioning).
    E_pair  all masked design pairs; relative geometry features, symmetrized.
    E_glob  one per scene: pooled trajectory stats + budget usage.

Calibration (docs/method.md §2):
    E = sum_p E_flow_p / c_p              c_p = EXACT per-instance overlap
                                          multiplicity (product of per-dim
                                          mean coverage counts x temporal
                                          window coverage; constant in the
                                          lattice interior, smaller at edges)
      + sum_{k,m} E_mod_{k,m} / c_m       plain sum over UNITS (never 1/K);
                                          c_m = the same temporal window
                                          coverage as E_flow (interior 2,
                                          first/last 1.5, single window 1),
                                          so the per-coordinate module score
                                          is independent of how many windows
                                          overlap a frame (training sees
                                          M=1, inference M>>1)
      + 1/(K-1) sum_{j<k} E_pair_{jk}     degree-normalized (mean-inside)
      + E_glob                            once
    NEVER divided by the global factor count. Per-instance energies use
    PoU-weighted MEAN pooling (mean/attention only, never max/sum), so the
    intensive readout E / n_active is scale-stable and the extensive E grows
    with the number of active factors.

Every per-instance energy is norm-form E_f = ||v_f||^2 (nonnegative, zero
floor, cross-type comparable), final layers zero-initialized, SiLU
activations. A smootherstep mass gate g(M) multiplies each set-slice energy so
E is continuous when instances become (un)occupied as particles cross patch
boundaries.

Default slice geometry and numerics (GEMv2Config): patch_size=0.25 (~2 wall
lengths), mod_radius=0.10, mod_plateau=0.5, mod_z_offset=0.05,
mod_z_half=0.12, gate_mass=2.0, vel_scale=0.02, pad_slots=2 (the lattice
extends beyond the unit box so noisy particles keep flow gradients),
pairs see geometry only (no flow-tube summary yet).

fp32 throughout; chunked factor evaluation wrapped in
``torch.utils.checkpoint(use_reentrant=False)`` (verified on torch 2.6 to
support the double-backprop DSM loss, including closure-captured tensors).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from benchmarks.ptv.design_space import (
    BUDGET_FULL,
    K_MAX as AXIS_K_MAX,
    LEN_RANGE,
    X_RANGE,
    Y_RANGE,
    world,
)
from models.encoders import ENCODERS, _FLOW_SEG_SLICE, _build_encoder, _mlp


# ----------------------------------------------------------------------- #
# smooth primitives
# ----------------------------------------------------------------------- #
def _smootherstep(t: torch.Tensor) -> torch.Tensor:
    """Quintic smootherstep on [0,1]: C^2, S(0)=0, S(1)=1, S(t)+S(1-t)=1."""
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def _pou_1d(xi: torch.Tensor) -> torch.Tensor:
    """Partition-of-unity ramp for a patch covering xi in [0, 2] stride units.

    phi(xi) = S(xi) on [0,1], S(2-xi) on [1,2], 0 outside; adjacent patches
    (offset 1 stride) sum to exactly 1. C^2 everywhere (S' = S'' = 0 at the
    knots).
    """
    return _smootherstep(torch.clamp(1.0 - (xi - 1.0).abs(), 0.0, 1.0))


def _window_1d(xi: torch.Tensor, plateau: float) -> torch.Tensor:
    """Oriented module window profile: 1 on |xi|<=plateau, C^2 falloff to 0
    at |xi|=1."""
    a = (xi.abs() - plateau) / max(1.0 - plateau, 1e-6)
    return 1.0 - _smootherstep(torch.clamp(a, 0.0, 1.0))


def _window_coverage(M: int, device, dtype) -> torch.Tensor:
    """Exact temporal overlap multiplicity of each half-overlapping window.

    With stride = win_h/2 every frame lies in 2 windows except the first and
    last half-windows (1 each), so the per-window mean coverage is 1.5 at the
    ends, 2 in the interior, and exactly 1 when a single window is
    instantiated (the training regime). Shared by E_flow and E_mod so their
    per-coordinate score scales are calibrated identically.
    """
    m = torch.arange(M, device=device, dtype=dtype)
    return 0.5 * ((1.0 + (m > 0).to(dtype)) + (1.0 + (m < M - 1).to(dtype)))


def _gate(mass: torch.Tensor, gate_mass: float) -> torch.Tensor:
    """Smooth occupancy gate: 0 at zero mass, saturates at ~gate_mass."""
    return _smootherstep(torch.clamp(mass / gate_mass, 0.0, 1.0))


def _tau_embedding(tau: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of a scalar tau in [0,1] -> [dim]."""
    half = dim // 2
    freqs = torch.exp(
        torch.linspace(0.0, math.log(1000.0), half,
                       device=tau.device, dtype=torch.float32))
    ang = tau.reshape(1).to(torch.float32) * freqs * math.pi
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=0)


def _from_unit_t(u: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return (u + 1.0) * 0.5 * (hi - lo) + lo


def _smooth_relu(x: torch.Tensor, eps: float = 1e-2) -> torch.Tensor:
    """Smooth max(x, 0): 0.5*(x + sqrt(x^2 + eps^2)). C^inf."""
    return 0.5 * (x + torch.sqrt(x * x + eps * eps))


def _bilinear(hf: torch.Tensor, lo: float, hi: float,
              q: torch.Tensor) -> torch.Tensor:
    """Smoothstep-blended heightfield sample. hf [G,G] over [lo,hi]^2;
    q [...,2] -> [...].

    Bilinear weights with the cell fractions passed through the quintic
    smootherstep, i.e. C^2 in q: plain bilinear has a piecewise-CONSTANT
    first derivative and therefore jump discontinuities in ``grad_gamma E``
    on every grid line, which the DSM-through-``grad E`` contract and the
    PEM design descent both forbid (membership must be smooth in both arguments).
    S'(0) = S'(1) = S''(0) = S''(1) = 0 makes the derivative vanish at the
    knots, so the interpolant matches exactly at grid nodes and joins C^2
    across cells. Clamped flat outside the extent.
    """
    G = hf.shape[0]
    u = (q - lo) / (hi - lo) * (G - 1)
    u = u.clamp(0.0, G - 1 - 1e-4)
    i0f = u.floor()
    f = _smootherstep(u - i0f.detach())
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
# config
# ----------------------------------------------------------------------- #
# engine material code -> role: 0 water(liquid), 1 goop(snow role),
# 2 sand(rock role)
_CODE_ROLES = ({"water", "liquid"}, {"snow", "goop", "jelly"},
               {"rock", "sand"})
N_MATERIALS = 3
MAT_FEAT_DIM = N_MATERIALS + 2           # one-hot + (visc, rho)
RHEO_DIM = 2 * N_MATERIALS
ELEM_DIM = 3 + 3 + 1 + 1 + 1 + MAT_FEAT_DIM   # xloc, v, speed, w, tphase, mat
FLOW_TER_DIM = 11                        # 9 relative heights + 2 slopes
MOD_TER_DIM = 10                         # 9 relative heights + center height
PAIR_GEOM_DIM = 12
GLOB_FEAT_DIM = 12 + 3 + RHEO_DIM        # pooled stats(12) + scalars(3) + rheo


@dataclass
class GEMv2Config:
    """Frozen-API config for the v2 slice factor graph.

    ``patch_stride`` must equal ``patch_size/2`` and ``win_stride`` must equal
    ``win_h/2`` — the PoU stencil and the 2-slot temporal assignment assume
    half-overlap. ``k_max`` defaults to the axis's design-space K_MAX.
    """

    axis: str = "parts"
    encoder: str = "deepsets"
    # ---- slice geometry ----
    patch_size: float = 0.25
    patch_stride: Optional[float] = None      # default patch_size / 2
    win_h: int = 32
    win_stride: int = 16
    mod_radius: float = 0.10
    mod_plateau: float = 0.5
    mod_z_offset: float = 0.05
    mod_z_half: float = 0.12
    pad_slots: int = 2
    # ---- capacity ----
    vec_dim: int = 8
    hidden: int = 128
    elem_layers: int = 2
    # graph slice encoders only: fixed out-degree of the intra-slice
    # k-NN (see GraphSliceEncoder). Ignored by deepsets.
    slice_knn: int = 4
    # --- frozen scene conditioning (optional) -----------------------------
    # A pooled embedding of the scene's INITIAL state, produced by one of the
    # surrogate backbones held frozen (benchmarks/ptv/backbones/scene_embed.py).
    # It is design-independent and computed from
    # a state we never differentiate, so it is a genuine constant w.r.t. the
    # DSM double backward and stays outside create_graph entirely -- which is
    # what makes this route cheap where an element-feature route would not be.
    # scene_dim = 0 disables it and gives the paper's model exactly.
    scene_dim: int = 0
    scene_encoder: str = ""              # which backbone produced the vector
    scene_stats: Optional[Tuple[Tuple[float, ...], Tuple[float, ...]]] = None
    tau_emb: int = 32
    k_max: Optional[int] = None
    # ---- numerics ----
    gate_mass: float = 2.0
    vel_scale: float = 0.02
    eps_mass: float = 1e-6
    chunk_frames: int = 8
    checkpoint: bool = True
    terrain_hf_res: int = 192
    terrain_hf_lo: float = -0.25
    terrain_hf_hi: float = 1.25

    def __post_init__(self) -> None:
        self.axis = self.axis.lower()
        if self.axis not in AXIS_K_MAX:
            raise ValueError(f"unknown axis {self.axis!r}")
        self.encoder = self.encoder.lower()
        if self.encoder not in ENCODERS:
            raise ValueError(f"unknown encoder {self.encoder!r}; "
                             f"choose one of {sorted(ENCODERS)}")
        if self.patch_stride is None:
            self.patch_stride = self.patch_size / 2.0
        if abs(self.patch_stride - self.patch_size / 2.0) > 1e-9:
            raise ValueError("patch_stride must be patch_size/2 (PoU stencil)")
        if self.win_h != 2 * self.win_stride:
            raise ValueError("win_h must be 2*win_stride (2-slot windows)")
        if self.k_max is None:
            self.k_max = AXIS_K_MAX[self.axis]
        if self.tau_emb % 2:
            raise ValueError("tau_emb must be even")
        if not (0.0 < self.mod_plateau < 1.0):
            raise ValueError("mod_plateau must be in (0,1)")


# ----------------------------------------------------------------------- #
# static context
# ----------------------------------------------------------------------- #
@dataclass
class StaticCtx:
    """Scene-level precomputation (build_static): terrain patch features on
    the fixed spatial lattice, material/rheology conditioning, heightfield
    for differentiable module-window queries. No per-step particle loops."""

    axis: str
    n_particles: int
    horizon: int
    k_max: int
    mat_feats: torch.Tensor       # [N, MAT_FEAT_DIM] f32
    rheo_vec: torch.Tensor        # [RHEO_DIM] f32
    active: torch.Tensor          # [T] long (active-particle count per frame)
    hf: torch.Tensor              # [G, G] f32 heightfield over hf extent
    hf_lo: float
    hf_hi: float
    stride: float                 # spatial lattice stride (= patch_size/2)
    jmin: int                     # smallest lattice slot index (per dim)
    n_slots: int                  # slots per dim; n_cells = n_slots**3
    cell_terrain: torch.Tensor    # [n_cells, FLOW_TER_DIM] f32
    cell_coverage: torch.Tensor   # [n_cells] f32 spatial overlap multiplicity
    # [scene_dim] f32, already whitened with TRAINING-table statistics;
    # None when scene_dim = 0
    scene_vec: Optional[torch.Tensor] = None

    @property
    def n_cells(self) -> int:
        return self.n_slots ** 3

    def to(self, device) -> "StaticCtx":
        return StaticCtx(
            axis=self.axis, n_particles=self.n_particles,
            horizon=self.horizon, k_max=self.k_max,
            mat_feats=self.mat_feats.to(device),
            rheo_vec=self.rheo_vec.to(device),
            active=self.active.to(device),
            hf=self.hf.to(device), hf_lo=self.hf_lo, hf_hi=self.hf_hi,
            stride=self.stride, jmin=self.jmin, n_slots=self.n_slots,
            cell_terrain=self.cell_terrain.to(device),
            cell_coverage=self.cell_coverage.to(device),
            scene_vec=(None if self.scene_vec is None
                       else self.scene_vec.to(device)))


# ----------------------------------------------------------------------- #
# the slice encoders (DeepSets / graph), ENCODERS, register_encoder, _build_encoder: models/encoders.py
# ----------------------------------------------------------------------- #


# ----------------------------------------------------------------------- #
# the model
# ----------------------------------------------------------------------- #
class GEMv2(nn.Module):
    """Bipartite slice factor-graph energy over z = (X, gamma).

    ``energy`` returns the EXTENSIVE, calibrated scalar E plus
    the active factor count for the intensive readout E / n_active.
    Velocities are finite-differenced inside (X stores positions only).
    """

    def __init__(self, cfg: GEMv2Config):
        super().__init__()
        self.cfg = cfg
        h, te = cfg.hidden, cfg.tau_emb
        self.len_lo, self.len_hi = LEN_RANGE[cfg.axis]
        # one shared encoder per factor TYPE (reusable subroutines)
        sd = int(cfg.scene_dim)
        # The scene vector conditions the relations that already see scene
        # CONTENT -- flow, unit and global. E_pair is deliberately geometry
        # only (see the module docstring), so it is left alone: giving it a
        # scene vector would change what the pair relation represents, not
        # just how it is conditioned.
        self.flow_enc = _build_encoder(
            cfg, ELEM_DIM, 1 + FLOW_TER_DIM + te + RHEO_DIM + sd)
        self.mod_enc = _build_encoder(
            cfg, ELEM_DIM, 1 + 5 + MOD_TER_DIM + te + RHEO_DIM + sd)
        self.pair_head = _mlp([PAIR_GEOM_DIM + te, h, h, cfg.vec_dim],
                              zero_last=True)
        self.glob_head = _mlp([GLOB_FEAT_DIM + te + sd, h, h, cfg.vec_dim],
                              zero_last=True)

    # ------------------------------------------------------------------ #
    # static precomputation
    # ------------------------------------------------------------------ #
    def build_static(self, scene: dict) -> StaticCtx:
        """Precompute scene-level conditioning from a scene dict:

        ``{"axis": str, "material": np[N] int8, "rheology": dict|None,
           "k_max": int, "horizon": int, "active": np[T] int32}``

        ``k_max`` is the AXIS design-space cap (``DesignSpace(axis).k_max``),
        NOT the instance's active row count: it is the denominator of
        E_glob's ``K / k_max`` conditioning feature, so train and inference
        must pass the same convention or that feature collapses to a
        constant 1.0 at test time.
        """
        cfg = self.cfg
        # Optional frozen scene embedding, supplied by the caller already
        # whitened with the TRAINING-table statistics. Whitening on the
        # caller's side is deliberate: the statistics are persisted in the
        # checkpoint (cfg.scene_stats), so train and test scenes get the
        # identical transform.
        sv = scene.get("scene_vec")
        if sv is not None:
            sv = torch.as_tensor(np.asarray(sv, dtype=np.float32)).reshape(-1)
            if int(sv.numel()) != int(self.cfg.scene_dim):
                raise ValueError(
                    f"scene_vec has {int(sv.numel())} dims but cfg.scene_dim "
                    f"is {self.cfg.scene_dim}")
        elif int(self.cfg.scene_dim) > 0:
            raise ValueError("cfg.scene_dim > 0 but the scene dict carries no "
                             "'scene_vec'")
        axis = str(scene["axis"]).lower()
        if axis != cfg.axis:
            raise ValueError(f"scene axis {axis!r} != config axis {cfg.axis!r}")
        k_max = int(scene["k_max"])
        if k_max > cfg.k_max:
            raise ValueError(f"scene k_max {k_max} > config k_max {cfg.k_max}")
        material = np.asarray(scene["material"]).astype(np.int64).reshape(-1)
        if material.size and not ((material >= 0) & (material < N_MATERIALS)).all():
            raise ValueError("material codes must be in {0,1,2}")
        N = int(material.shape[0])
        horizon = int(scene["horizon"])
        active = np.asarray(scene["active"]).astype(np.int64).reshape(-1)
        if active.shape[0] != horizon:
            raise ValueError(f"active length {active.shape[0]} != horizon {horizon}")

        # rheology table indexed by ENGINE CODE (0 water, 1 goop/snow,
        # 2 sand/rock); role names or codes accepted as keys.
        table = np.zeros((N_MATERIALS, 2), np.float32)
        rhe = scene.get("rheology") or {}
        for key, val in rhe.items():
            code = None
            if isinstance(key, (int, np.integer)):
                code = int(key) if 0 <= int(key) < N_MATERIALS else None
            else:
                kl = str(key).lower()
                for c, names in enumerate(_CODE_ROLES):
                    if kl in names:
                        code = c
                        break
            if code is not None:
                table[code] = np.asarray(val, np.float32)[:2]
        mat_feats = np.zeros((N, MAT_FEAT_DIM), np.float32)
        if N:
            mat_feats[np.arange(N), material] = 1.0
            mat_feats[:, N_MATERIALS:] = table[material]
        rheo_vec = table.reshape(-1)

        # terrain: heightfield grid (differentiable module queries) +
        # per-lattice-cell patch features (flow conditioning)
        h_fn = world().make_terrain()
        G = int(cfg.terrain_hf_res)
        lo, hi = float(cfg.terrain_hf_lo), float(cfg.terrain_hf_hi)
        ax = np.linspace(lo, hi, G)
        gx, gy = np.meshgrid(ax, ax, indexing="ij")
        hf = h_fn(gx, gy).astype(np.float32)

        s = float(cfg.patch_stride)
        jmin = -1 - int(cfg.pad_slots)
        jmax = int(math.floor(1.0 / s)) + int(cfg.pad_slots)
        n_slots = jmax - jmin + 1
        centers = (np.arange(jmin, jmax + 1) + 1.0) * s          # [n_slots]
        offs = np.array([-0.75, 0.0, 0.75]) * s
        # 3x3 (x, y) height samples per (jx, jy) column
        cx = centers[:, None, None, None] + offs[None, None, :, None]
        cy = centers[None, :, None, None] + offs[None, None, None, :]
        h9 = h_fn(np.broadcast_to(cx, (n_slots, n_slots, 3, 3)).astype(np.float64),
                  np.broadcast_to(cy, (n_slots, n_slots, 3, 3)).astype(np.float64))
        slope_x = (h9[:, :, 2, :].mean(-1) - h9[:, :, 0, :].mean(-1)) / (1.5 * s)
        slope_y = (h9[:, :, :, 2].mean(-1) - h9[:, :, :, 0].mean(-1)) / (1.5 * s)
        h9 = h9.reshape(n_slots, n_slots, 9)
        zc = centers                                              # z centers
        rel = (h9[:, :, None, :] - zc[None, None, :, None]) / s   # [nx,ny,nz,9]
        rel = np.clip(rel, -4.0, 4.0)
        slopes = np.clip(np.stack([slope_x, slope_y], -1), -4.0, 4.0)
        slopes = np.broadcast_to(slopes[:, :, None, :],
                                 (n_slots, n_slots, n_slots, 2))
        cell_terrain = np.concatenate([rel, slopes], -1).reshape(
            -1, FLOW_TER_DIM).astype(np.float32)

        # exact per-dim spatial overlap multiplicity of each lattice slot:
        # mean over the slot's support of the number of covering slots
        # (2 in the interior, 1.5 at lattice ends).
        idx = np.arange(n_slots)
        cov1 = 0.5 * ((1.0 + (idx > 0)) + (1.0 + (idx < n_slots - 1)))
        cell_cov = (cov1[:, None, None] * cov1[None, :, None]
                    * cov1[None, None, :]).reshape(-1).astype(np.float32)

        return StaticCtx(
            axis=axis, n_particles=N, horizon=horizon, k_max=k_max,
            mat_feats=torch.from_numpy(mat_feats),
            rheo_vec=torch.from_numpy(rheo_vec.astype(np.float32)),
            active=torch.from_numpy(active),
            hf=torch.from_numpy(hf), hf_lo=lo, hf_hi=hi,
            stride=s, jmin=jmin, n_slots=n_slots,
            cell_terrain=torch.from_numpy(cell_terrain),
            cell_coverage=torch.from_numpy(cell_cov),
            scene_vec=sv)

    # ------------------------------------------------------------------ #
    # public energies
    # ------------------------------------------------------------------ #
    def energy(self, static: StaticCtx, X: torch.Tensor, t0: int,
               gamma_z: torch.Tensor, gmask: torch.Tensor,
               tau: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Extensive E over frames [t0, t0+Tw) plus the active factor count."""
        terms = self.energy_terms(static, X, t0, gamma_z, gmask, tau)
        E = sum(e for e, _ in terms.values())
        n = int(sum(n for _, n in terms.values()))
        return E, n

    def energy_subsampled(self, static: StaticCtx, X: torch.Tensor, t0: int,
                          gamma_z: torch.Tensor, gmask: torch.Tensor,
                          tau: torch.Tensor, particle_idx: torch.Tensor
                          ) -> Tuple[torch.Tensor, int]:
        """Only the FLOW factors touching ``particle_idx``; every design-side
        factor (module windows of every unit, pairs, global) is evaluated in
        full. Each retained factor is evaluated with ALL its members, so

          * grad w.r.t. X[:, particle_idx, :] EQUALS the full computation's
            gradient at those coordinates (factor locality; membership
            weights vanish with zero slope at slice boundaries), and
          * grad w.r.t. ``gamma_z`` EQUALS the full computation's design
            gradient (the subsampled training loss relies on both).
        """
        terms = self.energy_terms(static, X, t0, gamma_z, gmask, tau,
                                  particle_idx=particle_idx)
        E = sum(e for e, _ in terms.values())
        n = int(sum(n for _, n in terms.values()))
        return E, n

    def energy_terms(self, static: StaticCtx, X: torch.Tensor, t0: int,
                     gamma_z: torch.Tensor, gmask: torch.Tensor,
                     tau: torch.Tensor,
                     particle_idx: Optional[torch.Tensor] = None
                     ) -> Dict[str, Tuple[torch.Tensor, int]]:
        """Per-factor-type (energy, active count) — the diagnostic view."""
        cfg = self.cfg
        if X.dim() != 3 or X.shape[-1] != 3:
            raise ValueError(f"X must be [Tw, N, 3], got {tuple(X.shape)}")
        if X.dtype != torch.float32:
            raise ValueError("GEMv2 is fp32-only")
        Tw, N, _ = X.shape
        if N != static.n_particles:
            raise ValueError(f"X has N={N}, static has {static.n_particles}")
        t0 = int(t0)
        if not (0 <= t0 and t0 + Tw <= static.horizon):
            raise ValueError(f"frames [{t0},{t0 + Tw}) outside horizon "
                             f"{static.horizon}")
        gmask = gmask.bool().reshape(-1)
        if gamma_z.dim() != 2 or gamma_z.shape[1] != 5 \
                or gamma_z.shape[0] != int(gmask.numel()):
            raise ValueError(f"gamma_z shape {tuple(gamma_z.shape)} vs "
                             f"gmask {int(gmask.numel())}")
        dev = X.device
        tau_t = torch.as_tensor(tau, dtype=torch.float32, device=dev)
        tau_e = _tau_embedding(tau_t, cfg.tau_emb)

        # frame-active mask + finite-difference velocity (positions only)
        act = static.active[t0:t0 + Tw].to(dev)                  # [Tw]
        ar = torch.arange(N, device=dev)
        act_mask = (ar[None, :] < act[:, None]).to(X.dtype)      # [Tw, N]
        V = torch.cat([torch.zeros_like(X[:1]), X[1:] - X[:-1]], 0)
        vmask = torch.cat([torch.zeros_like(act_mask[:1]), act_mask[:-1]], 0)
        V = V * vmask[..., None]

        # padded design rows are never read: index the masked rows FIRST
        rows = gamma_z[gmask]                                    # [K, 5]
        K = int(rows.shape[0])

        sub_mask = None
        if particle_idx is not None:
            sub_mask = torch.zeros(N, dtype=torch.bool, device=dev)
            sub_mask[particle_idx.reshape(-1).long()] = True

        out: Dict[str, Tuple[torch.Tensor, int]] = {}
        out["flow"] = self._flow_energy(static, X, V, act_mask, tau_e,
                                        sub_mask)
        out["mod"] = self._mod_energy(static, X, V, act_mask, rows, tau_e,
                                      sub_mask)
        out["pair"] = self._pair_energy(static, rows, tau_e)
        out["glob"] = self._glob_energy(static, X, V, act_mask, rows, tau_e)
        return out

    # ------------------------------------------------------------------ #
    # E_flow — fixed space-time lattice, PoU stencil
    # ------------------------------------------------------------------ #
    def _n_windows(self, Tw: int) -> int:
        cfg = self.cfg
        return 0 if Tw < cfg.win_h else (Tw - cfg.win_h) // cfg.win_stride + 1

    def _flow_scan(self, static: StaticCtx, Xc: torch.Tensor,
                   Vc: torch.Tensor, actc: torch.Tensor, c0: int, M: int,
                   compact_map: Optional[torch.Tensor],
                   n_out: int, embed: bool
                   ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """One frame-chunk pass of the P2G-style stencil.

        Xc/Vc [Tc, N, 3]; actc [Tc, N] {0,1}; frames are c0..c0+Tc-1 relative
        to the evaluated slice. Scatters PoU-weighted element embeddings (and
        masses) into ``n_out`` instance slots via ``compact_map`` (dense
        [M*n_cells] -> slot id, -1 = skip; None = identity/dense). With
        ``embed=False`` only masses are accumulated (occupancy prepass).
        """
        cfg = self.cfg
        Tc, N, _ = Xc.shape
        dev = Xc.device
        s = static.stride
        jmin, jmax = static.jmin, static.jmin + static.n_slots - 1
        n_slots, n_cells = static.n_slots, static.n_cells
        ws = cfg.win_stride

        u = Xc / s                                               # [Tc,N,3]
        b = u.detach().floor().clamp(min=jmin + 1, max=jmax)      # no grad
        vfeat = Vc / cfg.vel_scale
        speed = torch.linalg.norm(vfeat, dim=-1, keepdim=True)
        matf = static.mat_feats.to(dev)                          # [N, 5]
        frames = torch.arange(Tc, device=dev) + c0               # [Tc]

        mass = Xc.new_zeros(n_out)
        pooled = Xc.new_zeros((n_out, cfg.hidden)) if embed else None

        for ox in (0, 1):
            for oy in (0, 1):
                for oz in (0, 1):
                    off = torch.tensor([ox, oy, oz], device=dev,
                                       dtype=b.dtype)
                    j = b - 1 + off                              # [Tc,N,3]
                    xi = u - j
                    w = (_pou_1d(xi[..., 0]) * _pou_1d(xi[..., 1])
                         * _pou_1d(xi[..., 2])) * actc           # [Tc,N]
                    xloc = xi - 1.0                              # [-1,1]^3
                    i = (j - jmin).long()
                    cell = (i[..., 0] * n_slots + i[..., 1]) * n_slots \
                        + i[..., 2]                              # [Tc,N]
                    for q in (0, 1):
                        m = torch.div(frames, ws, rounding_mode="floor") - q
                        valid_t = (m >= 0) & (m < M)             # [Tc]
                        tph = ((frames - ws * m).to(Xc.dtype)
                               / float(cfg.win_h))               # [Tc]
                        inst = m.clamp(min=0, max=M - 1)[:, None] * n_cells \
                            + cell
                        if compact_map is not None:
                            slot = compact_map[inst]
                        else:
                            slot = inst
                        keep = (valid_t[:, None] & (w > 0) & (slot >= 0))
                        idx = keep.reshape(-1).nonzero(as_tuple=False)[:, 0]
                        if idx.numel() == 0:
                            continue
                        slot_k = slot.reshape(-1)[idx]
                        w_k = w.reshape(-1)[idx]
                        mass = mass.index_add(0, slot_k, w_k)
                        if not embed:
                            continue
                        ti = torch.div(idx, N, rounding_mode="floor")
                        pi = idx - ti * N
                        feats = torch.cat([
                            xloc.reshape(-1, 3)[idx],
                            vfeat.reshape(-1, 3)[idx],
                            speed.reshape(-1, 1)[idx],
                            w_k[:, None],
                            tph[ti][:, None],
                            matf[pi],
                        ], dim=-1)
                        # Keep every edge inside ONE slice. A flow slice is a
                        # space-TIME patch, so its element set is all (frame,
                        # particle) pairs in it and `slot_k` alone is the
                        # correct group: splitting by frame as well left ~1.3
                        # elements per group and 0.03 edges per element, i.e.
                        # message passing over isolated nodes.
                        seg_f = (slot_k if _FLOW_SEG_SLICE
                                 else slot_k * Tc + ti)
                        e = self.flow_enc.embed(feats, seg_f)   # [nk, h]
                        pooled = pooled.index_add(0, slot_k, w_k[:, None] * e)
                        # free the large per-variant transients eagerly —
                        # 16 variants/chunk otherwise drive the CPU caching
                        # allocator's high-water far above the live set
                        del feats, e, idx, slot_k, w_k, ti, pi
                    del w, xloc, cell
        return mass, pooled

    def _flow_energy(self, static: StaticCtx, X: torch.Tensor,
                     V: torch.Tensor, act_mask: torch.Tensor,
                     tau_e: torch.Tensor,
                     sub_mask: Optional[torch.Tensor]
                     ) -> Tuple[torch.Tensor, int]:
        cfg = self.cfg
        Tw, N, _ = X.shape
        dev = X.device
        zero = X.new_zeros(())
        M = self._n_windows(Tw)
        if M == 0 or N == 0:
            return zero, 0
        n_cells = static.n_cells

        # occupancy prepass (no grad): dense masses over (window, cell).
        # For the subsampled energy the scan is restricted to the sampled
        # particles — an instance is TOUCHED iff a sampled particle carries
        # nonzero membership weight in it (touched => occupied).
        with torch.no_grad():
            actp = act_mask if sub_mask is None else \
                act_mask * sub_mask.to(X.dtype)[None, :]
            dense = X.new_zeros(M * n_cells)
            for c0 in range(0, Tw, cfg.chunk_frames):
                c1 = min(c0 + cfg.chunk_frames, Tw)
                dm, _ = self._flow_scan(static, X[c0:c1], V[c0:c1],
                                        actp[c0:c1], c0, M, None,
                                        M * n_cells, embed=False)
                dense += dm
            inst_ids = (dense > 0).nonzero(as_tuple=False)[:, 0]
            nI = int(inst_ids.numel())
            if nI == 0:
                return zero, 0
            compact = torch.full((M * n_cells,), -1, dtype=torch.long,
                                 device=dev)
            compact[inst_ids] = torch.arange(nI, device=dev)
            inst_win = torch.div(inst_ids, n_cells, rounding_mode="floor")
            inst_cell = inst_ids - inst_win * n_cells

        use_ckpt = (cfg.checkpoint and torch.is_grad_enabled()
                    and (X.requires_grad or V.requires_grad))
        mass = X.new_zeros(nI)
        pooled = X.new_zeros((nI, cfg.hidden))
        for c0 in range(0, Tw, cfg.chunk_frames):
            c1 = min(c0 + cfg.chunk_frames, Tw)
            # partial binds every non-differentiated input at creation time
            # (checkpoint recomputes AFTER the loop moves on — a closure
            # would late-bind to the last chunk)
            call = partial(self._flow_scan, static, actc=act_mask[c0:c1],
                           c0=c0, M=M, compact_map=compact, n_out=nI,
                           embed=True)
            if use_ckpt:
                dm, dp = checkpoint(call, X[c0:c1], V[c0:c1],
                                    use_reentrant=False)
            else:
                dm, dp = call(X[c0:c1], V[c0:c1])
            mass = mass + dm
            pooled = pooled + dp

        mean = pooled / (mass[:, None] + cfg.eps_mass)
        cond_parts = [
            torch.log1p(mass)[:, None],
            static.cell_terrain.to(dev)[inst_cell],
            tau_e[None, :].expand(nI, -1),
            static.rheo_vec.to(dev)[None, :].expand(nI, -1),
        ]
        if static.scene_vec is not None:
            cond_parts.append(
                static.scene_vec.to(dev)[None, :].expand(nI, -1))
        cond = torch.cat(cond_parts, dim=-1)
        vec = self.flow_enc.head(mean, cond)                     # [nI, vec]
        e_inst = _gate(mass, cfg.gate_mass) * (vec ** 2).sum(-1)

        # exact per-instance overlap multiplicity: spatial (per-dim mean
        # coverage product, precomputed) x temporal window coverage
        cov_t = _window_coverage(M, dev, X.dtype)
        c_p = static.cell_coverage.to(dev)[inst_cell] * cov_t[inst_win]
        return (e_inst / c_p).sum(), nI

    # ------------------------------------------------------------------ #
    # E_mod — oriented smootherstep window in the unit's local frame
    # ------------------------------------------------------------------ #
    def _decode_rows(self, rows: torch.Tensor):
        """[K,5] diffusion-space rows -> world-frame pose, differentiably."""
        cx = _from_unit_t(rows[:, 0], *X_RANGE)
        cy = _from_unit_t(rows[:, 1], *Y_RANGE)
        c, s = rows[:, 2], rows[:, 3]
        norm = torch.sqrt(c * c + s * s + 1e-6)
        c, s = c / norm, s / norm
        hl_raw = _from_unit_t(rows[:, 4], self.len_lo, self.len_hi)
        hl = _smooth_relu(hl_raw, eps=1e-2) + 1e-3               # > 0 always
        return cx, cy, c, s, hl

    def _mod_weights(self, X: torch.Tensor, cx, cy, c, s, hl, zc):
        """Membership weight of every (frame, particle) for one unit; smooth
        in BOTH X and the design row (incl. via the terrain-following zc)."""
        cfg = self.cfg
        dx = X[..., 0] - cx
        dy = X[..., 1] - cy
        ul = c * dx + s * dy
        ut = -s * dx + c * dy
        xi_l = ul / (hl + cfg.mod_radius)
        xi_t = ut / cfg.mod_radius
        xi_z = (X[..., 2] - zc) / cfg.mod_z_half
        w = (_window_1d(xi_l, cfg.mod_plateau)
             * _window_1d(xi_t, cfg.mod_plateau)
             * _window_1d(xi_z, cfg.mod_plateau))
        return w, xi_l, xi_t, xi_z, ul, ut

    def _mod_unit(self, static: StaticCtx, Xk: torch.Tensor, Vk: torch.Tensor,
                  row: torch.Tensor, actk: torch.Tensor = None,
                  matk: torch.Tensor = None, tau_e: torch.Tensor = None,
                  win_mask: torch.Tensor = None, M: int = 0
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Energy of one unit's module slices over its member particles.

        Xk/Vk [Tw, nk, 3]; actk [Tw, nk]; win_mask bool [M] selects which
        temporal windows to instantiate (all for the full energy; the touched
        subset for the subsampled energy). Returns (sum energy, occupied
        window count)."""
        cfg = self.cfg
        dev = Xk.device
        cx, cy, c, s, hl = self._decode_rows(row[None])
        cx, cy, c, s, hl = cx[0], cy[0], c[0], s[0], hl[0]
        h_c = _bilinear(static.hf.to(dev), static.hf_lo, static.hf_hi,
                        torch.stack([cx, cy])[None, :])[0]
        zc = h_c + cfg.mod_z_offset
        w, xi_l, xi_t, xi_z, _, _ = self._mod_weights(Xk, cx, cy, c, s, hl, zc)
        w = w * actk                                             # [Tw, nk]
        vs = Vk / cfg.vel_scale
        vl = c * vs[..., 0] + s * vs[..., 1]
        vt = -s * vs[..., 0] + c * vs[..., 1]
        vz = vs[..., 2]
        speed = torch.sqrt(vl * vl + vt * vt + vz * vz + 1e-12)

        # local terrain conditioning: 3x3 samples in the unit's local frame,
        # heights relative to the unit center — differentiable in gamma_k
        reach = hl + cfg.mod_radius
        oth = torch.tensor([-1.0, 0.0, 1.0], device=dev)
        ol = (oth * reach)[:, None].expand(3, 3).reshape(-1)
        ot = (oth * cfg.mod_radius)[None, :].expand(3, 3).reshape(-1)
        qx = cx + ol * c - ot * s
        qy = cy + ol * s + ot * c
        h9 = _bilinear(static.hf.to(dev), static.hf_lo, static.hf_hi,
                       torch.stack([qx, qy], dim=-1))
        ter = torch.cat([(h9 - h_c) / cfg.mod_z_half,
                         (h_c / 0.5).reshape(1)], 0)             # [10]
        cond_tail = torch.cat(
            [row, ter, tau_e, static.rheo_vec.to(dev)]
            + ([] if static.scene_vec is None
               else [static.scene_vec.to(dev)]), 0)       # [5+10+te+6(+sd)]

        ws, H = cfg.win_stride, cfg.win_h
        tph_col = (torch.arange(H, device=dev, dtype=Xk.dtype)
                   / float(H))[:, None]                          # [H,1]
        # temporal coverage normalization (the coverage calibration): windows
        # half-overlap, so an interior frame belongs to TWO module slices per
        # unit at inference while training only ever instantiates one.
        cov_t = _window_coverage(M, dev, Xk.dtype)
        e_sum = Xk.new_zeros(())
        n_occ = torch.zeros((), dtype=torch.long, device=dev)
        for m in range(M):
            if not bool(win_mask[m]):
                continue
            sl = slice(m * ws, m * ws + H)
            wm = w[sl]                                           # [H, nk]
            mass = wm.sum()
            feats = torch.cat([
                xi_l[sl][..., None], xi_t[sl][..., None],
                xi_z[sl][..., None],
                vl[sl][..., None], vt[sl][..., None], vz[sl][..., None],
                speed[sl][..., None],
                wm[..., None],
                tph_col[:, None, :].expand(H, wm.shape[1], 1),
                matk[None, :, :].expand(H, -1, -1),
            ], dim=-1)                                           # [H,nk,ELEM]
            seg_m = torch.arange(feats.shape[0], device=feats.device
                                 )[:, None].expand(feats.shape[:2])
            e = self.mod_enc.embed(feats, seg_m)
            mean = (wm[..., None] * e).reshape(-1, e.shape[-1]).sum(0) \
                / (mass + cfg.eps_mass)
            cond = torch.cat([torch.log1p(mass).reshape(1), cond_tail])
            vec = self.mod_enc.head(mean[None, :], cond[None, :])[0]
            e_sum = e_sum + (_gate(mass, cfg.gate_mass)
                             * (vec ** 2).sum()) / cov_t[m]
            n_occ = n_occ + (mass > 0).long()
        return e_sum, n_occ

    def _mod_energy(self, static: StaticCtx, X: torch.Tensor, V: torch.Tensor,
                    act_mask: torch.Tensor, rows: torch.Tensor,
                    tau_e: torch.Tensor, sub_mask: Optional[torch.Tensor]
                    ) -> Tuple[torch.Tensor, int]:
        """Module energy. ``sub_mask`` is accepted for signature symmetry but
        deliberately unused: the design-gradient equality contract makes the
        module block a FULL evaluation even under subsampling (see
        ``energy_subsampled``)."""
        cfg = self.cfg
        Tw, N, _ = X.shape
        dev = X.device
        zero = X.new_zeros(())
        K = int(rows.shape[0])
        M = self._n_windows(Tw)
        if K == 0 or M == 0 or N == 0:
            return zero, 0

        total, n_act = zero, 0
        use_ckpt = (cfg.checkpoint and torch.is_grad_enabled()
                    and (X.requires_grad or rows.requires_grad))
        for k in range(K):
            row = rows[k]
            with torch.no_grad():
                cx, cy, c, s, hl = self._decode_rows(row[None])
                cx, cy, c, s, hl = cx[0], cy[0], c[0], s[0], hl[0]
                h_c = _bilinear(static.hf.to(dev), static.hf_lo,
                                static.hf_hi,
                                torch.stack([cx, cy])[None, :])[0]
                w0, *_ = self._mod_weights(X, cx, cy, c, s, hl,
                                           h_c + cfg.mod_z_offset)
                w0 = w0 * act_mask
                members = (w0.amax(dim=0) > 0)                   # [N]
                # Window occupancy is decided by ALL members, never by the
                # subsample: a window occupied only by non-sampled particles
                # still contributes an (exact, generally nonzero) gradient to
                # gamma_k, and the subsampled loss must
                # reproduce the full computation's DESIGN gradient too. Its
                # X-gradient at sampled coordinates is unchanged (those
                # particles carry w = 0 with zero slope inside such a
                # window). Cost is bounded by the unit's member count, which
                # does not scale with N.
                win_mask = torch.zeros(M, dtype=torch.bool, device=dev)
                ws, H = cfg.win_stride, cfg.win_h
                for m in range(M):
                    win_mask[m] = bool(w0[m * ws:m * ws + H].sum() > 0)
                idx_k = members.nonzero(as_tuple=False)[:, 0]
            if idx_k.numel() == 0 or not bool(win_mask.any()):
                continue
            Xk = X.index_select(1, idx_k)
            Vk = V.index_select(1, idx_k)
            actk = act_mask.index_select(1, idx_k)
            matk = static.mat_feats.to(dev).index_select(0, idx_k)
            call = partial(self._mod_unit, static, actk=actk, matk=matk,
                           tau_e=tau_e, win_mask=win_mask, M=M)
            if use_ckpt:
                ek, occ = checkpoint(call, Xk, Vk, row, use_reentrant=False)
            else:
                ek, occ = call(Xk, Vk, row)
            total = total + ek
            n_act += int(occ)
        return total, n_act

    # ------------------------------------------------------------------ #
    # E_pair — all masked pairs, relative geometry, mean-inside
    # ------------------------------------------------------------------ #
    def _pair_energy(self, static: StaticCtx, rows: torch.Tensor,
                     tau_e: torch.Tensor) -> Tuple[torch.Tensor, int]:
        K = int(rows.shape[0])
        if K < 2:
            return rows.new_zeros(()), 0
        dev = rows.device
        cx, cy, c, s, hl = self._decode_rows(rows)
        hn = _bilinear(static.hf.to(dev), static.hf_lo, static.hf_hi,
                       torch.stack([cx, cy], dim=-1))            # [K]
        ln = (hl - self.len_lo) / max(self.len_hi - self.len_lo, 1e-6)
        jj, kk = torch.triu_indices(K, K, offset=1, device=dev)

        def geom(a, b):
            dx, dy = cx[b] - cx[a], cy[b] - cy[a]
            d = torch.sqrt(dx * dx + dy * dy + 1e-12)
            ua = torch.stack([c[a] * dx + s[a] * dy,
                              -s[a] * dx + c[a] * dy], -1) / 0.3
            ub = torch.stack([c[b] * dx + s[b] * dy,
                              -s[b] * dx + c[b] * dy], -1) / 0.3
            cosd = c[a] * c[b] + s[a] * s[b]
            sind = s[a] * c[b] - c[a] * s[b]
            gap = (d - hl[a] - hl[b]) / 0.3
            dh = (hn[b] - hn[a]) / 0.1
            return torch.cat([
                (d / 0.3)[:, None], ua, ub, cosd[:, None], sind[:, None],
                ln[a][:, None], ln[b][:, None], gap[:, None], dh[:, None],
                ((hn[a] + hn[b]) * 0.5 / 0.5)[:, None],
            ], dim=-1)                                           # [P, 12]

        te = tau_e[None, :].expand(jj.numel(), -1)
        v_ab = self.pair_head(torch.cat([geom(jj, kk), te], -1))
        v_ba = self.pair_head(torch.cat([geom(kk, jj), te], -1))
        e_pairs = 0.5 * ((v_ab ** 2).sum(-1) + (v_ba ** 2).sum(-1))
        return e_pairs.sum() / float(K - 1), int(jj.numel())

    # ------------------------------------------------------------------ #
    # E_glob — pooled stats + budget usage, once per scene
    # ------------------------------------------------------------------ #
    def _glob_energy(self, static: StaticCtx, X: torch.Tensor,
                     V: torch.Tensor, act_mask: torch.Tensor,
                     rows: torch.Tensor, tau_e: torch.Tensor
                     ) -> Tuple[torch.Tensor, int]:
        cfg = self.cfg
        Tw, N, _ = X.shape
        dev = X.device
        w = act_mask[..., None]                                  # [Tw,N,1]
        denom = w.sum().clamp_min(1.0)
        mean_x = (X * w).sum((0, 1)) / denom
        var_x = (((X - mean_x) ** 2) * w).sum((0, 1)) / denom
        vs = V / cfg.vel_scale
        mean_v = (vs * w).sum((0, 1)) / denom
        var_v = (((vs - mean_v) ** 2) * w).sum((0, 1)) / denom
        K = int(rows.shape[0])
        if K:
            _, _, _, _, hl = self._decode_rows(rows)
            budget_use = (2.0 * hl).sum() / BUDGET_FULL
        else:
            budget_use = X.new_zeros(())
        scalars = torch.stack([
            denom / float(max(Tw * N, 1)),
            torch.as_tensor(K / max(static.k_max, 1), dtype=X.dtype,
                            device=dev),
            budget_use,
        ])
        feats = torch.cat([
            mean_x, torch.sqrt(var_x + 1e-8),
            mean_v, torch.sqrt(var_v + 1e-8),
            scalars, static.rheo_vec.to(dev), tau_e,
        ] + ([] if static.scene_vec is None
             else [static.scene_vec.to(dev)]), 0)
        vec = self.glob_head(feats[None, :])[0]
        return (vec ** 2).sum(), 1


# ----------------------------------------------------------------------- #
# checkpoint IO
# ----------------------------------------------------------------------- #
def save_gem_v2(model: GEMv2, path, meta: Optional[Dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(model.cfg), "state": model.state_dict(),
                "meta": meta or {}, "format": "gem_v2"}, path)


def load_gem_v2(path, device: str = "cpu") -> GEMv2:
    """Load a ``save_gem_v2`` export (model_ema.pt / model_raw.pt).

    The trainer's resume checkpoint (``ckpt.pt``) carries a different layout
    (``cfg_kwargs`` + ``model``/``ema``); it is accepted here — EMA weights
    preferred — but a file that is neither raises a message
    naming what to pass instead of a bare KeyError.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"{path} is not a gem_v2 checkpoint "
                         f"(got {type(ckpt).__name__})")
    if "cfg" in ckpt and "state" in ckpt:
        cfg, state = dict(ckpt["cfg"]), ckpt["state"]
    elif "cfg_kwargs" in ckpt and ("ema" in ckpt or "model" in ckpt):
        # trainer resume checkpoint (ckpt.pt)
        cfg = dict(ckpt["cfg_kwargs"])
        raw = ckpt.get("model") or {}
        ema = ckpt.get("ema") or {}
        state = {k: (ema[k].to(v.dtype) if k in ema else v)
                 for k, v in raw.items()} if raw else ema
    else:
        raise ValueError(
            f"{path} is not a gem_v2 export (keys={sorted(ckpt)}); pass "
            f"model_ema.pt / model_raw.pt from the same run directory")
    m = GEMv2(GEMv2Config(**cfg))
    m.load_state_dict(state)
    m.to(device).eval()
    return m
