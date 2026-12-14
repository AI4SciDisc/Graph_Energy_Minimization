"""The toy benchmark (a ``gem.benchmark.Benchmark``) on the generic energy ``gem.energy.FactorGraphEnergy``. Env: gem.

The D=2 deflector world of ``benchmarks/toy/sim.py`` seen from the method: a factor graph with the four relations
flow / unit / pair / global in the norm form (``graph_spec``), a ``Featurizer`` that turns particles and design rows
into the tensors the method pools, the ``DesignSpace`` (numpy rows <-> diffusion rows in [-1, 1]), the ``Objective``
(a soft village count on the Tweedie trajectory + the bounds / budget penalty), the ``TrainHooks`` (noising, the
InfoNCE negatives, the loss recipe dsm_x + dsm_z + info_nce) and the ``SamplerHooks`` (forward-noised sampled designs
as the initial population, frame 0 clean, unit-box projection, ranking by the intensive composed readout).

Why it exists: it is the template for a new benchmark (copy this directory; docs/adding_a_benchmark.md), the CPU
quickstart (the whole chain runs in minutes on one core, no download), and compositional generalisation in miniature:
training records carry K <= 2 deflectors (regimes flood_k0 / single_k1 / pair_k2), the test tiers ask for K = 3 and
K = 6 (``TIERS``); the energy never sees more than two units at once and composes them at design time.

Design rows. Benchmark form (numpy, what the simulator reads): ``(x, y, angle, length, active)``. Diffusion form
(the rows the energy sees, row_dim = 5): ``(x_u, y_u, cos, sin, hl_u)`` with x_u / y_u / hl_u the centre and the
half-length mapped to [-1, 1] (``sim.X_LO..X_HI``, ``Y_LO..Y_HI``, ``HL_LO..HL_HI``) -- the PtV layout, so
``gem.sample.project_rows`` and ``gem.diffusion.renorm_cos_sin`` apply verbatim.

Layering: gem.*, models.registry (lazily, for the model choices), benchmarks.toy.sim, numpy, torch.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from gem import diffusion as DF
from gem.benchmark import Candidate, Instance, LossTerm, Window
from gem.graph import FactorGraphSpec, GraphConfig, RelationSpec
from gem.primitives import from_unit_t, lattice_coverage, lattice_geometry, smooth_relu, window_1d
from gem.sample import project_rows, rank_finals

from benchmarks.toy import sim as S

__all__ = [
    "SPEC_NAME", "BASE_DIM", "FLOW_COND_DIM", "UNIT_COND_DIM", "PAIR_DIM", "GLOBAL_DIM", "WINDOW_H", "WINDOW_STRIDE",
    "PATCH_SIZE", "PAD_SLOTS", "REACH", "VEL_SCALE", "ACC_SCALE", "TAU_EMB", "TIERS", "TEST_SEEDS", "REGIMES", "DEFAULT_MODEL",
    "MANIFEST", "RECORDS_DIR", "NEGATIVE_FAMILIES", "DSM_X_RELATIONS", "DSM_Z_RELATIONS",
    "graph_spec", "graph_config", "to_unit", "ToyStatic", "ToyFeaturizer", "ToyDesignSpace", "ToyObjective",
    "ToyRecord", "ToyPipeline", "ToyWindow", "ToyTrainHooks", "ToyScaffold", "ToySamplerHooks", "ToyBenchmark",
    "write_record", "read_manifest", "write_manifest", "load_record", "instance_id_of",
]

SPEC_NAME = "toy/deflector@1"
BASE_DIM = 6                 # per-particle benchmark features: velocity (2), speed (1), free-fall residual (2), its norm (1)
FLOW_COND_DIM = 3            # per flow patch: cell centre (2) + source x (1)
UNIT_COND_DIM = S.ROW_DIM    # per unit window: the row itself (x_u, y_u, cos, sin, hl_u)
PAIR_DIM = 8                 # pair geometry in the frame of the first unit (method symmetrises)
GLOBAL_DIM = 3               # K / k_max, total length / budget, source x
WINDOW_H, WINDOW_STRIDE = 8, 4       # short 2-slot windows: a contact event spans ~5-10 frames; small patch masses (see below)
PATCH_SIZE, PAD_SLOTS = 0.125, 2     # PoU lattice: stride 0.0625 over [0, 1]^2 plus 2 slots of padding per side
REACH = 0.08                 # normal reach of a unit window (its tangential reach is half-length + REACH)
VEL_SCALE = 0.09             # ~ the terminal speed (sim.GRAVITY (1 - DRAG) / DRAG)
ACC_SCALE = 0.05             # ~ the velocity change of one contact frame (the free-fall residual is 0 off the deflectors)
TAU_EMB = 16                 # GEM-Toy/32's tau embedding width (models.registry)
TIERS: Dict[str, int] = {"k3": 3, "k6": 6}        # test tiers: K deflectors on a K_MAX = 8 state
TEST_SEEDS: Tuple[int, ...] = (1001, 1002, 1003, 1004)   # the fixed test split (4 scenes per tier)
REGIMES: Dict[str, int] = {"flood_k0": 0, "single_k1": 1, "pair_k2": 2}   # training regimes: K <= 2
DEFAULT_MODEL = "GEM-Toy/32"
MANIFEST, RECORDS_DIR = "manifest.json", "records"
NEGATIVE_FAMILIES: Tuple[str, ...] = ("temporal", "wrong_design")
# The trajectory DSM is taken through the two SET relations only and the design DSM through the three relations that
# read the rows (gem.benchmark.LossTerm.relations). With the global term in the x-DSM the trajectory summary it
# pools (mean / std of the positions) learns the Gaussian score of the noised cloud within ~100 steps and the local
# terms never get a gradient (measured: E_glob ~ 350, E_flow ~ 0.25, E_unit ~ 0.01 after 600 steps, no design
# discrimination); routed this way the flow / unit terms carry the trajectory score.
DSM_X_RELATIONS: Tuple[str, ...] = ("flow", "unit")
DSM_Z_RELATIONS: Tuple[str, ...] = ("unit", "pair", "global")
_TWO_PI = 2.0 * math.pi


# ======================================================================================================== #
# factor graph declaration + the generic config
# ======================================================================================================== #
def graph_spec(k_max: int = S.K_MAX) -> FactorGraphSpec:
    """flow / unit as smooth-membership sets (element = [local coords (2) | velocity (2), speed, free-fall residual (2)
    residual norm | w | tph], elem_dim 2 + BASE_DIM + 2 = 10), pair / global as fixed-feature vectors; the norm form everywhere
    (docs/method.md)."""
    d = 2
    rels = (
        RelationSpec("flow", "set", elem_dim=d + BASE_DIM + 2, cond_dim=FLOW_COND_DIM, pos_cols=(0, d), calibration="coverage"),
        RelationSpec("unit", "set", elem_dim=d + BASE_DIM + 2, cond_dim=UNIT_COND_DIM, pos_cols=(0, d), calibration="coverage"),
        RelationSpec("pair", "vector", cond_dim=PAIR_DIM, calibration="pairs"),
        RelationSpec("global", "vector", cond_dim=GLOBAL_DIM, calibration="once"),
    )
    return FactorGraphSpec(SPEC_NAME, dim=d, row_dim=S.ROW_DIM, k_max=int(k_max), relations=rels,
                           window_h=WINDOW_H, window_stride=WINDOW_STRIDE)


def graph_config(*, checkpoint: bool = False, chunk_frames: int = 8) -> GraphConfig:
    """The GraphConfig of the toy: patch 0.125 (stride 0.0625), 2-slot windows of 8 / 4, plateau 0.5.
    Small patches and short windows keep the mass of a set factor at ~2-10 elements, so the per-coordinate score
    (1 / mass of the patch-level sensitivity, mean pooling) is O(0.1-1) at initialisation and the DSM learns in a few
    hundred steps on a CPU; PtV's 0.25 / 32 windows need tens of thousands. ``checkpoint`` is a memory knob only
    (numerically identical either way)."""
    return GraphConfig(patch_size=PATCH_SIZE, win_h=WINDOW_H, win_stride=WINDOW_STRIDE, unit_plateau=0.5, gate_mass=2.0,
                       eps_mass=1e-6, pad_slots=PAD_SLOTS, chunk_frames=int(chunk_frames), checkpoint=bool(checkpoint))


def to_unit(v: Any, lo: float, hi: float) -> Any:
    """[lo, hi] -> [-1, 1] (numpy or torch); the inverse of gem.primitives.from_unit_t."""
    return 2.0 * (v - lo) / (hi - lo) - 1.0


# ======================================================================================================== #
# static context + featurizer (gem.benchmark.Featurizer; tensor conventions of gem.energy.FactorGraphEnergy)
# ======================================================================================================== #
@dataclass
class ToyStatic:
    """What ``build_static(scene)`` precomputes: the scene, the PoU lattice (stride / slots / coverage / centres) and
    the clean frame-0 positions ``x0`` (the initial condition the sampler keeps fixed)."""
    scene: Dict[str, Any]
    N: int
    T: int
    k_max: int
    src_x: float
    village: Tuple[float, float, float]      # (x, half-width, height)
    stride: float
    jmin: int
    n_slots: int
    cell_cov: torch.Tensor                   # [n_slots ** 2]
    cell_xy: torch.Tensor                    # [n_slots ** 2, 2]
    x0: torch.Tensor                         # [N, 2] float32

    def to(self, device) -> "ToyStatic":
        return dataclasses.replace(self, cell_cov=self.cell_cov.to(device), cell_xy=self.cell_xy.to(device),
                                   x0=self.x0.to(device))


class ToyFeaturizer:
    """Benchmark features of the toy world for FactorGraphEnergy (the conventions in gem/energy.py's class docstring).

    lattice            the PoU lattice over the unit square (gem.primitives.lattice_geometry / lattice_coverage)
    element_features   [Tw, N, 6]: velocity by finite differences (frame 0 = 0) / VEL_SCALE, its norm, the free-fall
                       residual r_t = (v_{t+1} - v_t) + DRAG v_t + GRAVITY (1 - DRAG) e_y (exactly 0 for a particle in free
                       fall, nonzero in contact with a deflector / wall / floor; 0 at the window ends) / ACC_SCALE, and its
                       norm. The norm is what makes the score learnable in a few hundred steps: the method pools a
                       MEAN of per-element embeddings, and the mean of a linear embedding of independent per-element
                       noise cancels, while the mean of a magnitude does not (E ~ (mean |r|)^2 is a linear path).
    flow_cond          [nI, 3]: patch centre (2) + source x
    unit_frames        rows -> (cx, cy, cos, sin, hl, rows) in world units (differentiable in the rows)
    unit_membership    [Tw, N', 3]: w = window(u / (hl + REACH)) * window(t / REACH) in the unit's local frame, (u, t) scaled
    unit_cond          the row itself [5]
    pair_features      [P, 8]: distance, the other centre in this unit's frame (2), this centre in the other's frame (2),
                       cos / sin of the angle difference, end-to-end gap  (all lengths / 0.3)
    global_features    [3]: K / k_max, total length / BUDGET, source x
    There is no active_mask: every particle is present in every frame (landed particles simply stop)."""

    def __init__(self, cfg: GraphConfig, k_max: int = S.K_MAX):
        self.cfg = cfg
        self.k_max = int(k_max)
        self.spec = graph_spec(k_max)

    # -- benchmark side ------------------------------------------------------------------------------------------
    def build_static(self, scene: Mapping[str, Any]) -> ToyStatic:
        scene = dict(scene)
        stride, jmin, n_slots = lattice_geometry(self.cfg.patch_size, self.cfg.pad_slots)
        centers = (torch.arange(jmin, jmin + n_slots, dtype=torch.float32) + 1.0) * stride    # patch centres
        cx, cy = torch.meshgrid(centers, centers, indexing="ij")
        x0 = torch.from_numpy(S.spawn(scene).astype(np.float32))
        return ToyStatic(scene=scene, N=int(scene["N"]), T=int(scene["T"]), k_max=int(scene.get("k_max", self.k_max)),
                         src_x=float(scene["src_x"]),
                         village=(float(scene["village_x"]), float(scene["village_w"]), float(scene["village_h"])),
                         stride=stride, jmin=jmin, n_slots=n_slots, cell_cov=lattice_coverage(n_slots, 2),
                         cell_xy=torch.stack([cx.reshape(-1), cy.reshape(-1)], -1), x0=x0)

    # -- Featurizer protocol -------------------------------------------------------------------------------------
    def lattice(self, static: ToyStatic):
        return static.cell_cov, static.stride, (static.jmin, static.n_slots)

    def element_features(self, static: ToyStatic, X: torch.Tensor, t0: int) -> torch.Tensor:
        dX = X[1:] - X[:-1]                                              # v_t = X_t - X_{t-1}  (t >= 1)
        V = torch.cat([torch.zeros_like(X[:1]), dX], 0)
        speed = torch.linalg.norm(V, dim=-1, keepdim=True) / VEL_SCALE
        g = X.new_zeros(2)
        g[1] = -S.GRAVITY * (1.0 - S.DRAG)
        r = (dX[1:] - dX[:-1]) + S.DRAG * dX[:-1] - g                    # r_t for t = 1 .. Tw-2 (needs t-1, t, t+1)
        res = torch.cat([torch.zeros_like(X[:1]), r, torch.zeros_like(X[:1])], 0) / ACC_SCALE
        rnorm = torch.sqrt((res * res).sum(-1, keepdim=True) + 1e-6)
        return torch.cat([V / VEL_SCALE, speed, res, rnorm], -1)

    def flow_cond(self, static: ToyStatic, cell_ids: torch.Tensor, t0: int) -> torch.Tensor:
        xy = static.cell_xy.to(cell_ids.device)[cell_ids]
        src = torch.full((xy.shape[0], 1), static.src_x, dtype=xy.dtype, device=xy.device)
        return torch.cat([xy, src], -1)

    def unit_frames(self, static: ToyStatic, rows: torch.Tensor, mask: torch.Tensor):
        cx = from_unit_t(rows[:, 0], S.X_LO, S.X_HI)
        cy = from_unit_t(rows[:, 1], S.Y_LO, S.Y_HI)
        c, s = rows[:, 2], rows[:, 3]
        norm = torch.sqrt(c * c + s * s + 1e-6)
        hl = from_unit_t(rows[:, 4], S.HL_LO, S.HL_HI)
        return (cx, cy, c / norm, s / norm, hl, rows)

    def unit_membership(self, static: ToyStatic, X: torch.Tensor, frames, k: int) -> torch.Tensor:
        cx, cy, c, s, hl, _ = frames
        dx = X[..., 0] - cx[k]
        dy = X[..., 1] - cy[k]
        ul = c[k] * dx + s[k] * dy
        ut = -s[k] * dx + c[k] * dy
        xi_l = ul / (hl[k] + REACH)
        xi_t = ut / REACH
        w = window_1d(xi_l, self.cfg.unit_plateau) * window_1d(xi_t, self.cfg.unit_plateau)
        return torch.stack([w, xi_l, xi_t], -1)

    def unit_cond(self, static: ToyStatic, frames, k: int, t0: int) -> torch.Tensor:
        return frames[5][k]

    def pair_features(self, static: ToyStatic, frames, a, b) -> torch.Tensor:
        cx, cy, c, s, hl, _ = frames
        dx, dy = cx[b] - cx[a], cy[b] - cy[a]
        d = torch.sqrt(dx * dx + dy * dy + 1e-12)
        ua = torch.stack([c[a] * dx + s[a] * dy, -s[a] * dx + c[a] * dy], -1) / 0.3
        ub = torch.stack([c[b] * dx + s[b] * dy, -s[b] * dx + c[b] * dy], -1) / 0.3
        cosd = c[a] * c[b] + s[a] * s[b]
        sind = s[a] * c[b] - c[a] * s[b]
        gap = (d - hl[a] - hl[b]) / 0.3
        return torch.cat([(d / 0.3)[:, None], ua, ub, cosd[:, None], sind[:, None], gap[:, None]], -1)

    def global_features(self, static: ToyStatic, rows: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        K = int(rows.shape[0])
        hl = from_unit_t(rows[:, 4].clamp(-1.0, 1.0), S.HL_LO, S.HL_HI) if K else rows.new_zeros(0)
        tot = (2.0 * hl).sum() / S.BUDGET
        return torch.stack([torch.as_tensor(K / max(static.k_max, 1), dtype=rows.dtype, device=rows.device), tot,
                            torch.as_tensor(static.src_x, dtype=rows.dtype, device=rows.device)])


# ======================================================================================================== #
# design space + objective
# ======================================================================================================== #
class ToyDesignSpace:
    """numpy rows (x, y, angle, length, active) <-> diffusion rows (x_u, y_u, cos, sin, hl_u) in [-1, 1]^5, padded to
    ``k_max``; ``project`` = gem.sample.project_rows with the toy's half-length range and budget."""

    row_dim = S.ROW_DIM
    noised_cols = None                          # every column is noised

    def __init__(self, k_max: int = S.K_MAX):
        self.k_max = int(k_max)

    def encode(self, design) -> Tuple[np.ndarray, np.ndarray]:
        d = S.project_design(design) if design is not None and np.size(design) else np.zeros((0, S.ROW_DIM))
        act = d[:, 4] > 0.0 if d.shape[0] else np.zeros(0, bool)
        d = d[act]
        K = int(d.shape[0])
        if K > self.k_max:
            raise ValueError("design has %d active rows > k_max %d" % (K, self.k_max))
        z = np.zeros((self.k_max, S.ROW_DIM), np.float32)
        z[:K, 0] = to_unit(d[:, 0], S.X_LO, S.X_HI)
        z[:K, 1] = to_unit(d[:, 1], S.Y_LO, S.Y_HI)
        z[:K, 2] = np.cos(d[:, 2])
        z[:K, 3] = np.sin(d[:, 2])
        z[:K, 4] = to_unit(0.5 * d[:, 3], S.HL_LO, S.HL_HI)
        m = np.zeros(self.k_max, bool)
        m[:K] = True
        return z, m

    def decode(self, z: np.ndarray, zmask: np.ndarray) -> np.ndarray:
        z = np.asarray(z, np.float64)
        m = np.asarray(zmask, bool).reshape(-1)
        r = z[m]
        K = int(r.shape[0])
        out = np.zeros((K, S.ROW_DIM), np.float64)
        if K == 0:
            return out
        u = np.clip(r, -1.0, 1.0)
        out[:, 0] = (u[:, 0] + 1.0) * 0.5 * (S.X_HI - S.X_LO) + S.X_LO
        out[:, 1] = (u[:, 1] + 1.0) * 0.5 * (S.Y_HI - S.Y_LO) + S.Y_LO
        out[:, 2] = np.arctan2(r[:, 3], r[:, 2])
        out[:, 3] = 2.0 * ((u[:, 4] + 1.0) * 0.5 * (S.HL_HI - S.HL_LO) + S.HL_LO)
        out[:, 4] = 1.0
        return out

    def project_gamma(self, design) -> np.ndarray:
        return S.project_design(design)

    def check(self, design) -> bool:
        return S.check_design(design, self.k_max)

    def sample(self, rng, k: int) -> np.ndarray:
        return S.sample_design(rng, int(k))

    # torch side (sampler)
    def project(self, z: torch.Tensor, zmask: torch.Tensor, cand: Any = None) -> torch.Tensor:
        return project_rows(z, zmask, S.HL_LO, S.HL_HI, S.BUDGET)

    def renorm_noised(self, z: torch.Tensor, zmask: torch.Tensor) -> torch.Tensor:
        g = DF.renorm_cos_sin(z)
        return torch.where(zmask[:, None], g, torch.zeros_like(g))

    def sample_rows(self, k: int, gen: torch.Generator, device="cpu") -> torch.Tensor:
        """``k`` random valid rows in DIFFUSION form drawn from a torch generator (the sampler's initial population)."""
        u = torch.rand((int(k), 3), generator=gen, device=device) * 2.0 - 1.0
        ang = (torch.rand((int(k),), generator=gen, device=device) * 2.0 - 1.0) * math.pi
        z = torch.stack([u[:, 0], u[:, 1], torch.cos(ang), torch.sin(ang), u[:, 2]], -1)
        return project_rows(z, torch.ones(int(k), dtype=torch.bool, device=device), S.HL_LO, S.HL_HI, S.BUDGET)

    def __repr__(self) -> str:
        return "ToyDesignSpace(k_max=%d, row_dim=%d)" % (self.k_max, self.row_dim)


class ToyObjective:
    """``cost`` = the soft village count on the Tweedie trajectory: mean over the last ``tail`` frames and over the
    particles of sigmoid-box(x, y; village) (beta = box sharpness, 40 ~ 1 / 0.025 box units); LOWER is better (the
    simulator's ``village_frac`` is the hard count at the last frame). ``penalty`` = bounds excess of the noised
    columns + length-budget excess (both smooth_relu^2), on the active rows."""

    def __init__(self, beta: float = 40.0, tail: int = 12, budget_weight: float = 10.0):
        self.beta, self.tail, self.budget_weight = float(beta), int(tail), float(budget_weight)

    @staticmethod
    def _village(cand) -> Tuple[float, float, float]:
        ctx = getattr(cand, "ctx", None) or (cand if isinstance(cand, Mapping) else {})
        if "village" in ctx:
            return tuple(float(v) for v in ctx["village"])
        st = getattr(cand, "static", None)
        if st is not None and hasattr(st, "village"):
            return tuple(float(v) for v in st.village)
        raise KeyError("ToyObjective needs cand.ctx['village'] = (x, half-width, height) or cand.static.village")

    def soft_inside(self, X: torch.Tensor, cand) -> torch.Tensor:
        vx, vw, vh = self._village(cand)
        b = self.beta
        return (torch.sigmoid(b * (X[..., 0] - (vx - vw))) * torch.sigmoid(b * ((vx + vw) - X[..., 0]))
                * torch.sigmoid(b * (vh - X[..., 1])))

    def cost(self, x0_hat: torch.Tensor, z0_hat: torch.Tensor, zmask: torch.Tensor, cand) -> torch.Tensor:
        tail = max(1, min(self.tail, int(x0_hat.shape[0])))
        return self.soft_inside(x0_hat[-tail:], cand).mean()

    def penalty(self, z0_hat: torch.Tensor, zmask: torch.Tensor, cand) -> torch.Tensor:
        rows = z0_hat[zmask.bool()]
        if int(rows.shape[0]) == 0:
            return z0_hat.sum() * 0.0
        u = rows[:, [0, 1, 4]]
        bounds = (smooth_relu(u.abs() - 1.0) ** 2).sum()
        hl = from_unit_t(rows[:, 4].clamp(-1.0, 1.0), S.HL_LO, S.HL_HI)
        budget = smooth_relu((2.0 * hl).sum() - S.BUDGET) ** 2
        return bounds + self.budget_weight * budget

    def __repr__(self) -> str:
        return "ToyObjective(beta=%g, tail=%d, budget_weight=%g)" % (self.beta, self.tail, self.budget_weight)


# ======================================================================================================== #
# dataset (what benchmarks/toy/generate.py writes) + records
# ======================================================================================================== #
def instance_id_of(tier: str, seed: int) -> str:
    return "toy_%s_s%d" % (tier, int(seed))


def write_record(root: Path, record_id: str, positions: np.ndarray, design: np.ndarray, scene: Mapping[str, Any],
                 regime: str) -> Dict[str, Any]:
    """``<root>/records/<record_id>.npz`` (positions float32 [T, N, 2], design float32 [K, 5]) + the manifest row."""
    root = Path(root)
    (root / RECORDS_DIR).mkdir(parents=True, exist_ok=True)
    d = np.asarray(design, np.float32).reshape(-1, S.ROW_DIM)
    np.savez_compressed(root / RECORDS_DIR / ("%s.npz" % record_id), positions=np.asarray(positions, np.float32), design=d)
    return {"record_id": record_id, "regime": regime, "K": int((d[:, 4] > 0).sum()) if d.size else 0,
            "file": "%s/%s.npz" % (RECORDS_DIR, record_id), "scene": dict(scene),
            "village_frac": round(S.village_frac(scene, positions), 6)}


def write_manifest(root: Path, rows: Sequence[Mapping[str, Any]], meta: Optional[Mapping[str, Any]] = None) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    doc = {"version": 1, "benchmark": S.BENCH_NAME, "spec": SPEC_NAME, "meta": dict(meta or {}), "records": list(rows)}
    p = root / MANIFEST
    p.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return p


def read_manifest(root: Path) -> Dict[str, Any]:
    p = Path(root) / MANIFEST
    if not p.is_file():
        raise FileNotFoundError("no toy dataset at %s (run benchmarks/toy/generate.py --out %s)" % (p, root))
    return json.loads(p.read_text())


@dataclass
class ToyRecord:
    """One training record: the rollout, its design (both forms) and the static context."""
    record_id: str
    regime: str
    K: int
    scene: Dict[str, Any]
    positions: np.ndarray                    # [T, N, 2] float32
    design: np.ndarray                       # [K, 5] benchmark form
    z: np.ndarray                            # [k_max, 5] float32
    zmask: np.ndarray                        # [k_max] bool
    static: ToyStatic
    window_starts: List[int]


def load_record(root: Path, row: Mapping[str, Any], featurizer: ToyFeaturizer, space: ToyDesignSpace,
                device: str = "cpu") -> ToyRecord:
    npz = np.load(Path(root) / row["file"])
    pos, design = npz["positions"].astype(np.float32), npz["design"].astype(np.float64).reshape(-1, S.ROW_DIM)
    scene = dict(row["scene"])
    T = int(pos.shape[0])
    starts = list(range(0, T - WINDOW_H + 1, WINDOW_STRIDE))
    z, m = space.encode(design)
    return ToyRecord(record_id=str(row["record_id"]), regime=str(row.get("regime", "")), K=int(m.sum()), scene=scene,
                     positions=pos, design=design, z=z, zmask=m, static=featurizer.build_static(scene).to(device),
                     window_starts=starts)


class ToyPipeline:
    """The manifest-driven record sampler (all records are small: they stay in memory once loaded). ``regimes``
    filters the manifest rows, ``limit_records`` caps them round-robin over the regimes (smoke)."""

    def __init__(self, root: Path, featurizer: ToyFeaturizer, space: ToyDesignSpace, device: str = "cpu", *,
                 regimes: Optional[Sequence[str]] = None, limit_records: int = 0, split: str = "train"):
        self.root = Path(root)
        self.featurizer, self.space, self.device = featurizer, space, str(device)
        man = read_manifest(self.root)
        rows = [r for r in man["records"] if r.get("split", "train") == split]
        regimes = tuple(regimes) if regimes else tuple(sorted({r["regime"] for r in rows}, key=lambda s: REGIMES.get(s, 99)))
        rows = [r for r in rows if r["regime"] in regimes]
        if not rows:
            raise SystemExit("no toy records for regimes %s in %s" % (list(regimes), self.root))
        if limit_records and limit_records < len(rows):
            by = {rg: [r for r in rows if r["regime"] == rg] for rg in regimes}
            picked, i = [], 0
            while len(picked) < limit_records:
                got = False
                for rg in regimes:
                    if i < len(by[rg]) and len(picked) < limit_records:
                        picked.append(by[rg][i])
                        got = True
                if not got:
                    break
                i += 1
            rows = picked
        self.rows, self.regimes = rows, regimes
        self.cache: "OrderedDict[str, ToyRecord]" = OrderedDict()
        self.n_loads = 0
        self.design_buffer: deque = deque(maxlen=16)      # (record_id, z, zmask, K) of recent records (wrong-design negatives)

    def get(self, row: Mapping[str, Any]) -> ToyRecord:
        rid = str(row["record_id"])
        rec = self.cache.get(rid)
        if rec is None:
            rec = load_record(self.root, row, self.featurizer, self.space, self.device)
            self.cache[rid] = rec
            self.n_loads += 1
        if rec.K > 0:
            self.design_buffer.append((rid, rec.z.copy(), rec.zmask.copy(), rec.K))
        return rec

    def sample(self, rng: np.random.Generator) -> ToyRecord:
        return self.get(self.rows[int(rng.integers(len(self.rows)))])

    def __len__(self) -> int:
        return len(self.rows)


# ======================================================================================================== #
# training hooks (gem.benchmark.TrainHooks + the data seam of gem.train.Trainer)
# ======================================================================================================== #
@dataclass
class ToyWindow(Window):
    """gem.benchmark.Window + the record it came from. ``x_noised`` marks every frame but the scene's frame 0 (the
    initial condition is conditioning, never noised; gem.diffusion.noise_x)."""
    K: int = 0
    regime: str = ""
    rec: Any = field(default=None, repr=False)


class ToyTrainHooks:
    """noise_x / noise_z (gem.diffusion), the InfoNCE negatives, the loss recipe, and the data seam.

    Negatives (family ``"shuffle"`` = both, the toy's default): ``temporal`` = the window's frames permuted (the same
    design), ``wrong_design`` = the record's rows displaced inside the flood (K = 0: another record's design) with
    the same trajectory -- particles fall straight through the displaced windows.
    loss_terms = [dsm_x on flow+unit (1.0), dsm_z on unit+pair+global (w_dsm), info_nce on the total intensive energy
    (w_nce, temp, negatives), info_nce on the design relations (w_nce_design, temp 0.1, per-unit readout, levels 1..20,
    wrong_design negatives)]."""

    row_keys: Tuple[str, ...] = ("K",)

    def __init__(self, pipe: ToyPipeline, space: ToyDesignSpace, device: str = "cpu", *, w_dsm: float = 1.0,
                 w_nce: float = 0.5, nce_temp: float = 1.0, negatives: str = "shuffle", w_nce_design: float = 1.0,
                 nce_design_temp: float = 0.1, nce_design_lvl_max: int = 20):
        self.pipe, self.space, self.device = pipe, space, str(device)
        self.w_dsm, self.w_nce, self.nce_temp = float(w_dsm), float(w_nce), float(nce_temp)
        self.w_nce_design, self.nce_design_temp = float(w_nce_design), float(nce_design_temp)
        self.nce_design_lvl_max = int(nce_design_lvl_max)
        self.negatives_family = str(negatives)
        self._terms = [
            LossTerm("dsm_x", relations=DSM_X_RELATIONS, weight=1.0),
            LossTerm("dsm_z", relations=DSM_Z_RELATIONS, weight=self.w_dsm),
            LossTerm("info_nce", weight=self.w_nce, temp=self.nce_temp, negatives=self.negatives_family),
            # the design InfoNCE (gem.benchmark.LossTerm docstring): the design relations only, per-unit
            # readout, low temperature, its own low noise levels, displaced-design negatives. The joint InfoNCE above
            # reads the TOTAL intensive energy, where E_flow / n_flow (hundreds of patches) hides a unit term of ~0.03:
            # without this term the unit relation never learns that a deflector must sit where particles turn.
            LossTerm("info_nce", relations=DSM_Z_RELATIONS, weight=self.w_nce_design, temp=self.nce_design_temp,
                     level_range=(1, self.nce_design_lvl_max), readout="per_unit", negatives="wrong_design"),
        ]

    # -- TrainHooks ----------------------------------------------------------------------------------------------
    def loss_terms(self) -> Sequence[LossTerm]:
        return list(self._terms)

    def noise_x(self, w: Window, sqrt_a, sigma, eps):
        return DF.noise_x(w.X, w.x_noised, sqrt_a, sigma, eps)

    def noise_z(self, w: Window, sqrt_a, sigma, eps):
        return DF.noise_z(w.z, w.zmask, sqrt_a, sigma, eps, renorm=DF.renorm_cos_sin)

    def negatives(self, family: str, w: Window, rng, idx: Optional[np.ndarray] = None) -> List[Tuple[Any, Any, Any]]:
        fams = NEGATIVE_FAMILIES if family in (None, "", "all", "shuffle") else tuple(f.strip() for f in family.split(","))
        bad = [f for f in fams if f not in NEGATIVE_FAMILIES]
        if bad:
            raise ValueError("unknown toy negatives family %s (choose from %s, 'shuffle' = all)" % (bad, NEGATIVE_FAMILIES))
        dev = self.device
        negs: List[Tuple[Any, Any, Any]] = []
        for f in fams:
            if f == "temporal":
                perm = torch.from_numpy(rng.permutation(int(w.X.shape[0]))).to(dev)
                negs.append((w.X[perm], w.z, w.zmask))
            elif f == "wrong_design":
                z, m = self._wrong_design(w, rng)
                negs.append((w.X, torch.from_numpy(z).to(dev), torch.from_numpy(m).to(dev)))
        return negs

    def _wrong_design(self, w: Window, rng) -> Tuple[np.ndarray, np.ndarray]:
        """A design that does NOT explain the window's trajectory: the record's own rows displaced (x +- 0.25, y +- 0.15,
        angle +- 1 rad -- still inside the wide flood, so its windows are populated by particles that fall straight
        through), or -- for a K = 0 record -- another recent record's design (deflectors in an undisturbed flood)."""
        rec = getattr(w, "rec", None)
        K = int(getattr(w, "K", 0))
        if K > 0 and rec is not None:
            d = np.array(rec.design, np.float64)
            act = d[:, 4] > 0
            n = int(act.sum())
            d[act, 0] += rng.uniform(-0.25, 0.25, n)
            d[act, 1] += rng.uniform(-0.15, 0.15, n)
            d[act, 2] += rng.uniform(-1.0, 1.0, n)
            return self.space.encode(d)
        for rid, z, m, _K in reversed(self.pipe.design_buffer):
            if rid != w.record_id:
                return z, m
        return self.space.encode(self.space.sample(rng, max(1, K)))

    # -- data seam (gem.train.Trainer) ---------------------------------------------------------------------------
    def sample_record(self, rng) -> ToyRecord:
        return self.pipe.sample(rng)

    def window(self, rec: ToyRecord, rng) -> ToyWindow:
        t0 = int(rec.window_starts[int(rng.integers(len(rec.window_starts)))])
        return make_window(rec, t0, self.device)

    def subsample_pool(self, w: Window) -> int:
        return int(w.X.shape[1])

    def log_fields(self, w: ToyWindow) -> Dict[str, Any]:
        return {"K": int(w.K), "regime": w.regime, "record_id": w.record_id}

    def io_stats(self) -> Dict[str, Any]:
        return {"loads": self.pipe.n_loads, "records": len(self.pipe)}

    def describe(self) -> str:
        return "toy regimes=%s records=%d negatives=%s" % (list(self.pipe.regimes), len(self.pipe), self.negatives_family)


def make_window(rec: ToyRecord, t0: int, device: str = "cpu") -> ToyWindow:
    H = WINDOW_H
    X = torch.from_numpy(np.ascontiguousarray(rec.positions[t0:t0 + H])).to(device)
    N = int(X.shape[1])
    noised = ((torch.arange(H, device=device) + int(t0)) > 0)[:, None].expand(H, N).clone()
    return ToyWindow(static=rec.static, X=X, t0=int(t0), z=torch.from_numpy(rec.z).to(device),
                     zmask=torch.from_numpy(rec.zmask).to(device), x_noised=noised,
                     z_noised_cols=torch.ones(S.ROW_DIM, dtype=torch.bool, device=device), record_id=rec.record_id,
                     K=int(rec.K), regime=rec.regime, rec=rec)


# ======================================================================================================== #
# sampler hooks (gem.benchmark.SamplerHooks)
# ======================================================================================================== #
@dataclass
class ToyScaffold:
    static: ToyStatic
    N: int
    T: int
    Tw: int
    k: int
    gmask: torch.Tensor
    ctx: Dict[str, Any]
    x_ref: torch.Tensor                      # [Tw, N, 2] the do-nothing rollout (the flood the design must change)


class ToySamplerHooks:
    """init_candidates = P x (the do-nothing reference rollout and a sampled valid design, both forward-noised to the
    top level S of the sampler's schedule: sqrt(abar_S) x + sqrt(1 - abar_S) eps; frame 0 = the scene's spawn
    positions); project_x = unit-box clamp + frame 0 re-imposed; decode = project + check on the benchmark rows;
    final_fields = J / R; select = rank by the intensive composed readout (gem.sample.rank_finals). Draw order per
    candidate: the trajectory noise first, then the design (its rows, then its noise)."""

    def __init__(self, bench: "ToyBenchmark", space: ToyDesignSpace, obj: ToyObjective, device: str = "cpu", *,
                 S_levels: int = 40, schedule: str = "cosine", sigma_min=None, sigma_max=None, k: int = 0, log=print):
        self.bench, self.space, self.obj, self.device = bench, space, obj, str(device)
        self.S = int(S_levels)
        self.k = int(k or 0)
        abar = DF.make_abar(schedule or "cosine", self.S, sigma_min, sigma_max)
        self.a_top = float(abar[self.S])
        self.log = log
        self._scaffolds: Dict[str, ToyScaffold] = {}

    def prepare(self, inst: Instance) -> ToyScaffold:
        iid = str(inst.instance_id)
        sc = self._scaffolds.get(iid)
        if sc is not None:
            return sc
        static = self.bench.build_static(inst.scene).to(self.device)
        T = int(static.T)
        H, ws = WINDOW_H, WINDOW_STRIDE
        assert T >= H, "the scaffold needs at least one window (H=%d), got T=%d" % (H, T)
        Tw = ((T - H) // ws) * ws + H
        k = int(self.k or inst.meta.get("K") or inst.scene.get("K") or 0)
        assert 1 <= k <= self.space.k_max, (k, self.space.k_max)
        gmask = torch.ones(k, dtype=torch.bool, device=self.device)
        ctx = {"village": static.village, "src_x": static.src_x, "Tw": Tw, "k": k, "x0": static.x0}
        x_ref = torch.from_numpy(S.rollout(inst.scene, None, Tw)).to(self.device)
        sc = ToyScaffold(static=static, N=int(static.N), T=T, Tw=int(Tw), k=k, gmask=gmask, ctx=ctx, x_ref=x_ref)
        self._scaffolds[iid] = sc
        return sc

    def instance_info(self, inst: Instance) -> Dict[str, Any]:
        sc = self.prepare(inst)
        return {"tier": inst.tier, "seed": int(inst.scene["seed"]), "k": sc.k, "k_max": self.space.k_max, "N": sc.N,
                "T": sc.T, "scaffold_frames": sc.Tw, "scene": dict(inst.scene), "do_nothing": dict(inst.ref or {})}

    def outer_plans(self, inst: Instance) -> Sequence[Mapping]:
        return [{}]

    def population_split(self, inst: Instance, plans: Sequence[Mapping], P: int) -> List[int]:
        return [int(P) // len(plans)] * len(plans)

    def init_candidates(self, inst: Instance, plan: Mapping, P: int, gen) -> List[Candidate]:
        sc = self.prepare(inst)
        dev = self.device
        sa, sn = math.sqrt(self.a_top), math.sqrt(1.0 - self.a_top)
        out = []
        for _ in range(int(P)):
            X = sa * sc.x_ref + sn * torch.randn((sc.Tw, sc.N, 2), generator=gen, device=dev)
            z0 = self.space.sample_rows(sc.k, gen, dev)
            z = self.space.project(sa * z0 + sn * torch.randn(z0.shape, generator=gen, device=dev), sc.gmask, None)
            cand = Candidate(static=sc.static, x0=sc.static.x0, X=X, z=z, zmask=sc.gmask, n=sc.N, ctx=sc.ctx)
            cand.X = self.project_x(cand, X)
            out.append(cand)
        return out

    def rebuild(self, cand: Candidate, X, z, lvl: int, gen):
        return None

    def project_x(self, cand: Candidate, X: torch.Tensor) -> torch.Tensor:
        X = X.clamp(0.0, 1.0)
        x0 = cand.x0 if cand.x0 is not None else None
        if x0 is None:
            return X
        return torch.cat([x0.to(X.dtype).to(X.device)[None], X[1:]], 0)

    def decode(self, cand: Candidate, z_np: np.ndarray, zmask_np: np.ndarray) -> Tuple[Any, bool]:
        g = self.space.project_gamma(self.space.decode(z_np, zmask_np))
        return g, bool(self.space.check(g))

    def final_fields(self, cand: Candidate) -> Dict[str, Any]:
        j = self.obj.cost(cand.X, cand.z, cand.zmask, cand)
        r = self.obj.penalty(cand.z, cand.zmask, cand)
        return {"j_soft": round(float(j), 6), "r_design": round(float(r), 6)}

    def select(self, finals: Sequence[Dict[str, Any]], K_v: int) -> List[Dict[str, Any]]:
        return rank_finals(finals, K_v)

    def __repr__(self) -> str:
        return "ToySamplerHooks(device=%r, S=%d, k=%d)" % (self.device, self.S, self.k)


# ======================================================================================================== #
# the Benchmark
# ======================================================================================================== #
class ToyBenchmark:
    """The Benchmark of the toy deflector world (module docstring). ``data_root`` is the dataset written by
    benchmarks/toy/generate.py (needed by ``windows`` / ``train_hooks`` only); the test split is FIXED in code
    (``TEST_SEEDS`` x ``TIERS``), so ``instances`` needs no data."""

    name = S.BENCH_NAME
    envs = {"learn": "gem", "sim": "gem"}                  # the simulator is numpy: it runs in every env
    verifier = "benchmarks.toy.sim:ToyVerifier"
    visualizer = "benchmarks.toy.visualize:ToyVisualizer"   # the visualization module is not part of this release
    TIERS = TIERS
    REGIMES = REGIMES
    default_model = DEFAULT_MODEL

    def __init__(self, data_root: Optional[Path] = None, *, k_max: int = S.K_MAX, checkpoint: bool = False,
                 chunk_frames: int = 8, device: str = "cpu"):
        self.data_root = Path(data_root) if data_root is not None else None
        self.k_max = int(k_max)
        self.device = str(device)
        self._cfg = graph_config(checkpoint=checkpoint, chunk_frames=chunk_frames)
        self._feat = ToyFeaturizer(self._cfg, self.k_max)
        self._space = ToyDesignSpace(self.k_max)
        self._pipe: Optional[ToyPipeline] = None

    # -- identity / CLI -----------------------------------------------------------------------------------------
    @property
    def full_name(self) -> str:
        return SPEC_NAME

    def __repr__(self) -> str:
        return "ToyBenchmark(data_root=%s, k_max=%d, tiers=%s)" % (self.data_root, self.k_max, list(TIERS))

    @classmethod
    def add_args(cls, parser: argparse.ArgumentParser, *, tier: bool = True, data: bool = False) -> None:
        g = parser.add_argument_group("benchmark", "toy deflector world (benchmarks/toy)")
        if tier:
            g.add_argument("--tier", choices=list(TIERS), default=None, help="test tier: k3 | k6 (deflectors per instance)")
        if data:
            g.add_argument("--data", default=None, help="toy dataset root written by benchmarks/toy/generate.py "
                                                       "(default $GEM_DATA_ROOT/toy)")

    @classmethod
    def model_choices(cls) -> List[str]:
        """models.registry presets the generic energy can realise: FG_MODELS + the deepsets presets of MODELS."""
        from models.registry import FG_MODELS, MODELS
        return sorted(FG_MODELS) + sorted(n for n, p in MODELS.items() if p.encoder == "deepsets")

    @classmethod
    def check_tier(cls, tier: Optional[str]) -> str:
        if tier is None:
            raise SystemExit("--tier is required (one of %s)" % ", ".join(TIERS))
        if tier not in TIERS:
            raise SystemExit("tier %r is not one of %s" % (tier, list(TIERS)))
        return tier

    # -- factor graph / energy ----------------------------------------------------------------------------------
    def graph_spec(self) -> FactorGraphSpec:
        return self._feat.spec

    def graph_config(self) -> GraphConfig:
        return self._cfg

    def featurizer(self) -> ToyFeaturizer:
        return self._feat

    def build_static(self, scene: Mapping[str, Any]) -> ToyStatic:
        return self._feat.build_static(scene)

    def legacy_energy(self, preset: Any = None):
        return None                                        # FactorGraphEnergy only: no benchmark-specific energy class

    def load_legacy(self, ckpt: Any):
        return None                                        # the toy has no checkpoint layout besides the gem envelope

    # -- design space / objective -------------------------------------------------------------------------------
    def design_space(self) -> ToyDesignSpace:
        return self._space

    def objective(self, beta: float = 40.0, tail: int = 12) -> ToyObjective:
        return ToyObjective(beta=beta, tail=tail)

    # -- data / training ----------------------------------------------------------------------------------------
    def pipeline(self, *, regimes: Optional[Sequence[str]] = None, limit_records: int = 0, split: str = "train") -> ToyPipeline:
        if self.data_root is None:
            raise ValueError("ToyBenchmark(data_root=...) is needed for training data (benchmarks/toy/generate.py --out)")
        return ToyPipeline(self.data_root, self._feat, self._space, self.device, regimes=regimes,
                           limit_records=limit_records, split=split)

    def windows(self, split: str, stage: int, seed: int) -> Iterator[ToyWindow]:
        """An endless seeded stream of training windows: record, then window start, per draw."""
        pipe = self.pipeline(split=split or "train")
        rng = np.random.default_rng(int(seed))
        while True:
            rec = pipe.sample(rng)
            t0 = int(rec.window_starts[int(rng.integers(len(rec.window_starts)))])
            yield make_window(rec, t0, self.device)

    def train_hooks(self, *, pipe: Optional[ToyPipeline] = None, w_dsm: float = 1.0, w_nce: float = 0.5,
                    nce_temp: float = 1.0, negatives: str = "shuffle", w_nce_design: float = 1.0,
                    nce_design_temp: float = 0.1, nce_design_lvl_max: int = 20, **pipe_kw) -> ToyTrainHooks:
        pipe = pipe if pipe is not None else self.pipeline(**pipe_kw)
        return ToyTrainHooks(pipe, self._space, self.device, w_dsm=w_dsm, w_nce=w_nce, nce_temp=nce_temp,
                             negatives=negatives, w_nce_design=w_nce_design, nce_design_temp=nce_design_temp,
                             nce_design_lvl_max=nce_design_lvl_max)

    def sampler_hooks(self, *, obj: Optional[ToyObjective] = None, S_levels: int = 40, schedule: str = "cosine",
                      sigma_min=None, sigma_max=None, k: int = 0, log=print) -> ToySamplerHooks:
        return ToySamplerHooks(self, self._space, obj if obj is not None else self.objective(), self.device,
                               S_levels=S_levels, schedule=schedule, sigma_min=sigma_min, sigma_max=sigma_max, k=k, log=log)

    # -- test instances (fixed split, no data needed) -----------------------------------------------------------
    def instances(self, tier: str, limit: Optional[int] = None, *, ids: Optional[Sequence[str]] = None) -> List[Instance]:
        tier = self.check_tier(tier)
        K = TIERS[tier]
        out: List[Instance] = []
        for seed in TEST_SEEDS:
            iid = instance_id_of(tier, seed)
            if ids and not any(s in iid for s in ids):
                continue
            scene = S.make_scene(seed, K, k_max=self.k_max)
            ref = {"do_nothing_metrics": {S.METRIC: round(S.do_nothing(scene), 6)}}
            out.append(Instance(instance_id=iid, tier=tier, scene=scene, ref=ref,
                                meta={"tier": tier, "K": K, "seed": int(seed), "benchmark": self.name}))
        if limit:
            out = out[: int(limit)]
        return out
