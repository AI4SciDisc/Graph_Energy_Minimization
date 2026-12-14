"""Record and scene contracts for the ProtectTheVillage datasets.

The data contract. Shapes are the law:

    positions       [T, N, 3] float32   dynamic particles only, fixed dt
    material        [N]       int8      engine codes (0 water / 1 goop / 2 sand)
    active          [T]       int32     active-particle count per frame
                                        (constant N for dam-break axes)
    gamma           [K, 4]    float32   benchmark form (x, y, yaw_deg, half_len)
    boundary_nodes  [K, 57, 3] float32  ANALYTIC wall-surface sample points
                                        x_m = p_k + R(yaw_k) (u_m * half_ext)
                                        — never raster cell centers
    terrain: not stored per record (the world is shared); scene carries
             the world version hash + axis parameters instead.

A record must be reproducible bit-for-bit (CPU) / to rerun tolerance (GPU)
from its SceneSpec alone: spec + seed -> seeding -> rollout.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# Bump when the benchmarks/ptv/world.py geometry or the engine's material
# defaults change in a way that invalidates stored rollouts.
WORLD_VERSION = "ptv-world-2026-08-17-liquid-v4"

AXES = ("parts", "time", "scale", "material")
REGIMES = (
    "flood_k0",        # structure-free flood (E_flow pretraining)
    "single_k1",       # one design unit      (E_mod pretraining)
    "pair_k2",         # two design units     (E_pair / pair-calibrated)
    "composed_k3",     # smallest composed    (stage-2 finetuning)
    "mat_single",      # MATERIAL: one-material flood
    "mat_pair",        # MATERIAL: two-material lane scene (its stage-2)
    "test",            # test instance: spec only, no trajectory required
)

# Fixed template of M=57 sample points per wall (30 long-face + 15 crest
# + 12 tip-cap), in the unit's local frame,
# expressed in HALF-EXTENT units (x along length, y across thickness, z up):
# a 5x3 grid on each long face (upstream/downstream), 5x3 on the crest,
# 2x3 caps on each tip -- pose-smooth by construction.
def _boundary_template() -> np.ndarray:
    pts = []
    xs = np.linspace(-1.0, 1.0, 5)
    zs = np.linspace(-1.0, 1.0, 3)
    for sy in (-1.0, 1.0):                       # long faces
        for x in xs:
            for z in zs:
                pts.append((x, sy, z))
    for x in xs:                                  # crest
        for y in np.linspace(-1.0, 1.0, 3):
            pts.append((x, y, 1.0))
    for sx in (-1.0, 1.0):                        # tip caps
        for y in np.linspace(-1.0, 1.0, 3):
            for z in (-0.5, 0.5):
                pts.append((sx, y, z))
    return np.asarray(pts, np.float32)            # [M, 3]


BOUNDARY_TEMPLATE = _boundary_template()
BOUNDARY_M = int(BOUNDARY_TEMPLATE.shape[0])


@dataclass
class SceneSpec:
    """Everything needed to rebuild and rerun one scene deterministically.

    ``disaster`` (per axis):
      parts    {"kind": "dam_break"}                        (world defaults)
      time     {"kind": "emitter", "rate": 12, "emit_lo": 0, "emit_hi": T-31}
      scale    {"kind": "emitter", "rate": 21*n, "tier": n, ...}
      material {"kind": "lanes", "materials": [...], "rheology":
                {"water": [0.0, 1.0], ...}}                 (visc, rho)
    """

    axis: str
    regime: str
    horizon: int
    seed: int
    disaster: Dict = field(default_factory=dict)
    gamma: Optional[np.ndarray] = None         # [K, 4] or None for K=0
    k_max: int = 4                             # 8 for parts
    budget_total_len: float = 0.58
    world_version: str = WORLD_VERSION
    sim: Dict = field(default_factory=dict)    # E, friction, n_grid, arch, ...
    sample_tag: str = "uniform"                # design-distribution provenance
    extra: Dict = field(default_factory=dict)  # axis-specific knobs

    def __post_init__(self) -> None:
        assert self.axis in AXES, self.axis
        assert self.regime in REGIMES, self.regime
        if self.gamma is not None:
            self.gamma = np.asarray(self.gamma, np.float32).reshape(-1, 4)

    @property
    def K(self) -> int:
        return 0 if self.gamma is None else int(self.gamma.shape[0])

    def to_json(self) -> str:
        d = dataclasses.asdict(self)
        d["gamma"] = None if self.gamma is None else self.gamma.tolist()
        return json.dumps(d, sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "SceneSpec":
        d = json.loads(s)
        if d.get("gamma") is not None:
            d["gamma"] = np.asarray(d["gamma"], np.float32)
        return cls(**d)

    def scene_id(self) -> str:
        """Stable content hash — shard/file naming and dedup."""
        return hashlib.sha1(self.to_json().encode()).hexdigest()[:16]


@dataclass
class PtVRecord:
    """One training record. Test instances store spec only."""

    spec: SceneSpec
    positions: np.ndarray                      # [T, N, 3] f32
    material: np.ndarray                       # [N] i8
    active: np.ndarray                         # [T] i32
    boundary_nodes: Optional[np.ndarray]       # [K, M, 3] f32; None iff K=0
    metrics: Dict = field(default_factory=dict)  # village/basin/validity/...

    def validate(self) -> List[str]:
        errs = []
        p, m, a = self.positions, self.material, self.active
        if p.ndim != 3 or p.shape[2] != 3 or p.dtype != np.float32:
            errs.append(f"positions shape/dtype {p.shape} {p.dtype}")
        if m.shape != (p.shape[1],) or m.dtype != np.int8:
            errs.append(f"material shape/dtype {m.shape} {m.dtype}")
        if a.shape != (p.shape[0],) or a.dtype != np.int32:
            errs.append(f"active shape/dtype {a.shape} {a.dtype}")
        elif not (np.all(np.diff(a) >= 0) and a[-1] <= p.shape[1]):
            errs.append("active must be nondecreasing and <= N")
        if p.shape[0] != self.spec.horizon:
            errs.append(f"T {p.shape[0]} != horizon {self.spec.horizon}")
        if not np.isfinite(p).all():
            errs.append("nonfinite positions")
        K = self.spec.K
        if K == 0:
            if self.boundary_nodes is not None:
                errs.append("boundary_nodes must be None for K=0")
        else:
            b = self.boundary_nodes
            if b is None or b.shape != (K, BOUNDARY_M, 3) or b.dtype != np.float32:
                errs.append(f"boundary_nodes shape/dtype "
                            f"{None if b is None else (b.shape, b.dtype)}")
        return errs
