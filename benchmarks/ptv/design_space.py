"""DesignSpace — gamma's shape law, shared by every method on the benchmark.

Responsibilities:
  * benchmark form  [K, 4] (x, y, yaw_deg, half_len)  <->  diffusion form
    [K_max, 5] (x_hat, y_hat, cos yaw, sin yaw, len_hat), all in [-1, 1],
    padded with zeros + validity mask;
  * uniform valid sampling under the budget (dataset generation);
  * analytic boundary-surface sample points x_m = p_k + R(yaw_k)(u_m * he)
    — pose-smooth, stored with every training record;
  * projection operators (bounds clip, unit-circle renorm, budget rescale)
    — idempotent, used by the design loop.

A wall is symmetric under yaw -> yaw + 180; (cos, sin) therefore double-
covers the design space. Decoding maps back to yaw in [0, 180).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from .spec import BOUNDARY_TEMPLATE

_REPO = Path(__file__).resolve().parents[2]


def world():
    """benchmarks/ptv/world.py, imported lazily (the single source of geometry)."""
    from . import world as W
    return W


X_RANGE = (0.24, 0.63)             # build zone
Y_RANGE = (0.10, 0.90)
LEN_RANGE = {"parts": (0.012, 0.055), "time": (0.012, 0.0725),
             "scale": (0.012, 0.0725), "material": (0.012, 0.0725)}
K_MAX = {"parts": 8, "time": 4, "scale": 4, "material": 4}
BUDGET_FULL = 0.58                 # the benchmark's construction budget; E_glob's budget_use is normalised by it
# Optional tighter budget (experimental): GEM_PTV_BUDGET_FRAC in (0, 1] tightens the budget enforced by
# sampling, projection, check and the budget penalty. Unset (= 1) reproduces the benchmark exactly. The model's
# budget_use feature keeps BUDGET_FULL, so a tighter budget only moves that input further inside its training range.
_BUDGET_FRAC = float(os.environ.get("GEM_PTV_BUDGET_FRAC", "1"))
if not 0.0 < _BUDGET_FRAC <= 1.0:
    raise ValueError(f"GEM_PTV_BUDGET_FRAC={_BUDGET_FRAC} must be in (0, 1]")
BUDGET = BUDGET_FULL * _BUDGET_FRAC   # sum(2 * half_len) <= BUDGET


def _to_unit(v, lo, hi):
    return 2.0 * (v - lo) / (hi - lo) - 1.0


def _from_unit(u, lo, hi):
    return (u + 1.0) * 0.5 * (hi - lo) + lo


@dataclass
class DesignSpace:
    axis: str

    def __post_init__(self):
        assert self.axis in K_MAX, self.axis
        self.k_max = K_MAX[self.axis]
        self.len_lo, self.len_hi = LEN_RANGE[self.axis]
        self._h_fn = None

    # ---------------- encode / decode ---------------- #
    def encode(self, gamma: Optional[np.ndarray]
               ) -> Tuple[np.ndarray, np.ndarray]:
        """[K,4] -> ([K_max,5] in [-1,1], mask [K_max] bool). Zero padding."""
        z = np.zeros((self.k_max, 5), np.float32)
        mask = np.zeros(self.k_max, bool)
        if gamma is not None and len(gamma):
            g = np.asarray(gamma, np.float32).reshape(-1, 4)
            K = g.shape[0]
            assert K <= self.k_max, (K, self.k_max)
            th = np.deg2rad(g[:, 2])
            z[:K, 0] = _to_unit(g[:, 0], *X_RANGE)
            z[:K, 1] = _to_unit(g[:, 1], *Y_RANGE)
            z[:K, 2] = np.cos(th)
            z[:K, 3] = np.sin(th)
            z[:K, 4] = _to_unit(g[:, 3], self.len_lo, self.len_hi)
            mask[:K] = True
        return z, mask

    def decode(self, z: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
        """Inverse of encode on the masked rows; yaw folded to [0, 180)."""
        K = int(mask.sum())
        if K == 0:
            return None
        r = np.asarray(z, np.float32)[np.asarray(mask, bool)]
        yaw = np.rad2deg(np.arctan2(r[:, 3], r[:, 2])) % 180.0
        g = np.stack([
            _from_unit(np.clip(r[:, 0], -1, 1), *X_RANGE),
            _from_unit(np.clip(r[:, 1], -1, 1), *Y_RANGE),
            yaw,
            _from_unit(np.clip(r[:, 4], -1, 1), self.len_lo, self.len_hi),
        ], axis=1).astype(np.float32)
        return g

    # ---------------- sampling ---------------- #
    def sample(self, rng: np.random.Generator, K: int) -> np.ndarray:
        """Uniform valid design: bounds-uniform rows, budget-rescaled."""
        assert 1 <= K <= self.k_max
        g = np.stack([
            rng.uniform(*X_RANGE, K), rng.uniform(*Y_RANGE, K),
            rng.uniform(0.0, 180.0, K),
            rng.uniform(self.len_lo, self.len_hi, K),
        ], axis=1).astype(np.float32)
        return self.project_budget(g)

    def sample_near(self, rng: np.random.Generator, ref: np.ndarray,
                    sigma: Sequence[float] = (0.03, 0.03, 8.0, 0.006)
                    ) -> np.ndarray:
        """Reference-neighborhood enrichment (provenance: sample_tag)."""
        g = np.asarray(ref, np.float32).copy()
        g += rng.normal(0.0, sigma, g.shape).astype(np.float32)
        return self.project(g)

    # ---------------- projections (idempotent) ---------------- #
    def project_bounds(self, gamma: np.ndarray) -> np.ndarray:
        g = np.asarray(gamma, np.float32).copy()
        g[:, 0] = np.clip(g[:, 0], *X_RANGE)
        g[:, 1] = np.clip(g[:, 1], *Y_RANGE)
        g[:, 2] = g[:, 2] % 180.0
        g[:, 3] = np.clip(g[:, 3], self.len_lo, self.len_hi)
        return g

    def project_budget(self, gamma: np.ndarray) -> np.ndarray:
        """Pure rescale (idempotent). len_lo is a SAMPLING floor, not a hard
        constraint — budget-scaled rows may dip below it."""
        g = np.asarray(gamma, np.float32).copy()
        total = float(2.0 * g[:, 3].sum())
        if total > BUDGET:
            g[:, 3] *= BUDGET / total
        return g

    def project(self, gamma: np.ndarray) -> np.ndarray:
        return self.project_budget(self.project_bounds(gamma))

    def check(self, gamma: Optional[np.ndarray]) -> bool:
        if gamma is None or not len(gamma):
            return True
        g = np.asarray(gamma, np.float32)
        return (len(g) <= self.k_max
                and bool(np.all((g[:, 0] >= X_RANGE[0]) & (g[:, 0] <= X_RANGE[1])))
                and bool(np.all((g[:, 1] >= Y_RANGE[0]) & (g[:, 1] <= Y_RANGE[1])))
                and bool(np.all((g[:, 3] > 0.0)
                                & (g[:, 3] <= self.len_hi + 1e-6)))
                and float(2.0 * g[:, 3].sum()) <= BUDGET + 1e-6)

    # ---------------- analytic boundary nodes ---------------- #
    def boundary_nodes(self, gamma: np.ndarray) -> np.ndarray:
        """[K, M, 3] world-frame surface samples; smooth in (x, y, yaw, len)."""
        W = world()
        if self._h_fn is None:
            self._h_fn = W.make_terrain()
        g = np.asarray(gamma, np.float32).reshape(-1, 4)
        out = np.empty((g.shape[0], BOUNDARY_TEMPLATE.shape[0], 3), np.float32)
        for k, (cx, cy, yaw, hl) in enumerate(g):
            he = np.array([hl, W.BARRIER_HALF_TH, W.BARRIER_HALF_H], np.float32)
            cz = W.wall_z(self._h_fn, cx, cy, yaw, hl, W.BARRIER_HALF_H)
            a = np.deg2rad(yaw)
            R = np.array([[np.cos(a), -np.sin(a), 0.0],
                          [np.sin(a), np.cos(a), 0.0],
                          [0.0, 0.0, 1.0]], np.float32)
            out[k] = np.array([cx, cy, cz], np.float32) \
                + (BOUNDARY_TEMPLATE * he) @ R.T
        return out
