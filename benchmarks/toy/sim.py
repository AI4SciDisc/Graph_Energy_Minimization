"""The toy world: a D=2 "deflector" flood. numpy only -- never torch.

Particles fall under gravity (with drag) through the unit box from a source band at the top. A design is a set of up
to ``K_MAX`` straight deflector segments, one row each: ``(x, y, angle, length, active)``. A particle that hits a
segment slides along it (inelastic contact: the normal velocity is removed, gravity's tangential component keeps
it moving) and drops off its lower end. The floor at y = 0 stops particles. The objective is the fraction of
particles that end up inside the protected zone, the "village" box ``|x - village_x| <= village_w, y <= village_h``,
at the last frame: ``village_frac``, LOWER IS BETTER (the analogue of PtV's village flood metric). With no
deflectors the source stream lands on the village (the test scenes put the village under the source), so a good
design is a roof that shunts the stream sideways within the length budget ``BUDGET``.

Everything here is deterministic (a scene's spawn positions come from its seed), fp64 inside, fp32 out, and cheap:
one rollout of N = 64 particles over T = 24 frames with K <= 8 segments takes a few milliseconds.

    scene      make_scene(seed, K) -> dict (seed, src_x, src_w, village_x/w/h, N, T, k_max, K)
    design     numpy [K, 5] rows (x, y, angle [rad], length, active); rows with active <= 0 are ignored
    rollout    rollout(scene, design) -> positions [T, N, 2] float32 (frame 0 = spawn(scene))
    metric     village_frac(scene, positions) -> float in [0, 1]
    verifier   ToyVerifier (gem.benchmark.Verifier): reads a gem.verify.Submission, reruns every design, best-of-K_v

Layering: imports gem.verify only (stdlib + numpy); parses on python 3.9. The verifier is resolved from
``gem.registry.VERIFIERS["toy"] = "benchmarks.toy.sim:ToyVerifier"`` without importing the Benchmark class.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from gem.verify import Submission, VerifyResult, best_of, write_json_atomic

__all__ = [
    "K_MAX", "ROW_DIM", "X_LO", "X_HI", "Y_LO", "Y_HI", "HL_LO", "HL_HI", "BUDGET", "N_DEFAULT", "T_DEFAULT",
    "SRC_W", "SRC_Y", "VILLAGE_W", "VILLAGE_H", "GRAVITY", "DRAG", "THICK", "METRIC", "BENCH_NAME",
    "make_scene", "spawn", "segments", "rollout", "village_frac", "landed_frac", "do_nothing",
    "sample_design", "project_design", "check_design", "total_length", "random_baseline",
    "ToyVerifier",
]

BENCH_NAME = "toy"
METRIC = "village_frac"                 # lower is better

# ---- design space (benchmark form) ------------------------------------------------------------------------------
K_MAX = 8                               # rows of the diffusion state (the test tiers use K = 3 and K = 6)
ROW_DIM = 5                             # (x, y, angle, length, active)
X_LO, X_HI = 0.05, 0.95                 # segment centre x
Y_LO, Y_HI = 0.20, 0.85                 # segment centre y (above the village, below the source band)
HL_LO, HL_HI = 0.04, 0.16               # half-length -> length in [0.08, 0.32]
BUDGET = 0.90                           # total length budget: sum of lengths <= BUDGET (binds for K >= 3)

# ---- world -----------------------------------------------------------------------------------------------------------
N_DEFAULT, T_DEFAULT = 64, 24           # particles, frames (a particle falls the box in ~12 frames; T = 24 = 5 windows of 8 / 4)
SRC_W = 0.30                            # source band half-width around src_x: a WIDE flood (most of the box is in the stream,
                                        # so a deflector anywhere meets particles and a village needs a composed roof)
SRC_Y = (0.86, 0.98)                    # spawn heights
VILLAGE_W, VILLAGE_H = 0.15, 0.10       # the protected box: |x - village_x| <= w, y <= h
GRAVITY = 0.012                         # per frame^2 (box units): big frames, so that one frame's motion (~0.09) is well above
                                        # the diffusion's smallest noise level (sigma ~ 0.025 at level 1 of 100, cosine schedule)
DRAG = 0.12                             # v *= (1 - DRAG) per frame -> terminal speed GRAVITY (1 - DRAG) / DRAG ~ 0.088
THICK = 0.015                           # contact thickness of a segment


# ======================================================================================================== #
# scenes
# ======================================================================================================== #
def make_scene(seed: int, K: int = 0, *, N: int = N_DEFAULT, T: int = T_DEFAULT, k_max: int = K_MAX) -> Dict[str, Any]:
    """A scene from its seed: the source x, the village x (under the source, so the do-nothing flood hits it),
    and the sizes. ``K`` is the number of deflectors the scene is meant for (a tier / regime label, not physics)."""
    rng = np.random.default_rng([int(seed), 7])
    src_x = float(rng.uniform(0.42, 0.58))
    village_x = float(np.clip(src_x + rng.uniform(-0.12, 0.12), 0.20, 0.80))
    return {"seed": int(seed), "src_x": round(src_x, 6), "src_w": SRC_W, "village_x": round(village_x, 6),
            "village_w": VILLAGE_W, "village_h": VILLAGE_H, "N": int(N), "T": int(T), "k_max": int(k_max), "K": int(K)}


def spawn(scene: Mapping[str, Any]) -> np.ndarray:
    """Frame-0 positions [N, 2] (float64), a deterministic function of the scene seed."""
    rng = np.random.default_rng([int(scene["seed"]), 11])
    n = int(scene["N"])
    x = float(scene["src_x"]) + rng.uniform(-float(scene["src_w"]), float(scene["src_w"]), n)
    y = rng.uniform(SRC_Y[0], SRC_Y[1], n)
    return np.stack([np.clip(x, 0.0, 1.0), y], 1)


# ======================================================================================================== #
# designs
# ======================================================================================================== #
def _rows(design: Any) -> np.ndarray:
    if design is None:
        return np.zeros((0, ROW_DIM), np.float64)
    d = np.asarray(design, dtype=np.float64)
    if d.size == 0:
        return np.zeros((0, ROW_DIM), np.float64)
    if d.ndim != 2 or d.shape[1] != ROW_DIM:
        raise ValueError("design must be [K, %d] rows (x, y, angle, length, active), got %s" % (ROW_DIM, d.shape))
    return d


def segments(design: Any) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """``[(centre, tangent, normal, half_length), ...]`` of the ACTIVE rows."""
    out = []
    for x, y, a, ln, act in _rows(design):
        if act <= 0.0:
            continue
        t = np.array([math.cos(a), math.sin(a)])
        n = np.array([-t[1], t[0]])
        out.append((np.array([x, y]), t, n, 0.5 * float(ln)))
    return out


def total_length(design: Any) -> float:
    d = _rows(design)
    return float(sum(ln for _, _, _, ln, act in d if act > 0.0))


def project_design(design: Any) -> np.ndarray:
    """Clip every row into the design box and rescale the lengths when the budget is exceeded (the numpy twin of
    ``gem.sample.project_rows`` on decoded rows)."""
    d = _rows(design).copy()
    if d.shape[0] == 0:
        return d
    d[:, 0] = np.clip(d[:, 0], X_LO, X_HI)
    d[:, 1] = np.clip(d[:, 1], Y_LO, Y_HI)
    d[:, 2] = np.arctan2(np.sin(d[:, 2]), np.cos(d[:, 2]))
    d[:, 3] = np.clip(d[:, 3], 2.0 * HL_LO, 2.0 * HL_HI)
    d[:, 4] = (d[:, 4] > 0.0).astype(np.float64)
    tot = float((d[:, 3] * d[:, 4]).sum())
    if tot > BUDGET:
        d[:, 3] = d[:, 3] * (BUDGET / tot)
    return d


def check_design(design: Any, k_max: int = K_MAX, tol: float = 1e-6) -> bool:
    """Bounds, budget, finiteness and K <= k_max. Lengths must be positive and <= 2 HL_HI; the sampling floor 2 HL_LO is
    NOT enforced here because the budget rescale of ``project_design`` / ``gem.sample.project_rows`` legitimately
    shortens rows below it (PtV's DesignSpace.project_budget dips below its floor the same way)."""
    try:
        d = _rows(design)
    except ValueError:
        return False
    if d.shape[0] > int(k_max) or not np.isfinite(d).all():
        return False
    act = d[:, 4] > 0.0
    if int(act.sum()) == 0:
        return True                             # an all-inactive design is the empty design: valid
    a = d[act]
    ok = ((a[:, 0] >= X_LO - tol) & (a[:, 0] <= X_HI + tol) & (a[:, 1] >= Y_LO - tol) & (a[:, 1] <= Y_HI + tol)
          & (a[:, 3] > 0.0) & (a[:, 3] <= 2.0 * HL_HI + tol)).all()
    return bool(ok) and float(a[:, 3].sum()) <= BUDGET + tol


def sample_design(rng: np.random.Generator, k: int, scene: Optional[Mapping[str, Any]] = None,
                  x_spread: Optional[float] = None) -> np.ndarray:
    """``k`` random valid rows: uniform over the design box (the random-search baseline), or -- with ``scene`` and
    ``x_spread`` -- with centres x ~ N(src_x, x_spread) clipped (the stream-biased placement the training records use,
    so that the deflectors actually meet the stream). Lengths are rescaled into the budget."""
    k = int(k)
    if k == 0:
        return np.zeros((0, ROW_DIM), np.float64)
    if scene is not None and x_spread:
        x = np.clip(float(scene["src_x"]) + rng.normal(0.0, float(x_spread), k), X_LO, X_HI)
    else:
        x = rng.uniform(X_LO, X_HI, k)
    y = rng.uniform(Y_LO, Y_HI, k)
    ang = rng.uniform(-math.pi, math.pi, k)
    ln = 2.0 * rng.uniform(HL_LO, HL_HI, k)
    d = np.stack([x, y, ang, ln, np.ones(k)], 1)
    return project_design(d)


# ======================================================================================================== #
# dynamics
# ======================================================================================================== #
def rollout(scene: Mapping[str, Any], design: Any = None, T: Optional[int] = None,
            return_landed: bool = False) -> Any:
    """Explicit integration of the deflector world: ``positions [T, N, 2]`` float32 (and the landed mask [N] bool).

    Per frame: v_y -= GRAVITY; v *= (1 - DRAG); q = p + v; for every active segment a particle whose new position is
    within the segment's span (|u| <= half-length) and on or past its contact plane on the side it started from is
    put back on that plane and loses its normal velocity (it slides); the walls x in [0, 1] stop lateral motion; the
    floor y <= 0 lands the particle (frozen from then on)."""
    T = int(T if T is not None else scene["T"])
    p = spawn(scene)
    n = p.shape[0]
    v = np.zeros_like(p)
    landed = np.zeros(n, dtype=bool)
    out = np.zeros((T, n, 2), dtype=np.float32)
    out[0] = p
    segs = segments(design)
    for f in range(1, T):
        v[:, 1] -= GRAVITY
        v *= (1.0 - DRAG)
        v[landed] = 0.0
        q = p + v
        for c, t, nrm, hl in segs:
            d0 = p - c
            d1 = q - c
            w0 = d0 @ nrm
            w1 = d1 @ nrm
            u1 = d1 @ t
            side = np.where(w0 >= 0.0, 1.0, -1.0)
            hit = (~landed) & (np.abs(u1) <= hl) & (side * w1 <= THICK)
            if not hit.any():
                continue
            q[hit] = c + u1[hit, None] * t + (side[hit] * THICK)[:, None] * nrm
            vn = v[hit] @ nrm
            into = side[hit] * vn < 0.0
            v[hit] = v[hit] - (vn * into)[:, None] * nrm
        # walls
        lo = q[:, 0] < 0.0
        hi = q[:, 0] > 1.0
        q[lo, 0] = 0.0
        q[hi, 0] = 1.0
        v[lo | hi, 0] = 0.0
        # floor
        land = (~landed) & (q[:, 1] <= 0.0)
        q[land, 1] = 0.0
        v[land] = 0.0
        landed |= land
        q[landed & ~land] = p[landed & ~land]
        p = q
        out[f] = p
    if return_landed:
        return out, landed
    return out


def village_frac(scene: Mapping[str, Any], positions: np.ndarray) -> float:
    """Fraction of particles inside the village box at the last frame (lower is better)."""
    last = np.asarray(positions[-1], dtype=np.float64)
    inside = (np.abs(last[:, 0] - float(scene["village_x"])) <= float(scene["village_w"])) & (last[:, 1] <= float(scene["village_h"]))
    return float(inside.mean())


def landed_frac(positions: np.ndarray) -> float:
    return float((np.asarray(positions[-1])[:, 1] <= 1e-9).mean())


def do_nothing(scene: Mapping[str, Any], T: Optional[int] = None) -> float:
    """The village_frac of the empty design (the flood reference)."""
    return village_frac(scene, rollout(scene, None, T))


def random_baseline(scene: Mapping[str, Any], k: int, n: int, seed: int, T: Optional[int] = None
                    ) -> Tuple[List[np.ndarray], List[float]]:
    """``n`` uniform random designs of ``k`` rows and their village_frac (the verification-budget-parity baseline:
    the caller takes the best of the same K_v the method submits)."""
    rng = np.random.default_rng([int(seed), 23])
    designs = [sample_design(rng, k) for _ in range(int(n))]
    js = [village_frac(scene, rollout(scene, d, T)) for d in designs]
    return designs, js


# ======================================================================================================== #
# the verifier (gem.benchmark.Verifier; simulator side, torch-free)
# ======================================================================================================== #
class ToyVerifier:
    """Rerun every submitted design in the true (numpy) world and pick the best of K_v by ``village_frac``.

    Reads a ``gem.verify.Submission`` whose ``extra["scene"]`` is the scene dict (benchmarks/toy/design.py writes it)
    and whose designs are benchmark-form rows. Writes ``<out_dir>/verify.json`` (the VerifyResult) and
    ``<out_dir>/traj_best.npz`` (positions + rows of the best design)."""

    benchmark = BENCH_NAME
    env = "gem"                       # numpy only: the toy world runs in every env (gem.registry ENVS["toy"])
    metric = METRIC
    lower_is_better = True

    def verify(self, sub_path: Path, out_dir: Path, *, arch: str = "cpu", horizon_override: Optional[int] = None,
               write: bool = True) -> VerifyResult:
        sub = Submission.load(sub_path)
        scene = sub.extra.get("scene")
        if not isinstance(scene, Mapping):
            raise ValueError("%s: Submission.extra['scene'] is missing (benchmarks/toy/design.py writes it)" % sub_path)
        T = int(horizon_override) if horizon_override else int(scene["T"])
        metrics: List[Dict[str, Any]] = []
        best_pos: Optional[np.ndarray] = None
        best_rows: Optional[np.ndarray] = None
        for d in sub.designs:
            rows = _rows(d.get("design"))
            t0 = time.perf_counter()
            valid = bool(d.get("valid", True)) and check_design(rows, int(scene.get("k_max", K_MAX)))
            pos, landed = rollout(scene, rows, T, return_landed=True)
            j = village_frac(scene, pos)
            metrics.append({METRIC: j if valid else float("inf"), "village_frac_raw": j, "landed_frac": float(landed.mean()),
                            "valid": valid, "K": int((rows[:, 4] > 0).sum()) if rows.size else 0,
                            "total_length": round(total_length(rows), 6), "wall_s": round(time.perf_counter() - t0, 4),
                            "smoke": bool(horizon_override)})
            if best_pos is None or (metrics[-1][METRIC] < min(m[METRIC] for m in metrics[:-1])):
                best_pos, best_rows = pos, rows
        bi = best_of(metrics, METRIC, True) if metrics else 0
        res = VerifyResult(benchmark=BENCH_NAME, instance_id=sub.instance_id, method=sub.method, metric=METRIC,
                           lower_is_better=True, metrics=metrics, best_idx=int(bi), out_dir=str(out_dir),
                           extra={"scene": dict(scene), "T": T, "arch": arch, "do_nothing": do_nothing(scene, T),
                                  "checkpoint": sub.checkpoint, "sampler": dict(sub.sampler)})
        if write:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            write_json_atomic(out_dir / "verify.json", res.to_dict(), indent=1)
            if metrics:
                bp, br = rollout(scene, _rows(sub.designs[bi]["design"]), T), _rows(sub.designs[bi]["design"])
                np.savez_compressed(out_dir / "traj_best.npz", positions=bp, design=br.astype(np.float32),
                                    village_frac=np.float32(metrics[bi]["village_frac_raw"]))
        return res
