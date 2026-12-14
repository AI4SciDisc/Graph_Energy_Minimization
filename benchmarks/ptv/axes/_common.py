"""Shared machinery for the PtV axis builders (parts / time / scale).

Each axis module exposes ``build(regime, seed, rng) -> SceneSpec`` and
``simulate(spec) -> PtVRecord``; everything they share lives here:

* deterministic seed bases per (axis, regime);
* the design-sampling policy for the train regimes (uniform via
  ``DesignSpace.sample``; every 5th record of pair_k2/composed_k3 is a
  ``sample_near`` jitter around a reference design of the axis
  (``benchmarks/ptv/references``) — provenance in
  ``spec.sample_tag`` / ``spec.extra["ref"]``);
* ONE cached MLSMPMSim reused across records
  (``ti.init`` once per process, re-rasterize solids per design,
  ``set_particles`` per record, ``bump_active`` per frame for emitters);
* the frame loop, identical to ``sim.runner.run_demo``'s (frame 0 = initial
  state; per frame: bump THEN steps_per_frame substeps; record
  ``get_full_state(N)`` so parked emitter particles are stored too);
* the metrics block every record carries (active-aware region series).
"""

from __future__ import annotations

import hashlib
import time as _time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..design_space import DesignSpace, world
from ..spec import PtVRecord, SceneSpec

FRAME_DT = 1.0e-4 * 20          # sim seconds per saved frame (dt * steps_per_frame)

# Train regimes -> number of design units K.
K_FOR = {"flood_k0": 0, "single_k1": 1, "pair_k2": 2, "composed_k3": 3}
TRAIN_REGIMES = tuple(K_FOR)
NEAR_EVERY = 5                  # every 5th k2/k3 record jitters a reference design


def base_seed(axis: str, regime: str) -> int:
    """Stable per-(axis, regime) seed base; record seed = base + index."""
    h = hashlib.sha1(f"ptv_v1/{axis}/{regime}".encode()).digest()
    return int.from_bytes(h[:4], "big") % (2 ** 31 - 1)


def sim_params(arch: str) -> Dict:
    """The one solver parameterization all three water axes share."""
    W = world()
    return {
        "engine": "mls_mpm",
        "n_grid": int(W.N_GRID),
        "dt": 1.0e-4,
        "steps_per_frame": 20,
        "E": float(W.E_WATER),
        "nu": 0.2,
        "gravity": 49.0,
        "solid_friction": float(W.FRICTION),
        "arch": arch,
    }


# ----------------------------------------------------------------------- #
# design sampling (train regimes)
# ----------------------------------------------------------------------- #
def sample_design(axis: str, regime: str, seed: int, rng: np.random.Generator,
                  refs_k2: Sequence[Tuple[str, Sequence]],
                  refs_k3: Sequence[Tuple[str, Sequence]],
                  ) -> Tuple[Optional[np.ndarray], str, Dict]:
    """(gamma, sample_tag, extra) for one train record.

    Uniform-valid via ``DesignSpace.sample``; for pair_k2/composed_k3 every
    ``NEAR_EVERY``-th index (exact 20%) instead jitters one of the axis's
    reference designs via ``DesignSpace.sample_near``.
    """
    if regime not in K_FOR:
        raise ValueError(f"{regime}: not a train regime {TRAIN_REGIMES}")
    K = K_FOR[regime]
    if K == 0:
        return None, "uniform", {}
    ds = DesignSpace(axis)
    index = seed - base_seed(axis, regime)
    if K >= 2 and index % NEAR_EVERY == 0:
        refs = list(refs_k2 if K == 2 else refs_k3)
        name, ref = refs[int(rng.integers(len(refs)))]
        g = ds.sample_near(rng, np.asarray(ref, np.float32).reshape(-1, 4))
        assert ds.check(g), (axis, regime, name, g)
        return g, "near_demo", {"ref": name}
    g = ds.sample(rng, K)
    assert ds.check(g), (axis, regime, g)
    return g, "uniform", {}


def contiguous_windows(name: str, rows: Sequence, k: int
                       ) -> List[Tuple[str, List]]:
    """All contiguous k-row windows of a reference chain."""
    rows = [tuple(map(float, r)) for r in rows]
    return [(f"{name}[{i}:{i + k}]", rows[i:i + k])
            for i in range(len(rows) - k + 1)]


# ----------------------------------------------------------------------- #
# ONE simulator per process
# ----------------------------------------------------------------------- #
_SIM: Dict = {"key": None, "sim": None}


def get_sim(spec: SceneSpec, n_needed: int, cap: int):
    """Cached MLSMPMSim: rebuilt only when solver params / arch change or
    the particle budget grows. ``ti.init`` therefore runs once per process
    for a whole (axis, regime, chunk) generation run."""
    from ..sim.mpm import MLSMPMConfig, MLSMPMSim  # lazy taichi

    s = spec.sim
    key = (s["arch"], s["n_grid"], s["dt"], s["steps_per_frame"], s["E"],
           s["nu"], s["gravity"], s["solid_friction"])
    sim = _SIM["sim"]
    if sim is not None and _SIM["key"] == key and sim.max_particles >= n_needed:
        return sim
    cfg = MLSMPMConfig(
        dim=3, n_grid=int(s["n_grid"]), dt=float(s["dt"]),
        steps_per_frame=int(s["steps_per_frame"]), E=float(s["E"]),
        nu=float(s["nu"]), gravity=float(s["gravity"]),
        solid_friction=float(s["solid_friction"]),
        deterministic=(s["arch"] == "cpu"), arch=s["arch"])
    sim = MLSMPMSim(cfg, max_particles=max(int(n_needed), int(cap)))
    _SIM["key"] = key
    _SIM["sim"] = sim
    return sim


def build_shapes_for(spec: SceneSpec, h) -> List:
    """World + houses + basin dikes + the record's wall design."""
    W = world()
    barriers = ([] if spec.gamma is None
                else [tuple(map(float, r)) for r in spec.gamma])
    return W.build_shapes(h, barriers=barriers,
                          barrier_half_th=W.BARRIER_HALF_TH,
                          barrier_half_h=W.BARRIER_HALF_H)


def run_rollout(spec: SceneSpec, shapes: List, water: np.ndarray,
                velocity: Sequence[float],
                per_frame: Optional[np.ndarray], cap: int
                ) -> Tuple[np.ndarray, np.ndarray, bool]:
    """The frame loop on the cached sim.

    Returns (positions [T,N,3] f32, active [T] i32, finite).
    ``per_frame=None`` = dam-break (all N active from frame 0).
    """
    from ..sim.runner import rasterize

    W = world()
    sim = get_sim(spec, len(water), cap)
    mask, normals = rasterize(shapes, W.N_GRID)
    sim.set_solids(mask, normals)

    N = len(water)
    v0 = np.tile(np.asarray(velocity, np.float32).reshape(1, 3), (N, 1))
    mat32 = np.zeros(N, np.int32)                       # all water
    n0 = N if per_frame is None else int(per_frame[0])
    sim.set_particles(water, v0, mat32, n_active_init=n0)

    T = int(spec.horizon)
    pos = np.zeros((T, N, 3), np.float32)
    active = np.zeros(T, np.int32)
    pos[0] = water
    active[0] = n0
    finite = True
    spf = int(spec.sim["steps_per_frame"])
    for t in range(1, T):
        if per_frame is not None:
            sim.bump_active(int(per_frame[t]))
        for _ in range(spf):
            sim.step()
        xs, _ = sim.get_full_state(N)
        if not np.isfinite(xs).all():
            finite = False
            xs = np.nan_to_num(xs)
        pos[t] = xs
        active[t] = int(sim.n_active[None])
    return pos, active, finite


# ----------------------------------------------------------------------- #
# metrics (active-aware)
# ----------------------------------------------------------------------- #
def compute_metrics(pos: np.ndarray, active: np.ndarray, shapes: List,
                    finite: bool) -> Dict:
    from ..sim.runner import scene_sdf

    W = world()
    ts, v = W.region_series(pos, W.VILLAGE_REGION, active)
    _, b = W.region_series(pos, W.BASIN_REGION, active)

    final = pos[-1][: int(active[-1])]
    deep_pen = float((scene_sdf(shapes)(final) < -1.5 / W.N_GRID).mean()) \
        if len(final) else 0.0

    # terminal village-series slope over the last ~40 frames (series step 2)
    k = max(len(ts) - 21, 0)
    dv = float(v[-1] - v[k])
    dt_frames = float(ts[-1] - ts[k]) if len(ts) > 21 else 1.0

    # max per-frame speed on particles alive in both frames
    max_speed = 0.0
    for t in range(1, pos.shape[0]):
        na = int(min(active[t - 1], active[t]))
        if na:
            step = np.linalg.norm(pos[t, :na] - pos[t - 1, :na], axis=1).max()
            max_speed = max(max_speed, float(step) / FRAME_DT)

    return {
        "village_peak": round(float(v.max()), 6),
        "village_final": round(float(v[-1]), 6),
        "village_integral": round(float(v.mean()), 6),
        "village_peak_frame": int(ts[int(np.argmax(v))]),
        "basin_final": round(float(b[-1]), 6),
        "deep_pen": round(deep_pen, 6),
        "terminal_slope_per_frame": round(dv / max(dt_frames, 1.0), 8),
        "max_speed": round(max_speed, 3),
        "emitted_total": int(active[-1]),
        "finite": bool(finite),
    }


def make_record(spec: SceneSpec, pos: np.ndarray, active: np.ndarray,
                metrics: Dict) -> PtVRecord:
    bn = None
    if spec.K > 0:
        bn = DesignSpace(spec.axis).boundary_nodes(spec.gamma)
    rec = PtVRecord(
        spec=spec,
        positions=np.ascontiguousarray(pos, np.float32),
        material=np.zeros(pos.shape[1], np.int8),       # water everywhere
        active=np.ascontiguousarray(active, np.int32),
        boundary_nodes=bn,
        metrics=metrics)
    errs = rec.validate()
    assert not errs, (spec.axis, spec.regime, spec.scene_id(), errs)
    return rec


def timed_simulate(fn, spec: SceneSpec) -> Tuple[PtVRecord, float]:
    t0 = _time.time()
    rec = fn(spec)
    return rec, _time.time() - t0
