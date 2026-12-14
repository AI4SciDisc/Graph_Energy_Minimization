"""MATERIAL axis builder — SpringMelt lanes: material identity is the axis.

Builds the SpringMelt world of ``melt_world.py`` (true-liquid regime)
against the ``benchmarks/ptv/spec.py`` contracts. The axis claim:
pairwise-trained material combinations compose to the unseen TERNARY scene.
In the liquid regime distinctness/composition live in DESTINATION FLUXES
and arrival timing, not centres of mass — so
per-material village/basin/past-wall fractions are first-class metrics.

Regimes (this axis replaces the water-axis regime ladder):
    mat_single  one material's lanes-only flood, 3 materials x 200 records,
                K in {0, 1} designs            -> E_flow / E_material stage
    mat_pair    two-material lane scenes, 3 combos x 500 records, random
                K <= 2 designs; every 5th record (exact 20%) jitters the
                2-segment reference MELT_CHAIN (sample_tag="near_demo")
    test        the ternary composed instance (spec-only; gamma=None also
                doubles as the do-nothing rollout spec)

Physics: T=240, at-rest lane release, E=300, friction 0.30, all three
material IDs on the fluid branch (material_constitutive=(0,0,0)); rheology
(visc, rho) = water (0.00, 1.00) / debris "rock" (0.01, 1.80) / slush
"snow" (0.03, 0.90) with a per-record +-15% multiplicative jitter on the
PRESENT non-water materials — the continuous ``material_params``
conditioning the energy model reads. Water is pinned at exactly (0.0, 1.0).
Jittered values are stored in ``spec.disaster["rheology"]``.

Seeding: per-role lane rng seed = ROLE_SEED[role] + 16 * spec.seed, so
seed=0 reproduces the lane sets of ``melt_world.py``. Seeds vary ONLY
stochastic seeding; world geometry is fixed.

Interface (mirrors parts/time/scale):
    build(regime, seed, rng, *, horizon_override=None, arch="cuda",
          smoke=False) -> SceneSpec
    simulate(spec) -> PtVRecord

Generation driver (``benchmarks/ptv/datagen.py`` covers the water axes
only; this module is its own driver for the material regimes — same CLI
semantics, same ``benchmarks/ptv/io.py`` writer/manifest/resume
contract). From the repository root::

    python -m benchmarks.ptv.axes.material --regime mat_single \
        --start 0 --count 600 --arch cuda --out <ptv_v1>
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..design_space import DesignSpace, world
from ..spec import PtVRecord, SceneSpec
from . import _common as C

AXIS = "material"
HORIZON = 240
K_MAX = 4
MAX_N_CAP = 12000               # ternary N = 11103; pairs/singles below
RHEO_JITTER = 0.15              # +-15% multiplicative on (visc, rho)
SEED_STRIDE = 16                # per-role lane seed = ROLE_SEED + 16*seed
ROLES = ("water", "rock", "snow")            # particle birth order
PAIR_KEYS = ("pair_watersand", "pair_watersnow", "pair_snowsand")
REGIMES = ("mat_single", "mat_pair", "test")
TRAIN_VOLUMES = {"mat_single": 600, "mat_pair": 1500}

_M = None


def melt():
    """The ``melt_world`` module, imported lazily (single source of the
    axis's lane geometry, rheology constants, and per-material metrics)."""
    global _M
    if _M is None:
        from . import melt_world as M
        _M = M
    return _M


def sim_params(arch: str) -> Dict:
    """The SpringMelt solver parameterization (differs from the water axes:
    E=300, friction 0.30, every material ID on the fluid branch)."""
    M, W = melt(), world()
    return {
        "engine": "mls_mpm",
        "n_grid": int(W.N_GRID),
        "dt": 1.0e-4,
        "steps_per_frame": 20,
        "E": float(M.E_MELT),
        "nu": 0.2,
        "gravity": 49.0,
        "solid_friction": float(M.FRICTION),
        "constitutive": list(M.FLUID_ALL),
        "arch": arch,
    }


def canonical_rheology() -> Dict[str, List[float]]:
    M = melt()
    return {r: [float(M.VISC[r]), float(M.RHO[r])] for r in ROLES}


def _jittered_rheology(rng: np.random.Generator,
                       present: List[str]) -> Dict[str, List[float]]:
    """+-15% multiplicative jitter on (visc, rho) of the PRESENT non-water
    materials; water pinned at exactly (0.0, 1.0); absent materials keep
    the canonical constants (they still fill the engine's 3-tuple)."""
    M = melt()
    rhe = canonical_rheology()
    for role in ("rock", "snow"):                # fixed draw order
        if role in present:
            v = float(M.VISC[role]) * float(rng.uniform(1 - RHEO_JITTER,
                                                        1 + RHEO_JITTER))
            r = float(M.RHO[role]) * float(rng.uniform(1 - RHEO_JITTER,
                                                       1 + RHEO_JITTER))
            rhe[role] = [round(v, 6), round(r, 6)]
    rhe["water"] = [0.0, 1.0]
    return rhe


# ----------------------------------------------------------------------- #
# build
# ----------------------------------------------------------------------- #
TEST_TIERS = ("ternary", "pair")


def build(regime: str, seed: int, rng: Optional[np.random.Generator] = None,
          *, horizon_override: Optional[int] = None, arch: str = "cuda",
          smoke: bool = False, tier: str = "ternary") -> SceneSpec:
    """Sample one MATERIAL-axis scene spec (deterministic in ``seed``).

    ``tier`` applies to the test regime only: ``"ternary"`` (the axis's
    composed instance) or ``"pair"`` (the seen two-material compositions
    as a test tier, scenes cycled from PAIR_KEYS by seed, canonical
    rheology, gamma=None)."""
    M = melt()
    rng = np.random.default_rng(seed) if rng is None else rng
    ds = DesignSpace(AXIS)
    extra: Dict = {}
    index = seed - C.base_seed(AXIS, regime)     # record seed = base + index
    if regime == "mat_single":
        role = ROLES[index % 3]
        scene = f"single_{role}"
        materials = [role]
        if (index // 3) % 2:                     # exact 50/50 K in {0, 1}
            gamma, tag = ds.sample(rng, 1), "uniform"
        else:
            gamma, tag = None, "none"
    elif regime == "mat_pair":
        scene = PAIR_KEYS[index % 3]
        materials = list(M.SCENE_ROLES[scene])
        if index % C.NEAR_EVERY == 0:            # exact 20% ref enrichment
            gamma = ds.sample_near(
                rng, np.asarray(M.MELT_CHAIN, np.float32))
            assert ds.check(gamma), (regime, seed, gamma)
            tag, extra = "near_demo", {"ref": "melt_chain"}
        else:
            gamma = ds.sample(rng, int(rng.integers(1, 3)))
            tag = "uniform"
    elif regime == "test":
        assert tier in TEST_TIERS, (tier, TEST_TIERS)
        if tier == "pair":
            scene = PAIR_KEYS[int(seed) % 3]
            extra = {"tier": "pair", "scene": scene}
        else:
            scene = "ternary_melt"
            extra = {"tier": "ternary"}
        materials = list(M.SCENE_ROLES[scene])
        gamma, tag = None, "none"
    else:
        raise ValueError(f"material axis has no regime {regime!r}")

    if smoke:
        extra = {**extra, "smoke": True}
    rhe = (canonical_rheology() if regime == "test"
           else _jittered_rheology(rng, materials))
    return SceneSpec(
        axis=AXIS, regime=regime,
        horizon=int(horizon_override or HORIZON), seed=int(seed),
        disaster={"kind": "lanes", "scene": scene, "materials": materials,
                  "rheology": rhe},
        gamma=gamma, k_max=K_MAX,
        sim=sim_params(arch), sample_tag=tag, extra=extra)


# ----------------------------------------------------------------------- #
# simulate
# ----------------------------------------------------------------------- #
def _seed_lanes(spec: SceneSpec, h_fn, shapes) -> Dict[str, np.ndarray]:
    """Lane seeding via the world's seeders; per-role rng seed offset by
    the record seed (seed=0 == the lane sets of ``melt_world.py``)."""
    M, W = melt(), world()
    parts = {}
    for role in spec.disaster["materials"]:
        lo, hi = M.lane_region(role)
        s = int(M.ROLE_SEED[role] + SEED_STRIDE * spec.seed)
        if role == "water":              # flat-topped pond in the lane
            parts[role] = W.seed_on_terrain(h_fn, lo, hi, M.DEPTHS[role],
                                            shapes, seed=s)
        else:                            # terrain-following drape
            parts[role] = M.seed_drape(h_fn, lo, hi, M.DEPTHS[role], shapes,
                                       seed=s)
    return parts


def simulate(spec: SceneSpec) -> PtVRecord:
    """True-simulator rollout of ``spec``; returns a validated PtVRecord."""
    from ..sim.runner import MATERIALS, rasterize

    assert spec.axis == AXIS and spec.disaster.get("kind") == "lanes"
    M, W = melt(), world()
    T = int(spec.horizon)
    chain = ([tuple(float(v) for v in row) for row in spec.gamma]
             if spec.K else [])

    h_fn = W.make_terrain()
    shapes = W.build_shapes(h_fn, chain)
    parts = _seed_lanes(spec, h_fn, shapes)
    roles = [r for r in ROLES if r in parts and len(parts[r])]
    x0 = np.concatenate([parts[r] for r in roles]).astype(np.float32)
    mat32 = np.concatenate(
        [np.full(len(parts[r]), MATERIALS[M.ROLE_MAT[r][0]], np.int32)
         for r in roles])
    N = len(x0)
    v0 = np.zeros_like(x0)               # at-rest release (M.V_REST)

    rhe = spec.disaster["rheology"]
    visc = {r: float(rhe[r][0]) for r in ROLES}
    rho = {r: float(rhe[r][1]) for r in ROLES}
    visc_t, rho_t = M.rheology_tuples(visc, rho, dt=float(spec.sim["dt"]))

    sim = C.get_sim(spec, N, MAX_N_CAP)
    # get_sim's cache key ignores material params — upload them per record
    # (the fluidized branch + this record's jittered rheology).
    sim.set_material_params(tuple(spec.sim["constitutive"]), rho_t, visc_t)
    mask, normals = rasterize(shapes, W.N_GRID)
    sim.set_solids(mask, normals)
    sim.set_particles(x0, v0, mat32)

    pos = np.zeros((T, N, 3), np.float32)
    pos[0] = x0
    finite = True
    for t in range(1, T):                # same frame loop as run_demo
        for _ in range(int(spec.sim["steps_per_frame"])):
            sim.step()
        xs, _ = sim.get_full_state(N)
        if not np.isfinite(xs).all():
            finite = False
            xs = np.nan_to_num(xs)
        pos[t] = xs
    active = np.full(T, N, np.int32)
    mat8 = mat32.astype(np.int8)

    roles_codes = {r: int(MATERIALS[M.ROLE_MAT[r][0]]) for r in roles}
    metrics = C.compute_metrics(pos, active, shapes, finite)
    metrics.update(_material_metrics(pos, mat8, active, shapes, roles_codes,
                                     h_fn, chain))
    bnodes = (DesignSpace(AXIS).boundary_nodes(spec.gamma)
              if spec.K else None)
    rec = PtVRecord(spec=spec, positions=np.ascontiguousarray(pos),
                    material=mat8, active=active,
                    boundary_nodes=bnodes, metrics=metrics)
    errs = rec.validate()
    assert not errs, (AXIS, spec.regime, spec.scene_id(), errs)
    return rec


# ----------------------------------------------------------------------- #
# metrics (destination fluxes are the observables)
# ----------------------------------------------------------------------- #
def _material_metrics(pos, mat8, active, shapes, roles_codes, h_fn,
                      chain) -> Dict:
    """The material-axis block ADDED to the common metrics: the per-material
    table of ``melt_world.material_metrics`` (called on a scratch bundle)
    plus the destination fluxes and the 1-cell validity rate."""
    from ..sim.runner import scene_sdf

    M, W = melt(), world()
    N = pos.shape[1]
    wall_x = chain[0][0] if chain else None
    with tempfile.TemporaryDirectory(prefix="ptv_mat_") as td:
        np.savez(Path(td) / "traj_full.npz", pos=pos, material=mat8,
                 active=active)
        mm = M.material_metrics(Path(td), shapes, roles_codes, h_fn,
                                wall_x=wall_x)
    final = pos[-1]
    sdf = scene_sdf(shapes)(final)
    wall_ref = wall_x if wall_x is not None else M.MELT_CHAIN[0][0]
    per = mm["per_material"]
    dest = {}
    for role, code in roles_codes.items():
        p = final[mat8 == code]
        dest[role] = {
            "village": per[role]["village_frac"],
            "basin": per[role]["basin_frac"],
            "past_wall": (round(float((p[:, 0] < wall_ref).mean()), 4)
                          if len(p) else 0.0),
            "arrival_median_frame": per[role]["arrival_median_frame"],
        }
    return {
        "pen_1cell": round(float((sdf < -1.0 / W.N_GRID).mean()), 5),
        "n_particles": int(N),
        "counts": {r: int((mat8 == c).sum())
                   for r, c in roles_codes.items()},
        "K": len(chain),
        "total_len": round(float(sum(2.0 * s[3] for s in chain)), 4),
        "destination_fluxes": dest,
        "per_material": per,
        "max_step_disp": mm["max_step_disp"],
        "late_comx_drift_10f": mm["late_comx_drift_10f"],
    }


# ----------------------------------------------------------------------- #
# generation driver (material regimes; mirrors benchmarks/ptv/datagen.py)
# ----------------------------------------------------------------------- #
def _main() -> None:
    from ..io import (append_manifest, iter_manifest, manifest_path,
                           save_record)

    from gem import paths as _gem_paths
    default_out = _gem_paths.ptv_data_root()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--regime", choices=["mat_single", "mat_pair"],
                    required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--arch", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--out", default=default_out, help="dataset ROOT")
    ap.add_argument("--horizon-override", type=int, default=None,
                    help="SMOKE ONLY: truncated horizon; marks "
                         "spec.extra['smoke']=true and refuses ptv_v1 roots")
    args = ap.parse_args()

    smoke = args.horizon_override is not None
    out = Path(args.out)
    if smoke and out.name == "ptv_v1":
        ap.error("--horizon-override records are smoke records; write them "
                 "to a scratch root, never into ptv_v1")

    base = C.base_seed(AXIS, args.regime)
    done = {row["scene_id"] for row in iter_manifest(
        manifest_path(out, AXIS))}
    print(f"[gen {AXIS}/{args.regime}] start={args.start} "
          f"count={args.count} base_seed={base} arch={args.arch} "
          f"smoke={smoke} out={out} (manifest holds {len(done)} ids)",
          flush=True)

    made = skipped = 0
    t0 = time.time()
    for index in range(args.start, args.start + args.count):
        seed = base + index
        rng = np.random.default_rng(seed)
        spec = build(args.regime, seed, rng,
                     horizon_override=args.horizon_override,
                     arch=args.arch, smoke=smoke)
        sid = spec.scene_id()
        if sid in done:
            skipped += 1
            continue
        t1 = time.time()
        rec = simulate(spec)
        wall = time.time() - t1
        gen = {"engine": "mpm", "arch": args.arch, "sim": spec.sim,
               "hostname": socket.gethostname(),
               "timestamp": datetime.now(timezone.utc).isoformat(
                   timespec="seconds"),
               "wall_s": round(wall, 2)}
        row = save_record(out, rec, gen)
        append_manifest(out, AXIS, row)
        done.add(sid)
        made += 1
        rate = made / max((time.time() - t0) / 60.0, 1e-9)
        m = rec.metrics
        print(f"[gen {AXIS}/{args.regime}] idx={index} {sid} "
              f"K={row['K']} N={row['N']} T={row['T']} "
              f"scene={spec.disaster['scene']} tag={row['sample_tag']} "
              f"vp={row['village_peak']:.4f} bf={row['basin_final']:.4f} "
              f"dp={row['deep_pen']:.4f} p1c={m['pen_1cell']:.4f} "
              f"{wall:.1f}s ({rate:.1f} rec/min)", flush=True)

    total_min = (time.time() - t0) / 60.0
    print(json.dumps({
        "axis": AXIS, "regime": args.regime, "start": args.start,
        "count": args.count, "made": made, "skipped": skipped,
        "minutes": round(total_min, 2),
        "records_per_min": round(made / max(total_min, 1e-9), 2),
    }), flush=True)


if __name__ == "__main__":
    _main()
