"""PARTS axis builder — dam-break surge, segment count is the axis.

Disaster: the dam-break of ``benchmarks/ptv/world.py``: a water block on
the plateau channel head (SRC_LO/SRC_HI/SRC_DEPTH), released with SRC_KICK,
E_WATER = 400, FRICTION = 0.22, n_grid = 64, gravity 49. N ≈ 4998 at
seed 0; per-record jitter seeds and wall-overlap rejection move it only
slightly (guarded below). Horizon 170 (150 + 20 settle frames).

Train regimes: flood_k0 (K=0) / single_k1 (K=1) / pair_k2 (K=2) /
composed_k3 (K=3), K_max = 8 (segment count is what grows at test time; the
test specs come from ``benchmarks/ptv/testspecs.py``). Reference designs for
the 20% ``sample_near`` enrichment: contiguous windows of the 8-segment
reference chain ``W.V3_BARRIERS``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..design_space import world
from ..spec import PtVRecord, SceneSpec
from . import _common as C

AXIS = "parts"
HORIZON = 170
K_MAX = 8
N_REF = 4998                    # measured N (seed 0, no intruding walls)
N_TOL_WARN = 0.02               # the benchmark's 2% band
N_TOL_FAIL = 0.05               # hard stop — something is wrong
MAX_N_CAP = 5400                # sim particle budget (N_REF + headroom)

_REFS: Optional[Dict[int, List]] = None


def _refs() -> Dict[int, List]:
    global _REFS
    if _REFS is None:
        v3 = world().V3_BARRIERS
        _REFS = {2: C.contiguous_windows("v3", v3, 2),
                 3: C.contiguous_windows("v3", v3, 3)}
    return _REFS


def build(regime: str, seed: int, rng: np.random.Generator, *,
          horizon_override: Optional[int] = None, arch: str = "cuda",
          smoke: bool = False) -> SceneSpec:
    refs = _refs()
    gamma, tag, extra = C.sample_design(AXIS, regime, seed, rng,
                                        refs[2], refs[3])
    if smoke:
        extra = {**extra, "smoke": True}
    return SceneSpec(
        axis=AXIS, regime=regime,
        horizon=int(horizon_override or HORIZON), seed=int(seed),
        disaster={"kind": "dam_break"},
        gamma=gamma, k_max=K_MAX,
        sim=C.sim_params(arch), sample_tag=tag, extra=extra)


def simulate(spec: SceneSpec) -> PtVRecord:
    assert spec.axis == AXIS and spec.disaster.get("kind") == "dam_break"
    W = world()
    h = W.make_terrain()
    shapes = C.build_shapes_for(spec, h)
    # source block: W.seed_on_terrain (z anchored on the terrain,
    # rejecting points that overlap a solid)
    water = W.seed_on_terrain(h, W.SRC_LO, W.SRC_HI, W.SRC_DEPTH, shapes,
                              lift=0.0, seed=int(spec.seed))
    N = len(water)
    dev = abs(N - N_REF) / N_REF
    if dev > N_TOL_FAIL:
        raise RuntimeError(f"parts seeding N={N} deviates {dev:.1%} from "
                           f"reference {N_REF} (scene {spec.scene_id()})")
    if dev > N_TOL_WARN:
        print(f"[parts] WARN N={N} is {dev:.1%} from {N_REF} "
              f"(design intrudes into the source block?) "
              f"scene={spec.scene_id()}", flush=True)
    pos, active, finite = C.run_rollout(spec, shapes, water, W.SRC_KICK,
                                        per_frame=None, cap=MAX_N_CAP)
    metrics = C.compute_metrics(pos, active, shapes, finite)
    metrics["n_seed"] = int(N)
    return C.make_record(spec, pos, active, metrics)
