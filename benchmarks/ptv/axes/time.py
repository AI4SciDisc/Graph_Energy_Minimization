"""TIME axis builder — StormHorizon: constant storm, the horizon is the axis.

EXPERIMENTAL: not one of the paper's axes and not reported as a main result.

Disaster: the standard upper-valley
storm inlet emits 12 particles/frame on frames 0..T-31 (SETTLE_TAIL = 30
emission-free frames close the horizon), velocity STORM_EMIT_V. T = 150 for
ALL train regimes (the axis grows T only at test time,
``benchmarks/ptv/testspecs.py``), so every train record has exactly
N = 12 * 120 = 1440 particles.

Budget: the reduced caps (K_max = 4, half_len <= 0.0725). Reference designs
for the 20% ``sample_near`` enrichment (``references/time.py``): the T=150
sweep winner TRAIN_BARRIERS (the 2-segment detention dam) and contiguous
windows of the T=600 sweep winner ADAPTED_BARRIERS (deflector chain +
leak-band wall).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..design_space import world
from ..spec import PtVRecord, SceneSpec
from . import _common as C

AXIS = "time"
HORIZON = 150                   # all train regimes
RATE = 12
SETTLE_TAIL = 30
K_MAX = 4
MAX_N_CAP = RATE * HORIZON      # generous cap; actual N = RATE * (T - 30)

_REFS: Optional[Dict[int, List]] = None


def _refs() -> Dict[int, List]:
    global _REFS
    if _REFS is None:
        from ..references import time as DT      # constants only
        _REFS = {
            2: (C.contiguous_windows("train", DT.TRAIN_BARRIERS, 2)
                + C.contiguous_windows("adapted", DT.ADAPTED_BARRIERS, 2)),
            3: C.contiguous_windows("adapted", DT.ADAPTED_BARRIERS, 3),
        }
    return _REFS


def build(regime: str, seed: int, rng: np.random.Generator, *,
          horizon_override: Optional[int] = None, arch: str = "cuda",
          smoke: bool = False) -> SceneSpec:
    refs = _refs()
    gamma, tag, extra = C.sample_design(AXIS, regime, seed, rng,
                                        refs[2], refs[3])
    if smoke:
        extra = {**extra, "smoke": True}
    T = int(horizon_override or HORIZON)
    return SceneSpec(
        axis=AXIS, regime=regime, horizon=T, seed=int(seed),
        disaster={"kind": "emitter", "rate": RATE,
                  "emit_lo": 0, "emit_hi": int(max(T - SETTLE_TAIL, 1) - 1)},
        gamma=gamma, k_max=K_MAX,
        sim=C.sim_params(arch), sample_tag=tag, extra=extra)


def _per_frame(spec: SceneSpec) -> np.ndarray:
    d = spec.disaster
    pf = np.zeros(int(spec.horizon), dtype=int)
    pf[int(d["emit_lo"]): int(d["emit_hi"]) + 1] = int(d["rate"])
    return pf


def simulate(spec: SceneSpec) -> PtVRecord:
    assert spec.axis == AXIS and spec.disaster.get("kind") == "emitter"
    W = world()
    h = W.make_terrain()
    shapes = C.build_shapes_for(spec, h)
    pf = _per_frame(spec)
    # standard inlet (STORM_INLET_LO/HI, lift 0.04, zjit 0.020); seeding is
    # design-independent — the inlet hovers above terrain and walls.
    water = W.emitter_seed(h, pf, seed=int(spec.seed))
    assert len(water) == int(pf.sum()), (len(water), int(pf.sum()))
    pos, active, finite = C.run_rollout(spec, shapes, water, W.STORM_EMIT_V,
                                        per_frame=pf, cap=MAX_N_CAP)
    assert int(active[-1]) == len(water), "final active != emitted total"
    metrics = C.compute_metrics(pos, active, shapes, finite)
    return C.make_record(spec, pos, active, metrics)
