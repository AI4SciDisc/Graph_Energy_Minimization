"""SCALE axis builder — FloodVolume: emission rate (bodies) is the axis.

Disaster: the fixed storm site emits ``21 * tier`` particles/frame on frames
0..239, horizon 360 (120 drain frames), velocity STORM_EMIT_V. TRAIN is tier
1x ONLY: rate 21, the standard 1x inlet (0.08 x 0.12 footprint, zjit 0.020
== the world's STORM_INLET), so every full-horizon train record has exactly
N = 21 * 240 = 5040 particles by construction (asserted). Higher tiers are
test-time only (``benchmarks/ptv/testspecs.py``).

Budget: reduced caps (K_max = 4, half_len <= 0.0725). Reference designs for
the 20% ``sample_near`` enrichment: contiguous windows of
``references/scale.py: STALE_BARRIERS``, the 1x optimum of a design sweep
(at 1x stale IS adapted).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..design_space import world
from ..spec import PtVRecord, SceneSpec
from . import _common as C

AXIS = "scale"
HORIZON = 360
EMIT_FRAMES = 240
RATE_1X = 21
TIER = 1                        # train tier only
INLET_1X = {"dx": 0.08, "dy": 0.12, "zjit": 0.020}   # == W.STORM_INLET + zjit
K_MAX = 4
N_EXACT = RATE_1X * EMIT_FRAMES                      # 5040 by construction
MAX_N_CAP = N_EXACT + 60

_REFS: Optional[Dict[int, List]] = None


def _refs() -> Dict[int, List]:
    global _REFS
    if _REFS is None:
        from ..references import scale as DV     # constants only
        _REFS = {2: C.contiguous_windows("stale", DV.STALE_BARRIERS, 2),
                 3: C.contiguous_windows("stale", DV.STALE_BARRIERS, 3)}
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
        disaster={"kind": "emitter", "rate": RATE_1X * TIER, "tier": TIER,
                  "emit_lo": 0, "emit_hi": int(min(EMIT_FRAMES, T) - 1),
                  "inlet": dict(INLET_1X)},
        gamma=gamma, k_max=K_MAX,
        sim=C.sim_params(arch), sample_tag=tag, extra=extra)


def _per_frame(spec: SceneSpec) -> np.ndarray:
    d = spec.disaster
    pf = np.zeros(int(spec.horizon), dtype=int)
    pf[int(d["emit_lo"]): int(d["emit_hi"]) + 1] = int(d["rate"])
    return pf


def _inlet(spec: SceneSpec):
    """Inlet footprint centred on the fixed storm SITE."""
    W = world()
    d = spec.disaster["inlet"]
    site = ((W.STORM_INLET_LO[0] + W.STORM_INLET_HI[0]) / 2,
            (W.STORM_INLET_LO[1] + W.STORM_INLET_HI[1]) / 2)
    lo = (site[0] - d["dx"] / 2, site[1] - d["dy"] / 2)
    hi = (site[0] + d["dx"] / 2, site[1] + d["dy"] / 2)
    return lo, hi, float(d["zjit"])


def simulate(spec: SceneSpec) -> PtVRecord:
    assert spec.axis == AXIS and spec.disaster.get("kind") == "emitter"
    W = world()
    h = W.make_terrain()
    shapes = C.build_shapes_for(spec, h)
    pf = _per_frame(spec)
    lo, hi, zjit = _inlet(spec)
    water = W.emitter_seed(h, pf, lo_xy=lo, hi_xy=hi,
                           lift=W.STORM_INLET_LIFT, zjit=zjit,
                           seed=int(spec.seed))
    assert len(water) == int(pf.sum()), (len(water), int(pf.sum()))
    if spec.horizon >= EMIT_FRAMES:
        assert len(water) == N_EXACT, \
            f"emitted N {len(water)} != exact 1x count {N_EXACT}"
    pos, active, finite = C.run_rollout(spec, shapes, water, W.STORM_EMIT_V,
                                        per_frame=pf, cap=MAX_N_CAP)
    assert int(active[-1]) == len(water), "final active != emitted total"
    metrics = C.compute_metrics(pos, active, shapes, finite)
    return C.make_record(spec, pos, active, metrics)
