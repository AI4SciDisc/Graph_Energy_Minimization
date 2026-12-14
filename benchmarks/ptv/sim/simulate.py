"""``simulate_test``: the true-simulator rollout of one PtV TEST spec, dispatched per axis (taichi; env ptv_sim).

``benchmarks/ptv/testspecs.py`` re-exports it, so ``testspecs.simulate_test`` (used by ``sim/rerun.py``) is this
function. The axis modules keep ONE cached MLSMPMSim per process (``axes/_common.get_sim``).
"""
from __future__ import annotations

from benchmarks.ptv.axes import _common as C
from benchmarks.ptv.axes import material as MX
from benchmarks.ptv.axes import parts as PX
from benchmarks.ptv.axes import scale as SX
from benchmarks.ptv.axes import time as TX
from benchmarks.ptv.design_space import world
from benchmarks.ptv.spec import SceneSpec


def simulate_test(spec: SceneSpec):
    """Axis dispatch. scale bypasses SX.simulate (its 1x-exactness assert)
    but uses the same _common machinery + the tier's exact-N assert."""
    if spec.axis == "parts":
        return PX.simulate(spec)
    if spec.axis == "time":
        return TX.simulate(spec)
    if spec.axis == "material":
        return MX.simulate(spec)
    assert spec.axis == "scale"
    W = world()
    h = W.make_terrain()
    shapes = C.build_shapes_for(spec, h)
    pf = SX._per_frame(spec)
    lo, hi, zjit = SX._inlet(spec)
    water = W.emitter_seed(h, pf, lo_xy=lo, hi_xy=hi,
                           lift=W.STORM_INLET_LIFT, zjit=zjit,
                           seed=int(spec.seed))
    assert len(water) == int(pf.sum()), (len(water), int(pf.sum()))
    if spec.horizon >= SX.EMIT_FRAMES:       # N = 5040 * tier by construction
        n_exact = int(spec.disaster["rate"]) * SX.EMIT_FRAMES
        assert len(water) == n_exact, (len(water), n_exact)
    pos, active, finite = C.run_rollout(spec, shapes, water, W.STORM_EMIT_V,
                                        per_frame=pf, cap=len(water))
    assert int(active[-1]) == len(water)
    metrics = C.compute_metrics(pos, active, shapes, finite)
    return C.make_record(spec, pos, active, metrics)
