"""PtV test-instance specs for all four axes (spec-only JSONs).

Layout (FIXED)::

    <root>/<axis>/test/<tier>/<scene_id>.json
        {"spec": <SceneSpec.to_json() parsed>,
         "references": {
            "stale":   [[x, y, yaw, half_len], ...] | null,
            "adapted": [[x, y, yaw, half_len], ...] | null,
            "do_nothing_metrics": {...},     # THIS instance's K=0 rollout
            "reference_metrics": {...}}}     # stale/adapted rerun at seed 0
                                             # on the FORMAL horizon (tier-
                                             # level; duplicated per file)

Tiers (20 seeds each; seeds vary ONLY the stochastic seeding rng — the
dam-break block jitter / the emitter batches / the lane seeds — world
geometry fixed):

    parts     k4..k8   T=170 dam-break; k_max = tier. References: the
                       8-segment V3 protected chain as "adapted" for k8.
                       The K=0 rollout is IDENTICAL across tiers (only
                       k_max differs), so it is computed once per seed.
    time      T600     T=600, rate 12 (train T=150). References: stale =
                       TRAIN_BARRIERS (detention dam), adapted =
                       ADAPTED_BARRIERS (routing chain).
    scale     2x..6x   T=360, rate 21*n (train 1x). References: stale =
                       STALE_BARRIERS (1x optimum), adapted = per-tier
                       ADAPTED_BARRIERS.
    material  ternary  T=240 three-lane melt, canonical rheology.
                       Reference: the 2-segment MELT_CHAIN as "adapted".
              pair     the two-material training compositions as a test
                       tier (scenes cycled by seed); same reference.

Usage (repo root, ``ptv_sim`` env)::

    python -m benchmarks.ptv.testspecs --write-specs [--root R]   # CPU, fast
    python -m benchmarks.ptv.testspecs --run --axis scale --tier 6x \
        [--root R]                                    # GPU: fills metrics
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]

from benchmarks.ptv.axes import _common as C           # noqa: E402
from benchmarks.ptv.axes import material as MX         # noqa: E402
from benchmarks.ptv.axes import parts as PX            # noqa: E402
from benchmarks.ptv.axes import scale as SX            # noqa: E402
from benchmarks.ptv.axes import time as TX             # noqa: E402
from benchmarks.ptv.design_space import DesignSpace, world  # noqa: E402
from benchmarks.ptv.spec import SceneSpec              # noqa: E402
from gem import paths as _gem_paths  # noqa: E402

DEFAULT_ROOT = _gem_paths.ptv_data_root()
N_SEEDS = 20
ARCH = "cuda"                    # baked into the test spec's sim dict

PARTS_TIERS = ("k4", "k5", "k6", "k7", "k8")
SCALE_TIERS = ("2x", "3x", "4x", "5x", "6x")
# material "pair": the two-material compositions seen in training as a
# test tier (scenes cycled from material.PAIR_KEYS by seed), next to the
# held-out ternary tier.
TIERS = {"parts": PARTS_TIERS, "time": ("T600",),
         "scale": SCALE_TIERS, "material": ("ternary", "pair")}


def _demo_time():
    from benchmarks.ptv.references import time as DT
    return DT


def _demo_volume():
    from benchmarks.ptv.references import scale as DV
    return DV


def _g(rows) -> List[List[float]]:
    return [[float(v) for v in r] for r in rows]


# ----------------------------------------------------------------------- #
# spec builders (one per axis; deterministic, spec-only)
# ----------------------------------------------------------------------- #
def build_test_spec(axis: str, tier: str, seed: int) -> SceneSpec:
    if axis == "parts":
        k = int(tier[1:])
        return SceneSpec(
            axis="parts", regime="test", horizon=PX.HORIZON, seed=int(seed),
            disaster={"kind": "dam_break"}, gamma=None, k_max=k,
            sim=C.sim_params(ARCH), sample_tag="none",
            extra={"tier": tier})
    if axis == "time":
        T = 600
        return SceneSpec(
            axis="time", regime="test", horizon=T, seed=int(seed),
            disaster={"kind": "emitter", "rate": TX.RATE, "emit_lo": 0,
                      "emit_hi": int(T - TX.SETTLE_TAIL - 1)},
            gamma=None, k_max=TX.K_MAX,
            sim=C.sim_params(ARCH), sample_tag="none",
            extra={"tier": tier})
    if axis == "scale":
        DV = _demo_volume()
        n = int(tier[0])
        dx, dy, zjit = DV.TIER_INLET[tier]
        return SceneSpec(
            axis="scale", regime="test", horizon=SX.HORIZON, seed=int(seed),
            disaster={"kind": "emitter", "rate": int(SX.RATE_1X * n),
                      "tier": n, "emit_lo": 0,
                      "emit_hi": int(SX.EMIT_FRAMES - 1),
                      "inlet": {"dx": dx, "dy": dy, "zjit": zjit}},
            gamma=None, k_max=SX.K_MAX,
            sim=C.sim_params(ARCH), sample_tag="none",
            extra={"tier": tier})
    if axis == "material":
        return MX.build("test", seed, arch=ARCH, tier=tier)
    raise ValueError(axis)


def references_for(axis: str, tier: str) -> Dict[str, Optional[List]]:
    """Stale/adapted reference designs (budget-checked)."""
    ds = DesignSpace(axis)
    if axis == "parts":
        adapted = _g(world().V3_BARRIERS) if tier == "k8" else None
        stale = None
    elif axis == "time":
        DT = _demo_time()
        stale, adapted = _g(DT.TRAIN_BARRIERS), _g(DT.ADAPTED_BARRIERS)
    elif axis == "scale":
        DV = _demo_volume()
        stale = _g(DV.STALE_BARRIERS)
        adapted = _g(DV.ADAPTED_BARRIERS[tier])
    else:                                        # material (ternary + pair)
        # MELT_CHAIN is the hand-designed chain for every melt scene (pair_*
        # and ternary alike), so it is the reference on the pair tier as
        # well
        stale, adapted = None, _g(MX.melt().MELT_CHAIN)
    for name, g in (("stale", stale), ("adapted", adapted)):
        if g is not None:
            assert ds.check(np.asarray(g, np.float32)), (axis, tier, name, g)
    return {"stale": stale, "adapted": adapted}


# ----------------------------------------------------------------------- #
# rollouts (do-nothing + references) — GPU mode
# ----------------------------------------------------------------------- #
def _with_gamma(spec: SceneSpec, gamma: Optional[Sequence]) -> SceneSpec:
    d = json.loads(spec.to_json())
    d["gamma"] = gamma
    return SceneSpec.from_json(json.dumps(d))


def _count_extras(rec) -> Dict:
    """Absolute-count metrics (emission tiers divide by a growing N)."""
    W = world()
    pos, active = rec.positions, rec.active
    ts, v = W.region_series(pos, W.VILLAGE_REGION, active)
    _, b = W.region_series(pos, W.BASIN_REGION, active)
    vc = v * active[ts]
    return {"village_peak_count": int(vc.max()),
            "village_final_count": int(vc[-1]),
            "basin_final_count": int(b[-1] * active[-1])}


# simulate_test lives in benchmarks/ptv/sim/simulate.py; re-exported here so that
# testspecs.simulate_test (used by sim/rerun.py) is the same function
from benchmarks.ptv.sim.simulate import simulate_test  # noqa: E402


def _metrics_of(spec: SceneSpec) -> Dict:
    import time as _t
    t0 = _t.time()
    rec = simulate_test(spec)
    m = dict(rec.metrics)
    if spec.axis in ("time", "scale"):
        m.update(_count_extras(rec))
    m["wall_s"] = round(_t.time() - t0, 1)
    print(f"    [{spec.axis}/{spec.extra.get('tier')}] seed={spec.seed} "
          f"K={spec.K} vp={m['village_peak']:.4f} vf={m['village_final']:.4f} "
          f"bf={m['basin_final']:.4f} slope={m['terminal_slope_per_frame']} "
          f"dp={m['deep_pen']:.4f} ({m['wall_s']}s)", flush=True)
    return m


# ----------------------------------------------------------------------- #
def tier_dir(root: Path, axis: str, tier: str) -> Path:
    return root / axis / "test" / tier


def write_specs(root: Path, axes: Sequence[str]) -> None:
    for axis in axes:
        for tier in TIERS[axis]:
            d = tier_dir(root, axis, tier)
            d.mkdir(parents=True, exist_ok=True)
            refs = references_for(axis, tier)
            n_new = 0
            for seed in range(N_SEEDS):
                spec = build_test_spec(axis, tier, seed)
                path = d / f"{spec.scene_id()}.json"
                if path.exists():        # keep any filled-in metrics
                    continue
                payload = {"spec": json.loads(spec.to_json()),
                           "references": {**refs,
                                          "do_nothing_metrics": None,
                                          "reference_metrics": None}}
                path.write_text(json.dumps(payload, sort_keys=True))
                n_new += 1
            print(f"[specs] {axis}/test/{tier}: {N_SEEDS} instances "
                  f"({n_new} new) -> {d}")


def run_metrics(root: Path, axis: str, tiers: Sequence[str]) -> None:
    """Fill do_nothing_metrics (per seed) + reference_metrics (seed 0) into
    the tier's spec JSONs. parts: the K=0 rollout is tier-independent, so
    it is computed once per seed and shared across tiers."""
    do_nothing_cache: Dict[int, Dict] = {}
    for tier in tiers:
        d = tier_dir(root, axis, tier)
        assert d.is_dir(), f"run --write-specs first ({d})"
        refs = references_for(axis, tier)
        # tier-level reference reruns at seed 0 on the formal horizon
        ref_metrics: Dict[str, Dict] = {
            "note": ("rerun at seed 0 on the formal horizon "
                     f"(T={build_test_spec(axis, tier, 0).horizon}, cuda)")}
        for name in ("stale", "adapted"):
            if refs[name] is not None:
                print(f"  [{axis}/{tier}] reference '{name}' "
                      f"K={len(refs[name])}", flush=True)
                ref_metrics[name] = _metrics_of(
                    _with_gamma(build_test_spec(axis, tier, 0), refs[name]))
        for seed in range(N_SEEDS):
            spec = build_test_spec(axis, tier, seed)
            path = d / f"{spec.scene_id()}.json"
            payload = json.loads(path.read_text())
            if axis == "parts" and seed in do_nothing_cache:
                dn = do_nothing_cache[seed]
            elif (payload["references"].get("do_nothing_metrics")
                    and axis == "parts"):
                dn = payload["references"]["do_nothing_metrics"]
                do_nothing_cache[seed] = dn
            elif payload["references"].get("do_nothing_metrics"):
                dn = payload["references"]["do_nothing_metrics"]
            else:
                dn = _metrics_of(spec)
                if axis == "parts":
                    do_nothing_cache[seed] = dn
            payload["references"]["do_nothing_metrics"] = dn
            payload["references"]["reference_metrics"] = ref_metrics
            path.write_text(json.dumps(payload, sort_keys=True))
        print(f"[metrics] {axis}/test/{tier} complete", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT))
    ap.add_argument("--write-specs", action="store_true",
                    help="write/refresh the spec-only JSONs (no simulation)")
    ap.add_argument("--run", action="store_true",
                    help="fill do-nothing + reference metrics (GPU node)")
    ap.add_argument("--axis", choices=sorted(TIERS), default=None)
    ap.add_argument("--tier", default=None)
    args = ap.parse_args()

    axes = [args.axis] if args.axis else sorted(TIERS)
    if args.write_specs:
        write_specs(args.root, axes)
    if args.run:
        for axis in axes:
            tiers = [args.tier] if args.tier else list(TIERS[axis])
            for t in tiers:
                assert t in TIERS[axis], (axis, t)
            run_metrics(args.root, axis, tiers)
    if not (args.write_specs or args.run):
        ap.error("nothing to do: pass --write-specs and/or --run")


if __name__ == "__main__":
    main()
