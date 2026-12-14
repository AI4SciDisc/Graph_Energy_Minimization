"""PtV train-dataset generation driver (parts / time / scale axes).

One invocation generates ``--count`` records of one (axis, regime) starting
at index ``--start``. Determinism: record seed = base_seed(axis, regime) +
index; the design, the seeding jitter, and (on cpu) the rollout follow from
the seed alone. Records whose scene_id is already in the axis manifest are
skipped, so interrupted or re-submitted runs resume for free.

Usage (repo root, ``ptv_sim`` env; GPU for real volumes, CPU for smoke)::

    python -m benchmarks.ptv.datagen --axis parts --regime single_k1 \
        --start 0 --count 400 --arch cuda --out $GEM_DATA_ROOT/ptv_v1

    # smoke (truncated horizon, spec.extra["smoke"]=true, NEVER into ptv_v1):
    python -m benchmarks.ptv.datagen --axis time --regime pair_k2 --start 0 \
        --count 3 --arch cpu --horizon-override 40 --out /tmp/ptv_smoke

Train volumes (per axis): flood_k0 600, single_k1 1000, pair_k2 1000,
composed_k3 400. The material axis has its own driver
(``python -m benchmarks.ptv.axes.material``); ``benchmarks/ptv/generate.py
records`` wraps both.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]

from benchmarks.ptv.axes import AXIS_MODULES, TRAIN_REGIMES, base_seed  # noqa: E402
from benchmarks.ptv.io import (  # noqa: E402
    append_manifest,
    iter_manifest,
    manifest_path,
    save_record,
)
from gem import paths as _gem_paths  # noqa: E402

DEFAULT_OUT = _gem_paths.ptv_data_root()
TRAIN_VOLUMES = {"flood_k0": 600, "single_k1": 1000,
                 "pair_k2": 1000, "composed_k3": 400}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--axis", choices=sorted(AXIS_MODULES), required=True)
    ap.add_argument("--regime", choices=list(TRAIN_REGIMES), required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--arch", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--out", default=DEFAULT_OUT, help="dataset ROOT")
    ap.add_argument("--horizon-override", type=int, default=None,
                    help="SMOKE ONLY: truncated horizon; marks "
                         "spec.extra['smoke']=true and refuses ptv_v1 roots")
    args = ap.parse_args()

    smoke = args.horizon_override is not None
    out = Path(args.out)
    if smoke and out.name == "ptv_v1":
        ap.error("--horizon-override records are smoke records; write them "
                 "to a scratch root, never into ptv_v1")

    mod = AXIS_MODULES[args.axis]
    base = base_seed(args.axis, args.regime)
    done = {row["scene_id"] for row in iter_manifest(
        manifest_path(out, args.axis))}
    print(f"[gen {args.axis}/{args.regime}] start={args.start} "
          f"count={args.count} base_seed={base} arch={args.arch} "
          f"smoke={smoke} out={out} (manifest holds {len(done)} ids)",
          flush=True)

    made = skipped = 0
    t0 = time.time()
    for index in range(args.start, args.start + args.count):
        seed = base + index
        rng = np.random.default_rng(seed)
        spec = mod.build(args.regime, seed, rng,
                         horizon_override=args.horizon_override,
                         arch=args.arch, smoke=smoke)
        sid = spec.scene_id()
        if sid in done:
            skipped += 1
            continue
        t1 = time.time()
        rec = mod.simulate(spec)
        wall = time.time() - t1
        gen = {"engine": "mpm", "arch": args.arch, "sim": spec.sim,
               "hostname": socket.gethostname(),
               "timestamp": datetime.now(timezone.utc).isoformat(
                   timespec="seconds"),
               "wall_s": round(wall, 2)}
        row = save_record(out, rec, gen)
        append_manifest(out, args.axis, row)
        done.add(sid)
        made += 1
        rate = made / max((time.time() - t0) / 60.0, 1e-9)
        print(f"[gen {args.axis}/{args.regime}] idx={index} {sid} "
              f"K={row['K']} N={row['N']} T={row['T']} tag={row['sample_tag']} "
              f"vp={row['village_peak']:.4f} bf={row['basin_final']:.4f} "
              f"dp={row['deep_pen']:.4f} {wall:.1f}s ({rate:.1f} rec/min)",
              flush=True)

    total_min = (time.time() - t0) / 60.0
    print(json.dumps({
        "axis": args.axis, "regime": args.regime, "start": args.start,
        "count": args.count, "made": made, "skipped": skipped,
        "minutes": round(total_min, 2),
        "records_per_min": round(made / max(total_min, 1e-9), 2),
    }), flush=True)


if __name__ == "__main__":
    main()
