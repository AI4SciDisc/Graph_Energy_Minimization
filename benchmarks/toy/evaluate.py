#!/usr/bin/env python
"""Verify toy designs in the true (numpy) world and compare with the baselines. Env: gem (numpy only; runs in any env).

    python benchmarks/toy/evaluate.py --designs /path/to/designs --out /path/to/eval        # every submission of the run
    python benchmarks/toy/evaluate.py --designs /path/to/designs --out /path/to/eval --random-k 4 --seed 0
    python benchmarks/toy/evaluate.py --designs /path/to/designs --out /tmp/x --dry-run

For every ``<designs>/submissions/<instance_id>.json`` (benchmarks/toy/design.py) the ToyVerifier (benchmarks.toy.sim)
reruns the K_v submitted designs and picks the best by ``village_frac`` (lower is better); the two baselines are
``donothing`` (no deflectors) and ``random`` (``--random-k`` uniform designs of the same K drawn with the instance seed,
best-of and mean -- the same verification budget as GEM's K_v). Writes ``<out>/<instance_id>/verify.json`` +
``traj_best.npz`` (the best design's rollout) and ``<out>/summary.json`` with the per-instance table and
the means; prints the table. Default ``<out>`` = ``$GEM_RUNS_ROOT/eval/<basename of --designs>``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from gem import cli                                   # noqa: E402
from gem.verify import Submission, write_json_atomic  # noqa: E402
from benchmarks.toy import common as C                # noqa: E402
from benchmarks.toy import sim as S                   # noqa: E402

ENTRY, ENV = "evaluate", "gem"
METHODS = ("gem", "random", "donothing")


def build_parser():
    p = cli.parser(__doc__)
    g = p.add_argument_group("verify")
    g.add_argument("--designs", default=None, help="design run directory (<dir>/submissions/*.json)")
    g.add_argument("--instances", default=None, help="comma list of instance_id substrings")
    g.add_argument("--random-k", dest="random_k", type=int, default=None, help="random-search designs per instance (default K_v parity, 4)")
    g.add_argument("--horizon-override", dest="horizon_override", type=int, default=None, help="SMOKE ONLY: truncated horizon")
    return p


def _config_doc(args):
    return {"verify": C.section(C.load_config(args.config), "verify")}


def evaluate(designs: Path, out: Path, *, random_k: int, seed: int, ids=None, horizon_override=None) -> Dict[str, Any]:
    V = S.ToyVerifier()
    subs = sorted((designs / "submissions").glob("*.json"))
    if ids:
        subs = [p for p in subs if any(s in p.stem for s in ids)]
    if not subs:
        raise SystemExit("[toy.evaluate] no submissions under %s" % (designs / "submissions"))
    rows: List[Dict[str, Any]] = []
    for sp in subs:
        t0 = time.perf_counter()
        sub = Submission.load(sp)
        res = V.verify(sp, out / sub.instance_id, horizon_override=horizon_override)
        scene = res.extra["scene"]
        K = int(sub.extra.get("k") or scene.get("K") or 0)
        gem_all = [m["village_frac_raw"] for m in res.metrics]
        _, rj = S.random_baseline(scene, K, random_k, int(seed) * 1000 + int(scene["seed"]), horizon_override)
        row = {"instance_id": sub.instance_id, "tier": sub.extra.get("tier"), "K": K, "K_v": len(res.metrics),
               "gem_best": float(res.best_value), "gem_mean": float(np.mean(gem_all)), "gem_all": [round(v, 4) for v in gem_all],
               "gem_valid": [bool(m["valid"]) for m in res.metrics], "gem_best_idx": int(res.best_idx),
               "random_best": float(min(rj)), "random_mean": float(np.mean(rj)), "random_all": [round(v, 4) for v in rj],
               "donothing": float(res.extra["do_nothing"]), "wall_s": round(time.perf_counter() - t0, 3)}
        rows.append(row)
    keys = ("gem_best", "gem_mean", "random_best", "random_mean", "donothing")
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    by_tier: Dict[str, Dict[str, float]] = {}
    for t in sorted({str(r["tier"]) for r in rows}):
        sel = [r for r in rows if str(r["tier"]) == t]
        by_tier[t] = {k: float(np.mean([r[k] for r in sel])) for k in keys}
        by_tier[t]["n"] = len(sel)
    return {"benchmark": S.BENCH_NAME, "metric": S.METRIC, "lower_is_better": True, "designs": str(designs),
            "random_k": int(random_k), "seed": int(seed), "horizon_override": horizon_override, "instances": rows,
            "mean": mean, "by_tier": by_tier}


def table(summary: Dict[str, Any]) -> str:
    lines = ["%-16s %-4s %2s  %9s %9s  %11s %11s  %9s" % ("instance", "tier", "K", "gem_best", "gem_mean", "random_best", "random_mean", "donothing")]
    for r in summary["instances"]:
        lines.append("%-16s %-4s %2d  %9.3f %9.3f  %11.3f %11.3f  %9.3f" % (r["instance_id"], r["tier"], r["K"], r["gem_best"], r["gem_mean"],
                                                                        r["random_best"], r["random_mean"], r["donothing"]))
    m = summary["mean"]
    lines.append("%-16s %-4s %2s  %9.3f %9.3f  %11.3f %11.3f  %9.3f" % ("MEAN", "", "", m["gem_best"], m["gem_mean"], m["random_best"],
                                                                     m["random_mean"], m["donothing"]))
    return "\n".join(lines)


def main(argv=None) -> int:
    p = build_parser()
    args = cli.parse_with_config(p, _config_doc, argv)
    if not args.designs:
        raise SystemExit("[toy.evaluate] --designs <design run directory> is required")
    designs = Path(args.designs).resolve()
    root = C.runs_root(args.dry_run)
    out_dir = C.resolved_out(args, (root / "eval" / designs.name) if root is not None else None, what="the eval")
    reasons = ["--horizon-override %d" % args.horizon_override] if args.horizon_override else []
    out_dir = C.guard(out_dir, args=args, kind="sim", reasons=reasons, dry_run=args.dry_run)
    ids = [s.strip() for s in str(args.instances).split(",") if s.strip()] if args.instances else None
    notes = ["designs %s" % designs, "out %s" % out_dir, "random_k %s seed %s" % (args.random_k, args.seed)]
    if args.dry_run:
        return C.dry_run_exit(ENTRY, args, notes)
    C.print_notes(ENTRY, notes)
    t0 = time.perf_counter()
    summary = evaluate(designs, out_dir, random_k=int(args.random_k), seed=int(args.seed), ids=ids,
                       horizon_override=args.horizon_override)
    summary["wall_s"] = round(time.perf_counter() - t0, 2)
    write_json_atomic(out_dir / "summary.json", summary, indent=1)
    cli.write_resolved_config(args, out_dir)
    print(table(summary))
    print("[toy.evaluate] %d instances in %.1fs -> %s" % (len(summary["instances"]), summary["wall_s"], out_dir / "summary.json"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
