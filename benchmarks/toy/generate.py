#!/usr/bin/env python
"""Generate the toy training data: deflector-world rollouts with K <= 2 deflectors. Env: gem (numpy only; runs in any env).

    python benchmarks/toy/generate.py --out /path/to/toy_data                     # 96 records, ~1 s
    python benchmarks/toy/generate.py --out /path/to/toy_data --n-records 24 --seed 1
    python benchmarks/toy/generate.py --out /path/to/toy_data --dry-run

Writes ``<out>/records/<record_id>.npz`` (positions float32 [T, N, 2], design float32 [K, 5]) and ``<out>/manifest.json``
(one row per record: record_id, regime, K, scene, village_frac), plus ``card.md`` and ``config.yaml``. The regimes are
flood_k0 / single_k1 / pair_k2 (``--counts``, default 16 / 40 / 40 -- the YAML's ``generate.n_records`` scales them);
scenes are drawn per record (source x, village x), designs uniformly over the design box (benchmarks.toy.sim
.sample_design), rollouts by benchmarks.toy.sim.rollout. The test split is fixed in code (benchmarks.toy.benchmark
.TEST_SEEDS x TIERS) and needs no data. Default ``<out>`` = ``$GEM_DATA_ROOT/toy`` (gem.paths; ``<repo>/data/toy``
when the variable is unset).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from gem import cli                                   # noqa: E402
from benchmarks.toy import common as C                # noqa: E402
from benchmarks.toy import sim as S                   # noqa: E402

ENTRY, ENV = "generate", "gem"
DEFAULT_COUNTS = {"flood_k0": 16, "single_k1": 40, "pair_k2": 40}
REGIME_K = {"flood_k0": 0, "single_k1": 1, "pair_k2": 2}


def build_parser():
    p = cli.parser(__doc__)
    g = p.add_argument_group("dataset")
    g.add_argument("--n-records", type=int, default=None, help="total records (default YAML generate.n_records = 96)")
    g.add_argument("--counts", default=None, help="per-regime counts, e.g. flood_k0=16,single_k1=40,pair_k2=40 (overrides --n-records)")
    g.add_argument("--N", type=int, default=None, help="particles per record (default %d)" % S.N_DEFAULT)
    g.add_argument("--T", type=int, default=None, help="frames per record (default %d)" % S.T_DEFAULT)
    g.add_argument("--scene-seed0", type=int, default=None, help="first scene seed (records use scene_seed0 + i; default 10000)")
    g.add_argument("--overwrite", action="store_true", default=False, help="regenerate into a non-empty directory")
    return p


def _config_doc(args):
    return {"generate": C.section(C.load_config(args.config), "generate")}


def counts_of(args) -> Dict[str, int]:
    if args.counts:
        out: Dict[str, int] = {}
        for kv in str(args.counts).split(","):
            k, _, v = kv.partition("=")
            if k.strip() not in REGIME_K:
                raise SystemExit("[toy.generate] unknown regime %r (choose from %s)" % (k, list(REGIME_K)))
            out[k.strip()] = int(v)
        return out
    n = int(args.n_records or sum(DEFAULT_COUNTS.values()))
    tot = sum(DEFAULT_COUNTS.values())
    out = {k: max(1, round(v * n / tot)) for k, v in DEFAULT_COUNTS.items()}
    return out


def generate(out: Path, counts: Dict[str, int], seed: int, *, N: int, T: int, scene_seed0: int, meta: Dict) -> Path:
    from benchmarks.toy.benchmark import write_manifest, write_record     # numpy only
    rng = np.random.default_rng(int(seed))
    rows: List[Dict] = []
    i = 0
    t0 = time.perf_counter()
    for regime, n in counts.items():
        K = REGIME_K[regime]
        for _ in range(int(n)):
            scene = S.make_scene(scene_seed0 + i, K, N=N, T=T)
            design = S.sample_design(rng, K)
            pos = S.rollout(scene, design)
            rows.append(write_record(out, "rec%04d" % i, pos, design, scene, regime))
            i += 1
    man = write_manifest(out, rows, dict(meta, counts=counts, seed=int(seed), N=int(N), T=int(T), scene_seed0=int(scene_seed0),
                                         wall_s=round(time.perf_counter() - t0, 2)))
    by_k = {rg: float(np.mean([r["village_frac"] for r in rows if r["regime"] == rg])) for rg in counts}
    card = ["# toy dataset card", "", "world: benchmarks/toy/sim.py (D=2 deflector flood; G=%g drag=%g; N=%d T=%d)" % (S.GRAVITY, S.DRAG, N, T),
            "records: %d (%s)" % (len(rows), ", ".join("%s=%d" % kv for kv in counts.items())),
            "mean village_frac per regime: %s" % json.dumps({k: round(v, 3) for k, v in by_k.items()}),
            "design rows: (x, y, angle, length, active); K <= 2 in training, K = 3 / 6 at test (fixed scenes in code)",
            "seed %d, scene seeds %d.." % (seed, scene_seed0), ""]
    (out / "card.md").write_text("\n".join(card))
    return man


def main(argv=None) -> int:
    p = build_parser()
    args = cli.parse_with_config(p, _config_doc, argv)
    counts = counts_of(args)
    N = int(args.N or S.N_DEFAULT)
    T = int(args.T or S.T_DEFAULT)
    if T < 8:
        raise SystemExit("[toy.generate] --T must be >= 8 (one window)")
    seed0 = int(args.scene_seed0 if args.scene_seed0 is not None else 10_000)
    out = C.resolved_out(args, (C.data_root(args.dry_run) if not args.out_dir else None), what="the dataset")
    out = C.guard(out, args=args, kind="sim", reasons=["toy dataset generation (regenerable in seconds)"], dry_run=args.dry_run)
    notes = ["records %s (%d)" % (counts, sum(counts.values())), "N=%d T=%d seed=%d scene seeds %d.." % (N, T, args.seed, seed0),
             "out %s" % out]
    if args.dry_run:
        return C.dry_run_exit(ENTRY, args, notes)
    if (out / "manifest.json").exists() and not args.overwrite:
        raise SystemExit("[toy.generate] %s already holds a manifest; pass --overwrite or another --out" % out)
    C.print_notes(ENTRY, notes)
    t0 = time.perf_counter()
    man = generate(out, counts, int(args.seed), N=N, T=T, scene_seed0=seed0,
                   meta={"entry": "benchmarks/toy/generate.py", "argv": list(sys.argv)})
    cli.write_resolved_config(args, out)
    print("[toy.generate] wrote %s (%d records) in %.1fs" % (man, sum(counts.values()), time.perf_counter() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
