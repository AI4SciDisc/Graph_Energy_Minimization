#!/usr/bin/env python
"""Generate Protect-the-Village data: training records, test specs, the dataset card. Env: ptv_sim.

A thin entry around the simulator-side modules, run with every flag written out (torch-free; taichi env):

    records     python -m benchmarks.ptv.datagen (parts / scale / time)  |  python -m benchmarks.ptv.axes.material
    test-specs  python -m benchmarks.ptv.testspecs --write-specs / --run
    gates       python -m benchmarks.ptv.gates_report                    (dataset QA card)

Examples::

    python benchmarks/ptv/generate.py records --axis parts --regime all --out /path/to/ptv_v1   # flood_k0 single_k1 pair_k2 composed_k3
    python benchmarks/ptv/generate.py records --axis material --regime all --out /path/to/ptv_v1   # mat_single mat_pair
    python benchmarks/ptv/generate.py records --axis parts --regime single_k1 --start 0 --count 3 --arch cpu \
        --horizon-override 40 --out /tmp/scratch/ptv_smoke                                    # smoke
    python benchmarks/ptv/generate.py test-specs --root /tmp/scratch/specs --write --run
    python benchmarks/ptv/generate.py gates --root /path/to/ptv_v1 --out /path/to/card.md

``records`` appends to the dataset root (scene_ids already in the axis manifest are skipped, so array jobs and
requeues resume for free); ``--regime all`` runs one driver per regime with the paper volumes (flood_k0 600,
single_k1 1000, pair_k2 1000, composed_k3 400; mat_single 600, mat_pair 1500). The default ``--out`` is
``$GEM_DATA_ROOT/ptv_v1``.
"""
from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from gem import cli                                   # noqa: E402
from benchmarks.ptv import common as D              # noqa: E402

ENTRY, ENV = "generate", "ptv_sim"
ALL_REGIMES = tuple(dict.fromkeys(r for ax in D.AXES for r in D.TRAIN_REGIMES[ax]))
# the chunk size of the paper generation per regime (the volume of a regime was generated as parallel tasks):
# task i writes the records [i*CHUNK, min((i+1)*CHUNK, volume))
GEN_CHUNK = {"flood_k0": 400, "single_k1": 400, "pair_k2": 400, "composed_k3": 400, "mat_single": 200, "mat_pair": 250}


def records_smoke_reasons(args, regimes) -> list:
    """Why a ``records`` run is a smoke / partial generation: ``gem.cli.smoke_reasons(kind="sim")``
    (``--horizon-override``) plus this entry's volume rules -- a ``--start`` off the paper chunk grid of the regime, or a
    ``--count`` below the paper chunk (min(CHUNK, volume - start), the last task is shorter) -- so that a stray
    small ``--count`` / ``--start`` can never write partial records into a protected dataset root, not even with
    GEM_ALLOW_PROTECTED_OUT=1 (the output guard refuses smoke settings under a protected root unconditionally).
    The default ``--count`` (None = the paper volume from ``--start``) and whole-chunk tasks are not smoke."""
    reasons = list(cli.smoke_reasons(args, "sim"))
    start = int(args.start)
    for rg in regimes:
        chunk, vol = GEN_CHUNK[rg], D.TRAIN_VOLUMES[rg]
        if start % chunk != 0 or start >= vol:
            reasons.append("--start %d is off the paper chunk grid of %s (chunk %d, volume %d)" % (start, rg, chunk, vol))
        if args.count is not None and int(args.count) < min(chunk, max(vol - start, 0)):
            reasons.append("--count %d < the paper chunk of %s (%d)" % (int(args.count), rg, min(chunk, vol - start)))
    return reasons


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    sp = p.add_subparsers(dest="cmd", required=True, metavar="{records,test-specs,gates}")
    dry = argparse.ArgumentParser(add_help=False)
    dry.add_argument("--dry-run", action="store_true", default=False, help="print the command line(s) and exit")

    r = sp.add_parser("records", parents=[dry], help="training records",
                      allow_abbrev=False)
    r.add_argument("--axis", required=True, choices=list(D.AXES))
    r.add_argument("--regime", required=True, choices=["all"] + list(ALL_REGIMES),
                   help="one regime, or `all` = every regime of the axis with the paper volumes")
    r.add_argument("--start", type=int, default=0, help="first record index (array jobs: task * chunk)")
    r.add_argument("--count", type=int, default=None, help="records to generate (default: the paper volume - start)")
    r.add_argument("--arch", choices=["cpu", "cuda"], default="cuda")
    r.add_argument("--out", dest="out_dir", default=None, help="dataset ROOT (default $GEM_DATA_ROOT/ptv_v1)")
    r.add_argument("--horizon-override", type=int, default=None,
                   help="SMOKE ONLY: truncated horizon; spec.extra['smoke']=true; the driver refuses ptv_v1 roots")

    t = sp.add_parser("test-specs", parents=[dry], help="test-instance specs",
                      allow_abbrev=False)
    t.add_argument("--root", required=True, help="SCRATCH root: <root>/<axis>/test/<tier>/<scene_id>.json")
    t.add_argument("--write", action="store_true", default=False, help="write/refresh the spec-only JSONs (CPU, no sim)")
    t.add_argument("--run", action="store_true", default=False, help="fill do-nothing + reference metrics (GPU)")
    t.add_argument("--axis", choices=list(D.AXES), default=None)
    t.add_argument("--tier", default=None)

    g = sp.add_parser("gates", parents=[dry], help="dataset acceptance-gates card",
                      allow_abbrev=False)
    g.add_argument("--root", default=None, help="ptv_v1 root (default $GEM_DATA_ROOT/ptv_v1)")
    g.add_argument("--out", dest="out_dir", default=None,
                   help="markdown file (default $GEM_RUNS_ROOT/report/ptv_dataset_card.md)")
    return p


def main(argv=None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    args.provenance = {}
    if not args.dry_run:
        cli.require_env(ENV)
    dry = args.dry_run
    notes = []
    cmds = []
    if args.cmd == "records":
        regimes = list(D.TRAIN_REGIMES[args.axis]) if args.regime == "all" else [args.regime]
        for rg in regimes:
            if rg not in D.TRAIN_REGIMES[args.axis]:
                raise SystemExit("[ptv.generate] regime %s is not one of axis %s's %s" % (rg, args.axis, D.TRAIN_REGIMES[args.axis]))
        out_dir = Path(args.out_dir) if args.out_dir else D.ptv_data_root(dry_run=dry)
        out_dir = D.guard(out_dir, args=args, kind="sim", reasons=records_smoke_reasons(args, regimes), dry_run=dry)
        for rg in regimes:
            count = args.count if args.count is not None else max(0, D.TRAIN_VOLUMES[rg] - int(args.start))
            target = "generate_material" if args.axis == "material" else "generate_water"
            c = D.module_cmd(target)
            if args.axis != "material":
                c += ["--axis", args.axis]
            c += ["--regime", rg, "--start", str(int(args.start)), "--count", str(int(count)), "--arch", args.arch,
                  "--out", str(out_dir)]
            c += D.flags(("--horizon-override", args.horizon_override))
            cmds.append(c)
        notes.append("dataset root %s (regimes %s)" % (out_dir, regimes))
    elif args.cmd == "test-specs":
        if not (args.write or args.run):
            p.error("test-specs: pass --write and/or --run")
        root = Path(args.root)
        out_dir = D.guard(root, reasons=["test-specs rewrites every spec JSON under --root in place"],
                          dry_run=dry)
        if args.write:
            cmds.append(D.module_cmd("test_specs", "--write-specs", "--root", str(out_dir)) + D.flags(("--axis", args.axis)))
        if args.run:
            cmds.append(D.module_cmd("test_specs", "--run", "--root", str(out_dir))
                        + D.flags(("--axis", args.axis), ("--tier", args.tier)))
        notes.append("scratch root %s; diff-review before copying into benchmarks/ptv/splits/test" % out_dir)
    else:  # gates
        root = Path(args.root) if args.root else D.ptv_data_root(dry_run=dry)
        out_file = Path(args.out_dir) if args.out_dir else D.runs_root(dry_run=dry) / "report" / "ptv_dataset_card.md"
        if not str(out_file).startswith("<") and cli.is_protected(out_file, list(cli.protected_roots())):
            D.refuse("[ptv.generate] refusing to write the card at %s (protected root); pass --out" % out_file)
        out_dir = out_file.parent
        cmds.append(D.module_cmd("gates", "--root", str(root), "--out", str(out_file)))
        notes.append("card -> %s" % out_file)
    args.commands = [shlex.join(c) for c in cmds]
    if args.cmd != "test-specs":                        # the specs root is the product itself; no config.yaml beside it
        D.write_config(args, out_dir, dry_run=dry)
    D.print_plan("%s.%s" % (ENTRY, args.cmd), cmds, env=ENV, dry_run=dry, notes=notes)
    return D.run(cmds, dry_run=dry)


if __name__ == "__main__":
    sys.exit(main())
