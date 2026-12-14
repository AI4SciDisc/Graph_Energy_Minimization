#!/usr/bin/env python
"""Verify Protect-the-Village designs in the true simulator (rerun + best-of-K_v). Env: ptv_sim.

A thin entry around ``python -m benchmarks.ptv.sim.rerun`` with every flag written out. torch-free (taichi env).
By default only the GEM submission is rerun; ``--methods gem,donothing,random`` adds the do-nothing scene and a
random search with the same true-simulation budget.

Examples::

    python benchmarks/ptv/evaluate.py --designs $GEM_RUNS_ROOT/designs/ptv-parts-k8-GEM-DS-192-S120-R1-P32-Kv8-seed0
    python benchmarks/ptv/evaluate.py --designs <run dir> --methods gem,donothing,random --paper-only
    # CPU smoke: shortened horizon -> summaries are marked smoke=true
    python benchmarks/ptv/evaluate.py --designs <run dir> --arch cpu --horizon-override 40 --limit 1 --out /tmp/x

The entry reads ``<designs>/<axis>/<tier>/<scene_id>.json`` (what benchmarks/ptv/design.py writes) and infers
axis / tier from that layout when they are not given; it writes ``<out>/<axis>/<tier>/<scene_id>/summary.json``
(resumable: present methods are kept). Default ``<out>`` = ``$GEM_RUNS_ROOT/eval/<basename of --designs>``.
Test specs come from the shipped splits (copied to ``<out>/_specs``) unless ``--data-root`` names a root laid out
as ``<root>/<axis>/test/<tier>/*.json``.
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
from benchmarks.ptv.benchmark import PtVBenchmark     # noqa: E402

ENTRY, ENV = "evaluate", "ptv_sim"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    g = p.add_argument_group("run")
    g.add_argument("--config", default=None, help="YAML file or directory (default: benchmarks/ptv/configs)")
    g.add_argument("--out", dest="out_dir", default=None, help="output root (default $GEM_RUNS_ROOT/eval/<run name>)")
    g.add_argument("--data-root", default=None,
                   help="spec root <root>/<axis>/test/<tier>/*.json (default: shipped splits -> <out>/_specs)")
    g.add_argument("--seed", type=int, default=None, help="default: YAML verify.seed (0)")
    g.add_argument("--arch", choices=["keep", "cpu", "cuda"], default=None, help="override spec.sim.arch (smoke: cpu)")
    g.add_argument("--horizon-override", type=int, default=None, help="SMOKE ONLY: truncated horizon (summaries marked smoke)")
    g.add_argument("--dry-run", action="store_true", default=False, help="print the command line and exit")
    r = p.add_argument_group("rerun")
    r.add_argument("--designs", default=None, help="design run directory (<dir>/<axis>/<tier>/<scene_id>.json)")
    r.add_argument("--axis", choices=list(D.AXES), default=None, help="(inferred from --designs when unique)")
    r.add_argument("--tier", default=None, help="(inferred from --designs when unique)")
    r.add_argument("--methods", default=None, help="comma list (default: YAML verify.methods = gem)")
    r.add_argument("--limit", type=int, default=None, help="max instances (default all)")
    r.add_argument("--instances", default=None, help="comma list of scene_id substrings")
    r.add_argument("--paper-only", action="store_true", default=False, help="only the paper's instances of the tier")
    r.add_argument("--max-designs", type=int, default=None, help="cap the GEM designs rerun per instance (0 = all)")
    r.add_argument("--random-k", type=int, default=None, help="random-search candidates (YAML: 8 = K_v parity)")
    r.add_argument("--other-designs-root", default=None,
                   help="root of other methods' design JSONs (<root>/<method>/<axis>/<tier>/<scene_id>.json)")
    return p


def _argv_with_default(argv):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "rerun":                 # the optional sub-command spelling
        argv = argv[1:]
    return argv


def _fill(args, doc_verify, key, default=None, dest=None):
    """Precedence CLI > YAML verify section > default; records the source in args.provenance."""
    dest = dest or key
    if getattr(args, dest, None) is not None:
        args.provenance[dest] = "cli"
        return
    if key in doc_verify:
        setattr(args, dest, doc_verify[key])
        args.provenance[dest] = "yaml"
    else:
        setattr(args, dest, default)
        args.provenance[dest] = "default" if default is not None else "unset"


def main(argv=None) -> int:
    p = build_parser()
    args = p.parse_args(_argv_with_default(argv))
    args.provenance = {}
    if not args.dry_run:
        cli.require_env(ENV)
    notes = []
    if not args.designs and not (args.axis and args.tier):
        p.error("pass --designs <run dir> (or --axis/--tier with --data-root)")
    designs = Path(args.designs).resolve() if args.designs else None
    if designs is not None and (args.axis is None or args.tier is None):
        pairs = D.find_design_pairs(designs)
        if args.axis:
            pairs = [q for q in pairs if q[0] == args.axis]
        if len(pairs) != 1:
            raise SystemExit("[ptv.evaluate] cannot infer axis/tier from %s (found %s); pass --axis and --tier"
                             % (designs, pairs))
        args.axis, args.tier = pairs[0]
        notes.append("inferred axis=%s tier=%s from %s" % (args.axis, args.tier, designs))
    bench = PtVBenchmark(args.axis)
    tier = bench.check_tier(args.axis, args.tier)
    doc = D.load_config(args.axis, args.config)
    ver = D.section(doc, "verify")
    _fill(args, ver, "seed", 0)
    _fill(args, ver, "arch", "keep")
    args.config_doc = {"verify": ver}
    root = D.runs_root(dry_run=args.dry_run)

    _fill(args, ver, "methods", "gem")
    _fill(args, ver, "random_k", 8)
    inst_arg = args.instances
    if args.paper_only:
        ids = [r["scene_id"] for r in bench.paper_instances(tier)]
        inst_arg = ",".join(ids) if not inst_arg else ",".join(i for i in ids if any(k in i for k in inst_arg.split(",")))
        notes.append("paper instances: %s" % inst_arg)
    run_name = designs.name if designs is not None else "ptv-%s-%s-rerun-seed%d" % (args.axis, tier, int(args.seed))
    out_dir = Path(args.out_dir) if args.out_dir else root / "eval" / run_name
    out_dir = D.guard(out_dir, args=args, kind="sim", dry_run=args.dry_run)
    spec_root = D.spec_root_for(out_dir, args.axis, tier, args.data_root, create=not args.dry_run)
    methods = str(args.methods).replace("+", ",")
    cmd = D.module_cmd("rerun", "--axis", args.axis, "--tier", tier, "--methods", methods)
    cmd += D.flags(("--limit", args.limit or None), ("--instances", inst_arg))
    cmd += D.flags(("--data-root", str(spec_root)), ("--designs-root", str(designs) if designs else None),
                   ("--other-designs-root", args.other_designs_root), ("--out", str(out_dir)),
                   ("--random-k", args.random_k), ("--max-designs", args.max_designs or None),
                   ("--seed", args.seed), ("--horizon-override", args.horizon_override or None), ("--arch", args.arch))
    notes += ["designs %s" % designs, "out %s -> <out>/%s/%s/<scene_id>/summary.json" % (out_dir, args.axis, tier)]
    args.run_name, args.spec_root, args.command = run_name, str(spec_root), shlex.join(cmd)
    D.write_config(args, out_dir, dry_run=args.dry_run)
    D.print_plan(ENTRY, [cmd], env=ENV, dry_run=args.dry_run, notes=notes)
    return D.run([cmd], dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
