#!/usr/bin/env python
"""Design deflectors for the toy test instances with a trained GEM energy (PEM over guided reverse diffusion). Env: gem.

    python benchmarks/toy/design.py --tier k6 --ckpt /path/to/train/model_ema.pt --out /path/to/designs   # 4 instances, P=16 S=40
    python benchmarks/toy/design.py --tier k3 --ckpt ... --out ... -P 8 --steps 30 --limit 2            # smaller
    python benchmarks/toy/design.py --tier k6 --ckpt ... --out /tmp/x --dry-run

The checkpoint is a gem envelope written by benchmarks/toy/train.py (gem.checkpoint.find_checkpoint -> gem.energy
.create_energy -> FactorGraphEnergy with the checkpoint's GraphConfig / tau_emb / state, spec hash checked). The
sampler is gem.sample.Sampler with the toy's SamplerHooks (initial population = the do-nothing rollout and a sampled
design forward-noised to the top level, frame 0 clean, unit-box projection, ranking by the intensive composed readout)
and Objective (soft village count on the Tweedie trajectory + bounds / budget penalty). Dials from the YAML
(P 16, S 40, R 1, K_v 4, t_pem 0.4, lam 2, rho 0.5); the noise schedule follows the checkpoint meta.
Outputs: ``<out>/submissions/<instance_id>.json`` (gem.verify.Submission: the top-K_v benchmark-form designs, the
scene in ``extra``, provenance) and ``<out>/config.yaml``. Default ``<out>`` =
``$GEM_RUNS_ROOT/designs/toy-<tier>-<model>-S<S>-R<R>-P<P>-Kv<Kv>-seed<s>`` (gem.cli.run_name).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from gem import cli                                   # noqa: E402
from benchmarks.toy import common as C                # noqa: E402
from benchmarks.toy.benchmark import DEFAULT_MODEL, ToyBenchmark   # noqa: E402

ENTRY, ENV = "design", "gem"


def build_parser():
    p = cli.parser(__doc__)
    ToyBenchmark.add_args(p, tier=True, data=False)
    cli.add_model_args(p, choices=ToyBenchmark.model_choices(), default=DEFAULT_MODEL)
    cli.add_sampler_args(p)
    g = p.add_argument_group("instances")
    g.add_argument("--instances", default=None, help="comma list of instance_id substrings (default: all 4 of the tier)")
    g.add_argument("--limit", type=int, default=None, help="max instances")
    g.add_argument("--k", type=int, default=None, help="active design rows (default: the tier's K)")
    g.add_argument("--beta", type=float, default=None, help="soft village box sharpness (default 40)")
    g.add_argument("--chunk", type=int, default=None, help="candidates resident on the device at once")
    g.add_argument("--log-every", type=int, default=None)
    g.add_argument("--overwrite", action="store_true", default=False, help="redo instances whose submission exists")
    return p


def _config_doc(args):
    doc = C.load_config(args.config)
    return {"model": doc.get("model"), "sampler": C.section(doc, "sampler")}


def design_in_process(args, bench: ToyBenchmark, *, ckpt: Path, out_dir: Path, tier: str, run_name: str) -> int:
    import torch
    from gem.checkpoint import find_checkpoint, git_info, sha256_file
    from gem.energy import create_energy
    from gem.sample import create_sampler
    from models.registry import build_fg_modules

    device = args.device or "auto"
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if int(args.threads or 0) > 0:
        torch.set_num_threads(int(args.threads))
    ck = find_checkpoint(ckpt)
    if not ck.is_envelope:
        raise SystemExit("[toy.design] %s is not a gem envelope written by benchmarks/toy/train.py (layout %s)" % (ckpt, ck.layout))
    model = str(ck.meta.get("model") or args.model)
    spec = bench.graph_spec()
    modules = build_fg_modules(model, spec, tau_emb=int((ck.cfg or {}).get("tau_emb", 16)))
    E = create_energy(bench, ck, modules=modules).to(device).eval()
    if args.provenance.get("chunk_frames") == "cli" and int(args.chunk_frames or 0) > 0:
        E.cfg.chunk_frames = int(args.chunk_frames)
    obj = bench.objective(beta=float(args.beta or 40.0))
    space = bench.design_space()
    scfg = cli.sampler_config(args)
    hooks = bench.sampler_hooks(obj=obj, S_levels=int(args.steps), schedule=str(args.schedule or "cosine"),
                                sigma_min=args.sigma_min, sigma_max=args.sigma_max, k=int(args.k or 0),
                                log=lambda m: print(m, flush=True))
    sampler = create_sampler(E, bench, scfg, meta=ck.meta, hooks=hooks, obj=obj, space=space, device=device,
                             chunk=int(args.chunk), log_every=int(args.log_every), log=lambda m: print(m, flush=True))
    prov: Dict[str, Any] = {**git_info(), "ckpt_sha256": sha256_file(ckpt), "ckpt": str(ckpt), "fg_spec_hash": spec.hash(),
                            "run_name": run_name, "entry": "benchmarks/toy/design.py", "sampler": "gem.sample.Sampler",
                            "model": model, "schedule": {"schedule": sampler.cfg.schedule, "sigma_min": sampler.cfg.sigma_min,
                                                         "sigma_max": sampler.cfg.sigma_max}}
    ids = [s.strip() for s in str(args.instances).split(",") if s.strip()] if args.instances else None
    insts = bench.instances(tier, args.limit, ids=ids)
    if not insts:
        raise SystemExit("[toy.design] no matching instances in tier %s" % tier)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[toy.design] tier=%s instances=%d P=%d S=%d R=%d K_v=%d lam=%g rho=%g t_pem=%g schedule=%s(%s..%s) device=%s ckpt=%s"
          % (tier, len(insts), sampler.cfg.P, sampler.cfg.S, sampler.cfg.R_eff, sampler.cfg.K_v, sampler.cfg.lam, sampler.cfg.rho,
             sampler.cfg.t_pem, sampler.cfg.schedule, sampler.cfg.sigma_min, sampler.cfg.sigma_max, device, ckpt), flush=True)
    for inst in insts:
        sub_path = out_dir / "submissions" / ("%s.json" % inst.instance_id)
        if sub_path.exists() and not args.overwrite:
            print("[toy.design] skip %s (exists)" % inst.instance_id, flush=True)
            continue
        gen = cli.generator(args, inst, device)
        t0 = time.perf_counter()
        res = sampler.run(inst, gen)
        info = dict(res.info)
        extra = {"scene": dict(inst.scene), "tier": tier, "k": info.get("k"), "N": info.get("N"), "T": info.get("T"),
                 "seed": int(inst.scene["seed"]), "do_nothing": dict(inst.ref or {}), "instance_meta": dict(inst.meta)}
        sub = sampler.submit(res, inst, method="gem", checkpoint=str(ckpt), extra=extra, provenance=prov)
        written = cli.write_submission(sub, out_dir)
        best = res.ranked[0]
        print("[toy.design] %s done in %.1fs: best ebar_total=%.4f j_soft=%.4f r=%.4f valid=%s -> %s"
              % (inst.instance_id, time.perf_counter() - t0, best["ebar_total"], best.get("j_soft", float("nan")),
                 best.get("r_design", float("nan")), best["valid"], written["submission"]), flush=True)
    return 0


def main(argv=None) -> int:
    p = build_parser()
    args = cli.parse_with_config(p, _config_doc, argv)
    if not args.dry_run:
        cli.require_env(ENV)
    tier = ToyBenchmark.check_tier(args.tier)
    if not args.ckpt:
        raise SystemExit("[toy.design] --ckpt <model_ema.pt of benchmarks/toy/train.py> is required")
    ckpt = Path(args.ckpt)
    notes = []
    if ckpt.exists():
        from gem.checkpoint import load_raw, classify
        raw = load_raw(ckpt)
        if classify(raw) == "envelope":
            changed = cli.apply_ckpt_meta(args, raw.get("meta") or {})       # the checkpoint's schedule overrides the YAML
            if changed:
                notes.append("schedule from the checkpoint meta: %s" % {k: getattr(args, k) for k in changed})
    elif not args.dry_run:
        raise SystemExit("[toy.design] checkpoint %s does not exist" % ckpt)
    root = C.runs_root(args.dry_run)
    run_name = cli.run_name("design", C.BENCH, args.model, args.seed, tier=tier, S=args.steps, R=args.recur,
                            P=args.n_candidates, K_v=args.top)
    out_dir = C.resolved_out(args, (root / "designs" / run_name) if root is not None else None, what="the run")
    paper = C.section(C.load_config(args.config), "sampler")
    reasons = []
    if int(args.n_candidates) < int(paper.get("P", 16)):
        reasons.append("-P %d < default %d" % (args.n_candidates, int(paper.get("P", 16))))
    if int(args.steps) < int(paper.get("S", 40)):
        reasons.append("--steps %d < default %d" % (args.steps, int(paper.get("S", 40))))
    out_dir = C.guard(out_dir, args=args, kind="design", reasons=reasons, dry_run=args.dry_run)
    notes += ["run %s" % run_name, "out %s" % out_dir, "ckpt %s" % ckpt,
              "NFE = P*S*R = %d per instance" % (int(args.n_candidates) * int(args.steps) * int(args.recur))]
    if args.dry_run:
        return C.dry_run_exit(ENTRY, args, notes)
    bench = ToyBenchmark(None, chunk_frames=int(args.chunk_frames or 8))
    out_dir.mkdir(parents=True, exist_ok=True)
    args.run_name = run_name
    cli.write_resolved_config(args, out_dir)
    C.print_notes(ENTRY, notes)
    return design_in_process(args, bench, ckpt=ckpt, out_dir=out_dir, tier=tier, run_name=run_name)


if __name__ == "__main__":
    sys.exit(main())
