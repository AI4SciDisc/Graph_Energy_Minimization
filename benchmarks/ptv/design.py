#!/usr/bin/env python
"""Design flood barriers with a pre-trained GEM energy (Protect the Village). Env: gem.

Built on ``gem.sample.Sampler`` + ``benchmarks.ptv.sampler_hooks.PtVSamplerHooks`` + ``gem.checkpoint.find_checkpoint``
/ ``gem.create_energy`` + the YAML configs. The defaults are the paper's main-table settings
(``configs/<axis>.yaml``): P = 32, S = 120, R = 1, K_v = 8, T_pem = 0.4 (scale: P = 16, S = 100). Precedence: CLI >
checkpoint meta (schedule only; a non-cosine schedule is refused because the PtV energy is cosine-trained) > YAML >
gem.cli defaults.

Examples::

    # paper settings (GPU), all 20 instances of the tier
    python benchmarks/ptv/design.py --axis parts --tier k8 --ckpt /path/to/model_ema.pt
    # the paper's 5 instances only, other dials
    python benchmarks/ptv/design.py --axis parts --tier k8 --paper-only --steps 120 --recur 2 -P 32 --top 8
    # CPU smoke
    python benchmarks/ptv/design.py --axis parts --tier k4 --ckpt /path/to/model_ema.pt --limit 1 -P 4 --steps 20 \\
        --scaffold-frames 48 --device cpu --out /tmp/scratch/design
    # show the resolved configuration, run nothing
    python benchmarks/ptv/design.py --axis scale --tier 6x --out /tmp/x --dry-run

Outputs: the design JSON ``<out>/<axis>/<tier>/<scene_id>.json`` (read by benchmarks/ptv/evaluate.py), the Submission
JSON ``<out>/submissions/<scene_id>.json`` (with provenance), ``<out>/config.yaml`` (the resolved configuration) and
``<out>/_specs/`` (the test specs the run saw, unless ``--data-root`` names a spec root). Default ``<out>`` =
``$GEM_RUNS_ROOT/designs/ptv-<axis>-<tier>-<model>-S<S>-R<R>-P<P>-Kv<Kv>-seed<s>``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from gem import cli                                   # noqa: E402
from gem.benchmark import Instance                    # noqa: E402
from benchmarks.ptv import common as D              # noqa: E402
from benchmarks.ptv.benchmark import PtVBenchmark     # noqa: E402

ENTRY, ENV = "design", "gem"


def build_parser():
    p = cli.parser(__doc__)                           # --model choices: the ENTRY passes them in, torch-free
    PtVBenchmark.add_args(p)
    cli.add_model_args(p, choices=PtVBenchmark.model_choices(), default=D.DEFAULT_MODEL)   # gem_v2 family only
    cli.add_sampler_args(p)
    g = p.add_argument_group("instances")
    g.add_argument("--instances", default=None,
                   help="comma list of scene_id substrings (default: every spec of the tier, sorted)")
    g.add_argument("--limit", type=int, default=None, help="max instances (default all)")
    g.add_argument("--paper-only", action="store_true", default=False,
                   help="only the paper's instances of the tier (splits/paper_instances.json)")
    g.add_argument("--data-root", default=None,
                   help="spec root <root>/<axis>/test/<tier>/*.json (default: the shipped splits, copied to "
                        "<out>/_specs)")
    g.add_argument("--overwrite", action="store_true", default=False,
                   help="redo instances whose design JSON exists (skipped otherwise)")
    g = p.add_argument_group("benchmark knobs")
    g.add_argument("--j-mode", choices=["auto", "tail_mean", "peak_lse"], default=None,
                   help="J_soft aggregation (YAML: peak_lse on parts, tail_mean elsewhere)")
    g.add_argument("--beta", type=float, default=None, help="soft-box sigmoid sharpness (64 = 1/grid cell)")
    g.add_argument("--k", type=int, default=None, help="active design rows (default: the tier's k_max)")
    g.add_argument("--scaffold-frames", type=int, default=None,
                   help="SMOKE ONLY: truncate the trajectory scaffold to this many frames")
    g.add_argument("--chunk", type=int, default=None, help="candidates resident on the device at once (memory)")
    g.add_argument("--gpu-resident", action="store_true", default=None, help="keep ALL candidates on the device")
    g.add_argument("--log-every", type=int, default=None)
    g.add_argument("--scene-emb", default=None, help="frozen scene-embedding table (scene-conditioned GEM)")
    g.add_argument("--scene-const", action="store_true", default=None)
    g.add_argument("--scene-clip", default=None)
    return p


def _config_doc(args):
    doc = D.load_config(args.axis, args.config)
    return {"model": doc.get("model"), "ckpt": doc.get("ckpt"), "sampler": D.section(doc, "sampler")}


def resolve_ckpt(args, notes):
    """``--ckpt``: a registered name (gem.checkpoint.NAMES) or a path. An EXPLICIT value (given on the CLI) that does
    not resolve is an error -- a real run must never silently design with another checkpoint instead (under
    --dry-run the literal is kept and the note says a real run exits). Only a name that comes from the YAML
    (``ckpt:``) falls back, with a note, to the checkpoint a default training run leaves behind
    (``common.default_ckpt_path``: stage 2, else stage 1, ``model_ema.pt``), and when there is none, to the
    pre-trained weights of that name, which ``gem.checkpoint`` downloads from the Hugging Face Hub."""
    from gem import paths as gem_paths
    from gem.checkpoint import resolve
    name = args.ckpt
    explicit = args.provenance.get("ckpt") == "cli"
    if name:
        try:
            # a name from the YAML is first looked up locally; it is downloaded only when no own training run exists
            path, reg = resolve(name, download=None if (explicit and not args.dry_run) else False)
            notes.append("ckpt %s -> %s" % (name, path) if reg else "ckpt %s" % path)
            return Path(path)
        except (FileNotFoundError, gem_paths.PathsError) as e:
            msg = str(e).splitlines()[0]
            if explicit:
                if not args.dry_run:
                    raise SystemExit("[ptv.design] --ckpt %r does not resolve (%s); refusing to fall back to the paper "
                                     "checkpoint (pass a path)" % (name, msg))
                from gem.checkpoint import NAMES
                if name in NAMES:
                    notes.append("ckpt %r is not on disk: a real run downloads the pre-trained weights" % name)
                else:
                    notes.append("ckpt %r does not resolve (%s): kept verbatim; a real run exits here" % (name, msg))
                return Path(name)
            notes.append("ckpt %r (from the YAML) did not resolve (%s); falling back to the default training run" % (name, msg))
    fb = D.default_ckpt_path(args.axis, dry_run=args.dry_run)
    if name and not explicit and not args.dry_run and not fb.exists():
        try:
            path, _ = resolve(name)                    # the pre-trained weights (Hugging Face Hub)
            notes.append("ckpt %s -> %s (downloaded pre-trained weights)" % (name, path))
            return Path(path)
        except (FileNotFoundError, gem_paths.PathsError) as e:
            notes.append("pre-trained %r not available (%s)" % (name, str(e).splitlines()[0]))
    if not args.dry_run and not fb.exists():
        raise SystemExit("[ptv.design] no checkpoint: pass --ckpt <name|path>; the default %s does not exist" % fb)
    notes.append("ckpt (default training run) %s" % fb)
    return fb


def instances_from_root(bench: PtVBenchmark, spec_root: Path, tier: str, *, ids: Optional[Sequence[str]] = None,
                        limit: Optional[int] = None) -> List[Instance]:
    """The test instances under ``<spec_root>/<axis>/test/<tier>/*.json`` in sorted order, as
    ``gem.benchmark.Instance`` records shaped like ``PtVBenchmark.instances`` (meta: axis / tier / scene_id /
    spec_file / paper_rank / in_paper)."""
    tier_dir = Path(spec_root) / bench.axis / "test" / tier
    if not tier_dir.is_dir():
        raise SystemExit("[ptv.design] no test specs at %s" % tier_dir)
    paper = {r["scene_id"]: (i, bool(r["in_paper"])) for i, r in enumerate(bench.paper_instances(tier))}
    out: List[Instance] = []
    for p in sorted(tier_dir.glob("*.json")):
        iid = p.stem
        if ids and not any(k in iid for k in ids):
            continue
        payload = json.loads(p.read_text())
        rank, in_paper = paper.get(iid, (None, False))
        meta = {"axis": bench.axis, "tier": tier, "scene_id": iid, "spec_file": str(p), "paper_rank": rank,
                "in_paper": in_paper}
        out.append(Instance(instance_id=iid, tier=tier, scene=payload["spec"],
                            ref=dict(payload.get("references") or {}), meta=meta))
    if limit:
        out = out[: int(limit)]
    return out


def design_in_process(args, bench: PtVBenchmark, *, ckpt: Path, out_dir: Path, spec_root: Path, tier: str,
                      inst_ids: Optional[Sequence[str]], run_name: str) -> int:
    """Load the energy (find_checkpoint + Benchmark.load_legacy -> LegacyEnergyAdapter), build the PtV hooks and the
    Sampler, run every instance and write its Submission + PtV design JSON (cli.write_submission)."""
    import torch
    from gem.checkpoint import find_checkpoint, git_info, sha256_file
    from gem.energy import create_energy
    from gem.sample import create_sampler
    from benchmarks.ptv.sampler_hooks import PtVSamplerHooks, load_scene_table, ptv_submission

    device = args.device or "auto"
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True                     # TF32 for matmul and cuDNN
    torch.backends.cudnn.allow_tf32 = True
    if int(args.threads or 0) > 0:
        torch.set_num_threads(int(args.threads))

    ck = find_checkpoint(ckpt, legacy=bench.load_legacy)             # export / resume layout -> GEMv2 (CPU, eval)
    E = create_energy(bench, ck).to(device)
    module = E.module
    assert module.cfg.axis == args.axis, (module.cfg.axis, args.axis)
    # The CHECKPOINT decides the architecture; --model only names the run directory. Warn about a --model that does
    # not match instead of silently ignoring it.
    ck_model = D.model_name_of_cfg(vars(module.cfg) if hasattr(module.cfg, "__dict__") else {})
    if args.model and ck_model != str(args.model):
        print("[ptv.design] WARNING: --model %s (from the %s) differs from the checkpoint's architecture %s (%s); the "
              "checkpoint decides, --model only names the run directory (%s)"
              % (args.model, args.provenance.get("model", "?"), ck_model, ckpt, run_name), flush=True)
    # inference is first-order: chunk-level activation checkpointing bounds the live graph to ONE frame chunk
    # (mandatory for T600 / SCALE tiers); chunk_frames stays the CHECKPOINT's unless given on the CLI (changing it
    # alters dE/dX in the last bits)
    module.cfg.checkpoint = True
    if args.provenance.get("chunk_frames") == "cli" and int(args.chunk_frames or 0) > 0:
        module.cfg.chunk_frames = int(args.chunk_frames)

    # frozen scene conditioning (optional): whitened with the CHECKPOINT's statistics
    scene_tab, scene_clip_value = None, None
    if int(getattr(module.cfg, "scene_dim", 0)) > 0:
        if not args.scene_emb:
            raise SystemExit("[ptv.design] checkpoint was trained with scene_dim=%d (%s); pass --scene-emb with the "
                             "matching table" % (module.cfg.scene_dim, module.cfg.scene_encoder or "?"))
        try:
            tab = load_scene_table(module.cfg, args.scene_emb, scene_const=bool(args.scene_const),
                                   scene_clip=args.scene_clip or "")
        except ValueError as e:
            raise SystemExit("[ptv.design] %s" % e)
        scene_tab, scene_clip_value = tab["tab"], tab["clip"]
        print("[ptv.design] scene conditioning: %d vectors, dim %d, encoder %s, whitened with the checkpoint's own "
              "statistics%s" % (tab["n"], tab["dim"], tab["encoder"], tab["note"]), flush=True)

    j_mode = None if args.j_mode in (None, "auto") else str(args.j_mode)
    obj = bench.objective(j_mode, float(args.beta))
    space = bench.design_space()
    hooks = PtVSamplerHooks(args.axis, E, space, obj, device, k=int(args.k or 0),
                            scaffold_frames=int(args.scaffold_frames or 0), scene_tab=scene_tab,
                            log=lambda m: print(m, flush=True))
    sampler = create_sampler(E, bench, cli.sampler_config(args), meta=ck.meta, hooks=hooks, obj=obj, space=space,
                             device=device, chunk=int(args.chunk), gpu_resident=bool(args.gpu_resident),
                             log_every=int(args.log_every), log=lambda m: print(m, flush=True))
    spec = bench.graph_spec(tau_emb=int(module.cfg.tau_emb), scene_dim=int(getattr(module.cfg, "scene_dim", 0)))
    prov: Dict[str, Any] = {**git_info(), "ckpt_sha256": sha256_file(ckpt), "ckpt": str(ckpt), "fg_spec_hash": spec.hash(),
                            "run_name": run_name, "entry": "benchmarks/ptv/design.py", "sampler": "gem.sample.Sampler",
                            "model": ck_model}

    insts = instances_from_root(bench, spec_root, tier, ids=inst_ids, limit=args.limit)
    if not insts:
        raise SystemExit("[ptv.design] no matching test instances under %s" % spec_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[ptv.design] axis=%s tier=%s instances=%d P=%d steps=%d recur=%d chunk=%d device=%s ckpt=%s j_mode=%s"
          % (args.axis, tier, len(insts), sampler.cfg.P, sampler.cfg.S, sampler.cfg.R_eff, sampler.chunk, device, ckpt,
             obj.j_mode), flush=True)
    for inst in insts:
        legacy_path = out_dir / args.axis / tier / ("%s.json" % inst.instance_id)
        if legacy_path.exists() and not args.overwrite:
            print("[ptv.design] skip %s (exists)" % inst.instance_id, flush=True)
            continue
        gen = cli.generator(args, inst, device)                      # torch.manual_seed(seed) + the per-instance generator
        t0 = time.perf_counter()
        print("[ptv.design] %s: T=%s k_max=%s" % (inst.instance_id, inst.scene["horizon"], inst.scene["k_max"]), flush=True)
        res = sampler.run(inst, gen)
        sub = ptv_submission(sampler, res, inst, checkpoint=str(ckpt), scene_const=bool(args.scene_const),
                             scene_clip=scene_clip_value, spec_file=Path(inst.meta["spec_file"]).name, provenance=prov)
        written = cli.write_submission(sub, out_dir, legacy_json=True)
        best = res.ranked[0]
        print("[ptv.design] %s done in %.1fs: best ebar_tot=%.5f j_tail=%.4f valid=%s -> %s (submission %s)"
              % (inst.instance_id, time.perf_counter() - t0, best["ebar_total"], best.get("j_tail", float("nan")),
                 best["valid"], written["legacy"], written["submission"]), flush=True)
    return 0


def main(argv=None) -> int:
    p = build_parser()
    args = cli.parse_with_config(p, _config_doc, argv)
    if not args.dry_run:
        cli.require_env(ENV)
    bench = PtVBenchmark(args.axis)
    tier = bench.check_tier(args.axis, args.tier)
    notes = []
    ckpt = resolve_ckpt(args, notes)
    notes.append(D.apply_ckpt_meta(args, ckpt, dry_run=args.dry_run))     # precedence: checkpoint schedule > YAML
    if args.schedule not in (None, "cosine"):
        raise SystemExit("[ptv.design] the PtV energy is trained on the cosine schedule only (got schedule %s from the %s)"
                         % (args.schedule, args.provenance.get("schedule", "?")))

    # instances: --instances substrings, --paper-only -> the paper ids, --limit
    inst_arg = args.instances
    if args.paper_only:
        ids = [r["scene_id"] for r in bench.paper_instances(tier)]
        inst_arg = ",".join(ids) if not inst_arg else ",".join(i for i in ids if any(k in i for k in inst_arg.split(",")))
        notes.append("paper instances: %s" % inst_arg)
    inst_ids = [s.strip() for s in inst_arg.split(",") if s.strip()] if inst_arg else None

    root = D.runs_root(dry_run=args.dry_run)
    run_name = cli.run_name("design", "ptv", args.model, args.seed, axis=args.axis, tier=tier,
                            S=args.steps, R=args.recur, P=args.n_candidates, K_v=args.top)
    out_dir = Path(args.out_dir) if args.out_dir else root / "designs" / run_name
    out_dir = D.guard(out_dir, args=args, kind="design", dry_run=args.dry_run)
    spec_root = D.spec_root_for(out_dir, args.axis, tier, args.data_root, create=not args.dry_run)

    args.run_name, args.ckpt_path, args.spec_root = run_name, str(ckpt), str(spec_root)
    args.sampler = "gem.sample.Sampler"
    D.write_config(args, out_dir, dry_run=args.dry_run)
    notes += ["run %s" % run_name, "out %s" % out_dir, "specs %s (shipped splits)" % spec_root if not args.data_root
              else "specs %s" % spec_root,
              "NFE = P*S*R = %d per instance" % (int(args.n_candidates) * int(args.steps) * int(args.recur))]
    print(D.env_name_line(ENTRY, ENV), flush=True)
    for n in notes:
        print("[ptv.%s] %s" % (ENTRY, n), flush=True)
    if args.dry_run:
        print("[ptv.%s] DRY-RUN: nothing was run" % ENTRY, flush=True)
        return 0
    return design_in_process(args, bench, ckpt=ckpt, out_dir=out_dir, spec_root=spec_root, tier=tier,
                             inst_ids=inst_ids, run_name=run_name)


if __name__ == "__main__":
    sys.exit(main())
