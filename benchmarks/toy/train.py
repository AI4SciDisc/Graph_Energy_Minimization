#!/usr/bin/env python
"""Train the generic GEM energy (gem.energy.FactorGraphEnergy) on the toy deflector world. Env: gem.

    python benchmarks/toy/train.py --data /path/to/toy_data --out /path/to/train --no-resume      # 300 steps, ~40 s CPU
    python benchmarks/toy/train.py --data /path/to/toy_data --out /path/to/train --steps 8 --no-resume   # smoke
    python benchmarks/toy/train.py --data /path/to/toy_data --out /tmp/x --dry-run

The recipe is the YAML (benchmarks/toy/configs/default.yaml): model GEM-Toy/32 (models.registry FG_MODELS ->
models.heads on the toy's FactorGraphSpec), gem.train.Trainer with the toy's TrainHooks (dsm_x on flow + unit, dsm_z on
unit + pair + global, the joint InfoNCE, the design InfoNCE), the logsnr schedule 0.03..0.5, lr 1e-2, 300 steps.
Precedence: CLI > YAML > gem.cli defaults. Outputs (the trainer's names): ``<out>/ckpt.pt`` (resume), ``model_ema.pt``
and ``model_raw.pt`` (gem envelopes, format gem_fg_v1: cfg = GraphConfig + tau_emb + spec hash, meta = model /
benchmark / schedule / args / git), ``train_log.jsonl``, ``args.json``, ``log.txt``, ``config.yaml``. Default ``<out>`` =
``$GEM_RUNS_ROOT/train/toy-GEM-Toy-32-seed<s>`` (gem.cli.run_name).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from gem import cli                                   # noqa: E402
from benchmarks.toy import common as C                # noqa: E402
from benchmarks.toy.benchmark import DEFAULT_MODEL, ToyBenchmark   # noqa: E402

ENTRY, ENV = "train", "gem"


def build_parser():
    p = cli.parser(__doc__)
    ToyBenchmark.add_args(p, tier=False, data=True)
    cli.add_model_args(p, choices=ToyBenchmark.model_choices(), default=DEFAULT_MODEL)
    cli.add_train_args(p)
    g = p.add_argument_group("toy knobs")
    g.add_argument("--negatives", default=None, help="InfoNCE negatives family: shuffle (= temporal + wrong_design) | temporal | wrong_design")
    g.add_argument("--w-nce-design", dest="w_nce_design", type=float, default=None, help="design InfoNCE weight (0 disables)")
    g.add_argument("--nce-design-temp", dest="nce_design_temp", type=float, default=None)
    g.add_argument("--nce-design-lvl-max", dest="nce_design_lvl_max", type=int, default=None)
    g.add_argument("--log-every", type=int, default=None)
    g.add_argument("--ckpt-every", type=int, default=None, help="0 = only at the end")
    g.add_argument("--checkpoint", action="store_true", default=None, help="activation checkpointing (memory knob; numerically identical)")
    g.add_argument("--chunk-frames", type=int, default=None, help="frame chunking of the energy (memory knob)")
    return p


def _config_doc(args):
    doc = C.load_config(args.config)
    return {"model": doc.get("model"), "train": C.section(doc, "train")}


def train_in_process(args, bench: ToyBenchmark, *, out_dir: Path, run_name: str) -> int:
    import torch
    from gem.checkpoint import json_safe, make_meta
    from gem.energy import create_energy
    from gem.train import Trainer, TrainConfig, seed_all
    from models.registry import build_fg_modules, get_fg_preset

    device = args.device or "auto"
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_all(int(args.seed), int(args.threads or 0))       # torch.manual_seed BEFORE the modules are built
    preset = get_fg_preset(args.model)
    spec = bench.graph_spec()
    modules = build_fg_modules(preset, spec)
    energy = create_energy(bench, None, modules=modules).to(device).float()   # a fresh FactorGraphEnergy, cfg = bench.graph_config()
    hooks = bench.train_hooks(w_dsm=float(args.w_dsm), w_nce=float(args.w_nce), nce_temp=float(args.nce_temp),
                              negatives=str(args.negatives or "shuffle"), w_nce_design=float(args.w_nce_design),
                              nce_design_temp=float(args.nce_design_temp), nce_design_lvl_max=int(args.nce_design_lvl_max),
                              limit_records=int(args.limit_records or 0))
    tcfg = TrainConfig.from_mapping(cli.train_config(args))
    resolved = {k: v for k, v in vars(args).items() if k not in ("provenance", "config_doc")}
    meta = make_meta(model=preset.name, benchmark=bench.full_name, fg_spec_hash=spec.hash(), recipe="toy",
                     schedule=tcfg.schedule, sigma_min=tcfg.sigma_min if tcfg.schedule == "logsnr" else None,
                     sigma_max=tcfg.sigma_max if tcfg.schedule == "logsnr" else None, n_levels=tcfg.n_levels,
                     args=resolved, extra={"run_name": run_name, "provenance": getattr(args, "provenance", {}),
                                           "data": str(bench.data_root), "spec": spec.to_json()})
    n_par = sum(p.numel() for p in energy.parameters())
    print("[toy.train] model %s (FactorGraphEnergy, %d params) spec %s records=%d device=%s schedule=%s(%s..%s) steps=%d"
          % (preset.name, n_par, spec.name, len(hooks.pipe), device, tcfg.schedule, tcfg.sigma_min, tcfg.sigma_max, tcfg.steps), flush=True)
    trainer = Trainer(bench, energy, tcfg, out_dir, hooks=hooks, device=device, args=json_safe(resolved),
                      cfg_kwargs=energy.config_dict(), export_meta=meta, resume=not args.no_resume,
                      log_every=int(args.log_every), ckpt_every=int(args.ckpt_every), revisit=1, stage=None,
                      extra_artifacts=True, json_safe_args=True, prefix="[toy.train]", export_format="gem_fg_v1")
    trainer.fit()
    return 0


def main(argv=None) -> int:
    p = build_parser()
    args = cli.parse_with_config(p, _config_doc, argv)
    if not args.dry_run:
        cli.require_env(ENV)
    data = Path(args.data) if args.data else C.data_root(args.dry_run)
    paper = C.section(C.load_config(args.config), "train")
    root = C.runs_root(args.dry_run)
    run_name = cli.run_name("train", C.BENCH, args.model, args.seed)
    out_dir = C.resolved_out(args, (root / "train" / run_name) if root is not None else None, what="the run")
    reasons = []
    if int(args.steps) < int(paper.get("steps", 300)):
        reasons.append("--steps %d < default %d" % (args.steps, int(paper.get("steps", 300))))
    if args.limit_records:
        reasons.append("--limit-records %s" % args.limit_records)
    out_dir = C.guard(out_dir, args=args, kind="train", reasons=reasons, dry_run=args.dry_run)
    if args.schedule == "logsnr" and (args.sigma_min is None or args.sigma_max is None):
        raise SystemExit("[toy.train] the logsnr schedule needs --sigma-min and --sigma-max")
    notes = ["run %s" % run_name, "out %s" % out_dir, "data %s" % data,
             "model %s, steps %s, lr %s, schedule %s (%s..%s), negatives %s" % (args.model, args.steps, args.lr, args.schedule,
                                                                             args.sigma_min, args.sigma_max, args.negatives)]
    if args.dry_run:
        return C.dry_run_exit(ENTRY, args, notes)
    if data is None or not (Path(data) / "manifest.json").is_file():
        raise SystemExit("[toy.train] no toy dataset at %s (run benchmarks/toy/generate.py --out %s first)" % (data, data))
    bench = ToyBenchmark(Path(data), checkpoint=bool(args.checkpoint), chunk_frames=int(args.chunk_frames or 8))
    out_dir.mkdir(parents=True, exist_ok=True)
    args.run_name = run_name
    cli.write_resolved_config(args, out_dir)
    C.print_notes(ENTRY, notes)
    return train_in_process(args, bench, out_dir=out_dir, run_name=run_name)


if __name__ == "__main__":
    sys.exit(main())
