#!/usr/bin/env python
"""Train the GEM energy on Protect the Village (two stages). Env: gem.

Built on ``gem.train.Trainer`` + ``benchmarks.ptv.train_hooks.PtVTrainHooks`` + ``models.registry`` + the YAML configs.
The defaults are the paper recipe (``configs/<axis>.yaml``): GEM-DS/192, n_sub 512, 30k steps (stage 1) then 5k steps
(stage 2), AdamW 1e-4, w_dsm 1.0, w_nce 0.5, seed 0. Precedence: CLI > ``--init-from`` checkpoint meta (schedule only;
the PtV energy is cosine-trained, so a logsnr init checkpoint is refused) > YAML > gem.cli defaults.

Stage 1 (factor pretraining) trains on flood_k0 + single_k1 + pair_k2 (material axis: mat_single + mat_pair); stage 2
(composed finetuning) on composed_k3 (material: mat_pair), initialised from the stage-1 checkpoint.

Examples::

    python benchmarks/ptv/train.py --axis parts --stage 1
    python benchmarks/ptv/train.py --axis parts --stage 2            # init from stage 1 of the SAME run name
    python benchmarks/ptv/train.py --axis parts --stage 1 --model GEM-GNS/84   # swap the model only (experimental)
    # CPU smoke
    python benchmarks/ptv/train.py --axis parts --stage 1 --steps 8 --limit-records 6 --model GEM-DS/32 \
        --n-sub 32 --accum 2 --threads 2 --device cpu --no-resume --out /tmp/scratch/train
    python benchmarks/ptv/train.py --axis material --stage 2 --out /tmp/x --dry-run     # resolved settings, run nothing

Outputs: ``<out>/ckpt.pt`` (resume), ``model_ema.pt``, ``model_raw.pt`` (exports whose ``meta`` records model /
benchmark / schedule / n_levels / args / git), ``train_log.jsonl`` (appended), plus ``args.json``, ``log.txt`` and
``config.yaml`` (the resolved configuration). Default ``<out>`` =
``$GEM_RUNS_ROOT/train/ptv-<axis>-<model>-stage<k>-seed<s>``; the trainer auto-resumes from ckpt.pt there.
"""
from __future__ import annotations

import ast
import dataclasses
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from gem import cli                                   # noqa: E402
from benchmarks.ptv import common as D              # noqa: E402
from benchmarks.ptv.benchmark import PtVBenchmark     # noqa: E402

ENTRY, ENV = "train", "gem"
_FLAGGED = ("axis", "encoder", "hidden", "vec_dim")           # GEMv2Config fields that have their own CLI flag
_TRAINER_OWNED = ("k_max", "checkpoint", "patch_stride")      # set by train_in_process / GEMv2Config.__post_init__
# GEMv2Config fields this entry sets itself for training (no activation checkpointing); everything else = defaults
_LEGACY_RUNTIME_CFG = {"checkpoint": False}


def build_parser():
    p = cli.parser(__doc__)
    PtVBenchmark.add_args(p, tier=False)
    cli.add_model_args(p, choices=PtVBenchmark.model_choices(), default=D.DEFAULT_MODEL)   # gem_v2 family only
    cli.add_train_args(p)
    g = p.add_argument_group("benchmark knobs")
    g.add_argument("--data-root", default=None, help="ptv_v1 dataset root (default $GEM_DATA_ROOT/ptv_v1)")
    g.add_argument("--encoder", default=None, help="must agree with the model preset (consistency check only)")
    g.add_argument("--hidden", type=int, default=None,
                   help="override the preset's width (smoke / sweeps; the run name then uses GEM-<ENC>/<hidden>)")
    g.add_argument("--vec-dim", type=int, default=None, help="override the preset's factor vector width")
    g.add_argument("--revisit", type=int, default=None, help="micro-steps per record visit (IO knob; paper 4)")
    g.add_argument("--lru", type=int, default=None, help="record cache size (IO knob)")
    g.add_argument("--log-every", type=int, default=None)
    g.add_argument("--ckpt-every", type=int, default=None)
    g.add_argument("--cfg", action="append", default=None, metavar="KEY=VAL", help="extra GEMv2Config override")
    g.add_argument("--scene-emb", default=None, help="frozen scene-embedding table (scene-conditioned GEM)")
    g.add_argument("--scene-const", action="store_true", default=None)
    g.add_argument("--scene-encoder", default=None)
    return p


def _config_doc(args):
    if args.stage is None:
        raise SystemExit("[ptv.train] --stage is required (1 or 2)")
    doc = D.load_config(args.axis, args.config)
    return {"model": doc.get("model"), "train": D.stage_section(doc, int(args.stage))}


def model_flags(model: str, axis: str, hidden=None, vec_dim=None):
    """The preset (with optional ``--hidden`` / ``--vec-dim`` overrides applied) plus ``--cfg k=v`` for every
    GEMv2Config field the preset pins away from the dataclass default (GEM-DS/192 pins none: its stored cfg_kwargs
    are the defaults + hidden 192)."""
    from models.registry import get_preset
    from benchmarks.ptv.benchmark import gem_v2_config as build_config   # the PtV family builder
    from benchmarks.ptv.gem_v2 import GEMv2Config          # torch; gem env
    pr = get_preset(model)
    if hidden is not None or vec_dim is not None:
        h = int(hidden if hidden is not None else pr.hidden)
        pr = dataclasses.replace(pr, hidden=h, vec_dim=int(vec_dim if vec_dim is not None else pr.vec_dim),
                                 expected_params=None,
                                 name="GEM-%s/%d" % ("DS" if pr.encoder == "deepsets" else pr.encoder.upper(), h))
    cfg = build_config(pr, axis=axis)
    base = GEMv2Config(axis=axis, encoder=pr.encoder)
    out = []
    for f in dataclasses.fields(GEMv2Config):
        if f.name in _FLAGGED or f.name in _TRAINER_OWNED:
            continue
        v = getattr(cfg, f.name)
        if v != getattr(base, f.name):
            out += ["--cfg", "%s=%r" % (f.name, v)]
    return pr, out


def parse_cfg_pins(pins) -> Dict[str, Any]:
    """``--cfg KEY=VAL`` pairs as a dict: the value is ``ast.literal_eval``-ed, else kept as the string."""
    out: Dict[str, Any] = {}
    for kv in (pins or []):
        k, sep, v = kv.partition("=")
        if not sep:
            raise SystemExit("[ptv.train] --cfg %r: expected KEY=VAL" % (kv,))
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def legacy_namespace(args, preset, *, out_dir, data_root, init_from, stage) -> Dict[str, Any]:
    """The argument dict stored in ``ckpt.pt["args"]`` and ``args.json``: 35 keys in the spelling of the PtV resume
    layout (``n_steps`` = noise levels, ``nce`` = w_nce, ``w_d`` = w_dsm), which is what
    gem.checkpoint.find_checkpoint reads back (``n_steps`` -> n_levels)."""
    return {
        "accum": int(args.accum), "axis": args.axis, "cfg": list(args.cfg or []), "ckpt_every": int(args.ckpt_every),
        "data_root": str(data_root), "device": str(args.device or "auto"), "ema": float(args.ema), "encoder": preset.encoder,
        "freeze_base": bool(args.freeze_base), "grad_clip": float(args.grad_clip), "hidden": int(preset.hidden),
        "init_from": str(init_from or ""), "init_jitter": float(args.init_jitter),
        "limit_records": int(args.limit_records or 0), "log_every": int(args.log_every), "lr": float(args.lr),
        "lru": int(args.lru), "n_steps": int(args.n_levels), "n_sub": int(args.n_sub), "nce": float(args.w_nce),
        "nce_temp": float(args.nce_temp), "no_resume": bool(args.no_resume), "out": str(out_dir),
        "revisit": int(args.revisit), "scene_const": bool(args.scene_const), "scene_emb": str(args.scene_emb or ""),
        "scene_encoder": str(args.scene_encoder or ""), "scene_meta": None, "seed": int(args.seed), "stage": int(stage),
        "steps": int(args.steps), "threads": int(args.threads or 0), "vec_dim": int(preset.vec_dim),
        "w_d": float(args.w_dsm), "weight_decay": float(args.weight_decay),
    }


def train_in_process(args, bench: PtVBenchmark, preset, *, out_dir: Path, data_root: Path, init_from: Optional[str],
                     stage: int, run_name: str) -> int:
    """Build the energy (models.registry -> GEMv2, seeded before construction), the PtV pipeline + hooks, and run
    gem.train.Trainer.fit()."""
    import numpy as np
    import torch
    from gem.checkpoint import json_safe, make_meta
    from gem.energy import LegacyEnergyAdapter
    from gem.train import Trainer, TrainConfig, read_resume, seed_all
    from benchmarks.ptv.benchmark import gem_v2_config as build_config   # the PtV family builder
    from benchmarks.ptv.train_hooks import PtVPipeline, PtVTrainHooks, load_scene_emb
    from benchmarks.ptv.gem_v2 import GEMv2, GEMv2Config           # the PtV energy class

    device = args.device or "auto"
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_all(int(args.seed), int(args.threads or 0))     # torch.manual_seed BEFORE the model is built (seeded init)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # frozen side-input conditioning: load BEFORE the config so scene_dim widens the relation conditioning
    scene_tab, scene_meta = None, None
    if args.scene_emb:
        scene_tab, scene_meta = load_scene_emb(args.scene_emb)
        if args.scene_const:
            zero = np.zeros(scene_meta["dim"], dtype=np.float32)
            scene_tab = {k: zero for k in scene_tab}
            print("[ptv.train] scene-const control: every instance receives the whitened training mean (zeros)", flush=True)
        print("[ptv.train] scene conditioning: %d vectors, dim %d, encoder %s <- %s"
              % (scene_meta["n"], scene_meta["dim"], args.scene_encoder or "?", args.scene_emb), flush=True)

    resume = (not args.no_resume) and (out_dir / "ckpt.pt").exists()
    stored = read_resume(out_dir, device) if resume else None
    if stored is not None and stored.get("cfg_kwargs"):
        names = {f.name for f in dataclasses.fields(GEMv2Config)}
        cfg = GEMv2Config(**{k: v for k, v in stored["cfg_kwargs"].items() if k in names})   # rebuild the stored config
    else:
        overrides: Dict[str, Any] = dict(axis=args.axis, k_max=bench.k_max, **_LEGACY_RUNTIME_CFG)
        if scene_meta:
            overrides.update(scene_dim=int(scene_meta["dim"]), scene_encoder=str(args.scene_encoder or ""),
                             scene_stats=(tuple(float(x) for x in scene_meta["mu"]),
                                          tuple(float(x) for x in scene_meta["sd"])))
        overrides.update(parse_cfg_pins(args.cfg))
        cfg = build_config(preset, **overrides)
    cfg_kwargs = dataclasses.asdict(cfg)
    model = GEMv2(cfg).to(device).float()
    spec = bench.graph_spec(tau_emb=int(cfg.tau_emb), scene_dim=int(getattr(cfg, "scene_dim", 0)))
    energy = LegacyEnergyAdapter(model, spec)
    bench._energy = model

    ds = bench.design_space()
    regimes = bench.stage_regimes(stage)
    pipe = PtVPipeline(str(data_root), args.axis, regimes, model, ds, device,
                       limit_records=int(args.limit_records or 0), lru=int(args.lru), scene_emb=scene_tab)
    hooks = PtVTrainHooks(pipe, ds, device, w_dsm=float(args.w_dsm), w_nce=float(args.w_nce),
                          nce_temp=float(args.nce_temp))
    tcfg = TrainConfig.from_mapping(cli.train_config(args))
    legacy_args = legacy_namespace(args, preset, out_dir=out_dir, data_root=data_root, init_from=init_from,
                                   stage=stage)
    legacy_args["scene_meta"] = json_safe(scene_meta) if scene_meta else None
    resolved = {k: v for k, v in vars(args).items() if k not in ("provenance", "config_doc")}
    meta = make_meta(model=preset.name, benchmark=bench.full_name, fg_spec_hash=spec.hash(), recipe=args.axis,
                     schedule=tcfg.schedule, sigma_min=tcfg.sigma_min if tcfg.schedule == "logsnr" else None,
                     sigma_max=tcfg.sigma_max if tcfg.schedule == "logsnr" else None, n_levels=tcfg.n_levels,
                     args=resolved, extra={"run_name": run_name, "provenance": getattr(args, "provenance", {})})
    # the export meta is {"step", "axis", "stage", "weights"} + these fields; the envelope MARKER is left out on
    # purpose so gem.checkpoint classifies the files as "export" and PtVBenchmark.load_legacy (the loader design.py
    # passes to find_checkpoint) handles them; the schedule keys are read back by Checkpoint.schedule().
    meta.pop("gem_envelope", None)
    export_meta = {"axis": args.axis, "stage": int(stage), **meta}
    n_par = sum(p.numel() for p in model.parameters())
    print("[ptv.train] model %s (%s, %d params) axis=%s stage=%d regimes=%s records=%d device=%s"
          % (preset.name, type(model).__name__, n_par, args.axis, stage, list(regimes), len(pipe.rows), device), flush=True)
    trainer = Trainer(bench, energy, tcfg, out_dir, hooks=hooks, init_from=init_from,
                      widen_scene_dim=int(getattr(cfg, "scene_dim", 0)), freeze_base=bool(args.freeze_base),
                      device=device, args=legacy_args, cfg_kwargs=cfg_kwargs, export_meta=export_meta,
                      resume=not args.no_resume, log_every=int(args.log_every), ckpt_every=int(args.ckpt_every),
                      revisit=int(args.revisit), stage=stage, extra_artifacts=True, json_safe_args=True,
                      prefix="[ptv.train]")
    trainer.fit()
    return 0


def main(argv=None) -> int:
    p = build_parser()
    args = cli.parse_with_config(p, _config_doc, argv)
    if not args.dry_run:
        cli.require_env(ENV)
    bench = PtVBenchmark(args.axis)
    stage = int(args.stage)
    preset, mflags = model_flags(args.model, args.axis, args.hidden, args.vec_dim)
    model_name = preset.name                      # == args.model unless --hidden / --vec-dim overrode the preset
    if args.encoder and args.encoder != preset.encoder:
        raise SystemExit("[ptv.train] --encoder %s disagrees with model %s (encoder %s)" % (args.encoder, preset.name, preset.encoder))
    notes = ["model %s (encoder %s, hidden %d, vec_dim %d)" % (preset.name, preset.encoder, preset.hidden, preset.vec_dim),
             "stage %d regimes %s" % (stage, list(getattr(args, "regimes", None) or bench.stage_regimes(stage)))]

    root = D.runs_root(dry_run=args.dry_run)
    run_name = cli.run_name("train", "ptv", model_name, args.seed, axis=args.axis, stage=stage)
    out_dir = Path(args.out_dir) if args.out_dir else root / "train" / run_name
    paper = D.stage_section(D.load_config(args.axis, args.config), stage)
    reasons = []
    if int(args.steps) < int(paper["steps"]):
        reasons.append("--steps %d < paper stage-%d %d" % (args.steps, stage, paper["steps"]))
    if args.limit_records:
        reasons.append("--limit-records %s" % args.limit_records)
    if int(args.n_sub) < int(paper["n_sub"]):
        reasons.append("--n-sub %d < paper %d" % (args.n_sub, paper["n_sub"]))
    out_dir = D.guard(out_dir, args=args, kind="train", reasons=reasons, dry_run=args.dry_run)

    # stage 2 initialises from stage 1 of the same run name unless --init-from is given
    init_from = args.init_from
    if stage == 2 and init_from in (None, "", "stage1"):
        init_from = str((Path(args.out_dir).parent if args.out_dir else root / "train")
                        / cli.run_name("train", "ptv", model_name, args.seed, axis=args.axis, stage=1) / "ckpt.pt")
        if not args.dry_run and not Path(init_from).exists():
            raise SystemExit("[ptv.train] stage 2 needs the stage-1 checkpoint %s (run --stage 1 first, or pass "
                             "--init-from <ckpt.pt>)" % init_from)
        notes.append("init-from %s" % init_from)
    elif stage == 1:
        init_from = args.init_from if args.init_from not in ("stage1",) else None
    if init_from:                                     # precedence: the init checkpoint's schedule > YAML
        notes.append(D.apply_ckpt_meta(args, init_from, dry_run=args.dry_run, what="init-from"))
    if args.schedule not in (None, "cosine"):
        raise SystemExit("[ptv.train] the PtV energy is trained on the cosine schedule only (got schedule %s from the %s)"
                         % (args.schedule, args.provenance.get("schedule", "?")))
    data_root = Path(args.data_root) if args.data_root else D.ptv_data_root(dry_run=args.dry_run)

    args.run_name, args.init_from_resolved = run_name, init_from
    args.trainer = "gem.train.Trainer"
    D.write_config(args, out_dir, dry_run=args.dry_run)
    notes += ["run %s" % run_name, "out %s" % out_dir, "data %s" % data_root]
    print(D.env_name_line(ENTRY, ENV), flush=True)
    for n in notes:
        print("[ptv.%s] %s" % (ENTRY, n), flush=True)
    if args.dry_run:
        print("[ptv.%s] DRY-RUN: nothing was run" % ENTRY, flush=True)
        return 0
    return train_in_process(args, bench, preset, out_dir=out_dir, data_root=data_root, init_from=init_from,
                            stage=stage, run_name=run_name)


if __name__ == "__main__":
    sys.exit(main())
