"""Shared CLI plumbing for the benchmark entry scripts (argparse + YAML).

torch-free at import (``generator`` imports it lazily); pyyaml is a hard dependency of both environments.

Config precedence: CLI > checkpoint meta (noise schedule only: ``schedule / sigma_min / sigma_max``)
> ``benchmarks/<b>/configs/<axis>.yaml`` > dataclass defaults. Every argparse dest that ``add_*_args`` registers
defaults to ``None`` so ``parse_with_config`` can tell "given on the CLI" from "not given"; the resolved value and
its source (``cli | argparse-default | ckpt | yaml | default``) are recorded in ``args.provenance`` and written by
``write_resolved_config`` to ``config.yaml`` next to the outputs.

YAML file (one per axis, loaded by ``load_yaml_config(dir) -> {stem: doc}``)::

    # paper: tab:main_parts
    model: GEM-DS/192
    ckpt: gem-ptv-parts
    train:   {steps: 30000, n_sub: 512}
    sampler: {S: 120, R: 1, P: 32, K_v: 8, t_pem: 0.4}

Section names are ignored when flattening (a dest may appear once); the sampler dials may be spelled as the
SamplerConfig fields (``S R P K_v``) or as their argparse dests (``steps recur n_candidates top``).

Flags: sampler ``--steps`` (S), ``--recur`` (R), ``-P/--n-candidates`` (P), ``--top`` (K_v), ``--t-pem``,
``--resample-every``, ``--ess-min``, ``--lam``, ``--ramp``, ``--rho``, ``--eta``, ``--dump-every``, ``--chunk-frames``;
trainer ``--lr --weight-decay --grad-clip --accum --ema --w-d --nce --nce-temp --n-steps --n-sub --init-jitter --stage
--init-from --freeze-base --no-resume --limit-records``. The defaults are the paper's settings.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
import platform
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from gem import paths as _paths
from gem.checkpoint import json_safe
from gem.verify import Submission, to_ptv_design_json, write_json_atomic

__all__ = [
    "SAMPLER_DEFAULTS", "TRAIN_DEFAULTS", "RUN_DEFAULTS", "ENTRY_DEFAULTS", "DIAL_DEST", "DEST_DIAL", "SCHEDULE_KEYS",
    "RAMPS", "SCHEDULES", "parser", "add_model_args", "add_sampler_args", "add_train_args",
    "load_yaml_config", "flatten_config", "parse_with_config", "parse_with_recipe", "apply_ckpt_meta",
    "sampler_config", "train_config", "write_resolved_config",
    "PROTECTED_ROOTS", "protected_roots", "site_protected_roots", "site_evidence_roots", "evidence_roots",
    "is_protected", "smoke_reasons", "guard_out",
    "GuardRefusal", "GUARD_EXIT",
    "explicit_out", "shared_root_of",
    "seed_for", "instance_seed", "generator",
    "ENVS", "env_status", "require_env",
    "run_name", "run_dir", "write_submission",
]

# SamplerConfig defaults (the settings of the paper's main table)
SAMPLER_DEFAULTS: Dict[str, Any] = dict(
    S=120, R=1, P=32, K_v=8,
    t_pem=0.4, resample_every=10, ess_min=0.0,
    lam=2.0, ramp="cosine-late", rho=0.5, eta=1.0,
    dump_every=0, chunk_frames=8, seed=0,
    schedule=None, sigma_min=None, sigma_max=None,
)
# TrainConfig defaults (the stage-1 training settings of the paper's PtV models)
TRAIN_DEFAULTS: Dict[str, Any] = dict(
    steps=30_000, lr=1e-4, weight_decay=1e-4, grad_clip=1.0, accum=4,
    ema=0.999, w_dsm=1.0, w_nce=0.5, nce_temp=1.0, n_levels=100, seed=0,
    n_sub=512, init_jitter=1e-3,
    schedule="cosine", sigma_min=2e-4, sigma_max=10.0,
    clip_mode="global", ebar_denom="n_active",
)
RUN_DEFAULTS: Dict[str, Any] = dict(seed=0, device="auto", threads=0, out_dir=None, config=None)
ENTRY_DEFAULTS: Dict[str, Any] = dict(model=None, ckpt=None, stage=None, init_from=None, freeze_base=False,
                                      no_resume=False, limit_records=0)
DIAL_DEST: Dict[str, str] = {"S": "steps", "R": "recur", "P": "n_candidates", "K_v": "top"}   # SamplerConfig field -> argparse dest
DEST_DIAL: Dict[str, str] = {v: k for k, v in DIAL_DEST.items()}
SCHEDULE_KEYS: Tuple[str, ...] = ("schedule", "sigma_min", "sigma_max")   # the only values a checkpoint may override
RAMPS = ("none", "linear", "cosine", "late", "cosine-late")               # == gem.sample.RAMPS
SCHEDULES = ("cosine", "logsnr")

_TABLES_ATTR = "_gem_tables"          # parser attribute: list of (table name, {dest: default})


def _tables(p: argparse.ArgumentParser) -> List[Tuple[str, Dict[str, Any]]]:
    if not hasattr(p, _TABLES_ATTR):
        setattr(p, _TABLES_ATTR, [])
    return getattr(p, _TABLES_ATTR)


def _dest_defaults(table: Mapping[str, Any]) -> Dict[str, Any]:
    """A defaults table keyed by argparse dest (sampler dials S/R/P/K_v renamed)."""
    return {DIAL_DEST.get(k, k): v for k, v in table.items()}


# ----------------------------------------------------------------------------------------------------------- #
# argparse groups
# ----------------------------------------------------------------------------------------------------------- #
def parser(doc: Optional[str] = None, **kwargs) -> argparse.ArgumentParser:
    """``ArgumentParser(allow_abbrev=False, description=doc, RawDescriptionHelpFormatter)`` with the run group:
    ``--config`` (YAML file or directory; default = the benchmark's configs dir chosen by the entry), ``--out``
    (dest ``out_dir``; default = ``run_dir(...)`` derived by the entry), ``--seed``, ``--device``, ``--threads``,
    ``--dry-run`` (print the resolved command / config and exit)."""
    kwargs.setdefault("allow_abbrev", False)
    kwargs.setdefault("description", doc)
    kwargs.setdefault("formatter_class", argparse.RawDescriptionHelpFormatter)
    p = argparse.ArgumentParser(**kwargs)
    g = p.add_argument_group("run")
    g.add_argument("--config", default=None,
                   help="YAML file, or directory of <axis>.yaml files (default: the benchmark's configs/)")
    g.add_argument("--out", dest="out_dir", default=None,
                   help="output directory (default: <GEM_RUNS_ROOT>/{train,designs,eval}/<run name>)")
    g.add_argument("--seed", type=int, default=None, help="default 0")
    g.add_argument("--device", default=None, help="auto | cpu | cuda[:i] (default auto)")
    g.add_argument("--threads", type=int, default=None, help="torch CPU threads (default 0 = torch default)")
    g.add_argument("--dry-run", action="store_true", default=False,
                   help="resolve the configuration, print it and exit without running")
    _tables(p).append(("run", dict(RUN_DEFAULTS)))
    return p


def add_model_args(p: argparse.ArgumentParser, choices: Sequence[str], default: Optional[str] = None) -> None:
    """``--model`` (choices come from models.registry via the ENTRY script; gem never imports models) and
    ``--ckpt`` (registered name or path, gem.checkpoint.find_checkpoint)."""
    g = p.add_argument_group("model")
    g.add_argument("--model", choices=list(choices), default=None,
                   help="model preset (default: the YAML's `model`%s)" % (", else %s" % default if default else ""))
    g.add_argument("--ckpt", default=None,
                   help="checkpoint: registered name (%s) or path (default: the YAML's `ckpt`)"
                        % ", ".join(_registered_names()))
    tab = dict(model=default, ckpt=None)
    _tables(p).append(("model", tab))


def _registered_names() -> List[str]:
    from gem.checkpoint import registered_names
    return registered_names()


def add_sampler_args(p: argparse.ArgumentParser, defaults: Optional[Mapping[str, Any]] = None) -> None:
    """The inference dials S / R / P / K_v (+ PEM and guidance knobs) under their flag spellings. All argparse
    defaults are None; ``defaults`` (SamplerConfig fields or dests) overrides SAMPLER_DEFAULTS as the last
    fallback of ``parse_with_config``."""
    tab = _dest_defaults(SAMPLER_DEFAULTS)
    if defaults:
        tab.update(_dest_defaults(defaults))
    g = p.add_argument_group("sampler", "inference-time dials; defaults from the YAML, else %s"
                             % {DEST_DIAL.get(k, k): v for k, v in tab.items() if v is not None})
    g.add_argument("--steps", type=int, default=None, help="S: diffusion levels (depth)")
    g.add_argument("--recur", type=int, default=None, help="R: per-level self-recurrence (1 = off)")
    g.add_argument("-P", "--n-candidates", type=int, default=None, help="P: population")
    g.add_argument("--top", type=int, default=None, help="K_v: designs verified in the true simulator")
    g.add_argument("--t-pem", type=float, default=None, help="PEM resampling temperature on Ebar_total")
    g.add_argument("--resample-every", type=int, default=None)
    g.add_argument("--ess-min", type=float, default=None,
                   help="ESS-adaptive PEM: resample only when ESS < ess_min * P (0 = unconditional)")
    g.add_argument("--lam", type=float, default=None, help="peak lambda(tau) on J")
    g.add_argument("--ramp", choices=list(RAMPS), default=None)
    g.add_argument("--rho", type=float, default=None, help="weight of the design penalty R")
    g.add_argument("--eta", type=float, default=None, help="ancestral-noise scale: 1.0 = DDPM posterior, 0.0 = DDIM")
    g.add_argument("--dump-every", type=int, default=None, help="anytime dumps every this many levels (0 = off)")
    g.add_argument("--chunk-frames", type=int, default=None, help="frame chunking of the energy (memory knob)")
    g.add_argument("--schedule", choices=list(SCHEDULES), default=None,
                   help="noise schedule (default: the checkpoint's meta, then the YAML, then cosine)")
    g.add_argument("--sigma-min", type=float, default=None, help="logsnr schedule only")
    g.add_argument("--sigma-max", type=float, default=None, help="logsnr schedule only")
    _tables(p).append(("sampler", tab))


def add_train_args(p: argparse.ArgumentParser, defaults: Optional[Mapping[str, Any]] = None) -> None:
    """TrainConfig fields; ``--w-d / --nce / --n-steps`` also accept the field-name spellings ``--w-dsm / --w-nce /
    --n-levels``. Also registers the entry flags ``--stage --init-from --freeze-base --no-resume --limit-records``."""
    tab = dict(TRAIN_DEFAULTS)
    if defaults:
        tab.update(defaults)
    g = p.add_argument_group("train", "training; defaults from the YAML, else %s" % tab)
    g.add_argument("--stage", type=int, choices=[1, 2], default=None, help="training stage (benchmarks with two)")
    g.add_argument("--steps", type=int, default=None, help="optimizer steps (each = --accum micro-steps)")
    g.add_argument("--lr", type=float, default=None)
    g.add_argument("--weight-decay", type=float, default=None)
    g.add_argument("--grad-clip", type=float, default=None)
    g.add_argument("--accum", type=int, default=None)
    g.add_argument("--ema", type=float, default=None)
    g.add_argument("--w-d", "--w-dsm", dest="w_dsm", type=float, default=None, help="design-block DSM weight")
    g.add_argument("--nce", "--w-nce", dest="w_nce", type=float, default=None, help="InfoNCE weight")
    g.add_argument("--nce-temp", type=float, default=None)
    g.add_argument("--n-steps", "--n-levels", dest="n_levels", type=int, default=None, help="diffusion levels")
    g.add_argument("--n-sub", type=int, default=None, help="particles per subsampled-exact micro-step")
    g.add_argument("--init-jitter", type=float, default=None,
                   help="std of the symmetry-breaking noise on exactly-zero-initialised parameters (0 disables)")
    g.add_argument("--schedule", choices=list(SCHEDULES), default=None)
    g.add_argument("--sigma-min", type=float, default=None, help="logsnr schedule only")
    g.add_argument("--sigma-max", type=float, default=None, help="logsnr schedule only")
    g.add_argument("--clip-mode", choices=["global"], default=None)
    g.add_argument("--ebar-denom", default=None)
    g.add_argument("--init-from", default=None, help="init checkpoint (stage 2: default the stage-1 export)")
    g.add_argument("--freeze-base", action="store_true", default=None,
                   help="train ONLY the appended scene columns")
    g.add_argument("--no-resume", action="store_true", default=None, help="ignore an existing ckpt.pt in --out")
    g.add_argument("--limit-records", type=int, default=None, help="cap manifest rows (smoke); 0 = all")
    _tables(p).append(("train", tab))
    _tables(p).append(("entry", {k: v for k, v in ENTRY_DEFAULTS.items() if k not in ("model", "ckpt")}))


# ----------------------------------------------------------------------------------------------------------- #
# YAML + precedence
# ----------------------------------------------------------------------------------------------------------- #
def _resolve_config_path(path) -> Path:
    p = Path(path).expanduser()
    if p.exists():
        return p
    if not p.is_absolute():
        q = _paths.REPO_ROOT / p
        if q.exists():
            return q
    return p


def load_yaml_config(dir_or_file) -> Dict[str, Dict[str, Any]]:
    """``{stem: document}`` for every ``*.yaml`` / ``*.yml`` in a directory (or the single file given). Relative
    paths are tried against the CWD, then the repository root. A missing directory yields ``{}`` (an entry may
    run before its configs exist); a missing FILE raises."""
    p = _resolve_config_path(dir_or_file)
    if p.is_file():
        return {p.stem: yaml.safe_load(p.read_text(encoding="utf-8")) or {}}
    if not p.is_dir():
        if str(dir_or_file).endswith((".yaml", ".yml")):
            raise FileNotFoundError("config file %s does not exist" % dir_or_file)
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for f in sorted(list(p.glob("*.yaml")) + list(p.glob("*.yml"))):
        out[f.stem] = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    return out


def flatten_config(doc: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """One-level flatten of a YAML document: dict-valued keys are sections whose entries are merged (sampler dials
    S / R / P / K_v renamed to their dests); a dest occurring twice with different values is an error.

    Because ``train.steps`` and ``sampler.S`` both map to the dest ``steps``, pass ONE section per entry
    (``lambda a: PAPER[a.axis]["sampler"]`` or ``{"train": ..., "stages": ...}``), not a whole benchmark document
    that carries both a ``train`` and a ``sampler`` section."""
    flat: Dict[str, Any] = {}
    seen: Dict[str, str] = {}

    def put(k: str, v: Any, where: str) -> None:
        d = DIAL_DEST.get(k, k)
        if d in flat and flat[d] != v:
            raise ValueError("config key %r given twice (%s and %s) with different values" % (d, seen[d], where))
        flat[d] = v
        seen[d] = where

    for k, v in (doc or {}).items():
        if isinstance(v, Mapping):
            for kk, vv in v.items():
                put(str(kk), vv, k)
        else:
            put(str(k), v, "top level")
    return flat


def parse_with_config(p: argparse.ArgumentParser, config_fn: Optional[Callable[[argparse.Namespace], Any]] = None,
                      argv: Optional[Sequence[str]] = None, meta: Optional[Mapping[str, Any]] = None
                      ) -> argparse.Namespace:
    """Parse, then fill every unset dest by precedence CLI > checkpoint meta (SCHEDULE_KEYS only) > YAML (the
    document ``config_fn(args)`` returns, e.g. ``lambda a: PAPER[a.axis]``) > registered defaults tables.
    ``args.provenance[dest]`` records the winning source. Pass ``meta`` when the checkpoint is already read;
    otherwise call ``apply_ckpt_meta(args, ck.meta)`` after ``find_checkpoint`` (it only replaces yaml / default
    values, never CLI ones)."""
    args = p.parse_args(list(argv) if argv is not None else None)
    prov: Dict[str, str] = {}
    action_defaults = {a.dest: a.default for a in p._actions if a.dest != "help"}
    for dest, val in vars(args).items():
        if val is None:
            continue
        prov[dest] = "argparse-default" if (dest in action_defaults and action_defaults[dest] is not None
                                           and val == action_defaults[dest]) else "cli"
    args.provenance = prov
    if meta:
        apply_ckpt_meta(args, meta)
    doc = config_fn(args) if config_fn is not None else None
    flat = flatten_config(doc) if doc else {}
    for dest, val in flat.items():
        if getattr(args, dest, None) is None:
            setattr(args, dest, val)
            prov[dest] = "yaml"
    for _, tab in _tables(p):
        for dest, val in tab.items():
            if getattr(args, dest, None) is None and val is not None:
                setattr(args, dest, val)
                prov[dest] = "default"
    # dests that stayed None are recorded so config.yaml shows them (e.g. sigma_min under the cosine schedule)
    for dest in vars(args):
        if dest != "provenance" and getattr(args, dest) is None and dest not in prov:
            prov[dest] = "unset"
    args.config_doc = json_safe(doc) if doc else None
    return args


parse_with_recipe = parse_with_config   # alias


def apply_ckpt_meta(args: argparse.Namespace, meta: Optional[Mapping[str, Any]]) -> List[str]:
    """Copy SCHEDULE_KEYS from a checkpoint's meta into ``args`` unless the CLI set them (provenance ``cli``).
    Returns the dests that changed. A logsnr-trained energy sampled on the cosine schedule runs without error but
    on the wrong noise levels, which is why the checkpoint outranks the YAML here."""
    if not meta:
        return []
    prov = getattr(args, "provenance", None)
    if prov is None:
        prov = args.provenance = {}
    changed = []
    for k in SCHEDULE_KEYS:
        if k not in meta or meta[k] is None or not hasattr(args, k):
            continue
        if prov.get(k) == "cli":
            continue
        if getattr(args, k) != meta[k] or prov.get(k) != "ckpt":
            setattr(args, k, meta[k])
            prov[k] = "ckpt"
            changed.append(k)
    return changed


def sampler_config(args: argparse.Namespace) -> Dict[str, Any]:
    """SamplerConfig kwargs (field names) from a parsed namespace: ``gem.sample.SamplerConfig(**d)``."""
    return {f: getattr(args, DIAL_DEST.get(f, f), SAMPLER_DEFAULTS[f]) for f in SAMPLER_DEFAULTS}


def train_config(args: argparse.Namespace) -> Dict[str, Any]:
    """TrainConfig kwargs (field names) from a parsed namespace: ``gem.train.TrainConfig(**d)``."""
    return {f: getattr(args, f, TRAIN_DEFAULTS[f]) for f in TRAIN_DEFAULTS}


def write_resolved_config(args: argparse.Namespace, out_dir) -> Path:
    """``<out_dir>/config.yaml``: the resolved arguments, the provenance of each, the YAML document that was used,
    the path roots (gem.paths.provenance), argv, python and host."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ns = {k: v for k, v in vars(args).items() if k not in ("provenance", "config_doc")}
    doc = {
        "args": json_safe(ns),
        "provenance": dict(getattr(args, "provenance", {}) or {}),
        "config_doc": getattr(args, "config_doc", None),
        "paths": _paths.provenance(),
        "argv": list(sys.argv),
        "python": sys.version.split()[0],
        "host": platform.node(),
        "cwd": os.getcwd(),
    }
    path = out_dir / "config.yaml"
    tmp = path.with_name(path.name + ".tmp%d" % os.getpid())
    tmp.write_text(yaml.safe_dump(doc, sort_keys=True, default_flow_style=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


# ----------------------------------------------------------------------------------------------------------- #
# output guard
# ----------------------------------------------------------------------------------------------------------- #
# Protected roots are OPTIONAL and user-defined: ``GEM_EVIDENCE_ROOTS`` (results that must never be overwritten) and
# ``GEM_PROTECTED_ROOTS`` (shared trees). Both are os.pathsep-separated lists read from the environment and from
# ``site.env``, and both are treated alike by ``guard_out``: writable only with GEM_ALLOW_PROTECTED_OUT=1, and never
# for smoke settings. With neither set the guard is a no-op.
_PAPER_EVIDENCE_SUBPATHS: Tuple[Tuple[str, str], ...] = ()   # (path variable, sub-directory) pairs; none built in


def _site_list(var: str) -> Tuple[str, ...]:
    """``var`` (os.pathsep-separated paths) from the environment AND from ``site.env`` -- the UNION, so a value
    exported in the shell can add roots but never drop those of site.env -- realpath-normalised, sorted."""
    vals = (os.environ.get(var, ""), _paths.read_site_env().get(var, ""))
    roots = [r.strip() for v in vals for r in v.split(os.pathsep) if r.strip()]
    return tuple(sorted({os.path.realpath(os.path.expanduser(r)) for r in roots}))


def site_protected_roots() -> Tuple[str, ...]:
    """``GEM_PROTECTED_ROOTS`` of the environment and of site.env (union, realpath-normalised): e.g. a shared result
    tree. Writing under one needs ``GEM_ALLOW_PROTECTED_OUT=1``, and smoke settings are always refused there
    (``guard_out``). Empty when the variable is not set."""
    return _site_list("GEM_PROTECTED_ROOTS")


def site_evidence_roots() -> Tuple[str, ...]:
    """``GEM_EVIDENCE_ROOTS`` of the environment and of site.env (union, realpath-normalised): results to preserve,
    given by ABSOLUTE path so that pointing GEM_RUNS_ROOT elsewhere does not unprotect them. Empty when not set."""
    return _site_list("GEM_EVIDENCE_ROOTS")


def evidence_roots() -> Tuple[str, ...]:
    """``site_evidence_roots()`` plus the ``_PAPER_EVIDENCE_SUBPATHS`` entries that resolve (none are built in),
    realpath-normalised. ``guard_out`` treats them like every protected root."""
    roots = []
    for var, sub in _PAPER_EVIDENCE_SUBPATHS:
        try:
            r = _paths.resolve(var)
        except _paths.PathsError:
            r = None
        if r is not None:
            roots.append(str(r / sub))
    roots += list(site_evidence_roots())
    return tuple(sorted({os.path.realpath(os.path.expanduser(r)) for r in roots}))


def protected_roots() -> Tuple[str, ...]:
    """``evidence_roots()`` + ``site_protected_roots()``, realpath-normalised. No path is hard-coded: the roots come
    from ``GEM_EVIDENCE_ROOTS`` / ``GEM_PROTECTED_ROOTS`` (environment or site.env); empty when neither is set."""
    return tuple(sorted(set(evidence_roots()) | set(site_protected_roots())))


PROTECTED_ROOTS: Tuple[str, ...] = protected_roots()


def is_protected(path, protected: Optional[Sequence[str]] = None) -> Optional[str]:
    """The protected root that contains ``path`` (after realpath), or None."""
    p = os.path.realpath(os.path.expanduser(str(path)))
    for root in (protected if protected is not None else protected_roots()):
        root = os.path.realpath(os.path.expanduser(str(root)))
        if p == root or p.startswith(root.rstrip(os.sep) + os.sep):
            return root
    return None


SMOKE_TRAIN_STEPS = 30_000     # --steps below this is a smoke training run
SMOKE_DESIGN_S = 50            # S below this, or P below SMOKE_DESIGN_P, is a smoke design run
SMOKE_DESIGN_P = 8


def smoke_reasons(args: Any, kind: str = "auto", *, train_steps: Optional[int] = None) -> List[str]:
    """Why ``args`` describe a smoke run: train ``--steps < train_steps`` (default ``SMOKE_TRAIN_STEPS`` = the paper's
    stage-1 30000; pass the stage's own paper value, e.g. 5000 for PtV stage 2, so a paper-setting stage-2 run is not
    called a smoke run) / ``--limit-records``; design ``--scaffold-frames``, small ``-P``, small ``--steps`` (S);
    sim ``--horizon-override``. ``kind="auto"`` infers train (has ``accum`` or ``stage``) vs design (has
    ``n_candidates``) vs sim."""
    g = (lambda k: getattr(args, k, None)) if not isinstance(args, Mapping) else (lambda k: args.get(k))
    if kind == "auto":
        if g("accum") is not None or g("stage") is not None or g("limit_records") is not None:
            kind = "train"
        elif g("n_candidates") is not None or g("top") is not None:
            kind = "design"
        else:
            kind = "sim"
    out: List[str] = []
    if kind == "train":
        thr = SMOKE_TRAIN_STEPS if train_steps is None else int(train_steps)
        if g("steps") is not None and int(g("steps")) < thr:
            out.append("--steps %s < %d" % (g("steps"), thr))
        if g("limit_records"):
            out.append("--limit-records %s" % g("limit_records"))
    elif kind == "design":
        if g("scaffold_frames"):
            out.append("--scaffold-frames %s" % g("scaffold_frames"))
        if g("n_candidates") is not None and int(g("n_candidates")) < SMOKE_DESIGN_P:
            out.append("-P %s < %d" % (g("n_candidates"), SMOKE_DESIGN_P))
        if g("steps") is not None and int(g("steps")) < SMOKE_DESIGN_S:
            out.append("--steps %s < %d" % (g("steps"), SMOKE_DESIGN_S))
    if g("horizon_override") is not None:
        out.append("--horizon-override %s" % g("horizon_override"))
    return out


GUARD_EXIT = 3          # the refusal exit code (== benchmarks/ptv/common.py REFUSE_EXIT)


class GuardRefusal(SystemExit):
    """``SystemExit`` with exit code ``GUARD_EXIT`` (3) whose ``str()`` is the refusal message. ``guard_out`` prints
    the message to stderr before raising, because the interpreter prints nothing for an integer exit code."""

    def __init__(self, message: str) -> None:
        super().__init__(GUARD_EXIT)
        self.message = message

    def __str__(self) -> str:
        return self.message


def _refuse(message: str) -> "GuardRefusal":
    print(message, file=sys.stderr, flush=True)
    return GuardRefusal(message)


def explicit_out(args: Any) -> Optional[bool]:
    """Whether ``--out`` was given on the command line: ``args.provenance["out_dir"] == "cli"`` for entries parsed by
    ``parse_with_config``, else ``args.out_dir is not None`` for plain-argparse entries; ``None`` when ``args`` says
    nothing about it (no ``out_dir`` attribute / key)."""
    if args is None:
        return None
    g = (lambda k: getattr(args, k, None)) if not isinstance(args, Mapping) else (lambda k: args.get(k))
    prov = g("provenance")
    if isinstance(prov, Mapping) and "out_dir" in prov:
        return prov["out_dir"] == "cli"
    has = ("out_dir" in args) if isinstance(args, Mapping) else hasattr(args, "out_dir")
    if has:
        return g("out_dir") is not None
    return None


def shared_root_of(path) -> Optional[str]:
    """The result root (``$GEM_RUNS_ROOT`` / ``$GEM_DATA_ROOT``, when resolvable) that contains ``path``, or None:
    the default output location of every entry."""
    p = os.path.realpath(os.path.expanduser(str(path)))
    for fn in (_paths.runs_root, _paths.data_root):
        try:
            r = fn()
        except _paths.PathsError:
            continue
        if r is None:
            continue
        root = os.path.realpath(str(r))
        if p == root or p.startswith(root.rstrip(os.sep) + os.sep):
            return root
    return None


def guard_out(out_dir, protected: Optional[Sequence[str]] = None, *, args: Any = None,
              kind: str = "auto", reasons: Optional[Sequence[str]] = None,
              allow_env: str = "GEM_ALLOW_PROTECTED_OUT") -> Path:
    """Return the resolved output Path, or refuse (``GuardRefusal``, a SystemExit with code 3, message printed to
    stderr) when it lies under a protected root (``protected_roots()``: ``GEM_EVIDENCE_ROOTS`` /
    ``GEM_PROTECTED_ROOTS``). With no protected root configured every path passes.

    Under a protected root, SMOKE settings (``reasons``, else ``smoke_reasons(args, kind)``) are always refused;
    other settings are refused unless ``GEM_ALLOW_PROTECTED_OUT=1`` (a deliberate full-setting run). ``protected=None``
    recomputes ``protected_roots()`` at call time (so variables set after import count); pass ``PROTECTED_ROOTS`` or
    your own list to pin it. When ``--out`` was not given (``explicit_out(args)`` is False) the refusal message says
    that the path is the entry's default output."""
    if out_dir is None:
        raise ValueError("guard_out: out_dir is None (derive it with run_dir first)")
    path = Path(os.path.realpath(os.path.expanduser(str(out_dir))))
    root = is_protected(path, protected)
    why = list(reasons) if reasons is not None else (smoke_reasons(args, kind) if args is not None else [])
    if root is None:
        return path
    default_note = (" (no --out was given: this is the entry's default output)"
                    if explicit_out(args) is False else "")
    if why:
        raise _refuse("[gem.cli] refusing to write %s: it is under the protected root %s%s and the "
                      "settings are a smoke run (%s). Pass --out <scratch dir> (mktemp -d)."
                      % (path, root, default_note, "; ".join(why)))
    if os.environ.get(allow_env, "").strip() not in ("1", "true", "yes"):
        raise _refuse("[gem.cli] refusing to write %s: it is under the protected root %s (paper evidence or the shared "
                      "site result tree)%s. Pass --out <scratch dir> (mktemp -d), or set %s=1 for a deliberate "
                      "paper-setting run." % (path, root, default_note, allow_env))
    return path


# ----------------------------------------------------------------------------------------------------------- #
# seeding
# ----------------------------------------------------------------------------------------------------------- #
def seed_for(seed: int, inst_seed: int) -> int:
    """The per-instance generator seed: ``(seed * 1_000_003 + inst_seed) % 2**63``."""
    return (int(seed) * 1_000_003 + int(inst_seed)) % 2 ** 63


def instance_seed(inst: Any) -> int:
    """The instance's own seed: PtV ``spec["seed"]`` (Instance.scene["seed"]), else ``meta["seed"]``, else the
    ``s<seed>`` token of a ``__``-separated instance_id (``<a>__<b>__s<seed>``), else 0."""
    scene = getattr(inst, "scene", None)
    if isinstance(scene, Mapping) and scene.get("seed") is not None:
        return int(scene["seed"])
    meta = getattr(inst, "meta", None)
    if isinstance(meta, Mapping) and meta.get("seed") is not None:
        return int(meta["seed"])
    iid = str(getattr(inst, "instance_id", ""))
    for tok in iid.split("__"):
        if len(tok) > 1 and tok[0] == "s" and tok[1:].isdigit():
            return int(tok[1:])
    return 0


def generator(args: Any, inst: Any, device: str = "cpu"):
    """The per-instance ``torch.Generator`` on ``device``, seeded with ``seed_for(args.seed, instance_seed(inst))``.
    Also calls ``torch.manual_seed(args.seed)``, so the global stream restarts for every instance."""
    import torch
    seed = int(getattr(args, "seed", 0) or 0)
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed_for(seed, instance_seed(inst)))
    return gen


# ----------------------------------------------------------------------------------------------------------- #
# environments (simulator-side entries call require_env("ptv_sim"))
# ----------------------------------------------------------------------------------------------------------- #
ENVS: Dict[str, Dict[str, Any]] = {
    # name: {"python": major.minor prefix, "needs": {dist: version prefix}, "forbids": (dists that must be absent)}
    "gem":         {"python": "3", "needs": {"torch": "2."}, "forbids": ()},        # envs/gem.yml
    "ptv_sim":     {"python": "3", "needs": {"taichi": "1.7"}, "forbids": ()},      # envs/ptv_sim.yml
}


def _dist_version(dist: str) -> Optional[str]:
    """Installed version of ``dist`` WITHOUT importing it (importlib.metadata), None when absent."""
    if importlib.util.find_spec(dist) is None:
        return None
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "?"


def env_status(name: str) -> Tuple[bool, List[str], Dict[str, Optional[str]]]:
    """(ok, problems, found versions) of the ACTIVE interpreter against ``ENVS[name]``; nothing is imported."""
    if name not in ENVS:
        raise KeyError("unknown environment %r (known: %s)" % (name, ", ".join(ENVS)))
    spec = ENVS[name]
    problems: List[str] = []
    found: Dict[str, Optional[str]] = {"python": platform.python_version()}
    if not found["python"].startswith(spec["python"] + "."):
        problems.append("python %s (expected %s.x)" % (found["python"], spec["python"]))
    for dist, prefix in spec["needs"].items():
        v = _dist_version(dist)
        found[dist] = v
        if v is None:
            problems.append("%s not importable" % dist)
        elif v != "?" and not v.startswith(prefix):
            problems.append("%s %s (expected %s*)" % (dist, v, prefix))
    for dist in spec["forbids"]:
        v = _dist_version(dist)
        found[dist] = v
        if v is not None:
            problems.append("%s %s is installed (must be absent in %s)" % (dist, v, name))
    return (not problems), problems, found


def require_env(name: str, *, exit: bool = True) -> Dict[str, Optional[str]]:
    """Assert the active interpreter is the ``name`` environment (probing importability + versions, never importing
    torch / taichi). On mismatch print what is wrong, then ``SystemExit(2)`` (or RuntimeError when ``exit=False``).
    ``GEM_SKIP_ENV_CHECK=1`` disables the check. The environments are ``envs/gem.yml`` and ``envs/ptv_sim.yml``."""
    ok, problems, found = env_status(name)
    if ok or os.environ.get("GEM_SKIP_ENV_CHECK", "").strip() in ("1", "true", "yes"):
        return found
    msg = ("[gem.cli] this entry runs in the `%s` environment, but the active interpreter (%s) does not match: %s.\n"
           "          Fix:  conda env create -f %s/envs/%s.yml && conda activate %s   (or set GEM_SKIP_ENV_CHECK=1)"
           % (name, sys.executable, "; ".join(problems), _paths.REPO_ROOT, name, name))
    if exit:
        print(msg, file=sys.stderr, flush=True)
        raise SystemExit(2)
    raise RuntimeError(msg)


# ----------------------------------------------------------------------------------------------------------- #
# run naming -- the only implementation; every entry derives its default output directory from it
# ----------------------------------------------------------------------------------------------------------- #
_KIND_SUBDIR = {"train": "train", "design": "designs", "eval": "eval"}


def run_name(kind: str, bench: str, model: str, seed: int, *, axis: Optional[str] = None,
             tier: Optional[str] = None, stage: Optional[int] = None, S: Optional[int] = None,
             R: Optional[int] = None, P: Optional[int] = None, K_v: Optional[int] = None) -> str:
    """``train``: ``{bench}-{axis}-{model}-stage{k}-seed{s}``; ``design``/``eval``:
    ``{bench}-{axis}-{tier}-{model}-S{S}-R{R}-P{P}-Kv{Kv}-seed{s}``. ``-{axis}`` is omitted when the benchmark has
    none, ``-stage{k}`` when there is a single stage (``stage=None``); ``/`` in the model name becomes ``-``.
    toy: ``toy-GEM-DS-32-seed0`` and ``toy-k4-GEM-DS-32-S50-R1-P8-Kv4-seed0``. Deterministic on purpose (no
    ``{NNN}`` counter): a restarted job finds its own directory again."""
    if kind not in _KIND_SUBDIR:
        raise ValueError("kind must be train | design | eval, got %r" % (kind,))
    m = str(model).replace("/", "-")
    parts = [str(bench)]
    if axis:
        parts.append(str(axis))
    if kind == "train":
        parts.append(m)
        if stage is not None:
            parts.append("stage%d" % int(stage))
    else:
        if tier:
            parts.append(str(tier))
        parts.append(m)
        for lbl, v in (("S", S), ("R", R), ("P", P), ("Kv", K_v)):
            if v is None:
                raise ValueError("run_name(%s) needs S, R, P and K_v (missing %s)" % (kind, lbl))
            parts.append("%s%d" % (lbl, int(v)))
    parts.append("seed%d" % int(seed))
    return "-".join(parts)


def run_dir(kind: str, bench: str, model: str, seed: int, *, root=None, **kw) -> Path:
    """``<root or GEM_RUNS_ROOT>/{train,designs,eval}/<run_name(...)>``."""
    base = Path(root) if root is not None else _paths.runs_root()
    return base / _KIND_SUBDIR[kind] / run_name(kind, bench, model, seed, **kw)


# ----------------------------------------------------------------------------------------------------------- #
def write_submission(sub: Submission, out_dir, *, legacy_json: bool = False) -> Dict[str, Path]:
    """``<out_dir>/submissions/<instance_id>.json`` (Submission JSON) and, with ``legacy_json`` on a PtV
    submission, the PtV design JSON at ``<out_dir>/<axis>/<tier>/<instance_id>.json`` that the PtV simulator-side
    evaluation reads (``json.dumps(sort_keys=True)``, tmp + rename). Returns the written paths."""
    out_dir = Path(out_dir)
    written = {"submission": sub.write(out_dir / "submissions" / ("%s.json" % sub.instance_id))}
    if legacy_json:
        if sub.benchmark != "ptv":
            raise ValueError("legacy_json is the PtV design JSON; submission is for %r" % sub.benchmark)
        axis, tier = sub.extra.get("axis"), sub.extra.get("tier")
        if not axis or not tier:
            raise ValueError("a PtV submission needs extra['axis'] and extra['tier'] for the <axis>/<tier> layout")
        written["legacy"] = write_json_atomic(out_dir / str(axis) / str(tier) / ("%s.json" % sub.instance_id),
                                              to_ptv_design_json(sub))
    return written
