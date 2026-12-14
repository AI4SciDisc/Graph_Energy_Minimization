"""Plumbing shared by the Protect-the-Village entry points: the axis / tier / regime tables, YAML configuration,
command lines of the simulator-side modules, data / run roots, the shipped test specs and the output guard.

torch-free and taichi-free at import (the simulator-side entries import it): stdlib + pyyaml (via ``gem.cli``) only.
Layering: imports ``gem.*`` and, lazily, ``models.registry``; never another benchmark.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from gem import cli
from gem import paths as gem_paths

__all__ = [
    "REPO", "PKG", "CONFIG_DIR", "SPLITS", "SPLITS_TEST", "PAPER_INSTANCES",
    "AXES", "PAPER_AXES", "TIERS", "K_MAX", "TRAIN_REGIMES", "TRAIN_VOLUMES", "STAGE_REGIMES", "stage_regimes",
    "J_MODE_BY_AXIS", "MODULES", "DEFAULT_MODEL",
    "load_config", "section", "stage_section", "python", "module_cmd", "fmt", "flags",
    "print_plan", "run", "runs_root", "data_root", "ptv_runs_root", "ptv_data_root", "placeholder",
    "spec_root_for", "find_design_pairs", "guard", "refuse", "REFUSE_EXIT", "write_config", "model_name_of_cfg",
    "read_paper_instances", "insert_repo_path", "env_name_line", "default_ckpt_path", "apply_ckpt_meta",
]

REPO = Path(__file__).resolve().parents[2]
PKG = Path(__file__).resolve().parent
CONFIG_DIR = PKG / "configs"
SPLITS = PKG / "splits"
SPLITS_TEST = SPLITS / "test"
PAPER_INSTANCES = SPLITS / "paper_instances.json"

AXES: Tuple[str, ...] = ("parts", "scale", "material", "time")           # the axes of spec.py, paper axes first
PAPER_AXES: Tuple[str, ...] = ("parts", "scale", "material")             # time is experimental, not in the paper
TIERS: Dict[str, Tuple[str, ...]] = {                                    # == benchmarks/ptv/testspecs.py TIERS
    "parts": ("k4", "k5", "k6", "k7", "k8"),
    "scale": ("2x", "3x", "4x", "5x", "6x"),
    "material": ("ternary", "pair"),
    "time": ("T600",),
}
K_MAX: Dict[str, int] = {"parts": 8, "time": 4, "scale": 4, "material": 4}   # == benchmarks/ptv/design_space.py K_MAX
TRAIN_REGIMES: Dict[str, Tuple[str, ...]] = {                            # the training regimes of each axis
    "parts": ("flood_k0", "single_k1", "pair_k2", "composed_k3"),
    "scale": ("flood_k0", "single_k1", "pair_k2", "composed_k3"),
    "time": ("flood_k0", "single_k1", "pair_k2", "composed_k3"),
    "material": ("mat_single", "mat_pair"),
}
TRAIN_VOLUMES: Dict[str, int] = {                                        # == datagen.py / axes/material.py volumes
    "flood_k0": 600, "single_k1": 1000, "pair_k2": 1000, "composed_k3": 400,
    "mat_single": 600, "mat_pair": 1500,
}
STAGE_REGIMES: Dict[Tuple[int, str], Tuple[str, ...]] = {               # (stage, "material" | "default") -> regimes
    (1, "default"): ("flood_k0", "single_k1", "pair_k2"),
    (1, "material"): ("mat_single", "mat_pair"),
    (2, "default"): ("composed_k3",),
    (2, "material"): ("mat_pair",),
}
J_MODE_BY_AXIS: Dict[str, str] = {"parts": "peak_lse", "time": "tail_mean",   # default J_soft aggregation per axis
                                  "scale": "tail_mean", "material": "tail_mean"}


def stage_regimes(stage: int, axis: str) -> Tuple[str, ...]:
    """The training regimes of a GEM stage on ``axis`` (a STAGE_REGIMES lookup)."""
    return STAGE_REGIMES[(stage, "material" if axis == "material" else "default")]


DEFAULT_MODEL = "GEM-DS/192"                                             # the paper's PtV model (models.registry)

# the simulator-side modules the entries run with ``python -m`` (each has its own CLI)
MODULES: Dict[str, str] = {
    "generate_water": "benchmarks.ptv.datagen",            # training records: parts / scale / time
    "generate_material": "benchmarks.ptv.axes.material",   # training records: material
    "test_specs": "benchmarks.ptv.testspecs",              # test-instance specs + reference metrics
    "gates": "benchmarks.ptv.gates_report",                # dataset acceptance-gates card
    "rerun": "benchmarks.ptv.sim.rerun",                   # true-simulator rerun of submitted designs
}


# ----------------------------------------------------------------------------------------------------------- #
# configuration
# ----------------------------------------------------------------------------------------------------------- #
def load_config(axis: str, path: Optional[str] = None) -> Dict[str, Any]:
    """The YAML document of ``axis``: ``configs/<axis>.yaml`` by default, or ``path`` (a file, or a directory that
    holds ``<axis>.yaml``). Raises when the axis has no document."""
    if path is None:
        docs = cli.load_yaml_config(CONFIG_DIR)
    else:
        p = Path(path)
        docs = cli.load_yaml_config(p)
        if p.is_file() and axis not in docs:            # a single file given: use it whatever its stem
            docs = {axis: next(iter(docs.values()))}
    if axis not in docs:
        raise FileNotFoundError("no config for axis %r under %s (have %s)" % (axis, path or CONFIG_DIR, sorted(docs)))
    doc = docs[axis] or {}
    if str(doc.get("axis", axis)) != axis:
        raise ValueError("config %s declares axis %r but was loaded for %r" % (path or CONFIG_DIR, doc.get("axis"), axis))
    return doc


def section(doc: Mapping[str, Any], name: str) -> Dict[str, Any]:
    """One section (``train`` / ``sampler`` / ``verify``) as a flat dict; missing -> {}."""
    sec = doc.get(name) or {}
    if not isinstance(sec, Mapping):
        raise ValueError("config section %r must be a mapping, got %s" % (name, type(sec).__name__))
    return dict(sec)


def stage_section(doc: Mapping[str, Any], stage: int) -> Dict[str, Any]:
    """``train`` merged with ``stages[stage]`` (steps, regimes, init_from). Stage keys may be ints or strings."""
    out = section(doc, "train")
    stages = doc.get("stages") or {}
    st = None
    for k, v in stages.items():
        if str(k) == str(stage):
            st = v
    if st is None:
        raise KeyError("config has no stages[%s] (stages: %s)" % (stage, sorted(str(k) for k in stages)))
    out.update(dict(st))
    return out


# ----------------------------------------------------------------------------------------------------------- #
# command lines
# ----------------------------------------------------------------------------------------------------------- #
def python() -> str:
    """The interpreter of the entry: the simulator-side module runs in the SAME environment (each entry names it)."""
    return sys.executable


def module_cmd(target: str, *args: Any, python_exe: Optional[str] = None) -> List[str]:
    """``[python, -m, <module>, *args]`` for a MODULES key (run with cwd = the repository root)."""
    return [python_exe or python(), "-m", MODULES[target]] + [fmt(a) for a in args]


def fmt(v: Any) -> str:
    """Argument formatting: bools are not accepted (flags are emitted by ``flags``), floats keep their shortest
    repr (``0.4``, ``0.0001``), Paths become strings."""
    if isinstance(v, bool):
        raise TypeError("fmt(bool): use flags() for store_true options")
    if isinstance(v, float):
        return repr(float(v))
    return str(v)


def flags(*pairs: Tuple[str, Any]) -> List[str]:
    """``[("--flag", value), ...]`` -> argv tokens. ``None`` skips the pair, ``True`` emits the bare flag, ``False``
    emits nothing, lists/tuples emit one token per element (nargs)."""
    out: List[str] = []
    for flag, v in pairs:
        if v is None or v is False:
            continue
        if v is True:
            out.append(flag)
            continue
        out.append(flag)
        if isinstance(v, (list, tuple)):
            out += [fmt(x) for x in v]
        else:
            out.append(fmt(v))
    return out


def env_name_line(entry: str, env: str) -> str:
    return "[ptv.%s] env=%s  cwd=%s  python=%s" % (entry, env, REPO, python())


def print_plan(entry: str, cmds: Sequence[Sequence[str]], *, env: str, dry_run: bool,
               notes: Iterable[str] = ()) -> None:
    """Print what will run (one shell-quoted line per command)."""
    print(env_name_line(entry, env), flush=True)
    for n in notes:
        print("[ptv.%s] %s" % (entry, n), flush=True)
    verb = "DRY-RUN, would run" if dry_run else "running"
    for i, c in enumerate(cmds):
        tag = "" if len(cmds) == 1 else " (%d/%d)" % (i + 1, len(cmds))
        print("[ptv.%s] %s%s:" % (entry, verb, tag), flush=True)
        print("  " + shlex.join(list(c)), flush=True)


def run(cmds: Sequence[Sequence[str]], *, dry_run: bool, env_extra: Optional[Mapping[str, str]] = None,
        cwd: Optional[Path] = None) -> int:
    """Run the commands in order (cwd = repository root, ``PYTHONPATH`` = repository root first); stop at the first
    non-zero exit and return it. ``dry_run`` returns 0 without running."""
    if dry_run:
        return 0
    env = dict(os.environ)
    pp = env.get("PYTHONPATH", "")
    parts = [p for p in pp.split(os.pathsep) if p]
    if not parts or Path(parts[0]).resolve() != REPO:
        env["PYTHONPATH"] = os.pathsep.join([str(REPO)] + [p for p in parts if Path(p).resolve() != REPO])
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})
    for c in cmds:
        rc = subprocess.run(list(c), cwd=str(cwd or REPO), env=env).returncode
        if rc != 0:
            print("[ptv] command exited with %d: %s" % (rc, shlex.join(list(c))), file=sys.stderr, flush=True)
            return rc
    return 0


# ----------------------------------------------------------------------------------------------------------- #
# roots (gem.paths; a placeholder in --dry-run when a root cannot be resolved)
# ----------------------------------------------------------------------------------------------------------- #
def placeholder(var: str, *sub: str) -> Path:
    return Path("<%s>" % var, *sub)


def _root(fn, var: str, *, dry_run: bool) -> Path:
    try:
        return fn()
    except gem_paths.PathsError as e:
        if dry_run:
            print("[ptv] NOTE: %s is unresolved (%s); showing a placeholder. Set %s." % (var, str(e).splitlines()[0], var),
                  file=sys.stderr, flush=True)
            return placeholder(var)
        raise SystemExit("[ptv] %s is unresolved: %s\n       pass an explicit path flag, or set %s"
                         % (var, e, var))


def runs_root(*, dry_run: bool = False) -> Path:
    return _root(gem_paths.runs_root, "GEM_RUNS_ROOT", dry_run=dry_run)


def data_root(*, dry_run: bool = False) -> Path:
    return _root(gem_paths.data_root, "GEM_DATA_ROOT", dry_run=dry_run)


def ptv_runs_root(*, dry_run: bool = False) -> Path:
    """``runs_root()/ptv`` -- the run root of the simulator-side modules."""
    return runs_root(dry_run=dry_run) / gem_paths.PTV_RUNS_SUBDIR


def ptv_data_root(*, dry_run: bool = False) -> Path:
    """``data_root()/ptv_v1`` -- the training records + manifests (the shipped test specs are under splits/)."""
    return data_root(dry_run=dry_run) / gem_paths.PTV_DATA_SUBDIR


def default_ckpt_path(axis: str, *, dry_run: bool = False) -> Path:
    """The checkpoint a default training run of ``axis`` leaves behind:
    ``$GEM_RUNS_ROOT/train/ptv-<axis>-<model>-stage2-seed0/model_ema.pt`` (stage 1 if stage 2 is absent)."""
    root = runs_root(dry_run=dry_run) / "train"
    cands = [root / cli.run_name("train", "ptv", DEFAULT_MODEL, 0, axis=axis, stage=st) / "model_ema.pt" for st in (2, 1)]
    for cand in cands:
        if str(root).startswith("<") or cand.exists():
            return cand
    return cands[0]


# ----------------------------------------------------------------------------------------------------------- #
# shipped specs -> the spec-root layout <root>/<axis>/test/<tier>/*.json
# ----------------------------------------------------------------------------------------------------------- #
def spec_root_for(out_dir: Path, axis: str, tier: str, data_root_arg: Optional[str] = None, *,
                  create: bool = True) -> Path:
    """The spec root (``<root>/<axis>/test/<tier>/*.json``) that design.py and the rerun module read specs from.

    ``data_root_arg`` given -> that root, untouched. Otherwise the shipped specs
    ``splits/test/<axis>/<tier>/*.json`` are COPIED (small: ~2 KB each) into ``<out_dir>/_specs/<axis>/test/<tier>/``
    (only when ``create``; a dry run just names the path), so the run directory records exactly which specs it
    saw."""
    if data_root_arg:
        return Path(data_root_arg)
    root = Path(out_dir) / "_specs"
    if create:
        src = SPLITS_TEST / axis / tier
        if not src.is_dir():
            raise FileNotFoundError("no shipped specs for %s/%s under %s" % (axis, tier, SPLITS_TEST))
        dst = root / axis / "test" / tier
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob("*.json")):
            t = dst / f.name
            if not t.exists() or t.stat().st_size != f.stat().st_size or t.read_bytes() != f.read_bytes():
                shutil.copy2(f, t)
    return root


def find_design_pairs(designs_dir: Path) -> List[Tuple[str, str]]:
    """``(axis, tier)`` pairs present in a design run directory (``<dir>/<axis>/<tier>/*.json``, the layout
    design.py writes and the rerun module reads)."""
    out: List[Tuple[str, str]] = []
    d = Path(designs_dir)
    if not d.is_dir():
        return out
    for ax in AXES:
        ad = d / ax
        if not ad.is_dir():
            continue
        for td in sorted(p for p in ad.iterdir() if p.is_dir()):
            if any(td.glob("*.json")):
                out.append((ax, td.name))
    return out


def read_paper_instances() -> Dict[str, Any]:
    return json.loads(PAPER_INSTANCES.read_text())


# ----------------------------------------------------------------------------------------------------------- #
# output guard + resolved config
# ----------------------------------------------------------------------------------------------------------- #
def guard(out_dir: Path, *, args: Any = None, kind: str = "auto", reasons: Optional[Sequence[str]] = None,
          dry_run: bool = False) -> Path:
    """``gem.cli.guard_out``: SystemExit(3) for smoke settings under a protected root, and for any output under one
    without ``GEM_ALLOW_PROTECTED_OUT=1``; a no-op unless ``GEM_PROTECTED_ROOTS`` / ``GEM_EVIDENCE_ROOTS`` are set.
    Placeholders (unresolved roots in a dry run) pass through."""
    if str(out_dir).startswith("<"):
        return Path(out_dir)
    try:
        return cli.guard_out(out_dir, args=args, kind=kind, reasons=reasons)
    except SystemExit:                         # gem.cli.GuardRefusal: message already on stderr, exit code 3
        refuse("[ptv] dry_run=%s: refusing." % dry_run)


REFUSE_EXIT = 3


def refuse(msg: str) -> None:
    """Print ``msg`` to stderr and exit with code 3 (the refusal code of the output guard)."""
    print(msg, file=sys.stderr, flush=True)
    raise SystemExit(REFUSE_EXIT)


def apply_ckpt_meta(args: Any, ckpt_path, *, dry_run: bool, what: str = "ckpt") -> str:
    """The second rung of the precedence ``CLI > checkpoint meta (noise schedule only) > YAML > defaults``: read
    the checkpoint's ``meta`` (``gem.checkpoint.find_checkpoint`` WITHOUT a ``legacy`` loader: no module is built) and
    copy ``schedule / sigma_min / sigma_max`` into ``args`` unless the CLI set them (``gem.cli.apply_ckpt_meta``,
    provenance ``ckpt``). The entry then applies its own schedule check, so a logsnr-trained checkpoint handed to the
    cosine-only PtV entries is refused instead of silently run on the wrong noise levels. Returns a note
    line. A checkpoint that cannot be read is a note under ``--dry-run`` (placeholder root, no torch in this env,
    file absent, unreadable) and a SystemExit otherwise. A checkpoint without schedule meta leaves the YAML values."""
    p = Path(ckpt_path)
    if str(p).startswith("<"):
        return "%s meta not read (placeholder path %s)" % (what, p)
    if not p.exists():
        if dry_run:
            return "%s meta not read (%s does not exist)" % (what, p)
        raise SystemExit("[ptv] %s %s does not exist" % (what, p))
    try:
        from gem.checkpoint import find_checkpoint
        ck = find_checkpoint(p)
    except Exception as e:                                  # ImportError (no torch here), unreadable file, ...
        if dry_run:
            return "%s meta not read (%s: %s)" % (what, type(e).__name__, str(e).splitlines()[0][:120])
        raise SystemExit("[ptv] cannot read %s %s: %s" % (what, p, e))
    sched = ck.schedule()
    changed = cli.apply_ckpt_meta(args, ck.meta)
    if not sched:
        return "%s meta: no noise schedule recorded (layout %s) -> YAML / defaults apply" % (what, ck.layout)
    return "%s meta: %s -> %s" % (what, ", ".join("%s=%s" % kv for kv in sorted(sched.items())),
                                  ("applied %s (provenance ckpt)" % ", ".join(changed)) if changed else "CLI values kept")


def write_config(args: Any, out_dir: Path, *, dry_run: bool) -> Optional[Path]:
    """Write ``<out_dir>/config.yaml`` (the resolved configuration) unless dry-run or the root is a placeholder."""
    if dry_run or str(out_dir).startswith("<"):
        return None
    return cli.write_resolved_config(args, out_dir)


def model_name_of_cfg(cfg: Mapping[str, Any]) -> str:
    """A ``models.registry`` preset name for a stored GEMv2Config dict (encoder / hidden / vec_dim / elem_layers),
    else ``GEM-<ENCODER>/<hidden>``. Torch-free (models.registry is torch-free at import)."""
    try:
        from models.registry import MODELS, family_of, FAMILY_GEM_V2
    except Exception:                                                     # pragma: no cover
        MODELS, family_of, FAMILY_GEM_V2 = {}, None, "gem_v2"
    enc = str(cfg.get("encoder", "deepsets")).lower()
    hidden, vec_dim, layers = int(cfg.get("hidden", 128)), int(cfg.get("vec_dim", 8)), int(cfg.get("elem_layers", 2))
    for name, p in MODELS.items():
        if family_of is not None and family_of(p) != FAMILY_GEM_V2:
            continue
        if p.encoder == enc and p.hidden == hidden and p.vec_dim == vec_dim and p.elem_layers == layers:
            return name
    return "GEM-%s/%d" % (enc.upper() if enc != "deepsets" else "DS", hidden)


def insert_repo_path() -> None:
    """Make ``gem``, ``models`` and ``benchmarks`` importable when an entry is run by file path."""
    s = str(REPO)
    if s not in sys.path:
        sys.path.insert(0, s)
