"""Shared plumbing of the four toy entries (config document, output guard, output roots, printing). Env: any.

Imports gem.cli / gem.paths only. Never imports torch, so the numpy-only entries (generate, evaluate) run in every
environment.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from gem import cli
from gem import paths as gem_paths

__all__ = ["CONFIGS", "BENCH", "load_config", "section", "runs_root", "data_root", "guard", "print_notes", "dry_run_exit",
           "resolved_out"]

BENCH = "toy"
CONFIGS = Path(__file__).resolve().parent / "configs"
_DEFAULT_YAML = "default"


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """The toy's YAML document: ``--config`` (file or directory) or ``benchmarks/toy/configs/default.yaml``."""
    docs = cli.load_yaml_config(path or CONFIGS)
    if _DEFAULT_YAML in docs:
        return dict(docs[_DEFAULT_YAML])
    if len(docs) == 1:
        return dict(next(iter(docs.values())))
    if not docs:
        return {}
    raise SystemExit("[toy] --config %s holds several documents (%s); pass the file" % (path, sorted(docs)))


def section(doc: Mapping[str, Any], name: str) -> Dict[str, Any]:
    sec = doc.get(name) or {}
    if not isinstance(sec, Mapping):
        raise SystemExit("[toy] configs: section %r must be a mapping" % name)
    return dict(sec)


def runs_root(dry_run: bool = False) -> Optional[Path]:
    """``$GEM_RUNS_ROOT`` (None under --dry-run when it cannot be resolved)."""
    try:
        return gem_paths.runs_root()
    except gem_paths.PathsError as e:
        if dry_run:
            return None
        raise SystemExit("[toy] %s" % e)


def data_root(dry_run: bool = False) -> Optional[Path]:
    try:
        return gem_paths.data_root() / BENCH
    except gem_paths.PathsError as e:
        if dry_run:
            return None
        raise SystemExit("[toy] %s" % e)


def resolved_out(args: argparse.Namespace, default: Optional[Path], *, what: str) -> Path:
    if args.out_dir:
        return Path(args.out_dir)
    if default is None:
        raise SystemExit("[toy] no --out for %s and $GEM_RUNS_ROOT / $GEM_DATA_ROOT is not resolvable (gem.paths)" % what)
    return default


def guard(out_dir: Path, *, args: Any = None, kind: str = "auto", reasons: Optional[Sequence[str]] = None,
          dry_run: bool = False) -> Path:
    """gem.cli.guard_out (refuses to write under a protected root; a no-op when none is configured); under --dry-run
    a refusal is printed as a note instead of exiting."""
    try:
        return cli.guard_out(out_dir, args=args, kind=kind, reasons=reasons)
    except cli.GuardRefusal as e:
        if dry_run:
            print("[toy] (dry-run) a real run would be refused: %s" % e, flush=True)
            return Path(out_dir)
        raise


def print_notes(entry: str, notes: Sequence[str]) -> None:
    for n in notes:
        print("[toy.%s] %s" % (entry, n), flush=True)


def dry_run_exit(entry: str, args: argparse.Namespace, notes: Sequence[str]) -> int:
    """Print the resolved arguments (dest = value [source]) and return 0 without running."""
    print_notes(entry, notes)
    prov = getattr(args, "provenance", {}) or {}
    print("[toy.%s] resolved configuration (--dry-run: nothing runs):" % entry)
    for k in sorted(vars(args)):
        if k in ("provenance", "config_doc"):
            continue
        print("  %-20s = %-50s [%s]" % (k, getattr(args, k), prov.get(k, "?")))
    return 0
