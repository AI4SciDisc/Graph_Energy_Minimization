"""Data / run / cache roots. stdlib only, torch-free.

Resolution order for each variable (``resolve``):

1. the environment variable itself (``GEM_DATA_ROOT``, ``GEM_RUNS_ROOT``, ``GEM_CACHE``);
2. an optional ``site.env`` file at the repository root -- ``KEY=VALUE`` lines, located relative to THIS FILE, never
   relative to the current working directory (useful on a cluster, where the roots live on a scratch file system);
3. the repository-relative defaults ``<repo>/data``, ``<repo>/results``, ``<repo>/results/cache``.

Layout convention:

    GEM_DATA_ROOT -> Protect-the-Village data = data_root() / "ptv_v1"
    GEM_RUNS_ROOT -> entries write to runs_root() / "train" | "designs" | "eval" / <run name>

Nothing is cached: tests and entry scripts may change the environment between calls. ``python -m gem.paths``
prints the resolution of every variable with its source.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

__all__ = [
    "VARS", "REPO_ROOT", "SITE_ENV", "PathsError",
    "read_site_env", "resolve", "source_of", "provenance",
    "data_root", "runs_root", "cache_root", "describe", "main",
    "subpath", "ptv_data_root", "ptv_runs_root", "PTV_DATA_SUBDIR", "PTV_RUNS_SUBDIR",
]

VARS: Tuple[str, ...] = ("GEM_DATA_ROOT", "GEM_RUNS_ROOT", "GEM_CACHE")
REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_ENV = REPO_ROOT / "site.env"
# the Protect-the-Village sub-directories of the two roots
PTV_DATA_SUBDIR = "ptv_v1"
PTV_RUNS_SUBDIR = "ptv"
_LOCAL_DEFAULTS: Dict[str, Optional[str]] = {
    "GEM_DATA_ROOT": "data",
    "GEM_RUNS_ROOT": "results",
    "GEM_CACHE": "results/cache",
}


class PathsError(RuntimeError):
    """A root could not be resolved (the variable has no source and no repository-relative default)."""


def _expand(value: str, env: Dict[str, str]) -> str:
    """``$VAR`` / ``${VAR}`` / ``~`` expansion against ``env`` (site.env lines may reference each other and the
    process environment, as ``set -a; . site.env`` would)."""
    out, i, n = [], 0, len(value)
    while i < n:
        c = value[i]
        if c == "$" and i + 1 < n:
            if value[i + 1] == "{":
                j = value.find("}", i + 2)
                if j > 0:
                    out.append(env.get(value[i + 2:j], ""))
                    i = j + 1
                    continue
            else:
                j = i + 1
                while j < n and (value[j].isalnum() or value[j] == "_"):
                    j += 1
                if j > i + 1:
                    out.append(env.get(value[i + 1:j], ""))
                    i = j
                    continue
        out.append(c)
        i += 1
    return os.path.expanduser("".join(out))


def read_site_env(path=None) -> Dict[str, str]:
    """Parse ``KEY=VALUE`` lines (``export KEY=VALUE`` accepted; ``#`` comments and blank lines skipped; single or
    double quotes stripped; ``$VAR`` expanded against earlier lines + os.environ). Missing file -> ``{}``."""
    p = Path(path) if path is not None else SITE_ENV
    out: Dict[str, str] = {}
    if not p.is_file():
        return out
    env = dict(os.environ)
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or not (key[0].isalpha() or key[0] == "_"):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].rstrip()
        value = _expand(value, env)
        out[key] = value
        env[key] = value
    return out


def _lookup(var: str, site: Optional[Dict[str, str]] = None,
            default: Optional[str] = None) -> Tuple[Optional[str], str]:
    """(value, source) with source in {"env", "site.env", "caller-default", "local-default", "unset"}.

    ``default`` (the caller's own fall-back) wins over the repository-relative ``_LOCAL_DEFAULTS`` entry.
    """
    if var not in VARS:
        raise KeyError("unknown GEM path variable %r (known: %s)" % (var, ", ".join(VARS)))
    v = os.environ.get(var, "")
    if v.strip():
        return os.path.expanduser(v.strip()), "env"
    if site is None:
        site = read_site_env()
    v = site.get(var, "")
    if v.strip():
        return v.strip(), "site.env"
    if default is not None:
        return str(default), "caller-default"
    d = _LOCAL_DEFAULTS.get(var)
    if d is None:
        return None, "unset"
    return str(REPO_ROOT / d), "local-default"


def resolve(var: str, default: Optional[str] = None) -> Optional[Path]:
    """The resolved root of ``var`` as a ``Path``. ``default``: the caller's fall-back, used only where the
    repository-relative default would otherwise apply."""
    v, _ = _lookup(var, None, default)
    return Path(v) if v is not None else None


def subpath(var: str, sub: str = "", default: Optional[str] = None) -> str:
    """``str(<resolved var>/<sub>)`` as a plain string (``os.path.join``, no normalisation).

    ``default`` is the fall-back for the COMPOSED value: it is returned as-is when ``var`` comes from neither the
    environment nor site.env. Without ``default`` the repository-relative root is joined with ``sub``."""
    v, source = _lookup(var, None, None)
    if source in ("local-default", "unset"):
        if default is not None:
            return str(default)
        if v is None:
            raise PathsError("%s is not set and has no repository-relative default (export it or add it to %s)"
                             % (var, SITE_ENV))
    return os.path.join(v, sub) if sub else v


def ptv_data_root(default: Optional[str] = None, sub: str = "") -> str:
    """The Protect-the-Village dataset root ``$GEM_DATA_ROOT/ptv_v1[/sub]`` (see ``subpath``)."""
    return subpath("GEM_DATA_ROOT", os.path.join(PTV_DATA_SUBDIR, sub) if sub else PTV_DATA_SUBDIR, default)


def ptv_runs_root(default: Optional[str] = None, sub: str = "") -> str:
    """The Protect-the-Village run root ``$GEM_RUNS_ROOT/ptv[/sub]``."""
    return subpath("GEM_RUNS_ROOT", os.path.join(PTV_RUNS_SUBDIR, sub) if sub else PTV_RUNS_SUBDIR, default)


def source_of(var: str) -> str:
    return _lookup(var)[1]


def provenance() -> Dict[str, Dict[str, Optional[str]]]:
    """{var: {"value": ..., "source": ...}} for every variable, for ``config.yaml`` next to outputs; an unresolvable
    variable is reported (``source: "error"``) instead of raising."""
    site = read_site_env()
    out: Dict[str, Dict[str, Optional[str]]] = {}
    for var in VARS:
        try:
            v, s = _lookup(var, site)
        except PathsError as exc:
            v, s = None, "error: %s" % exc
        out[var] = {"value": v, "source": s}
    out["_site_env"] = {"value": str(SITE_ENV), "source": "present" if SITE_ENV.is_file() else "absent"}
    return out


def data_root(default: Optional[str] = None) -> Path:
    p = resolve("GEM_DATA_ROOT", default)
    assert p is not None
    return p


def runs_root(default: Optional[str] = None) -> Path:
    p = resolve("GEM_RUNS_ROOT", default)
    assert p is not None
    return p


def cache_root(default: Optional[str] = None) -> Path:
    p = resolve("GEM_CACHE", default)
    assert p is not None
    return p


def describe() -> str:
    lines = ["gem.paths: repo=%s  site.env=%s (%s)"
             % (REPO_ROOT, SITE_ENV, "present" if SITE_ENV.is_file() else "absent")]
    for var, info in provenance().items():
        if var.startswith("_"):
            continue
        lines.append("  %-14s = %-70s [%s]" % (var, info["value"], info["source"]))
    for label, fn in (("ptv_data_root", ptv_data_root), ("ptv_runs_root", ptv_runs_root)):
        try:
            lines.append("  %-14s = %-70s [derived]" % (label, fn()))
        except PathsError as exc:
            lines.append("  %-14s = %-70s [error]" % (label, exc))
    return "\n".join(lines)


def main(argv=None) -> int:
    """``python -m gem.paths [VAR ...]``: print the resolution (exit 1 when a requested VAR cannot be resolved)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(describe())
        bad = [v for v, i in provenance().items() if not v.startswith("_") and str(i["source"]).startswith("error")]
        return 1 if bad else 0
    rc = 0
    for var in argv:
        try:
            print("%s=%s" % (var, resolve(var)))
        except (PathsError, KeyError) as exc:
            print("%s: %s" % (var, exc), file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
