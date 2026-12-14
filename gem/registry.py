"""Benchmark discovery. stdlib only, torch-free, parses on python 3.9.

The ``"module:attr"`` strings here are the ONLY place in ``gem/`` that names ``models`` or ``benchmarks``:
they are used for discovery by tests and entry scripts, never by other ``gem`` modules.
``get_verifier`` resolves the verifier without importing the Benchmark class, so the simulator environments
stay torch-free. External packages register through the ``gem.benchmarks`` entry-point group
(``"<name> = <module>:<Benchmark class>"``; their verifier / visualizer are read from the class attributes
``verifier`` / ``visualizer`` of ``gem.benchmark.Benchmark``).

``ENVS`` declares the environment each registered string is imported in: the Benchmark classes in ``gem``,
the verifiers in the simulator env of their benchmark (``ptv_sim``: torch-free at import),
the visualizers where their default backend runs. No visualizer is registered for the built-in benchmarks.
"""
from __future__ import annotations

import importlib
from typing import Any, Dict, Iterable, List, Optional, Tuple

__all__ = [
    "BENCHMARKS", "VERIFIERS", "VISUALIZERS", "ENVS", "ALIASES", "ENTRY_POINT_GROUP",
    "canonical", "register_benchmark", "list_benchmarks", "parse_target", "load_target",
    "get_benchmark", "get_verifier", "get_visualizer", "benchmark_target", "verifier_target",
]

BENCHMARKS: Dict[str, str] = {
    "toy": "benchmarks.toy.benchmark:ToyBenchmark",
    "ptv": "benchmarks.ptv.benchmark:PtVBenchmark",
}
VERIFIERS: Dict[str, str] = {
    "toy": "benchmarks.toy.sim:ToyVerifier",
    "ptv": "benchmarks.ptv.sim.verifier:PtVVerifier",
}
VISUALIZERS: Dict[str, str] = {
}
# the environment each string is imported in: "benchmark" / "verifier" / "visualizer" -> env name
ENVS: Dict[str, Dict[str, str]] = {
    "toy": {"benchmark": "gem", "verifier": "gem"},             # numpy world: everything in gem
    "ptv": {"benchmark": "gem", "verifier": "ptv_sim"},
}
ALIASES: Dict[str, str] = {}
ENTRY_POINT_GROUP = "gem.benchmarks"


def canonical(name: str) -> str:
    return ALIASES.get(name, name)


def register_benchmark(name: str, target: str, *, verifier: str, visualizer: Optional[str] = None) -> None:
    """Register (or replace) a benchmark by ``"module:attr"`` strings; nothing is imported here."""
    for label, t in (("target", target), ("verifier", verifier), ("visualizer", visualizer)):
        if t is not None:
            parse_target(t)
    name = canonical(name)
    BENCHMARKS[name] = target
    VERIFIERS[name] = verifier
    if visualizer is not None:
        VISUALIZERS[name] = visualizer
    else:
        VISUALIZERS.pop(name, None)


def _entry_points() -> Dict[str, Any]:
    """{name: entry point} of the ``gem.benchmarks`` group on both the py3.9 (dict) and py3.10+ (select) APIs."""
    try:
        from importlib.metadata import entry_points
    except ImportError:                                               # pragma: no cover  (py<3.8)
        return {}
    try:
        eps = entry_points()
    except Exception:                                                 # pragma: no cover  (broken metadata)
        return {}
    found: Dict[str, Any] = {}
    if hasattr(eps, "select"):
        group = eps.select(group=ENTRY_POINT_GROUP)
    else:
        group = eps.get(ENTRY_POINT_GROUP, [])                        # py3.9: dict of lists
    for ep in group:
        found[ep.name] = ep
    return found


def list_benchmarks(*, entry_points: bool = True) -> List[str]:
    names = set(BENCHMARKS)
    if entry_points:
        names |= set(_entry_points())
    return sorted(names)


def parse_target(target: str) -> Tuple[str, str]:
    if not isinstance(target, str) or target.count(":") != 1:
        raise ValueError("registry target must be 'module:attr', got %r" % (target,))
    mod, attr = target.split(":")
    if not mod or not attr or not all(p.isidentifier() for p in mod.split(".")) or not attr.isidentifier():
        raise ValueError("registry target must be 'module:attr' with identifiers, got %r" % (target,))
    return mod, attr


def load_target(target: str) -> Any:
    """Import ``module`` and return ``attr``. Called by tests and entry scripts only."""
    mod, attr = parse_target(target)
    m = importlib.import_module(mod)
    try:
        return getattr(m, attr)
    except AttributeError:
        raise ImportError("%s defines no %r (registry target %r)" % (mod, attr, target), name=mod) from None


def benchmark_target(name: str) -> str:
    name = canonical(name)
    if name in BENCHMARKS:
        return BENCHMARKS[name]
    ep = _entry_points().get(name)
    if ep is not None:
        return ep.value
    raise KeyError("unknown benchmark %r; registered: %s" % (name, ", ".join(list_benchmarks())))


def verifier_target(name: str) -> str:
    name = canonical(name)
    if name in VERIFIERS:
        return VERIFIERS[name]
    if name in BENCHMARKS or name in _entry_points():
        raise KeyError("benchmark %r has no registered verifier string" % name)
    raise KeyError("unknown benchmark %r; registered: %s" % (name, ", ".join(list_benchmarks())))


def get_benchmark(name: str) -> Any:
    """The Benchmark class (not an instance) registered under ``name``; also scans the entry-point group."""
    return load_target(benchmark_target(name))


def get_verifier(name: str) -> Any:
    """The Verifier class; never imports the Benchmark class (keeps sim envs torch-free). For entry-point
    benchmarks without a registered verifier string the Benchmark class must be imported to read ``.verifier``."""
    name = canonical(name)
    if name in VERIFIERS:
        return load_target(VERIFIERS[name])
    ep = _entry_points().get(name)
    if ep is None:
        raise KeyError("unknown benchmark %r; registered: %s" % (name, ", ".join(list_benchmarks())))
    cls = load_target(ep.value)
    return load_target(getattr(cls, "verifier"))


def get_visualizer(name: str) -> Any:
    name = canonical(name)
    if name in VISUALIZERS:
        return load_target(VISUALIZERS[name])
    ep = _entry_points().get(name)
    if ep is None:
        raise KeyError("unknown benchmark %r; registered: %s" % (name, ", ".join(list_benchmarks())))
    cls = load_target(ep.value)
    return load_target(getattr(cls, "visualizer"))
