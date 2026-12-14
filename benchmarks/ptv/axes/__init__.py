"""PtV axis builders. Each axis module (``parts``, ``scale``, ``time``, ``material``) exposes

    build(regime, seed, rng, *, horizon_override=None, arch="cuda",
          smoke=False) -> SceneSpec
    simulate(spec) -> PtVRecord

against the contracts in ``benchmarks/ptv/spec.py`` / ``design_space.py``. The MATERIAL axis drives its own
generation (``python -m benchmarks.ptv.axes.material``) and takes its world from ``melt_world.py``; the TIME axis
is EXPERIMENTAL (not one of the paper's axes).

PEP 562 lazy package (nothing is imported at module level, so importing the package needs neither taichi nor
torch). The names ``parts``, ``scale``, ``time_axis`` (the ``time`` module), ``K_FOR``, ``TRAIN_REGIMES``,
``base_seed`` and ``AXIS_MODULES`` (the water axes: parts / time / scale) resolve on first access, once, and are
cached here.
"""

__all__ = ["AXIS_MODULES", "K_FOR", "TRAIN_REGIMES", "base_seed", "parts", "scale", "time_axis"]

_FROM_COMMON = ("K_FOR", "TRAIN_REGIMES", "base_seed")
_SUBMODULE_ALIASES = {"time_axis": "time"}


def _is_submodule(name):
    import importlib.util
    if name.startswith("__") or not name.isidentifier():
        return False
    try:
        return importlib.util.find_spec(__name__ + "." + name) is not None
    except (ImportError, ValueError):
        return False


def __getattr__(name):
    import importlib
    if name in _FROM_COMMON:
        value = getattr(importlib.import_module(__name__ + "._common"), name)
    elif name == "AXIS_MODULES":
        value = {"parts": __getattr__("parts"), "time": __getattr__("time_axis"), "scale": __getattr__("scale")}
    elif name in _SUBMODULE_ALIASES or _is_submodule(name):
        value = importlib.import_module(__name__ + "." + _SUBMODULE_ALIASES.get(name, name))
    else:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
