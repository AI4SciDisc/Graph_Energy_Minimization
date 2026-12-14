"""gem -- Graph Energy Minimization, the method package.

This package knows no network class and no benchmark: it never imports ``models`` or ``benchmarks``, and
importing it loads neither torch nor taichi, so the simulator-side environments (e.g. ``ptv_sim``, which has
no torch) can import ``gem.verify`` / ``gem.paths`` freely.

The three facade functions are resolved lazily (PEP 562) from their modules:

    gem.create_energy   -> gem.energy.create_energy
    gem.create_trainer  -> gem.train.create_trainer
    gem.create_sampler  -> gem.sample.create_sampler

``import gem`` itself always succeeds; touching a facade name whose module cannot be imported (say, no torch
in this environment) raises ImportError with a message that says so.
"""
import importlib.util
import sys

__version__ = "0.1.0"

__all__ = ["__version__", "create_energy", "create_trainer", "create_sampler"]

# facade name -> (submodule of gem, attribute in it); resolved on first access, never at import time
_LAZY = {
    "create_energy": ("energy", "create_energy"),
    "create_trainer": ("train", "create_trainer"),
    "create_sampler": ("sample", "create_sampler"),
}


def _load(full):
    """Import the submodule ``full`` (e.g. ``gem.energy``) on demand and return the module object.

    A missing module is reported explicitly (``find_spec``) instead of surfacing as a bare
    ``cannot import name ...``; an ImportError raised *inside* an existing module (say, no torch in this
    environment) propagates unchanged.
    """
    if importlib.util.find_spec(full) is None:
        raise ImportError(
            "%s does not exist in this checkout" % full,
            name=full,
        )
    __import__(full)
    return sys.modules[full]


def __getattr__(name):
    try:
        submodule, attr = _LAZY[name]
    except KeyError:
        raise AttributeError("module %r has no attribute %r" % (__name__, name)) from None
    full = "%s.%s" % (__name__, submodule)
    try:
        mod = _load(full)
    except ImportError as exc:
        raise ImportError("gem.%s is not available: %s" % (name, exc), name=getattr(exc, "name", None)) from exc
    try:
        value = getattr(mod, attr)
    except AttributeError:
        raise ImportError("gem.%s: module %s defines no %r" % (name, full, attr), name=full) from None
    globals()[name] = value  # cache: later accesses skip __getattr__
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
