"""Layering: ``gem`` (the method) imports no model and no benchmark; ``models`` imports only ``gem.graph`` /
``gem.primitives``; a benchmark never imports another benchmark.

Run with pytest, or directly: ``python tests/test_layering.py``.
"""
import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

ALLOWED = {
    "gem": lambda m: not m.startswith(("models", "benchmarks")),
    "models": lambda m: not m.startswith("benchmarks") and (not m.startswith("gem") or m in ("gem.graph", "gem.primitives")),
    "benchmarks/toy": lambda m: not m.startswith("benchmarks.") or m.startswith("benchmarks.toy"),
    "benchmarks/ptv": lambda m: not m.startswith("benchmarks.") or m.startswith("benchmarks.ptv"),
}


def _imports(path: Path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module


def test_layering():
    bad = []
    for root, ok in ALLOWED.items():
        files = sorted((REPO / root).rglob("*.py"))
        assert files, root
        for f in files:
            bad += ["%s imports %s" % (f.relative_to(REPO), m) for m in _imports(f) if not ok(m)]
    assert not bad, "\n".join(bad)


def test_method_package_is_torch_free_at_import():
    """``import gem`` and the stdlib-only modules must not pull in torch (the simulator environment has none)."""
    import subprocess
    code = ("import sys; import gem, gem.graph, gem.paths, gem.registry, gem.verify; "
            "assert 'torch' not in sys.modules and 'taichi' not in sys.modules, sorted(sys.modules)[:5]")
    subprocess.run([sys.executable, "-c", code], cwd=str(REPO), check=True)


if __name__ == "__main__":
    test_layering()
    test_method_package_is_torch_free_at_import()
    print("PASS")
