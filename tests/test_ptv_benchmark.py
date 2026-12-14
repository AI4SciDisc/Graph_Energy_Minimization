"""Protect the Village without data or a simulator: shipped test splits, configs, the factor-graph spec, the model
presets and the entry points' ``--dry-run``.

Run with pytest, or directly: ``python tests/test_ptv_benchmark.py``.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from benchmarks.ptv import common as D                    # noqa: E402
from benchmarks.ptv.benchmark import PtVBenchmark          # noqa: E402
from benchmarks.ptv.spec import SceneSpec                  # noqa: E402

SPLITS = REPO / "benchmarks" / "ptv" / "splits"


def test_splits_checksums_and_ids():
    lines = (SPLITS / "test" / "SHA256SUMS").read_text().split("\n")
    rows = [ln.split(None, 1) for ln in lines if ln.strip()]
    assert len(rows) == 260, len(rows)                                  # 13 tiers x 20 seeds
    for digest, rel in rows:
        f = SPLITS / "test" / rel.strip().lstrip("*")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == digest, rel
        payload = json.loads(f.read_text())
        spec = SceneSpec.from_json(json.dumps(payload["spec"]))
        assert hashlib.sha1(spec.to_json().encode()).hexdigest()[:16] == f.stem, rel      # content-hash scene ids


def test_tiers_configs_and_instances():
    for axis in D.AXES:
        doc = D.load_config(axis)
        assert D.section(doc, "sampler") and D.section(doc, "verify") is not None, axis
        for stage in (1, 2):
            assert int(D.stage_section(doc, stage)["steps"]) > 0
        bench = PtVBenchmark(axis)
        for tier in D.TIERS[axis]:
            insts = bench.instances(tier)
            assert len(insts) == 20, (axis, tier, len(insts))
            assert all(int(i.scene["k_max"]) <= D.K_MAX[axis] for i in insts)
            assert len(bench.paper_instances(tier)) == 5


def test_graph_spec_and_presets():
    import torch  # noqa: F401
    from models.registry import MODELS, build_model, count_params
    bench = PtVBenchmark("parts")
    spec = bench.graph_spec()
    assert [r.name for r in spec.relations] == ["flow", "unit", "pair", "global"]
    assert spec.dim == 3 and spec.row_dim == 5 and spec.k_max == 8
    assert spec.hash() == PtVBenchmark("parts").graph_spec().hash() != PtVBenchmark("scale").graph_spec().hash()
    for name in ("GEM-DS/192", "GEM-DS/32"):                             # the paper's model and the smoke model
        model = build_model(name, axis="parts", k_max=8, checkpoint=False)
        assert count_params(model) == MODELS[name].expected_params, name
    assert MODELS["GEM-DS/192"].expected_params == 347_360


def _dry(*argv):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, *argv, "--dry-run"], cwd=str(REPO), env=env, capture_output=True, text=True)
    assert r.returncode == 0, "%s\n%s\n%s" % (" ".join(argv), r.stdout[-2000:], r.stderr[-2000:])
    return r.stdout


def test_entries_dry_run():
    with tempfile.TemporaryDirectory() as tmp:
        out = _dry("benchmarks/ptv/train.py", "--axis", "parts", "--stage", "1", "--out", tmp + "/train")
        assert "GEM-DS/192" in out and "flood_k0" in out
        out = _dry("benchmarks/ptv/design.py", "--axis", "scale", "--tier", "6x", "--ckpt", tmp + "/none.pt",
                   "--out", tmp + "/designs")
        assert "NFE = P*S*R = 1600" in out                                # scale: P 16, S 100, R 1
        out = _dry("benchmarks/ptv/generate.py", "records", "--axis", "parts", "--regime", "all", "--out", tmp + "/data")
        assert out.count("benchmarks.ptv.datagen") == 4
        out = _dry("benchmarks/ptv/generate.py", "records", "--axis", "material", "--regime", "mat_pair",
                   "--out", tmp + "/data")
        assert "benchmarks.ptv.axes.material" in out
        out = _dry("benchmarks/ptv/evaluate.py", "--axis", "parts", "--tier", "k8", "--out", tmp + "/eval")
        assert "benchmarks.ptv.sim.rerun" in out and "--methods gem" in out


if __name__ == "__main__":
    test_splits_checksums_and_ids()
    test_tiers_configs_and_instances()
    test_graph_spec_and_presets()
    test_entries_dry_run()
    print("PASS")
