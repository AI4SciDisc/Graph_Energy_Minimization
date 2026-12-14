"""End to end on the CPU toy benchmark: generate -> train -> design -> evaluate, with tiny settings (about 20 s).

Run with pytest, or directly: ``python tests/test_toy_e2e.py``.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _run(*argv):
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, *argv], cwd=str(REPO), env=env, capture_output=True, text=True)
    assert r.returncode == 0, "%s\n%s\n%s" % (" ".join(argv), r.stdout[-2000:], r.stderr[-2000:])
    return r.stdout


def test_toy_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        _run("benchmarks/toy/generate.py", "--out", str(out / "data"))
        assert (out / "data" / "manifest.json").is_file()
        _run("benchmarks/toy/train.py", "--data", str(out / "data"), "--out", str(out / "train"), "--no-resume",
             "--threads", "1", "--steps", "30")
        for name in ("ckpt.pt", "model_ema.pt", "model_raw.pt", "train_log.jsonl"):
            assert (out / "train" / name).is_file(), name
        _run("benchmarks/toy/design.py", "--tier", "k6", "--ckpt", str(out / "train" / "model_ema.pt"),
             "--out", str(out / "designs"), "--threads", "1", "--limit", "1", "-P", "4", "--steps", "10")
        subs = sorted((out / "designs" / "submissions").glob("*.json"))
        assert len(subs) == 1, subs
        sub = json.loads(subs[0].read_text())
        assert sub["benchmark"] == "toy" and len(sub["designs"]) >= 1, sub.keys()
        _run("benchmarks/toy/evaluate.py", "--designs", str(out / "designs"), "--out", str(out / "eval"))
        summary = json.loads((out / "eval" / "summary.json").read_text())
        assert summary, "empty evaluation summary"


if __name__ == "__main__":
    test_toy_pipeline()
    print("PASS")
