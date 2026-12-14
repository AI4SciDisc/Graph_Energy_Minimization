#!/usr/bin/env python
"""Run every test file as a plain script (for environments without pytest): ``python tests/run_all.py``."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
failed = []
for f in sorted(HERE.glob("test_*.py")):
    rc = subprocess.run([sys.executable, str(f)], cwd=str(HERE.parent)).returncode
    print("%-4s %s" % ("ok" if rc == 0 else "FAIL", f.name), flush=True)
    if rc != 0:
        failed.append(f.name)
sys.exit(1 if failed else 0)
