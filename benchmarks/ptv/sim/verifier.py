"""``PtVVerifier``: the Protect-the-Village verifier -- true-simulator rerun of ONE submission. Env: ptv_sim.

Wraps the rerun of ``benchmarks/ptv/sim/rerun.py`` (the module behind ``benchmarks/ptv/evaluate.py``):
``eval_submission`` substitutes every submitted design into the instance's test spec and runs the true MLS-MPM
simulator, ``best_of`` picks the best of the K_v designs by ``village_peak`` (lower is better; a design the simulator
rejects scores +inf, ``rerun.rerun``).

Input ``sub_path``: a Submission JSON (``<designs>/submissions/<iid>.json``, benchmark ``ptv``) or the PtV design JSON
(``<designs>/<axis>/<tier>/<iid>.json``); benchmarks/ptv/design.py writes both. The test spec comes from
``data_root/<axis>/test/<tier>/<iid>.json`` when ``data_root`` is given, else from the shipped splits
``benchmarks/ptv/splits/test/<axis>/<tier>/<iid>.json``.
Output: ``<out_dir>/verify.json`` (the VerifyResult); ``write=False`` keeps it in memory.

torch-free and taichi-free at import (taichi is imported when the first design is simulated).

    from gem.registry import get_verifier
    res = get_verifier("ptv")().verify("designs/parts/k8/<iid>.json", "eval/<iid>")            # GPU, the paper protocol
    res = get_verifier("ptv")().verify(sub, out, arch="cpu", horizon_override=40)             # CPU smoke (marked smoke)
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

from gem.verify import Submission, VerifyResult, best_of, to_ptv_design_json, write_json_atomic

from benchmarks.ptv.sim import rerun as RR

__all__ = ["PtVVerifier", "SPLITS_TEST"]

SPLITS_TEST = Path(__file__).resolve().parents[1] / "splits" / "test"


class PtVVerifier:
    """Verifier for PtV. ``max_designs`` caps the designs rerun (0 = all, rerun.py --max-designs)."""

    benchmark = "ptv"
    env = "ptv_sim"
    metric = RR.OBJECTIVE                     # "village_peak"
    lower_is_better = True

    def __init__(self, data_root: Optional[str] = None, max_designs: int = 0) -> None:
        self.data_root = Path(data_root) if data_root else None
        self.max_designs = int(max_designs or 0)

    # -- inputs ------------------------------------------------------------------------------------------------- #
    @staticmethod
    def load_design(sub_path) -> Dict[str, Any]:
        """The design dict rerun.eval_submission reads (``designs[i]["gamma"]``, ``valid``, ``ebar_total``, ...)."""
        payload = json.loads(Path(sub_path).read_text())
        if "benchmark" in payload:                                        # a Submission
            sub = Submission.from_dict(payload)
            if sub.benchmark != "ptv":
                raise ValueError("%s is a %r submission, not ptv" % (sub_path, sub.benchmark))
            payload = to_ptv_design_json(sub)
        for key in ("instance_id", "axis", "tier", "designs"):
            if key not in payload:
                raise ValueError("%s: no %r (not a PtV design JSON / Submission)" % (sub_path, key))
        payload["_file"] = str(sub_path)
        return payload

    def spec_path(self, axis: str, tier: str, instance_id: str) -> Path:
        if self.data_root is not None:
            return self.data_root / axis / "test" / tier / ("%s.json" % instance_id)
        return SPLITS_TEST / axis / tier / ("%s.json" % instance_id)

    # -- protocol ----------------------------------------------------------------------------------------------- #
    def verify(self, sub_path, out_dir, *, arch: str = "cuda", horizon_override: Optional[int] = None,
               write: bool = True) -> VerifyResult:
        design = self.load_design(sub_path)
        axis, tier, iid = str(design["axis"]), str(design["tier"]), str(design["instance_id"])
        spec_file = self.spec_path(axis, tier, iid)
        if not spec_file.is_file():
            raise FileNotFoundError("no test spec for %s/%s/%s at %s" % (axis, tier, iid, spec_file))
        payload = json.loads(spec_file.read_text())
        smoke = bool(horizon_override)
        if write:                                       # the output guard of every entry (gem.cli.guard_out)
            from gem import cli
            cli.guard_out(out_dir, reasons=["--horizon-override %s" % horizon_override] if smoke else [])
        args = SimpleNamespace(max_designs=self.max_designs, horizon_override=int(horizon_override or 0), arch=arch)
        res = RR.eval_submission(payload["spec"], design, args)            # true simulator, one rerun per design
        metrics = res["metrics"]
        bi = best_of(metrics, self.metric, lower_is_better=True)
        assert bi == res["best_idx"], (bi, res["best_idx"])                # gem.verify.best_of == rerun.best_of
        refs = payload.get("references") or {}
        vr = VerifyResult(
            benchmark=self.benchmark, instance_id=iid, method=str(design.get("method", "gem")), metric=self.metric,
            lower_is_better=True, metrics=metrics, best_idx=bi, out_dir=str(out_dir),
            extra={"axis": axis, "tier": tier, "spec_file": str(spec_file), "source": str(sub_path),
                   "checkpoint": design.get("checkpoint"), "valid": res["valid"], "n_invalid": res["n_invalid"],
                   "best_valid": res["best_valid"], "ebar_total": res["ebar_total"], "arch": arch,
                   "horizon_override": int(horizon_override or 0) or None, "smoke": smoke,
                   "do_nothing": None if smoke else refs.get("do_nothing_metrics")})
        if write:
            write_json_atomic(Path(out_dir) / "verify.json", vr.to_dict(), indent=1)
        return vr
