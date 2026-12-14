"""Hand-off format between the learning side and the true simulator: ``Submission``, its converters to and from
the PtV design JSON, ``best_of`` and ``VerifyResult``.

stdlib + numpy only, torch-free, parses on python 3.9: the simulator environment (``ptv_sim``, which has no torch)
imports this module to read submissions.

PtV design JSON
---------------
The PtV designer writes one JSON per instance (``json.dumps(result, sort_keys=True)``); ``PTV_DESIGN_KEYS`` lists
its top-level keys. Design files may carry only a subset of them (the optional ones are ``recur / ess_min /
dump_every / n_calls / s_per_call / gpu_name / scene_const / scene_clip / anytime``), so the conversion is
key-preserving rather than schema-fixed: every top-level key that is not a Submission field or a sampler dial
travels verbatim in ``Submission.extra`` and comes back unchanged. ``from_ptv_design_json`` /
``to_ptv_design_json`` are exact inverses.

Two keys are *derived* rather than stored: ``sampler["K_v"]`` (== ``len(designs)``, the ``--top`` flag) and, for
GEM design files, the top-level ``gamma`` (== ``designs[0]["gamma"]``). ``method`` is emitted only when it is not
the implicit ``"gem"`` (GEM design files do not carry the key; files of other methods do). ``gamma`` is derived ONLY
for ``method == "gem"`` files whose value equals ``designs[0]["gamma"]``; for every other file it travels in
``Submission.extra`` verbatim like any other top-level key, and ``to_ptv_design_json`` never invents it, so files
of other methods round-trip exactly whether or not they carry a top-level ``gamma``.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "SUBMISSION_VERSION", "Submission", "VerifyResult", "best_of",
    "PTV_OBJECTIVE", "PTV_DESIGN_KEYS", "PTV_SAMPLER_KEYS", "PTV_DESIGN_ROW_KEY",
    "from_ptv_design_json", "to_ptv_design_json", "ptv_design_path",
    "write_json_atomic",
]

SUBMISSION_VERSION = 1

PTV_OBJECTIVE = "village_peak"                # the PtV metric (lower is better)

# the top-level keys of a PtV design JSON
PTV_DESIGN_KEYS: Tuple[str, ...] = (
    "instance_id",
    "axis", "tier",
    "seed", "k", "k_max", "N", "T",
    "scaffold_frames", "scaffold_frames_requested",
    "smoke",
    "P", "steps", "resample_every",
    "t_pem", "lam", "ramp",
    "rho", "j_mode", "eta",
    "recur", "ess_min",
    "dump_every",
    "n_calls",
    "s_per_call",
    "gpu_name",
    "checkpoint",
    "scene_const",
    "scene_clip",
    "gamma",
    "designs",
    "anytime",
    "diagnostics",
    "spec_file",
)
# the keys of one entry of ``designs`` in a PtV design JSON
PTV_DESIGN_ITEM_KEYS: Tuple[str, ...] = (
    "particle", "lineage", "ebar_phys", "j_tail", "j_peak", "r_design", "ebar_total", "valid", "gamma", "rank",
)
PTV_DESIGN_ROW_KEY = "gamma"                  # per-design tensor key in the JSON; "design" inside a Submission

# design-JSON key -> Submission.sampler key (the JSON spells the sampler dials as the CLI dests)
PTV_SAMPLER_KEYS: Dict[str, str] = {
    "steps": "S", "recur": "R", "P": "P",
    "t_pem": "t_pem", "resample_every": "resample_every", "ess_min": "ess_min",
    "lam": "lam", "ramp": "ramp", "rho": "rho", "eta": "eta", "dump_every": "dump_every",
    "j_mode": "j_mode",
}
_PTV_FIELD_KEYS = ("instance_id", "checkpoint", "designs", "method")     # "gamma" is derived only for GEM files (below)


@dataclass
class Submission:        # py3.9, stdlib only; generalises the PtV design JSON
    benchmark: str
    instance_id: str
    method: str
    checkpoint: Optional[str]
    designs: List[Dict[str, Any]]         # ranked; each {"design": ..., "valid": bool, "ebar_total": float | None}
    sampler: Dict[str, Any]               # {"S": 120, "R": 1, "P": 32, "K_v": 8, "t_pem": 0.4, ...}
    provenance: Dict[str, Any]            # git rev + dirty, ckpt sha256, fg_spec hash, ...
    extra: Dict[str, Any] = field(default_factory=dict)
    # ``extra`` carries the benchmark-specific top-level payload verbatim so the
    # design-JSON converters are lossless: PtV N / T / axis / tier / k / k_max / seed / smoke / spec_file /
    # scaffold_frames* / diagnostics / anytime / n_calls / s_per_call / gpu_name / scene_const / scene_clip.

    # -- JSON -------------------------------------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["version"] = SUBMISSION_VERSION
        return d

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Submission":
        d = dict(d)
        v = d.pop("version", SUBMISSION_VERSION)
        if int(v) > SUBMISSION_VERSION:
            raise ValueError("Submission version %s is newer than this reader (%d)" % (v, SUBMISSION_VERSION))
        return cls(
            benchmark=str(d["benchmark"]), instance_id=str(d["instance_id"]), method=str(d.get("method", "gem")),
            checkpoint=d.get("checkpoint"), designs=list(d.get("designs") or []), sampler=dict(d.get("sampler") or {}),
            provenance=dict(d.get("provenance") or {}), extra=dict(d.get("extra") or {}),
        )

    @classmethod
    def from_json(cls, s: str) -> "Submission":
        return cls.from_dict(json.loads(s))

    def write(self, path) -> Path:
        """Atomic write of ``to_dict()`` as JSON (sorted keys; tmp + rename)."""
        return write_json_atomic(path, self.to_dict())

    @classmethod
    def load(cls, path) -> "Submission":
        return cls.from_dict(json.loads(Path(path).read_text()))

    # -- views ------------------------------------------------------------------------------------------------
    @property
    def K_v(self) -> int:
        return len(self.designs)

    def design_tensors(self) -> List[Any]:
        return [d["design"] for d in self.designs]

    def valid(self) -> List[bool]:
        return [bool(d.get("valid", True)) for d in self.designs]      # a design without the key counts as valid


@dataclass
class VerifyResult:
    """What a ``Verifier.verify`` returns: the true-simulator metrics of every submitted design plus the
    best-of-K_v pick under the benchmark's metric. ``metrics[i]`` is the per-design metric dict (PtV: rerun()'s
    ``rec.metrics`` + ``wall_s``); ``best_idx`` follows ``best_of``."""
    benchmark: str
    instance_id: str
    method: str
    metric: str
    lower_is_better: bool
    metrics: List[Dict[str, Any]]
    best_idx: int
    out_dir: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def best(self) -> Dict[str, Any]:
        return self.metrics[self.best_idx]

    @property
    def best_value(self) -> float:
        return float(self.best.get(self.metric, float("nan")))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "VerifyResult":
        return cls(**dict(d))


def best_of(metrics: Sequence[Mapping[str, Any]], key: str, lower_is_better: bool = True) -> int:
    """Index of the best design: for ``lower_is_better``
    ``int(np.argmin([m.get(key, inf) for m in metrics]))`` (a missing key ranks last, ties -> first), mirrored
    with ``-inf`` / ``argmax`` for higher-is-better metrics."""
    if lower_is_better:
        return int(np.argmin([m.get(key, float("inf")) for m in metrics]))
    return int(np.argmax([m.get(key, float("-inf")) for m in metrics]))


# ----------------------------------------------------------------------------------------------------------- #
# PtV design JSON  <->  Submission
# ----------------------------------------------------------------------------------------------------------- #
def from_ptv_design_json(d: Mapping[str, Any], *, method: Optional[str] = None) -> Submission:
    """Read a PtV design JSON (a GEM design file, or another method's file carrying ``method``).

    Per design, ``gamma`` becomes ``design``; every other per-design key (ebar_phys, j_tail, ...) is kept next to
    it. Top-level sampler dials go to ``sampler`` under the SamplerConfig names, everything else to ``extra``
    verbatim. The top-level ``gamma`` is dropped from ``extra`` (re-derived by ``to_ptv_design_json``) only when the
    file is a GEM one (``method == "gem"``) and it equals ``designs[0]["gamma"]``; otherwise it stays in ``extra``
    verbatim so other methods' files round-trip exactly (module docstring).
    """
    d = dict(d)
    designs = []
    for x in d.get("designs") or []:
        x = dict(x)
        row = {"design": x.pop(PTV_DESIGN_ROW_KEY)}
        row.update(x)
        designs.append(row)
    sampler = {PTV_SAMPLER_KEYS[k]: d[k] for k in PTV_SAMPLER_KEYS if k in d}
    sampler["K_v"] = len(designs)
    extra = {k: v for k, v in d.items() if k not in PTV_SAMPLER_KEYS and k not in _PTV_FIELD_KEYS}
    if method is None:
        method = str(d.get("method", "gem"))
    if method == "gem" and designs and "gamma" in extra and extra["gamma"] == designs[0]["design"]:
        extra.pop("gamma")                                   # derived: to_ptv_design_json re-emits designs[0]
    return Submission(benchmark="ptv", instance_id=str(d["instance_id"]), method=method,
                      checkpoint=d.get("checkpoint"), designs=designs, sampler=sampler, provenance={}, extra=extra)


def to_ptv_design_json(sub: Submission) -> Dict[str, Any]:
    """Exact inverse of ``from_ptv_design_json``; for a fresh Submission it emits the ``PTV_DESIGN_KEYS`` whose
    values it holds (sampler dials under their CLI-dest spellings, ``extra`` verbatim, and -- for
    ``method == "gem"`` only -- ``gamma`` = the top design unless ``extra`` already carries one). Key order is
    irrelevant: the JSON is dumped with ``sort_keys=True``."""
    if sub.benchmark not in ("ptv",):
        raise ValueError("to_ptv_design_json: submission is for benchmark %r, not ptv" % sub.benchmark)
    out: Dict[str, Any] = dict(sub.extra)
    out["instance_id"] = sub.instance_id
    out["checkpoint"] = sub.checkpoint
    designs = []
    for x in sub.designs:
        x = dict(x)
        row = {PTV_DESIGN_ROW_KEY: x.pop("design")}
        row.update(x)
        designs.append(row)
    out["designs"] = designs
    if designs and sub.method == "gem" and "gamma" not in out:
        out["gamma"] = designs[0][PTV_DESIGN_ROW_KEY]         # the derived key of GEM design files
    for k, sk in PTV_SAMPLER_KEYS.items():
        if sk in sub.sampler:
            out[k] = sub.sampler[sk]
    if sub.method != "gem":
        out["method"] = sub.method
    return out


def ptv_design_path(root, axis: str, tier: str, instance_id: str) -> Path:
    """The PtV design-JSON layout: ``<root>/<axis>/<tier>/<instance_id>.json``."""
    return Path(root) / axis / tier / ("%s.json" % instance_id)


# ----------------------------------------------------------------------------------------------------------- #
def write_json_atomic(path, payload: Any, *, sort_keys: bool = True, indent: Optional[int] = None) -> Path:
    """``json.dumps(payload, sort_keys=sort_keys, indent=indent)`` to ``<path>.tmp<pid>`` then rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp%d" % os.getpid())
    tmp.write_text(json.dumps(payload, sort_keys=sort_keys, indent=indent))
    os.replace(tmp, path)
    return path
