"""PtV dataset IO — the on-disk format of ``ptv_v1``.

Layout (FIXED; generation and training both rely on it)::

    <root>/<axis>/<regime>/<scene_id>.npz     np.savez_compressed:
        positions       [T, N, 3] float32
        material        [N]       int8
        active          [T]       int32
        boundary_nodes  [K, 57, 3] float32    (key OMITTED when K = 0)
    <root>/<axis>/<regime>/<scene_id>.json    {"spec": <SceneSpec.to_json()
        parsed>, "metrics": {...}, "gen": {engine, arch, sim, hostname,
        timestamp, wall_s}}
    <root>/<axis>/manifest.jsonl              one line per record:
        {scene_id, regime, K, N, T, seed, sample_tag,
         village_peak, basin_final, deep_pen}

Records are validated (``PtVRecord.validate``) on save AND on load. Files are
written atomically (tmp + rename); the manifest line is appended last, so a
record "exists" iff its manifest line does — the resumability contract of
``benchmarks.ptv.datagen``. Manifest appends take an ``flock`` when the
filesystem grants one (parallel generation tasks share one per-axis manifest).

``WindowView`` is the training-side view: overlapping windows of H = 32
frames, stride 16, as lazy numpy views — never copies.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple, Union

import numpy as np

from .spec import PtVRecord, SceneSpec

try:  # POSIX only; degrade gracefully elsewhere
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

WINDOW_H = 32
WINDOW_STRIDE = 16


# ----------------------------------------------------------------------- #
# paths
# ----------------------------------------------------------------------- #
def record_dir(root: Union[str, Path], axis: str, regime: str) -> Path:
    return Path(root) / axis / regime


def record_paths(root: Union[str, Path], spec: SceneSpec) -> Tuple[Path, Path]:
    d = record_dir(root, spec.axis, spec.regime)
    sid = spec.scene_id()
    return d / f"{sid}.npz", d / f"{sid}.json"


def manifest_path(root: Union[str, Path], axis: str) -> Path:
    return Path(root) / axis / "manifest.jsonl"


# ----------------------------------------------------------------------- #
# save / load
# ----------------------------------------------------------------------- #
def _validate_or_raise(rec: PtVRecord, where: str) -> None:
    errs = rec.validate()
    if errs:
        raise ValueError(f"PtVRecord.validate failed on {where} "
                         f"({rec.spec.axis}/{rec.spec.regime}/"
                         f"{rec.spec.scene_id()}): {errs}")


def manifest_row(rec: PtVRecord) -> Dict:
    """The per-record manifest line (format above)."""
    s = rec.spec
    m = rec.metrics
    return {
        "scene_id": s.scene_id(),
        "regime": s.regime,
        "K": int(s.K),
        "N": int(rec.positions.shape[1]),
        "T": int(rec.positions.shape[0]),
        "seed": int(s.seed),
        "sample_tag": s.sample_tag,
        "village_peak": float(m.get("village_peak", float("nan"))),
        "basin_final": float(m.get("basin_final", float("nan"))),
        "deep_pen": float(m.get("deep_pen", float("nan"))),
    }


def save_record(root: Union[str, Path], rec: PtVRecord,
                gen: Optional[Dict] = None) -> Dict:
    """Validate + write ``<sid>.npz`` and ``<sid>.json`` atomically.

    Returns the manifest row (the caller decides when to
    :func:`append_manifest` it — after this returns, so a crash between the
    two leaves only an orphan pair that a rerun overwrites).
    """
    _validate_or_raise(rec, "save")
    npz_path, json_path = record_paths(root, rec.spec)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    arrays = {
        "positions": rec.positions,
        "material": rec.material,
        "active": rec.active,
    }
    if rec.spec.K > 0:
        arrays["boundary_nodes"] = rec.boundary_nodes
    tmp = npz_path.with_name(npz_path.name + f".tmp{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, npz_path)
    finally:
        tmp.unlink(missing_ok=True)

    sidecar = {
        "spec": json.loads(rec.spec.to_json()),
        "metrics": rec.metrics,
        "gen": gen or {},
    }
    tmp = json_path.with_name(json_path.name + f".tmp{os.getpid()}")
    try:
        tmp.write_text(json.dumps(sidecar, sort_keys=True))
        os.replace(tmp, json_path)
    finally:
        tmp.unlink(missing_ok=True)
    return manifest_row(rec)


def _base_path(path: Union[str, Path]) -> Path:
    p = Path(path)
    if p.suffix in (".npz", ".json"):
        return p.with_suffix("")
    return p


def load_record(path: Union[str, Path]) -> PtVRecord:
    """Load one record from its ``.npz``/``.json`` (or extension-less base)
    path; validates before returning. Metrics come from the sidecar."""
    base = _base_path(path)
    sidecar = json.loads(base.with_suffix(".json").read_text())
    spec = SceneSpec.from_json(json.dumps(sidecar["spec"]))
    with np.load(base.with_suffix(".npz")) as z:
        rec = PtVRecord(
            spec=spec,
            positions=z["positions"],
            material=z["material"],
            active=z["active"],
            boundary_nodes=(z["boundary_nodes"]
                            if "boundary_nodes" in z.files else None),
            metrics=sidecar.get("metrics", {}),
        )
    _validate_or_raise(rec, "load")
    return rec


def load_sidecar(path: Union[str, Path]) -> Dict:
    """The full JSON sidecar (spec / metrics / gen) without touching the npz."""
    return json.loads(_base_path(path).with_suffix(".json").read_text())


# ----------------------------------------------------------------------- #
# manifest
# ----------------------------------------------------------------------- #
def append_manifest(root: Union[str, Path], axis: str, row: Dict) -> Path:
    """Append one manifest line. Single write() + best-effort flock, so
    concurrent generation tasks interleave whole lines, not bytes."""
    path = manifest_path(root, axis)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, sort_keys=True) + "\n"
    with open(path, "a") as f:
        locked = False
        if fcntl is not None:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                locked = True
            except OSError:
                pass
        try:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        finally:
            if locked:
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
    return path


def iter_manifest(path: Union[str, Path]) -> Iterator[Dict]:
    """Yield manifest rows; silently skips blank lines, raises on corrupt
    JSON (a corrupt manifest should be looked at, not papered over)."""
    p = Path(path)
    if not p.exists():
        return
    with open(p) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"corrupt manifest line {p}:{ln}: {e}") from e


# ----------------------------------------------------------------------- #
# training windows
# ----------------------------------------------------------------------- #
class WindowView:
    """Lazy (window_start, positions[H, N, 3]) views over one record.

    H = 32, stride 16. Windows are plain numpy slices of the
    record's positions array — views, never copies. A record shorter than H
    yields no windows.
    """

    def __init__(self, record: Union[PtVRecord, np.ndarray],
                 H: int = WINDOW_H, stride: int = WINDOW_STRIDE):
        pos = record.positions if isinstance(record, PtVRecord) \
            else np.asarray(record)
        assert pos.ndim == 3 and pos.shape[2] == 3, pos.shape
        assert H > 0 and stride > 0
        self.positions = pos
        self.H = int(H)
        self.stride = int(stride)
        T = pos.shape[0]
        self.starts: Tuple[int, ...] = tuple(
            range(0, T - self.H + 1, self.stride)) if T >= self.H else ()

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int) -> Tuple[int, np.ndarray]:
        s = self.starts[i]
        return s, self.positions[s:s + self.H]

    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        for i in range(len(self.starts)):
            yield self[i]
