"""Checkpoint envelope I/O and name -> path resolution.

This module holds no benchmark-specific loader (those are ``Benchmark.load_legacy``) and never imports ``models``
or ``benchmarks``. torch is imported lazily inside the functions that read or write files, so
``import gem.checkpoint`` is torch-free.

Envelope::

    {"format": "gem_v2" | ..., "cfg": asdict(cfg), "state": state_dict,
     "meta": {"model": "GEM-DS/192", "benchmark": "ptv/parts", "fg_spec_hash": "...", "recipe": "parts",
              "schedule": "cosine" | "logsnr", "sigma_min": ..., "sigma_max": ..., "n_levels": 100,
              "args": {...JSON-safe...}, "git": "<sha>", "dirty": false, "env": {"GEM_FLOW_SEG": "..."},
              "gem_envelope": 1}}

``meta["gem_envelope"]`` is the marker that separates an envelope from a benchmark trainer's own export (e.g. the
PtV ``model_ema.pt``), which carries the same four top-level keys.

``find_checkpoint(name_or_path, legacy=None)``:
1. resolves a registered NAME (``NAMES``, relative to ``gem.paths.runs_root()``; the download hook fetches
   a missing file from the Hugging Face Hub) or a path;
2. reads the raw dict with ``torch.load(map_location="cpu", weights_only=False)`` (resume files hold numpy
   objects);
3. an envelope -> ``Checkpoint(cfg, state, meta)``; anything else -> ``legacy(raw)`` when given (the benchmark's
   ``load_legacy``, which recognises its own checkpoint layouts) -> ``Checkpoint.module``.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from gem import paths as _paths

__all__ = [
    "ENVELOPE_MARK", "LEGACY_FORMATS", "SCHEDULE_META_KEYS", "NAMES", "DOWNLOAD_HOOK", "HF_REPO_ID", "SHA256", "hf_download",
    "Checkpoint", "register_name", "registered_names", "resolve", "load_raw", "classify",
    "find_checkpoint", "read_envelope", "write_envelope", "make_meta", "json_safe", "git_info", "sha256_file",
]

ENVELOPE_MARK = "gem_envelope"
LEGACY_FORMATS: Tuple[str, ...] = ("gem_v2",)
SCHEDULE_META_KEYS: Tuple[str, ...] = ("schedule", "sigma_min", "sigma_max", "n_levels")   # read back by create_sampler
ENV_KEYS_RECORDED: Tuple[str, ...] = ("GEM_FLOW_SEG",)   # -> meta["env"]

# registered checkpoint names -> path relative to gem.paths.runs_root()
NAMES: Dict[str, str] = {
    "gem-ptv-parts": "pretrained/gem-ptv-parts/model_ema.pt",
    "gem-ptv-scale": "pretrained/gem-ptv-scale/model_ema.pt",
    "gem-ptv-material": "pretrained/gem-ptv-material/model_ema.pt",
}
# the pre-trained weights on the Hugging Face Hub: <HF_REPO_ID>/<name>/model_ema.pt, with their sha256
HF_REPO_ID = "Embodied-Minds-Lab/Graph-Energy-Minimization"
SHA256: Dict[str, str] = {
    "gem-ptv-parts": "3e00f9350943df7012081cfda1e5f57e705242b4a46b4632734978f1914f70b3",
    "gem-ptv-scale": "bcc9d93cc72a18d462b449423cfa41d34fdc532ef88826290b7068a6de9a94a1",
    "gem-ptv-material": "ee4460d9f54089e0355a8d317b0bac8dc8ec640df5990d40452258f9b2da3e4d",
}


def hf_download(name: str, dest: Path) -> Path:
    """Fetch the registered checkpoint ``name`` from the Hugging Face Hub into ``dest`` (needs ``huggingface_hub``) and
    verify its sha256. Any failure is a FileNotFoundError that says how to get the file by hand."""
    dest = Path(dest)
    manual = "download %s/model_ema.pt from https://huggingface.co/%s and place it at %s" % (name, HF_REPO_ID, dest)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise FileNotFoundError("registered checkpoint %r is not at %s: `pip install huggingface_hub` to fetch it "
                                "automatically, or %s" % (name, dest, manual))
    try:
        hf_hub_download(HF_REPO_ID, "%s/model_ema.pt" % name, local_dir=str(dest.parent.parent))
    except Exception as e:                                   # no network, no such repository or file, ...
        raise FileNotFoundError("could not download checkpoint %r (%s: %s); %s"
                                % (name, type(e).__name__, (str(e).splitlines() or [""])[0][:200], manual))
    want = SHA256.get(name)
    if want and dest.exists() and sha256_file(dest) != want:
        raise FileNotFoundError("checkpoint %s has an unexpected sha256 (expected %s); delete it and retry" % (dest, want))
    return dest


# a callable (name, destination Path) -> Path that fetches a missing registered file; None disables downloads
DOWNLOAD_HOOK: Optional[Callable[[str, Path], Path]] = hf_download


@dataclass
class Checkpoint:
    """What ``find_checkpoint`` returns. ``module`` is set only when a ``legacy`` loader (a benchmark's
    ``load_legacy``) built the object."""
    path: str
    name: Optional[str]
    format: Optional[str]
    cfg: Optional[Dict[str, Any]]
    state: Optional[Dict[str, Any]]
    meta: Dict[str, Any]
    layout: str = "unknown"                       # "envelope" | "export" | "resume" | "unknown"
    raw: Any = field(default=None, repr=False)
    module: Any = None
    legacy_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_envelope(self) -> bool:
        return self.layout == "envelope"

    @property
    def is_legacy(self) -> bool:
        return not self.is_envelope

    def schedule(self) -> Dict[str, Any]:
        """The noise-schedule entries of ``meta`` (the only checkpoint values that take precedence over YAML):
        ``schedule`` / ``sigma_min`` / ``sigma_max`` / ``n_levels`` (a ``n_steps`` entry is read as ``n_levels``)."""
        out = {k: self.meta[k] for k in SCHEDULE_META_KEYS if k in self.meta and self.meta[k] is not None}
        if "n_levels" not in out and self.meta.get("n_steps") is not None:
            out["n_levels"] = self.meta["n_steps"]
        return out

    def sha256(self) -> str:
        return sha256_file(self.path)


def register_name(name: str, rel_path: str) -> None:
    NAMES[name] = rel_path


def registered_names() -> List[str]:
    return sorted(NAMES)


def resolve(name_or_path, *, download: Optional[Callable[[str, Path], Path]] = None) -> Tuple[Path, Optional[str]]:
    """(local path, registered name or None). An existing path wins; otherwise the name table under
    ``gem.paths.runs_root()``; a missing registered file goes through the download hook (``download=False`` skips it)."""
    s = str(name_or_path)
    p = Path(s).expanduser()
    if p.exists():
        return p, (s if s in NAMES else None)
    if s in NAMES:
        dest = _paths.runs_root() / NAMES[s]
        if dest.exists():
            return dest, s
        hook = None if download is False else (download or DOWNLOAD_HOOK)
        if hook is not None:
            got = Path(hook(s, dest))
            if got.exists():
                return got, s
        raise FileNotFoundError(
            "registered checkpoint %r is not at %s and was not downloaded; "
            "GEM_RUNS_ROOT resolves to %s" % (s, dest, _paths.runs_root()))
    raise FileNotFoundError("%r is neither an existing path nor a registered checkpoint name (%s)"
                            % (s, ", ".join(registered_names())))


def load_raw(path) -> Any:
    """``torch.load(path, map_location="cpu", weights_only=False)`` (resume files pickle numpy objects)."""
    import torch
    return torch.load(str(path), map_location="cpu", weights_only=False)


def classify(raw: Any) -> str:
    """``"envelope"`` (marked meta), ``"export"`` (cfg + state [+ format]: a trainer's model_ema.pt / model_raw.pt),
    ``"resume"`` (cfg_kwargs + model / ema: trainer ckpt.pt) or ``"unknown"``."""
    if not isinstance(raw, Mapping):
        return "unknown"
    meta = raw.get("meta")
    if isinstance(meta, Mapping) and meta.get(ENVELOPE_MARK) is not None and "cfg" in raw and "state" in raw:
        return "envelope"
    if "cfg" in raw and "state" in raw:
        return "export"
    if "cfg_kwargs" in raw and ("ema" in raw or "model" in raw):
        return "resume"
    return "unknown"


def find_checkpoint(name_or_path, legacy: Optional[Callable[[Any], Any]] = None, *,
                    download: Optional[Callable[[str, Path], Path]] = None) -> Checkpoint:
    """Resolve, read and dispatch (module docstring). ``legacy(raw)`` returns ``(module, meta)`` or a module, or
    ``None`` when the checkpoint is not that benchmark's (-> ValueError)."""
    path, name = resolve(name_or_path, download=download)
    raw = load_raw(path)
    layout = classify(raw)
    if layout == "envelope":
        cfg, state, meta = read_envelope(raw)
        return Checkpoint(path=str(path), name=name, format=raw.get("format"), cfg=dict(cfg), state=state,
                          meta=dict(meta), layout=layout, raw=raw)
    if layout == "export":
        cfg, state, meta = dict(raw["cfg"]), raw["state"], dict(raw.get("meta") or {})
    elif layout == "resume":
        cfg, state = dict(raw["cfg_kwargs"]), None                    # the benchmark's loader picks ema over model
        meta = {"resume": True, "step": raw.get("step")}
        args = raw.get("args")
        if isinstance(args, Mapping):
            meta["args"] = json_safe(args)
            for k in ("schedule", "sigma_min", "sigma_max"):
                if k in args and args[k] is not None:
                    meta[k] = args[k]
            if args.get("n_steps") is not None:
                meta["n_levels"] = args["n_steps"]
        if raw.get("bench") is not None:
            meta["bench"] = raw["bench"]
    else:
        cfg, state, meta = None, None, {}
    ck = Checkpoint(path=str(path), name=name, format=raw.get("format") if isinstance(raw, Mapping) else None,
                    cfg=cfg, state=state, meta=meta, layout=layout, raw=raw)
    if legacy is not None:
        res = legacy(raw)
        if res is None:
            raise ValueError("%s (layout %s, format %r) was declined by the legacy loader %r: not this benchmark's "
                             "checkpoint" % (path, layout, ck.format, getattr(legacy, "__qualname__", legacy)))
        if isinstance(res, tuple):
            ck.module, lmeta = res[0], (res[1] if len(res) > 1 else {})
            ck.legacy_meta = dict(lmeta or {})
        else:
            ck.module = res
    return ck


def read_envelope(raw: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    if classify(raw) != "envelope":
        raise ValueError("not a gem envelope (keys=%s): give it to Benchmark.load_legacy"
                         % (sorted(raw) if isinstance(raw, Mapping) else type(raw).__name__))
    return raw["cfg"], raw["state"], raw["meta"]


def make_meta(*, model: str, benchmark: str, fg_spec_hash: str, recipe: Optional[str] = None,
              schedule: str = "cosine", sigma_min: Optional[float] = None, sigma_max: Optional[float] = None,
              n_levels: int = 100, args: Any = None, extra: Optional[Mapping[str, Any]] = None,
              repo_root=None) -> Dict[str, Any]:
    """The ``meta`` block of the envelope (docstring): JSON-safe ``args``, git sha + dirty flag of the repository,
    the numerics-affecting environment variables (``ENV_KEYS_RECORDED``) and the envelope marker."""
    if schedule not in ("cosine", "logsnr"):
        raise ValueError("schedule must be cosine | logsnr, got %r" % (schedule,))
    g = git_info(repo_root)
    meta: Dict[str, Any] = {
        "model": model, "benchmark": benchmark, "fg_spec_hash": fg_spec_hash, "recipe": recipe,
        "schedule": schedule, "sigma_min": sigma_min, "sigma_max": sigma_max, "n_levels": int(n_levels),
        "args": json_safe(args) if args is not None else {},
        "git": g["git"], "dirty": g["dirty"],
        "env": {k: os.environ.get(k) for k in ENV_KEYS_RECORDED},
        ENVELOPE_MARK: 1,
    }
    if extra:
        for k, v in extra.items():
            meta.setdefault(k, json_safe(v))
    return meta


def write_envelope(path, *, format: str, cfg: Mapping[str, Any], state: Mapping[str, Any],
                   meta: Mapping[str, Any]) -> Path:
    """Atomic ``torch.save`` of the envelope (tmp + os.replace). ``meta`` should come from ``make_meta``: the
    ``schedule`` key is required, the marker is added when absent."""
    import torch
    meta = dict(meta)
    meta.setdefault(ENVELOPE_MARK, 1)
    missing = [k for k in ("schedule",) if k not in meta]
    if missing:
        raise ValueError("envelope meta lacks %s (use make_meta)" % missing)
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):   # a config OBJECT (GraphConfig, GEMv2Config, ...)
        cfg = dataclasses.asdict(cfg)                                    # -> the docstring's ``"cfg": asdict(cfg)``
    cfg = dict(cfg)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp%d" % os.getpid())
    torch.save({"format": str(format), "cfg": cfg, "state": dict(state), "meta": meta}, str(tmp))
    os.replace(tmp, path)
    return path


# ----------------------------------------------------------------------------------------------------------- #
def json_safe(obj: Any) -> Any:
    """Recursively convert to JSON-serialisable values: numpy / torch scalars and arrays (``.tolist()``),
    ``Path`` -> str, tuples / sets -> lists, dataclasses -> dicts, argparse Namespaces -> dicts, bytes -> hex;
    anything else falls back to ``str(obj)``."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return obj.hex()
    if isinstance(obj, Mapping):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(json_safe(v) for v in obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return json_safe(dataclasses.asdict(obj))
    if hasattr(obj, "__dict__") and type(obj).__name__ == "Namespace":
        return json_safe(vars(obj))
    if hasattr(obj, "tolist"):                                        # numpy arrays / scalars, torch tensors
        try:
            return json_safe(obj.tolist())
        except Exception:
            pass
    if hasattr(obj, "item"):
        try:
            return json_safe(obj.item())
        except Exception:
            pass
    return str(obj)


def git_info(repo_root=None, timeout: float = 5.0) -> Dict[str, Any]:
    """{"git": sha or None, "dirty": bool or None}; never raises (no git, not a repository, timeout -> None)."""
    root = str(Path(repo_root) if repo_root is not None else _paths.REPO_ROOT)
    try:
        sha = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=timeout)
        if sha.returncode != 0:
            return {"git": None, "dirty": None}
        st = subprocess.run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
                            capture_output=True, text=True, timeout=timeout)
        dirty = bool(st.stdout.strip()) if st.returncode == 0 else None
        return {"git": sha.stdout.strip(), "dirty": dirty}
    except Exception:
        return {"git": None, "dirty": None}


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
