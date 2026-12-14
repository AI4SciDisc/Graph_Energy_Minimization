"""The trainer of the method.

The benchmark-specific parts (data windows, noising masks, negatives, the loss recipe) come in through ``hooks``
(``gem.benchmark.TrainHooks`` + the data seam below), the run knobs through ``TrainConfig``.

Data seam (what ``Trainer.fit`` asks of ``hooks`` beyond the four TrainHooks methods; each optional except the first
pair when ``bench.windows`` is not used):
    sample_record(rng) -> record        one visit of the data pipeline; re-used ``revisit`` micro-steps
    window(record, rng) -> Window       draw the window start
    subsample_pool(w) -> int            size of the particle pool the n_sub subsample is drawn from (PtV: spawned at the
                                        window's last frame); default int(w.x_noised[-1].sum())
    log_fields(w) -> dict               per-micro-step fields returned next to the losses (PtV: regime / scene_id / K)
    row_keys -> tuple                   which of those are listed per optimizer step in train_log.jsonl (PtV: regime, K)
    io_stats() -> dict                  the ``io`` block of a log row (PtV: loads / load_s / static_s)
    describe() -> str                   one line for the start-of-run message
Without ``sample_record`` / ``window`` the trainer iterates ``bench.windows("train", stage, seed)``.

Seeding contract: the CALLER seeds torch (``seed_all``) BEFORE it builds the energy module -- parameter init and the
init jitter are consecutive draws of that stream -- and ``Trainer.fit`` never reseeds torch; the numpy stream is
created in ``fit`` (``default_rng(seed)``, ``default_rng([seed, step])`` on resume).

Artefacts of ``fit``: ``ckpt.pt`` (resume: step, cfg_kwargs, model, ema, opt, torch_rng, cuda_rng, args),
``model_ema.pt`` / ``model_raw.pt`` (format gem_v2 exports), ``train_log.jsonl`` (appended); with
``extra_artifacts=True`` also ``args.json`` (an args / cfg_kwargs / step summary) and ``log.txt`` (every printed
line). Layering: imports gem.* only.
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from gem.benchmark import LossTerm, Window
from gem.checkpoint import json_safe
from gem.diffusion import SCHEDULES, level_coeffs, make_abar, tau_of
from gem.losses import DSMResult, dsm_loss, energy_sum, info_nce_two_pass, readout_denominator, _terms_call

__all__ = [
    "TrainConfig", "EMA", "seed_all", "apply_init_jitter", "micro_step", "Trainer", "create_trainer", "check_loss_weights",
    "save_resume", "read_resume", "atomic_save",
    "load_widened", "freeze_base", "snapshot_base", "restore_base", "FREEZE_BASE_TENSORS",
]


# ----------------------------------------------------------------------------------------------------------- #
@dataclass
class TrainConfig:     # defaults = the stage-1 training settings of the paper's PtV models
    """The run knobs of ``Trainer`` / ``micro_step``.

    Loss weights: ``w_dsm``, ``w_nce`` and ``nce_temp`` are NOT read by the loss -- the weights and temperatures the
    trainer applies come only from ``hooks.loss_terms()`` (``gem.benchmark.LossTerm``). They are kept as a declaration
    of the recipe (checkpoint args, ``config.yaml``, the CLI / YAML field names), and ``Trainer.__init__`` refuses a
    config that contradicts the hooks (``check_loss_weights``, ValueError):
        w_dsm    == the weight of the ``dsm_z`` term (0.0 when the hooks declare none);
        w_nce    == the weight of the main ``info_nce`` term, the one without ``level_range`` (0.0 when none);
        nce_temp == that term's ``temp`` (checked only while the term is active, weight > 0).
    The ``dsm_x`` weight and the extra (``level_range``) InfoNCE terms have no TrainConfig field: the hooks own them.
    """
    steps: int = 30_000
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    accum: int = 4
    ema: float = 0.999
    w_dsm: float = 1.0
    w_nce: float = 0.5
    nce_temp: float = 1.0
    n_levels: int = 100
    seed: int = 0
    n_sub: int = 512      # particles per subsampled micro-step (the paper's setting)
    init_jitter: float = 1e-3
    schedule: Literal["cosine", "logsnr"] = "cosine"   # PtV trains on the cosine schedule
    sigma_min: float = 2e-4
    sigma_max: float = 10.0   # logsnr only (gem.diffusion.make_abar)
    clip_mode: Literal["global", "group"] = "global"   # only "global" is implemented
    ebar_denom: str = "n_active"
    # the loss is NOT a set of booleans: it is TrainHooks.loss_terms(), which carries per-term relations / weight /
    # temp / level range / negatives; dsm_x and dsm_z can target different relation subsets.

    def __post_init__(self) -> None:
        if self.schedule not in SCHEDULES:
            raise ValueError("TrainConfig.schedule must be one of %s, got %r" % (SCHEDULES, self.schedule))
        if self.clip_mode != "global":
            raise NotImplementedError("TrainConfig.clip_mode=%r: only 'global' (clip_grad_norm_ over all parameters) is "
                                      "implemented" % (self.clip_mode,))
        if self.ebar_denom != "n_active":
            raise NotImplementedError("TrainConfig.ebar_denom=%r: only 'n_active' is implemented" % (self.ebar_denom,))

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any]) -> "TrainConfig":
        """Build from a dict that may carry extra keys (e.g. gem.cli.train_config(args))."""
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names and v is not None})

    def asdict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


# ----------------------------------------------------------------------------------------------------------- #
# EMA of the floating-point entries of the state_dict
# ----------------------------------------------------------------------------------------------------------- #
class EMA:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(),
                                                     alpha=1.0 - self.decay)

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, sd):
        for k, v in sd.items():
            self.shadow[k] = v.clone()


# ----------------------------------------------------------------------------------------------------------- #
# checkpointing (safe under preemption: atomic tmp + rename, auto-resume)
# ----------------------------------------------------------------------------------------------------------- #
def atomic_save(payload: Dict, path: Path) -> None:
    """``torch.save`` to ``<name>.tmp<pid>`` then ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_resume(path, model, ema: EMA, opt, step: int, cfg_dict: Mapping[str, Any], args: Any, *,
                export_meta: Optional[Mapping[str, Any]] = None, fmt: str = "gem_v2",
                json_safe_args: bool = True) -> Path:
    """Write the resume file ``path`` (step, cfg_kwargs, model, ema, opt, torch_rng, cuda_rng, args) plus the two eval
    exports next to it, ``model_ema.pt`` (the EMA weights, used for evaluation) and ``model_raw.pt``, in the export
    layout ``{"cfg", "state", "meta": {**export_meta, "weights"}, "format"}``.

    ``args`` is stored JSON-safe (numpy arrays / Namespaces converted, gem.checkpoint.json_safe) unless
    ``json_safe_args=False`` (then ``vars(args)`` / the mapping is stored as given). ``export_meta`` defaults to
    ``{"step": step}``; the PtV trainer passes ``{"step", "axis", "stage"}``."""
    path = Path(path)
    args_out = json_safe(args) if json_safe_args else (vars(args) if hasattr(args, "__dict__") and not isinstance(args, Mapping) else args)
    atomic_save({
        "step": int(step),
        "cfg_kwargs": cfg_dict,
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "opt": opt.state_dict(),
        # numpy rng is reseeded deterministically as [seed, step] on resume
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None),
        "args": args_out,
    }, path)
    # eval exports (the EMA weights are the ones used for evaluation)
    meta = dict(export_meta) if export_meta is not None else {"step": int(step)}
    sd = model.state_dict()
    ema_sd = {k: (ema.shadow[k].to(v.dtype) if k in ema.shadow else v)
              for k, v in sd.items()}
    atomic_save({"cfg": cfg_dict, "state": ema_sd,
                 "meta": {**meta, "weights": "ema"}, "format": fmt},
                path.with_name("model_ema.pt"))
    atomic_save({"cfg": cfg_dict, "state": sd,
                 "meta": {**meta, "weights": "raw"}, "format": fmt},
                path.with_name("model_raw.pt"))
    return path


def read_resume(run_dir, device: str = "cpu") -> Optional[Dict[str, Any]]:
    """The raw ``ckpt.pt`` of ``run_dir`` (``torch.load(map_location=device, weights_only=False)``) or None. An entry
    calls this BEFORE building the model so that ``cfg_kwargs`` rebuilds the stored architecture."""
    p = Path(run_dir) / "ckpt.pt"
    if not p.exists():
        return None
    return torch.load(p, map_location=device, weights_only=False)


# ----------------------------------------------------------------------------------------------------------- #
# scene-pathway widening and base freezing  (the three widened tensors are addressed by their GEMv2 parameter names)
# ----------------------------------------------------------------------------------------------------------- #
FREEZE_BASE_TENSORS: Tuple[str, ...] = ("flow_enc.post.0.weight", "mod_enc.post.0.weight", "glob_head.0.weight")


def load_widened(model, src, scene_dim: int) -> int:
    """Load `src` into `model`, zero-padding weights the scene pathway widened.

    Adding scene conditioning does not create new tensors: it appends
    `scene_dim` columns to the INPUT of three layers (flow_enc.post.0,
    mod_enc.post.0, glob_head.0 -- the scene vector is the last item
    concatenated to each of these inputs).
    A strict load therefore fails on exactly those three with a size mismatch,
    and `strict=False` does not help -- it forgives missing/unexpected KEYS,
    never a shape mismatch on a key that is present.

    Copying the old weights into the leading columns and ZEROING the appended
    ones makes the initialised model compute the base model's function
    exactly, since W_new @ [x; 0] = W_old @ x. Fine-tuning therefore starts
    from the published model rather than near it, and any change it produces
    is attributable to the conditioning.
    """
    tgt = model.state_dict()
    missing = [k for k in tgt if k not in src]
    if missing:
        raise SystemExit(f"init checkpoint is missing {len(missing)} key(s): "
                         f"{missing[:4]}")
    n_pad = 0
    for k, v in tgt.items():
        o = src[k]
        if o.shape == v.shape:
            tgt[k] = o.clone()
            continue
        if not (scene_dim > 0 and o.dim() == 2 and v.dim() == 2
                and o.shape[0] == v.shape[0]
                and v.shape[1] - o.shape[1] == scene_dim):
            raise SystemExit(
                f"cannot reconcile {k}: {tuple(o.shape)} -> {tuple(v.shape)}; "
                f"only a trailing +{scene_dim} input widening is supported")
        w = torch.zeros_like(v)
        w[:, :o.shape[1]] = o
        tgt[k] = w
        n_pad += 1
    model.load_state_dict(tgt)
    return n_pad


def freeze_base(model, scene_dim: int):
    """Train ONLY the appended scene columns; freeze the published model.

    requires_grad is per-tensor, but the parameters we want to train are a
    COLUMN BLOCK inside three tensors that also hold frozen base weights. So
    those three keep requires_grad=True and get a hook that zeroes the
    gradient of the leading (base) columns on every backward; everything else
    is frozen outright. Returns the number of trainable scalars.
    """
    if scene_dim <= 0:
        raise SystemExit("--freeze-base requires a scene-conditioned model")
    widened = [(n, p) for n, p in model.named_parameters()
               if p.dim() == 2 and n.endswith(".weight")
               and n in FREEZE_BASE_TENSORS]
    if len(widened) != 3:
        raise SystemExit(f"expected 3 widened tensors, found {len(widened)}: "
                         f"{[n for n, _ in widened]}")
    keep = {n for n, _ in widened}
    for n, p in model.named_parameters():
        p.requires_grad_(n in keep)
    n_train = 0
    guard = []
    for n, p in widened:
        base_cols = p.shape[1] - scene_dim
        p.register_hook(lambda g, c=base_cols: torch.cat(
            [torch.zeros_like(g[:, :c]), g[:, c:]], dim=1))
        # The hook protects the base columns from the GRADIENT. It does not
        # protect them from AdamW's DECOUPLED weight decay, which multiplies
        # the whole tensor in-place and never consults .grad. At lr=1e-4 and
        # wd=1e-4 the per-step factor (1 - 1e-8) happens to round away in
        # float32, so the columns survive by numerical accident -- raising
        # either hyper-parameter would silently start eroding the published
        # weights. Snapshot them and restore after every optimizer step, so
        # the invariant holds structurally rather than by rounding.
        guard.append((p, base_cols))
        n_train += p.shape[0] * scene_dim
    return n_train, guard


def snapshot_base(guard):
    """Capture the base columns AFTER the published weights are loaded.

    Must not be folded into freeze_base: requires_grad and the gradient hooks
    are properties of the tensors and can be set on the freshly constructed
    model, but the SNAPSHOT is a copy of their values, and at that point the
    model still holds its random initialisation. Snapshotting too early makes
    restore_base write the random weights back after every optimizer step,
    destroying the published model -- silently, with a training log that looks
    entirely normal.
    """
    return [(p, c, p.detach()[:, :c].clone()) for p, c in guard]


def restore_base(guard) -> None:
    """Re-imprint the published columns after an optimizer step."""
    with torch.no_grad():
        for p, c, snap in guard:
            p[:, :c].copy_(snap)


# ----------------------------------------------------------------------------------------------------------- #
# seeding + init jitter
# ----------------------------------------------------------------------------------------------------------- #
def seed_all(seed: int, threads: int = 0) -> np.random.Generator:
    """``torch.set_num_threads(threads)`` when > 0, ``torch.manual_seed(seed)``; returns
    ``np.random.default_rng(seed)`` (Trainer.fit creates its own identical stream)."""
    if threads and int(threads) > 0:
        torch.set_num_threads(int(threads))
    torch.manual_seed(int(seed))
    return np.random.default_rng(int(seed))


def apply_init_jitter(model, std: float) -> int:
    """Break the zero-init saddle (--init-jitter help): add ``std * randn`` to every parameter that is EXACTLY zero
    (the zero_last head layers); returns how many tensors were touched. ``Trainer.fit`` applies it at FRESH init."""
    n_jit = 0
    if std > 0:
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad and p.numel() and float(p.abs().max()) == 0.0:
                    p.add_(std * torch.randn_like(p))
                    n_jit += 1
    return n_jit


# ----------------------------------------------------------------------------------------------------------- #
# one micro-step
# ----------------------------------------------------------------------------------------------------------- #
def _scaled(weight: float, x):
    """``weight * x`` unless weight is exactly 1.0 (then ``x`` itself: 1.0 * x is exact anyway, this only avoids an
    extra node in the autograd graph)."""
    return x if float(weight) == 1.0 else float(weight) * x


def _split_terms(terms: Sequence[LossTerm]):
    dsm_x = [t for t in terms if t.kind == "dsm_x"]
    dsm_z = [t for t in terms if t.kind == "dsm_z"]
    nce = [t for t in terms if t.kind == "info_nce" and float(t.weight) > 0]
    if len(dsm_x) > 1 or len(dsm_z) > 1:
        raise ValueError("loss_terms() may carry at most one dsm_x and one dsm_z term")
    main = [t for t in nce if t.level_range is None]
    extra = [t for t in nce if t.level_range is not None]
    if len(main) > 1:
        raise NotImplementedError("more than one info_nce term without level_range is not supported")
    return (dsm_x[0] if dsm_x else None), (dsm_z[0] if dsm_z else None), (main[0] if main else None), extra


def check_loss_weights(cfg: "TrainConfig", terms: Sequence[LossTerm]) -> None:
    """The TrainConfig / ``loss_terms()`` consistency rule of the TrainConfig docstring: ValueError naming every
    mismatch of ``w_dsm`` / ``w_nce`` / ``nce_temp`` with the hooks' terms (the loss reads only the terms)."""
    terms = list(terms)
    dsm_z = [t for t in terms if t.kind == "dsm_z"]
    main = [t for t in terms if t.kind == "info_nce" and t.level_range is None]
    active = [t for t in main if float(t.weight) > 0]
    bad: List[str] = []
    w_z = sum(float(t.weight) for t in dsm_z)
    if float(cfg.w_dsm) != w_z:
        bad.append("w_dsm=%r but the dsm_z term weight is %r" % (cfg.w_dsm, w_z if dsm_z else "absent (0.0)"))
    w_n = sum(float(t.weight) for t in main)
    if float(cfg.w_nce) != w_n:
        bad.append("w_nce=%r but the main info_nce term (no level_range) weight is %r"
                   % (cfg.w_nce, w_n if main else "absent (0.0)"))
    if len(active) == 1 and float(cfg.nce_temp) != float(active[0].temp):
        bad.append("nce_temp=%r but the main info_nce term temp is %r" % (cfg.nce_temp, float(active[0].temp)))
    if bad:
        raise ValueError("TrainConfig contradicts hooks.loss_terms() (the loss reads only the terms; see the "
                         "TrainConfig docstring): " + "; ".join(bad))


def _nce_own_level(E, w: Window, hooks, term: LossTerm, abar, cfg: "TrainConfig", rng, idx_t, device) -> float:
    """An info_nce term with ``level_range``: its own level in [lo, hi] (inclusive, lo >= 1) with FRESH noise, on the
    energies of ``term.relations`` with the ``term.readout`` denominator, backward'd on its own. Draw order: the main
    InfoNCE negatives (in ``micro_step``) come BEFORE this term's level, noise and negatives."""
    lo, hi = int(term.level_range[0]), int(term.level_range[1])
    lo = max(lo, 1)
    n_levels = int(abar.shape[0]) - 1
    lvl_d = int(rng.integers(lo, hi + 1))
    sqrt_a_d, sigma_d = level_coeffs(abar, lvl_d)
    tau_d = tau_of(lvl_d, n_levels, device)
    eps_xd, eps_zd = torch.randn(w.X.shape, device=device), torch.randn(w.z.shape, device=device)
    negs = hooks.negatives(term.negatives or "all", w, rng, idx=idx_t.cpu().numpy())
    T = max(term.temp, 1e-6)

    def _energy(x_c, g_c, mc):
        return energy_sum(_terms_call(E, w.static, x_c, w.t0, g_c, mc, tau_d, idx_t, term.relations))

    def _noised(Xc, zc, mc):
        wc = dataclasses.replace(w, X=Xc, z=zc, zmask=mc)
        return hooks.noise_x(wc, sqrt_a_d, sigma_d, eps_xd), hooks.noise_z(wc, sqrt_a_d, sigma_d, eps_zd), mc

    cands = [(w.X, w.z, w.zmask)] + list(negs)
    ebars, dens = [], []
    with torch.no_grad():
        for cand in cands:
            e_c, n_c = _energy(*_noised(*cand))
            den = readout_denominator(term.readout, float(n_c), cand[2])
            dens.append(den)
            ebars.append(float(e_c) / den)
    logits = torch.tensor([-e / T for e in ebars])
    logp = torch.log_softmax(logits, dim=0)
    nce_val = float(-logp[0])
    p = logp.exp()
    coefs = [-(p[c].item() - (1.0 if c == 0 else 0.0)) / T for c in range(len(ebars))]
    for c, cand in enumerate(cands):
        x_c, g_c, mc = _noised(*cand)
        e_c, _ = _energy(x_c.detach(), g_c.detach(), mc)
        ((term.weight * coefs[c] / (cfg.accum * dens[c])) * e_c).backward()
    return nce_val


def micro_step(E, w: Window, hooks, abar, cfg: TrainConfig, rng, device=None) -> Dict[str, Any]:
    """One micro-step on a Window: draw the subsampled particle set and the noise level, DSM through grad E
    (dsm_loss), the two-pass InfoNCE (info_nce_two_pass) with the benchmark's negatives, and the backward of
    ``loss / accum`` pieces (internally, at most one candidate graph alive). The parameters are NOT stepped. Returns
    the scalars ``loss, loss_x, loss_g, loss_nce, E, n_active, lvl, t0`` plus ``hooks.log_fields(w)``.

    RNG order: numpy ``rng`` -> particle subset, level, then the negatives; torch -> ``eps_x`` then ``eps_z``. The
    window start was drawn by ``hooks.window`` right before this call."""
    device = device if device is not None else w.X.device
    N = int(w.X.shape[1])
    # -- subsampled particle set (biased to spawned particles) --------------
    pool = hooks.subsample_pool(w) if hasattr(hooks, "subsample_pool") else int(w.x_noised[-1].sum())
    n_pool = int(pool)
    if n_pool <= 0:
        n_pool = N
    idx = np.sort(rng.choice(n_pool, size=min(cfg.n_sub, n_pool),
                             replace=False)).astype(np.int64)
    idx_t = torch.from_numpy(idx).to(device)
    # -- noise level (tau ~ U over the discrete schedule) -------------------
    lvl = int(rng.integers(1, cfg.n_levels + 1))
    eps_x = torch.randn(w.X.shape, device=device)
    eps_z = torch.randn(w.z.shape, device=device)

    t_x, t_z, t_nce, extra_nce = _split_terms(list(hooks.loss_terms()))
    res = dsm_loss(E, w, hooks, abar, lvl, eps_x, eps_z, idx_t,
                   x_relations=(t_x.relations if t_x is not None else None),
                   z_relations=(t_z.relations if t_z is not None else None), device=device)
    w_x = float(t_x.weight) if t_x is not None else 0.0
    w_z = float(t_z.weight) if t_z is not None else 0.0
    loss_dsm = _scaled(w_x, res.loss_x) + _scaled(w_z, res.loss_z)

    # -- InfoNCE on the intensive scalar, same tau / same eps ----------------
    nce_val = 0.0
    if t_nce is not None:
        negs = hooks.negatives(t_nce.negatives or "all", w, rng, idx=idx)
        nce_val = info_nce_two_pass(E, w, hooks, negs, res, loss_dsm, eps_x, eps_z, idx_t,
                                    weight=float(t_nce.weight), temp=float(t_nce.temp), accum=int(cfg.accum),
                                    readout=t_nce.readout, relations=t_nce.relations)
    else:
        (loss_dsm / cfg.accum).backward()
        res.release()
    extra_vals = [(_nce_own_level(E, w, hooks, t, abar, cfg, rng, idx_t, device), t) for t in extra_nce]

    loss_val = (_scaled(w_x, float(res.loss_x.detach())) + w_z * float(res.loss_z.detach())
                + (float(t_nce.weight) * nce_val if t_nce is not None else 0.0))
    for v, t in extra_vals:
        loss_val = loss_val + float(t.weight) * v
    out: Dict[str, Any] = {"loss": loss_val, "loss_x": float(res.loss_x.detach()),
                           "loss_g": float(res.loss_z.detach()), "loss_nce": nce_val,
                           "E": float(res.E.detach()), "n_active": res.n_active, "lvl": lvl,
                           "t0": int(w.t0)}
    for i, (v, _) in enumerate(extra_vals, start=1):
        out["loss_nce_%d" % i] = v
    if hasattr(hooks, "log_fields"):
        out.update(hooks.log_fields(w))
    return out


# ----------------------------------------------------------------------------------------------------------- #
# the driver
# ----------------------------------------------------------------------------------------------------------- #
_AGG_KEYS = ("loss", "loss_x", "loss_g", "loss_nce", "E", "n_active")


class Trainer:
    """``Trainer(bench, energy, cfg, run_dir, hooks=..., ...).fit()`` -- the training loop on a Window pipeline.

    ``energy``: an EnergyModel (its ``.module`` is the nn.Module when it has one) or the bare nn.Module; it must be
    built AFTER ``seed_all(cfg.seed, threads)`` by the caller (module docstring). ``args``: what goes into
    ``ckpt.pt["args"]`` (JSON-safe unless ``json_safe_args=False``); ``cfg_kwargs``: the architecture config dict
    stored as ``cfg_kwargs`` / export ``cfg`` (default: ``dataclasses.asdict(module.cfg)``); ``export_meta``: the
    ``meta`` of the exports (default ``{"step"}``; pass ``{"step", "axis", "stage", ...}``). ``init_from`` (a resume
    ckpt or an export) initialises a fresh run through ``load_widened`` (stage-2 init / scene widening);
    ``freeze_base`` trains only the appended scene columns (needs ``widen_scene_dim > 0``). The constructor raises
    ValueError when ``cfg.w_dsm / w_nce / nce_temp`` contradict ``hooks.loss_terms()`` (``check_loss_weights``)."""

    def __init__(self, bench: Any, energy: Any, cfg: TrainConfig, run_dir, *, hooks: Any = None,
                 init_from: Optional[str] = None, widen_scene_dim: int = 0, freeze_base: bool = False,
                 device: str = "cpu", args: Any = None, cfg_kwargs: Optional[Mapping[str, Any]] = None,
                 export_meta: Optional[Mapping[str, Any]] = None, resume: bool = True, log_every: int = 50,
                 ckpt_every: int = 500, revisit: int = 1, stage: Optional[int] = None,
                 extra_artifacts: bool = True, json_safe_args: bool = True, prefix: str = "[gem.train]",
                 export_format: str = "gem_v2"):
        self.bench, self.energy, self.cfg = bench, energy, cfg
        self.run_dir = Path(run_dir)
        self.hooks = hooks if hooks is not None else bench.train_hooks()
        if hasattr(self.hooks, "loss_terms"):
            check_loss_weights(cfg, self.hooks.loss_terms())     # cfg.w_dsm / w_nce / nce_temp vs the terms (no RNG)
        self.init_from = str(init_from) if init_from else None
        self.widen_scene_dim = int(widen_scene_dim)
        self.freeze_base = bool(freeze_base)
        self.device = str(device)
        self.args = args
        self._cfg_kwargs = dict(cfg_kwargs) if cfg_kwargs is not None else None
        self.export_meta = dict(export_meta) if export_meta is not None else None
        self.resume = bool(resume)
        self.log_every, self.ckpt_every, self.revisit = int(log_every), int(ckpt_every), int(revisit)
        self.stage = stage
        self.extra_artifacts = bool(extra_artifacts)
        self.json_safe_args = bool(json_safe_args)
        self.prefix = prefix
        self.export_format = export_format
        self._log_txt = None
        self.last_step: Optional[int] = None

    # -- helpers --------------------------------------------------------------------------------------------
    @property
    def module(self) -> torch.nn.Module:
        m = getattr(self.energy, "module", None)
        return m if isinstance(m, torch.nn.Module) else self.energy

    @property
    def cfg_kwargs(self) -> Dict[str, Any]:
        if self._cfg_kwargs is None:
            c = getattr(self.module, "cfg", None)
            self._cfg_kwargs = dataclasses.asdict(c) if dataclasses.is_dataclass(c) else dict(c or {})
        return self._cfg_kwargs

    def log(self, msg: str) -> None:
        print(msg, flush=True)
        if self._log_txt is not None:
            self._log_txt.write(msg + "\n")
            self._log_txt.flush()

    def _next_window(self, rng, micro: int, state: Dict[str, Any]) -> Window:
        """One Window per micro-step: the hooks' data seam (a record visit is re-used ``revisit`` micro-steps, the
        counter restarting at every optimizer step), else ``bench.windows()``."""
        h = self.hooks
        if hasattr(h, "sample_record") and hasattr(h, "window"):
            if state.get("ent") is None or micro % max(self.revisit, 1) == 0:
                state["ent"] = h.sample_record(rng)
            return h.window(state["ent"], rng)
        if state.get("it") is None:
            state["it"] = iter(self.bench.windows("train", self.stage, self.cfg.seed))
        return next(state["it"])

    def _save(self, path: Path, model, ema, opt, step: int) -> None:
        meta = self.export_meta if self.export_meta is not None else {"step": int(step)}
        meta = {**meta, "step": int(step)}
        save_resume(path, model, ema, opt, step, self.cfg_kwargs, self.args, export_meta=meta,
                    fmt=self.export_format, json_safe_args=self.json_safe_args)
        if self.extra_artifacts:
            summary = {"args": json_safe(self.args), "cfg_kwargs": json_safe(self.cfg_kwargs), "step": int(step),
                       "n_model_tensors": len(model.state_dict()), "n_ema_tensors": len(ema.shadow),
                       "train_config": self.cfg.asdict()}
            tmp = path.with_name("args.json.tmp%d" % os.getpid())
            tmp.write_text(json.dumps(summary, sort_keys=True, indent=1, default=str) + "\n")
            os.replace(tmp, path.with_name("args.json"))

    # -- the loop ----------------------------------------------------------------------------------------------
    def fit(self) -> Path:
        cfg, device, hooks, pre = self.cfg, self.device, self.hooks, self.prefix
        torch.backends.cuda.matmul.allow_tf32 = True     # allow TF32 matmul / convolutions on GPU
        torch.backends.cudnn.allow_tf32 = True
        rng = np.random.default_rng(cfg.seed)
        out = self.run_dir
        out.mkdir(parents=True, exist_ok=True)
        ckpt_path = out / "ckpt.pt"
        log_path = out / "train_log.jsonl"
        if self.extra_artifacts:
            self._log_txt = open(out / "log.txt", "a")
        model = self.module
        resume = self.resume and ckpt_path.exists()
        ck = torch.load(ckpt_path, map_location=device, weights_only=False) if resume else None
        model.to(device).float()
        if not resume and cfg.init_jitter > 0:
            # Break the zero-init saddle (see --init-jitter help). Applied only to parameters that are EXACTLY zero
            # (the zero_last head layers); skipped entirely on resume / stage-2 init (past the saddle already).
            n_jit = apply_init_jitter(model, cfg.init_jitter)
            self.log(f"{pre} init-jitter {cfg.init_jitter:g} applied to {n_jit} all-zero tensors")
        _base_guard: List[Any] = []
        if self.freeze_base:
            n_tr, _base_guard = freeze_base(model, self.widen_scene_dim)
            self.log(f"{pre} base FROZEN: training only the {n_tr:,} appended scene weights of "
                     f"{sum(p.numel() for p in model.parameters()):,}")
        n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)

        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],
                                lr=cfg.lr,
                                weight_decay=cfg.weight_decay)
        ema = EMA(model, cfg.ema)
        abar = make_abar(cfg.schedule, cfg.n_levels, cfg.sigma_min, cfg.sigma_max).to(device)

        start_step = 0
        if resume:
            model.load_state_dict(ck["model"])
            ema.load_state_dict(ck["ema"])
            opt.load_state_dict(ck["opt"])
            start_step = int(ck["step"])
            try:
                torch.set_rng_state(ck["torch_rng"].cpu()
                                    if torch.is_tensor(ck["torch_rng"])
                                    else ck["torch_rng"])
                if ck.get("cuda_rng") and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(ck["cuda_rng"])
            except Exception as e:  # rng restore is best-effort
                self.log(f"{pre} rng restore skipped: {e}")
            rng = np.random.default_rng([cfg.seed, start_step])
            self.log(f"{pre} resumed {ckpt_path} at step {start_step}")
        elif self.init_from:
            init = Path(self.init_from)
            if init.exists():
                ick = torch.load(init, map_location=device, weights_only=False)
                src = ick.get("model") or ick.get("state")
                n_pad = load_widened(model, src, self.widen_scene_dim)
                ema = EMA(model, cfg.ema)
                esrc = ick.get("ema")
                if esrc is not None:
                    try:
                        ema.load_state_dict(esrc)
                    except Exception:
                        # the EMA shadow has the OLD shapes when the scene pathway was just added; rebuilding it
                        # from the padded model is correct -- the shadow must track THIS architecture.
                        ema = EMA(model, cfg.ema)
                        self.log(f"{pre} EMA shadow rebuilt from the padded model")
                self.log(f"{pre} init from {init} (step {ick.get('step')}), "
                         f"{n_pad} tensor(s) zero-padded for the scene pathway")
            else:
                self.log(f"{pre} WARNING: init checkpoint {init} missing; training from scratch")

        if _base_guard:
            _base_guard = snapshot_base(_base_guard)
            n_chk = sum(int((p[:, :c] != s).sum()) for p, c, s in _base_guard)
            self.log(f"{pre} base columns snapshotted AFTER init ({len(_base_guard)} tensors, {n_chk} mismatches)")

        desc = hooks.describe() if hasattr(hooks, "describe") else "%s" % type(hooks).__name__
        self.log(f"{pre} {desc} params={n_par:,} device={device} out={out}")
        row_keys = tuple(getattr(hooks, "row_keys", ()) or ())

        data_state: Dict[str, Any] = {}
        log_f = open(log_path, "a")
        t_start = time.perf_counter()
        for step in range(start_step, cfg.steps):
            opt.zero_grad(set_to_none=True)
            agg = {k: 0.0 for k in _AGG_KEYS}
            infos = []
            for micro in range(cfg.accum):
                w = self._next_window(rng, micro, data_state)
                # micro_step backwards its own (loss / accum) pieces internally
                # (memory: at most one candidate graph alive at a time)
                outp = micro_step(self.energy, w, hooks, abar, cfg, rng, device)
                infos.append(outp)
                for k in _AGG_KEYS:
                    agg[k] += outp[k] / cfg.accum
                for k, v in outp.items():                       # extra own-level InfoNCE terms (loss_nce_1, ...):
                    if k.startswith("loss_nce_") and isinstance(v, (int, float)):   # aggregated like the main keys
                        agg[k] = agg.get(k, 0.0) + float(v) / cfg.accum             # and written to train_log.jsonl
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            if _base_guard:
                restore_base(_base_guard)
            ema.update(model)

            done = step + 1
            if done % self.log_every == 0 or done == cfg.steps or step == start_step:
                dt = time.perf_counter() - t_start
                row: Dict[str, Any] = {
                    "step": done, "loss": agg["loss"], "loss_x": agg["loss_x"],
                    "loss_g": agg["loss_g"], "loss_nce": agg["loss_nce"],
                    "E": agg["E"], "n_active": agg["n_active"],
                    "E_bar": agg["E"] / max(agg["n_active"], 1.0),
                    "lvl": [i["lvl"] for i in infos],
                }
                for k in sorted(agg):
                    if k not in row:
                        row[k] = agg[k]                         # loss_nce_1, ... (present only with extra terms)
                for k in row_keys:
                    row[k] = [i[k] for i in infos]
                row.update({
                    "lr": cfg.lr, "wall_s": round(dt, 2),
                    "steps_per_s": round((done - start_step) / max(dt, 1e-9), 4),
                })
                if hasattr(hooks, "io_stats"):
                    row["io"] = hooks.io_stats()
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                self.log(f"{pre} step {done:6d} loss={agg['loss']:.5f} "
                         f"x={agg['loss_x']:.5f} g={agg['loss_g']:.5f} "
                         f"nce={agg['loss_nce']:.5f} "
                         + "".join(f"{k[5:]}={agg[k]:.5f} " for k in sorted(agg) if k.startswith("loss_nce_"))
                         + f"E={agg['E']:.4e} "
                         f"n_act={agg['n_active']:.0f} "
                         f"({row['steps_per_s']:.3f} it/s)")
            if self.ckpt_every and done % self.ckpt_every == 0:
                self._save(ckpt_path, model, ema, opt, done)
        self._save(ckpt_path, model, ema, opt, cfg.steps)
        log_f.close()
        self.last_step = int(cfg.steps)
        self.log(f"{pre} done: {cfg.steps} steps -> {ckpt_path}")
        if self._log_txt is not None:
            self._log_txt.close()
            self._log_txt = None
        return ckpt_path


def create_trainer(bench: Any, energy: Any, cfg: TrainConfig, run_dir, **kwargs: Any) -> Trainer:
    """``gem.create_trainer``: ``Trainer(bench, energy, cfg, run_dir, **kwargs)``."""
    return Trainer(bench, energy, cfg, run_dir, **kwargs)
