"""The sampler of the method: population energy minimisation (PEM) over guided reverse diffusion.

Contents: ``guidance_ramp``, the design-row projection ``project_rows``, one guided reverse level ``guided_step``,
the self-recurrence ``renoise``, the PEM resampling step, and ``Sampler`` (scaffold, the S x R level loop, the anytime
dumps, PEM resampling, the final ranking). Everything benchmark-specific comes in through the ``gem.benchmark``
protocols (``Objective.cost / penalty``, ``DesignSpace.project``, ``SamplerHooks.init_candidates / project_x / select
/ decode / ...``); the run knobs are ``SamplerConfig``.

RNG-consumption order (the order in which the sampler draws from ``gen``; results are reproducible for a given seed
only while it holds): (1) ``hooks.init_candidates``: PtV draws every candidate's X scaffold first, then every
candidate's design rows; (2) per level, per candidate (chunk order = candidate order), per recurrence r: r > 0 draws
the re-noising pair (nx, ng) first, then ``guided_step`` draws its ancestral pair (nx, ng) when lvl > 1 -- always X
before z; (3) a PEM checkpoint draws one ``torch.multinomial`` of P picks unless the ESS-adaptive rule skips it (no
draw); (4) the anytime dumps and the final ranking draw nothing. ``torch.manual_seed`` is never called here: the
caller seeds (``gem.cli.generator``).

Layering: imports gem.* + torch only. The aux / diagnostics keys are ``e_bar``, ``j_soft``, ``r_design``,
``ebar_total``, ``ess`` / ``picked`` / ``skipped``, and ``gamma`` (the decoded design rows) inside ``anytime``.
"""
from __future__ import annotations

import os
import dataclasses
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from gem.benchmark import Candidate, Instance
from gem.diffusion import SCHEDULES, make_abar
from gem.verify import Submission

__all__ = [
    "SamplerConfig", "RAMPS", "GUIDANCE_RAMPS_V1", "guidance_ramp", "project_rows", "guided_step", "renoise",
    "PEMStep", "pem_weights", "pem_resample", "rank_finals", "SampleResult", "Sampler", "create_sampler",
    "round_rows",
]

RAMPS: Tuple[str, ...] = ("none", "linear", "cosine", "late", "cosine-late")       # the kinds guidance_ramp accepts
GUIDANCE_RAMPS_V1: Tuple[str, ...] = ("none", "linear", "cosine", "late")          # RAMPS without "cosine-late"


# ----------------------------------------------------------------------------------------------------------- #
@dataclass
class SamplerConfig:   # defaults = the settings of the paper's main table = gem.cli.SAMPLER_DEFAULTS
    S: int = 120            # depth (--steps)
    R: int = 1              # recurrence: re-noise q(z_l | z_{l-1}) and repeat the level (--recur)
    P: int = 32             # population (-P)
    K_v: int = 8            # designs verified in the true simulator (--top)
    t_pem: float = 0.4
    resample_every: int = 10
    ess_min: float = 0.0
    lam: float = 2.0
    ramp: str = "cosine-late"
    rho: float = 0.5
    eta: float = 1.0
    dump_every: int = 0
    chunk_frames: int = 8   # frame chunking of the energy (memory knob); applied by the entry script, not read here
    seed: int = 0
    schedule: Optional[str] = None      # None = the checkpoint meta's, else the YAML's, else "cosine" (create_sampler)
    sigma_min: Optional[float] = None
    sigma_max: Optional[float] = None

    def __post_init__(self) -> None:
        if self.schedule is not None and self.schedule not in SCHEDULES:
            raise ValueError("SamplerConfig.schedule must be one of %s or None, got %r" % (SCHEDULES, self.schedule))
        if self.ramp not in RAMPS:
            raise ValueError("SamplerConfig.ramp must be one of %s, got %r" % (RAMPS, self.ramp))

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any]) -> "SamplerConfig":
        """Build from a dict that may carry extra keys (e.g. gem.cli.sampler_config(args)); None values keep the default."""
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names and v is not None})

    def asdict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def R_eff(self) -> int:
        return max(1, int(self.R))                              # R <= 0 means no recurrence (one pass per level)


# ----------------------------------------------------------------------------------------------------------- #
def guidance_ramp(kind: str, lvl: int, S: int) -> float:
    """lambda(tau) multiplier in [0,1]; lvl counts down S..1 (prog 0 -> 1)."""
    prog = 1.0 - (lvl - 1) / max(1, S - 1)
    if kind == "none":
        return 1.0
    if kind == "linear":
        return prog
    if kind == "cosine":
        return 0.5 * (1.0 - math.cos(math.pi * prog))
    if kind == "late":
        return max(0.0, 2.0 * prog - 1.0)
    if kind == "cosine-late":                     # DEFAULT: cosine late-ramp
        q = max(0.0, 2.0 * prog - 1.0)
        return 0.5 * (1.0 - math.cos(math.pi * q))
    raise ValueError(f"unknown ramp {kind!r}")


def project_rows(g, gmask, lo: float, hi: float, budget: float):
    """Bounds clip + unit-circle renorm + budget rescale + padded-row zero on [K, 5] rows (x_hat, y_hat, cos, sin,
    len_hat in [-1, 1]); ``(lo, hi)`` is the physical half-length range that len_hat maps to and ``budget`` the cap
    on the total length ``sum(2 * half_length)`` over the active rows. Budget-rescaled lengths may map below
    u = -1 (below the sampling floor ``lo``)."""
    out = g.clone()
    out[:, 0] = out[:, 0].clamp(-1.0, 1.0)
    out[:, 1] = out[:, 1].clamp(-1.0, 1.0)
    cs = out[:, 2:4]
    out[:, 2:4] = cs / cs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    u4 = out[:, 4].clamp(-1.0, 1.0)
    hl = (u4 + 1.0) * 0.5 * (hi - lo) + lo
    m = gmask.to(g.dtype)
    total = float((2.0 * hl * m).sum())
    if total > budget:
        hl = hl * (budget / total)
        u4 = 2.0 * (hl - lo) / (hi - lo) - 1.0
    out[:, 4] = u4
    return out * gmask.to(g.dtype)[:, None]


def round_rows(rows, digits: int = 6) -> List[List[float]]:
    """``[[round(float(v), digits) for v in row] for row in rows]``."""
    return [[round(float(v), digits) for v in row] for row in rows]


# ----------------------------------------------------------------------------------------------------------- #
# one guided reverse-diffusion level for one candidate
# ----------------------------------------------------------------------------------------------------------- #
# Diagnostic switch: constant multiplying the trajectory score grad_x E before it is used as eps_hat. 1.0 (default,
# GEM_X_SCORE_GAIN unset) = the published sampler, bit-identical. Per-factor MEAN pooling makes the per-particle score
# fall as 1 / (particles per factor); a gain of k compensates an inflow multiple of k. Not a tuned knob.
_X_SCORE_GAIN = float(os.environ.get("GEM_X_SCORE_GAIN", "1") or 1.0)


def guided_step(E, cand: Candidate, lvl: int, abar, cfg: SamplerConfig, obj, space, hooks, gen,
                score: bool = True, trace: Optional[Dict[str, Any]] = None) -> Tuple[Any, Any, Dict[str, Any]]:
    """One guided reverse level for one candidate: ``(X_next, z_next, aux)``.

    eps_hat = grad E (extensive); objective guidance lam(tau) J + rho R on the Tweedie pair, converted to epsilon
    units by sigma / sqrt(abar); projection after the x0 estimate and after the step (``hooks.project_x`` on X --
    PtV: the unit-box clamp -- and ``space.project`` on z); eta-DDPM posterior. ``score=True`` additionally reads the
    PEM criterion at the Tweedie pair (``w = softmax(-Ebar(x0_hat)/T_pem)``) -- one extra no-grad energy call, so the
    caller asks for it only on resample / log / dump levels. ``aux`` keys: ``lam e_bar_z g0`` [+ ``e_bar j_soft
    r_design ebar_total``]. Draws (nx, ng) from ``gen`` in that order when lvl > 1, nothing otherwise.

    ``trace`` (default None = nothing is recorded): a dict that receives REFERENCES to the step's internals -- the
    energy score before guidance, the guidance terms in epsilon units, the Tweedie pair, the ancestral noise and the
    pre-projection next state. Read-only bookkeeping: no extra computation, no generator draw, the returned values
    are identical with and without it."""
    X, G, gmask, static = cand.X, cand.z, cand.zmask, cand.static
    S = int(cfg.S)
    a, ap = abar[lvl], abar[lvl - 1]
    sqrt_a, sigma = a.sqrt(), (1.0 - a).sqrt()
    tau = torch.tensor(lvl / S, dtype=torch.float32, device=X.device)
    lam = cfg.lam * guidance_ramp(cfg.ramp, lvl, S)

    # --- eps from the composed physical energy (extensive) ---------------
    x_in = X.detach().requires_grad_(True)
    g_in = G.detach().requires_grad_(True)
    Ev, n_act = E.energy(static, x_in, 0, g_in, gmask, tau)
    gx, gg = torch.autograd.grad(Ev, (x_in, g_in), allow_unused=True)
    eps_x = gx.detach() if gx is not None else torch.zeros_like(X)
    if _X_SCORE_GAIN != 1.0:
        eps_x = eps_x * _X_SCORE_GAIN        # diagnostic only (see _X_SCORE_GAIN above); default off
    eps_g = gg.detach() if gg is not None else torch.zeros_like(G)
    e_bar_z = float(Ev.detach()) / float(max(int(n_act), 1))
    if trace is not None:
        trace.update(E=float(Ev.detach()), n_act=int(n_act), eps_x_E=eps_x, eps_g_E=eps_g, sqrt_a=float(sqrt_a),
                     sigma=float(sigma), tau=float(tau), lam=float(lam))

    # --- objective guidance on the Tweedie estimates ----------------------
    # d/dx_in J(x0(x_in)) = (1/sqrt_a) dJ/dx0; epsilon units need one sigma.
    x0g = ((X - sigma * eps_x) / sqrt_a).detach().requires_grad_(True)
    g0g = ((G - sigma * eps_g) / sqrt_a).detach().requires_grad_(True)
    with torch.enable_grad():
        J = obj.cost(x0g, g0g, gmask, cand)
        R = obj.penalty(g0g, gmask, cand)
        tot = lam * J + cfg.rho * R
    gJ, gR = torch.autograd.grad(tot, (x0g, g0g), allow_unused=True)
    if trace is not None:                  # J, R at the UNPROJECTED energy-only Tweedie pair (what the guidance differentiates)
        trace.update(J_guid=float(J.detach()), R_guid=float(R.detach()),
                     guid_x=None if gJ is None else (sigma / sqrt_a) * gJ.detach(),
                     guid_g=None if gR is None else (sigma / sqrt_a) * (gR * gmask.to(G.dtype)[:, None]).detach())
    if gJ is not None:
        eps_x = eps_x + (sigma / sqrt_a) * gJ.detach()
    if gR is not None:
        gR = gR * gmask.to(G.dtype)[:, None]
        eps_g = eps_g + (sigma / sqrt_a) * gR.detach()

    # --- Tweedie estimate x0_hat (NOT an inner denoise) -------------------
    x0 = hooks.project_x(cand, (X - sigma * eps_x) / sqrt_a)
    g0 = space.project((G - sigma * eps_g) / sqrt_a, gmask, cand)

    aux: Dict[str, Any] = {"lam": lam, "e_bar_z": e_bar_z, "g0": g0.detach()}
    if trace is not None:
        trace.update(eps_x=eps_x, eps_g=eps_g, x0=x0.detach(), g0=g0.detach(),
                     g0_raw=((G - sigma * eps_g) / sqrt_a).detach())
    if score:
        # PEM criterion at x0_hat -- E-bar, J and R read at the SAME state
        # (E(z_tau) is noise-dominated at high tau and ranks candidates by
        # their shared noise realization, not by their design).
        tau_lo = torch.tensor(1.0 / S, dtype=torch.float32, device=X.device)
        with torch.no_grad():
            E0, n0 = E.energy(static, x0, 0, g0, gmask, tau_lo)
            e_bar = float(E0) / float(max(int(n0), 1))
            j0 = float(obj.cost(x0, g0, gmask, cand))
            r0 = float(obj.penalty(g0, gmask, cand))
        aux.update({"e_bar": e_bar, "j_soft": j0, "r_design": r0,
                    "ebar_total": e_bar + lam * j0 + cfg.rho * r0})

    # --- DDPM ancestral step, then PROJECT --------------------------------
    # z_{t-1} = sqrt(abar_{t-1}) x0_hat + sqrt(1 - abar_{t-1} - v) eps_hat
    #           + sqrt(v) n,   v = eta^2 * beta_tilde   (eta = 1 -> DDPM;
    # eta = 0 -> DDIM). Renoising x0_hat from the forward marginal instead
    # (v = 1 - abar_{t-1}) would discard the eps_hat direction every level.
    if lvl > 1:
        nx = torch.randn(X.shape, device=X.device, generator=gen)
        ng = torch.randn(G.shape, device=G.device, generator=gen)
    else:
        nx, ng = torch.zeros_like(X), torch.zeros_like(G)
    beta_t = (1.0 - a / ap).clamp(0.0, 0.999)
    var = (cfg.eta ** 2) * beta_t * (1.0 - ap) / (1.0 - a).clamp_min(1e-8)
    c_eps = (1.0 - ap - var).clamp_min(0.0).sqrt()
    c_n = var.sqrt()
    X_next = hooks.project_x(cand, ap.sqrt() * x0 + c_eps * eps_x + c_n * nx)
    G_next = space.project(ap.sqrt() * g0 + c_eps * eps_g + c_n * ng, gmask, cand)
    if trace is not None:
        trace.update(c_x0=float(ap.sqrt()), c_eps=float(c_eps), c_n=float(c_n), ng=ng,
                     g_next_raw=(ap.sqrt() * g0 + c_eps * eps_g + c_n * ng).detach())
    return X_next.detach(), G_next.detach(), aux


def renoise(cand: Candidate, lvl: int, abar, space, hooks, gen) -> Tuple[Any, Any]:
    """Self-recurrence (--recur): re-noise the level-(lvl-1) state ``cand.X / cand.z`` back to
    level lvl with the forward kernel q(z_lvl | z_{lvl-1}) so the level can be repeated. Draws (nx, ng) in that order."""
    X, G, gmask = cand.X, cand.z, cand.zmask
    ratio = (abar[lvl] / abar[lvl - 1]).clamp(0.0, 1.0)
    nx = torch.randn(X.shape, device=X.device, generator=gen)
    ng = torch.randn(G.shape, device=G.device, generator=gen)
    Xd = hooks.project_x(cand, ratio.sqrt() * X + (1.0 - ratio).sqrt() * nx)
    Gd = space.project(ratio.sqrt() * G + (1.0 - ratio).sqrt() * ng, gmask, cand)
    return Xd, Gd


# ----------------------------------------------------------------------------------------------------------- #
# PEM resampling
# ----------------------------------------------------------------------------------------------------------- #
@dataclass
class PEMStep:
    w: Any                      # softmax(-ebar / T_pem) [P]
    ess: float                  # 1 / sum(w^2)
    pick: Optional[Any] = None  # multinomial picks [P] (long), None when the ESS-adaptive rule skipped the draw
    skipped: bool = False

    def picks(self) -> Optional[List[int]]:
        return None if self.pick is None else [int(i) for i in self.pick.tolist()]


def pem_weights(ebar, t_pem: float) -> Tuple[Any, float]:
    """``w = softmax(-ebar / max(t_pem, 1e-8))``, ``ess = 1 / sum(w^2)``."""
    w = torch.softmax(-ebar / max(t_pem, 1e-8), dim=0)
    ess = float(1.0 / (w ** 2).sum().clamp_min(1e-12))
    return w, ess


def pem_resample(ebar, t_pem: float, gen, ess_min: float = 0.0) -> PEMStep:
    """One PEM resampling step on the intensive composed readout
    ``ebar`` [P] (read at the Tweedie pair): weights + ESS, then -- unless ``ess_min > 0`` and ``ESS >= ess_min * P``
    (ESS-adaptive PEM: the population is still diverse enough; no generator consumption) -- one
    ``torch.multinomial(w, P, replacement=True, generator=gen)`` draw."""
    P = int(ebar.shape[0])
    w, ess = pem_weights(ebar, t_pem)
    if ess_min > 0 and ess >= ess_min * P:
        return PEMStep(w=w, ess=ess, pick=None, skipped=True)
    pick = torch.multinomial(w, P, replacement=True, generator=gen)
    return PEMStep(w=w, ess=ess, pick=pick, skipped=False)


def rank_finals(finals: Sequence[Dict[str, Any]], K_v: int) -> List[Dict[str, Any]]:
    """The default ``SamplerHooks.select``: sort ALL finals by the intensive composed readout ``ebar_total``, number
    them (``rank`` on every row), keep the first K_v."""
    finals = sorted(finals, key=lambda d: d["ebar_total"])
    for rank, f in enumerate(finals):
        f["rank"] = rank
    return finals[: int(K_v)]


# ----------------------------------------------------------------------------------------------------------- #
@dataclass
class SampleResult:
    ranked: List[Dict[str, Any]]             # the selected top K_v rows ({"design", "valid", "ebar_total", "rank", ...})
    finals: List[Dict[str, Any]]             # every final candidate row (ranked order)
    ess_log: List[Dict[str, Any]]            # {"level", "ess", "picked": [...]} | {"level", "ess", "skipped": True}
    ebar_traj: List[List[float]]             # ebar_total of every candidate at every PEM checkpoint
    lineage: List[int]                       # ancestor (initial candidate index) of every final candidate
    anytime: List[Dict[str, Any]]            # --dump-every records (one per dumped level)
    rebuilds: List[Dict[str, Any]]           # hooks.rebuild events (benchmarks with a rebuild hook); PtV: []
    nfe: int                                 # gradient (energy) calls: sum over plans of P_i * S * R
    wall_s: float                            # level loop + final readout (after the scaffold)
    n_plans: int = 1
    info: Dict[str, Any] = field(default_factory=dict)   # hooks.instance_info(inst) (PtV: N, T, scaffold_frames, k, ...)

    @property
    def lineage_counts(self) -> List[int]:
        P = len(self.lineage)
        return [self.lineage.count(i) for i in range(P)]

    def diagnostics(self) -> Dict[str, Any]:
        """The ``diagnostics`` block of the PtV design JSON."""
        return {
            "ess": self.ess_log,
            "ebar_traj": self.ebar_traj,
            "lineage_counts": self.lineage_counts,
            "n_resamples": sum(1 for e in self.ess_log if not e.get("skipped")),
            "n_resample_skipped": sum(1 for e in self.ess_log if e.get("skipped")),
            "wall_s": round(self.wall_s, 1),
        }


def _hook(hooks, name: str, default: Optional[Callable] = None) -> Optional[Callable]:
    fn = getattr(hooks, name, None)
    return fn if callable(fn) else default


class Sampler:
    """PEM over guided reverse diffusion for one instance.

    ``E``: an EnergyModel; ``bench``: the Benchmark (its ``design_space()`` / ``objective()`` / ``sampler_hooks()``
    are used unless ``space`` / ``obj`` / ``hooks`` are given); ``cfg``: SamplerConfig. Run-time knobs that are not
    dials: ``device``, ``chunk`` (candidates resident on the device at once) and ``store`` (where the population lives
    between levels; default CPU when the device is not, as ``--gpu-resident`` off), ``log_every`` (progress lines;
    ``score`` is also read on those levels, which changes nothing in the trajectory), ``abar`` (default
    ``make_abar(schedule or 'cosine', S, sigma_min, sigma_max)``).
    """

    def __init__(self, E, bench, cfg: SamplerConfig, *, hooks=None, obj=None, space=None, device: Optional[str] = None,
                 chunk: int = 8, store: Optional[str] = None, gpu_resident: bool = False, log_every: int = 10,
                 abar=None, log: Callable[[str], None] = print, prefix: str = "    ", round_digits: int = 6):
        self.E = E
        self.bench = bench
        self.cfg = cfg
        self.space = space if space is not None else bench.design_space()
        self.obj = obj if obj is not None else bench.objective()
        self.hooks = hooks if hooks is not None else bench.sampler_hooks()
        self.device = str(device) if device is not None else "cpu"
        self.chunk = max(1, int(chunk))
        self.store = store if store is not None else ("cpu" if (self.device != "cpu" and not gpu_resident) else self.device)
        self.log_every = int(log_every or 0)
        self.abar = abar if abar is not None else make_abar(cfg.schedule or "cosine", int(cfg.S), cfg.sigma_min,
                                                            cfg.sigma_max).to(self.device)
        self.log = log
        self.prefix = prefix
        self.round_digits = int(round_digits)
        # optional observer with on_init / on_step / on_resample / on_final methods. None (the default) records
        # nothing and changes no result; a tracer must not draw from the sampler's generator.
        self.tracer = None

    # -- helpers --------------------------------------------------------------------------------------------------
    def _view(self, cand: Candidate, X, z) -> Candidate:
        """The candidate with its state on the device (a shallow copy; static / zmask / ctx shared)."""
        return dataclasses.replace(cand, X=X, z=z)

    def _decode(self, cand: Candidate, z) -> Tuple[Any, bool]:
        """``hooks.decode(cand, z_np, zmask_np) -> (design, valid)``; default ``space.decode`` + ``space.check``."""
        z_np = z.detach().cpu().numpy()
        zm_np = cand.zmask.detach().cpu().numpy()
        fn = _hook(self.hooks, "decode")
        if fn is not None:
            return fn(cand, z_np, zm_np)
        design = self.space.decode(z_np, zm_np)
        return design, bool(self.space.check(design))

    def _select(self, finals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        fn = _hook(self.hooks, "select")
        if fn is not None:
            return list(fn(finals, int(self.cfg.K_v)))
        return rank_finals(finals, int(self.cfg.K_v))

    # -- the PEM loop over one population (one plan) -----------------------------------------------------------------
    def _pem(self, cands: List[Candidate], gen, plan_idx: int, n_plans: int, t0: float, out: Dict[str, list]) -> List[Dict[str, Any]]:
        cfg, E, device, store = self.cfg, self.E, self.device, self.store
        abar, space, obj, hooks = self.abar, self.space, self.obj, self.hooks
        S, P, R_rec = int(cfg.S), len(cands), cfg.R_eff
        lineage = list(range(P))
        tag = {} if n_plans == 1 else {"plan": plan_idx}
        rebuild = _hook(hooks, "rebuild")
        tracer = self.tracer
        if tracer is not None:
            tracer.on_init(self, cands, plan_idx)
        for lvl in range(S, 0, -1):
            done = S - lvl + 1
            do_resample = (P > 1 and cfg.resample_every > 0 and lvl > 1
                           and done % cfg.resample_every == 0)
            do_log = bool(self.log_every) and (done % self.log_every == 0 or lvl == 1)
            do_dump = bool(cfg.dump_every) and (done % cfg.dump_every == 0 or lvl == 1)
            need_score = do_resample or do_log or do_dump
            auxes: List[Optional[Dict[str, Any]]] = [None] * P
            for c0 in range(0, P, self.chunk):
                for p in range(c0, min(c0 + self.chunk, P)):
                    cand = cands[p]
                    Xd, Gd = cand.X.to(device), cand.z.to(device)
                    for r in range(R_rec):
                        cd = self._view(cand, Xd, Gd)
                        if r > 0:
                            # self-recurrence: re-noise the level-(lvl-1) state back to level lvl with the forward
                            # kernel q(z_lvl | z_{lvl-1}) and repeat the level. Only R > 1 consumes extra draws.
                            Xd, Gd = renoise(cd, lvl, abar, space, hooks, gen)
                            cd = self._view(cand, Xd, Gd)
                        tr = {} if tracer is not None else None
                        Xd, Gd, aux = guided_step(E, cd, lvl, abar, cfg, obj, space, hooks, gen,
                                                  score=(need_score and r == R_rec - 1), trace=tr)
                        if tracer is not None:
                            tracer.on_step(self, cd, p, lvl, r, tr, Xd, Gd, aux)
                    if rebuild is not None:
                        rb = rebuild(cand, Xd, Gd, lvl, gen)
                        if rb is not None:
                            cand, Xd, Gd = rb
                            cands[p] = cand
                            out["rebuilds"].append({"level": lvl, "candidate": p, "n": int(getattr(cand, "n", 0)), **tag})
                    cand.X, cand.z = Xd.to(store), Gd.to(store)
                    auxes[p] = aux
            # anytime dump: the decoded Tweedie design of every particle at this checkpoint, BEFORE the level's
            # resample (pre-resample population)
            if do_dump:
                gam, valid = [], []
                for p, a in enumerate(auxes):
                    g_np, ok = self._decode(cands[p], a["g0"])
                    valid.append(bool(ok))
                    gam.append(round_rows(g_np, self.round_digits))
                out["anytime"].append({
                    "level": lvl, "done": done,
                    "ebar_total": [round(float(a["ebar_total"]), 6) for a in auxes],
                    "ebar_phys": [round(float(a["e_bar"]), 6) for a in auxes],
                    "j_soft": [round(float(a["j_soft"]), 6) for a in auxes],
                    "lineage": list(lineage),
                    "gamma": gam, "valid": valid, **tag,
                })
            # PEM resample on the intensive composed readout AT THE TWEEDIE PAIR
            if do_resample:
                ebars = torch.tensor([a["ebar_total"] for a in auxes], device=device)
                step = pem_resample(ebars, cfg.t_pem, gen, cfg.ess_min)
                if step.skipped:
                    out["ess_log"].append({"level": lvl, "ess": round(step.ess, 3), "skipped": True, **tag})
                else:
                    pick = step.picks()
                    cands = [dataclasses.replace(cands[i], X=cands[i].X.clone(), z=cands[i].z.clone()) for i in pick]
                    lineage = [lineage[i] for i in pick]
                    if tracer is not None:
                        tracer.on_resample(self, lvl, pick, step)
                    out["ess_log"].append({"level": lvl, "ess": round(step.ess, 3), "picked": pick, **tag})
                out["ebar_traj"].append([round(float(v), 6) for v in ebars])
            if do_log:
                eb = [a["ebar_total"] for a in auxes]
                self.log(f"{self.prefix}lvl {lvl:4d}/{S} ebar_tot "
                         f"min={min(eb):.5f} med={sorted(eb)[len(eb)//2]:.5f} "
                         f"lam={auxes[0]['lam']:.3f} "
                         f"({time.perf_counter() - t0:.1f}s)")

        # ---- final readout ------------------------------------------------------------------------------------
        tau1 = torch.tensor(1.0 / S, dtype=torch.float32, device=device)
        final_fields = _hook(hooks, "final_fields")
        finals = []
        for p, cand in enumerate(cands):
            Xd, Gd = cand.X.to(device), cand.z.to(device)
            cd = self._view(cand, Xd, Gd)
            with torch.no_grad():
                Ev, n_act = E.energy(cd.static, Xd, 0, Gd, cd.zmask, tau1)
                extra = dict(final_fields(cd)) if final_fields is not None else {}
                j_sel = obj.cost(Xd, Gd, cd.zmask, cd)
                R = obj.penalty(Gd, cd.zmask, cd)
            e_bar = float(Ev) / float(max(int(n_act), 1))
            ebar_tot = e_bar + cfg.lam * float(j_sel) + cfg.rho * float(R)
            g_np, ok = self._decode(cd, Gd)
            row = {"particle": p, "lineage": int(lineage[p]),
                   "ebar_phys": round(e_bar, 6),
                   "ebar_total": round(ebar_tot, 6),
                   "valid": bool(ok),
                   "design": round_rows(g_np, self.round_digits), **tag}
            row.update(extra)
            finals.append(row)
        out["lineage"].extend(lineage)
        out["nfe"][0] += P * S * R_rec
        if tracer is not None:
            tracer.on_final(self, cands, finals, lineage)
        return finals

    # -- public ----------------------------------------------------------------------------------------------------
    def run(self, inst: Instance, gen) -> SampleResult:
        """plans = hooks.outer_plans(inst); sizes = hooks.population_split(inst, plans, P); per plan the scaffold
        (``hooks.init_candidates``), S levels x R with ``guided_step``, optional ``hooks.rebuild``, PEM every
        ``resample_every``; finals of ALL plans -> ``hooks.select(finals, K_v)`` (default ``rank_finals``)."""
        cfg, hooks = self.cfg, self.hooks
        plans_fn = _hook(hooks, "outer_plans")
        plans = list(plans_fn(inst)) if plans_fn is not None else [{}]
        if not plans:
            plans = [{}]
        split_fn = _hook(hooks, "population_split")
        sizes = list(split_fn(inst, plans, int(cfg.P))) if split_fn is not None else [int(cfg.P) // len(plans)] * len(plans)
        out: Dict[str, list] = {"ess_log": [], "ebar_traj": [], "anytime": [], "rebuilds": [], "lineage": [], "nfe": [0]}
        finals: List[Dict[str, Any]] = []
        info: Dict[str, Any] = {}
        t_wall = 0.0
        for i, (plan, P_i) in enumerate(zip(plans, sizes)):
            cands = list(hooks.init_candidates(inst, plan, int(P_i), gen))
            if not cands:
                continue
            for c in cands:                               # the population lives on `store` between levels
                c.X, c.z = c.X.to(self.store), c.z.to(self.store)
            info_fn = _hook(hooks, "instance_info")
            if info_fn is not None and not info:
                info = dict(info_fn(inst) or {})
            t0 = time.perf_counter()
            finals += self._pem(cands, gen, i, len(plans), t0, out)
            t_wall += time.perf_counter() - t0
        ranked = self._select(finals)
        return SampleResult(ranked=ranked, finals=sorted(finals, key=lambda d: d.get("rank", 0)), ess_log=out["ess_log"],
                            ebar_traj=out["ebar_traj"], lineage=out["lineage"], anytime=out["anytime"],
                            rebuilds=out["rebuilds"], nfe=int(out["nfe"][0]), wall_s=t_wall, n_plans=len(plans), info=info)

    def sampler_dials(self) -> Dict[str, Any]:
        """The sampler dials under their field names (what ``Submission.sampler`` carries; ``K_v`` = what was
        selected)."""
        cfg = self.cfg
        return {"S": int(cfg.S), "R": cfg.R_eff, "P": int(cfg.P), "K_v": int(cfg.K_v),
                "t_pem": cfg.t_pem, "resample_every": int(cfg.resample_every), "ess_min": float(cfg.ess_min),
                "lam": cfg.lam, "ramp": cfg.ramp, "rho": cfg.rho, "eta": cfg.eta, "dump_every": int(cfg.dump_every)}

    def submit(self, res: SampleResult, inst: Instance, *, method: str = "gem", checkpoint: Optional[str] = None,
               extra: Optional[Mapping[str, Any]] = None, sampler_extra: Optional[Mapping[str, Any]] = None,
               provenance: Optional[Mapping[str, Any]] = None) -> Submission:
        """The top-K_v ``Submission``. ``extra`` (benchmark-specific top-level keys, e.g. PtV axis / tier /
        N / T / smoke) and ``sampler_extra`` (e.g. PtV ``j_mode``) are merged in; the generic PEM fields ``n_calls``,
        ``s_per_call``, ``gpu_name``, ``anytime``, ``diagnostics`` are always written."""
        gpu_name = torch.cuda.get_device_name(0) if str(self.device).startswith("cuda") else "cpu"
        ex: Dict[str, Any] = {
            "n_calls": int(res.nfe),
            "s_per_call": round(res.wall_s / max(res.nfe, 1), 4),
            "gpu_name": gpu_name,
            "anytime": res.anytime,
            "diagnostics": res.diagnostics(),
        }
        if res.rebuilds:
            ex["rebuilds"] = res.rebuilds
        if extra:
            ex.update(extra)
        sampler = self.sampler_dials()
        sampler["K_v"] = len(res.ranked)
        if sampler_extra:
            sampler.update(sampler_extra)
        return Submission(benchmark=str(getattr(self.bench, "name", "ptv")), instance_id=str(inst.instance_id),
                          method=str(method), checkpoint=checkpoint, designs=[dict(r) for r in res.ranked],
                          sampler=sampler, provenance=dict(provenance or {}), extra=ex)


# ----------------------------------------------------------------------------------------------------------- #
def create_sampler(E, bench, cfg: Any, meta: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> Sampler:
    """``gem.create_sampler``: ``cfg`` a SamplerConfig or a mapping (gem.cli.sampler_config);
    each of ``schedule``, ``sigma_min``, ``sigma_max`` that the config leaves None is taken from the checkpoint
    ``meta`` INDEPENDENTLY of the others (the per-key rule of gem.cli.apply_ckpt_meta, so a schedule set in the
    config still gets the checkpoint's sigmas); a schedule still None then means cosine. ``kwargs`` go to ``Sampler``
    (hooks / obj / space / device / chunk / ...)."""
    if not isinstance(cfg, SamplerConfig):
        cfg = SamplerConfig.from_mapping(dict(cfg))
    if meta:
        upd: Dict[str, Any] = {}
        for k in ("schedule", "sigma_min", "sigma_max"):           # == gem.cli.SCHEDULE_KEYS
            if getattr(cfg, k) is None and meta.get(k) is not None:
                upd[k] = meta[k]
        if upd:
            cfg = dataclasses.replace(cfg, **upd)
    return Sampler(E, bench, cfg, **kwargs)
