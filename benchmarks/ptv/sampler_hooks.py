"""Protect the Village sampler hooks (``gem.benchmark.SamplerHooks``). Env: gem.

The benchmark-specific parts of the design loop that ``gem.sample.Sampler`` calls back into:

    instance_arrays / _per_frame      scene conditioning from the spec
    project_z                         the DesignSpace law in diffusion coordinates = gem.sample.project_rows on
                                      LEN_RANGE[axis] / BUDGET
    load_scene_table                  the frozen scene-conditioning table: whitening with the
                                      CHECKPOINT's statistics, --scene-const, --scene-clip
    PtVSamplerHooks                   init_candidates = the per-instance scaffold (window-aligned Tw,
                                      static, act_w, mat_codes, gmask, then P x randn X, P x project_z(randn rows));
                                      project_x = the unit-box clamp; decode = ds.project(ds.decode(.))
                                      + ds.check; final_fields = j_tail / j_peak / r_design;
                                      select = rank by intensive Ebar_total (the default);
                                      outer_plans [{}]; rebuild None
    ptv_submission                    Sampler.submit + the PtV top-level keys of the design JSON

Layering: imports gem.*, benchmarks.ptv.* (the PtV tables LEN_RANGE / BUDGET / ROLE_CODE lazily, from
benchmarks/ptv/{design_space,objective}.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from gem.benchmark import Candidate, Instance
from gem.sample import SampleResult, Sampler, project_rows, rank_finals
from gem.verify import Submission

from benchmarks.ptv.benchmark import PtVDesignSpace, PtVObjective

__all__ = [
    "MAT_ROLES", "PARTS_N_FALLBACK", "instance_arrays", "project_z", "load_scene_table",
    "PtVScaffold", "PtVSamplerHooks", "ptv_submission", "PTV_EXTRA_KEYS",
]

# birth order of the material-axis roles in the simulated scene (== axes/material.py ROLES)
MAT_ROLES = ("water", "rock", "snow")
PARTS_N_FALLBACK = 4998       # parts-axis particle count used when the spec carries no do-nothing metrics


# ----------------------------------------------------------------------------------------------------------- #
# instance conditioning from the spec (no simulator in this env)
# ----------------------------------------------------------------------------------------------------------- #
def _per_frame(disaster: Dict, T: int) -> np.ndarray:
    pf = np.zeros(T, dtype=np.int64)
    pf[int(disaster["emit_lo"]): int(disaster["emit_hi"]) + 1] = \
        int(disaster["rate"])
    return pf


def instance_arrays(spec: Dict, dn: Optional[Dict]
                    ) -> Tuple[int, np.ndarray, np.ndarray]:
    """(N, active [T] int64, material [N] int8) for one test spec."""
    from benchmarks.ptv.objective import ROLE_CODE          # numpy-only table (the module imports torch; gem env)
    axis, T = spec["axis"], int(spec["horizon"])
    dis = spec["disaster"]
    if axis == "parts":
        N = int((dn or {}).get("n_seed") or (dn or {}).get("emitted_total")
                or PARTS_N_FALLBACK)
        if not dn:
            print(f"[design] WARN parts N fallback {N} (no do-nothing "
                  f"metrics in spec)", flush=True)
        return N, np.full(T, N, np.int64), np.zeros(N, np.int8)
    if axis in ("time", "scale"):
        pf = _per_frame(dis, T)
        active = np.cumsum(pf)
        N = int(pf.sum())
        if axis == "scale" and T >= int(dis["emit_hi"]) + 1:
            n_exact = 5040 * int(dis["tier"])
            assert N == n_exact, (N, n_exact)
        return N, active, np.zeros(N, np.int8)
    assert axis == "material", axis
    counts = (dn or {}).get("counts")
    assert counts, "material axis needs do_nothing_metrics.counts in the spec"
    mats = []
    for role in MAT_ROLES:                       # birth order
        if role in counts:
            mats.append(np.full(int(counts[role]), ROLE_CODE[role], np.int8))
    mat = np.concatenate(mats)
    N = int(mat.shape[0])
    return N, np.full(T, N, np.int64), mat


# ----------------------------------------------------------------------------------------------------------- #
# z-space projection (DesignSpace law in diffusion coordinates; the ops are gem.sample.project_rows)
# ----------------------------------------------------------------------------------------------------------- #
def project_z(g, gmask, axis: str):
    """Bounds clip + unit-circle renorm + budget rescale + padded-row zero on the [K,5] diffusion rows: exactly
    ``DesignSpace.project`` (project_bounds -> project_budget) expressed in diffusion coordinates, avoiding the
    decode/encode round trip whose yaw-fold would flip (cos, sin) signs mid-trajectory. The ops live in
    ``gem.sample.project_rows``; this binds the PtV tables ``LEN_RANGE[axis]`` and ``BUDGET``."""
    from benchmarks.ptv.design_space import BUDGET, LEN_RANGE   # numpy-only tables
    lo, hi = LEN_RANGE[axis]
    return project_rows(g, gmask, lo, hi, BUDGET)


# ----------------------------------------------------------------------------------------------------------- #
# frozen scene conditioning
# ----------------------------------------------------------------------------------------------------------- #
def load_scene_table(cfg: Any, path: str, *, scene_const: bool = False, scene_clip: str = "") -> Dict[str, Any]:
    """The per-instance scene-vector table of a checkpoint trained with ``scene_dim > 0``: an npz with ``emb`` /
    ``sid`` (``train_mask`` too for 'auto'), whitened with the CHECKPOINT's statistics (``cfg.scene_stats``, not the
    table's, so a regenerated table cannot silently change the transform); ``scene_const`` feeds the whitened
    training mean (zeros) to every instance; ``scene_clip`` (a float, or ``'auto'`` = the largest whitened norm among
    the table's training rows) rescales longer whitened vectors to that norm. Returns ``{"tab": {sid: vec}, "dim",
    "n", "note", "clip": None | float, "encoder"}``. Raises ValueError when the checkpoint has no scene_stats."""
    st = getattr(cfg, "scene_stats", None)
    if st is None:
        raise ValueError("checkpoint has scene_dim > 0 but no scene_stats; test scenes could not be whitened identically")
    mu = np.asarray(st[0], dtype=np.float32)
    sd = np.asarray(st[1], dtype=np.float32)
    z = np.load(path, allow_pickle=False)
    emb = (z["emb"].astype(np.float32) - mu) / sd
    scene_note = ""
    clip_value = None
    if scene_const:
        emb = np.zeros_like(emb)
        scene_note = ", CONST: whitened mean (zeros) for every instance"
    elif scene_clip:
        nrm = np.linalg.norm(emb, axis=1)
        if scene_clip == "auto":
            tm = z["train_mask"].astype(bool)
            clip = float(nrm[tm].max())
        else:
            clip = float(scene_clip)
        over = nrm > clip
        fac = np.where(over, clip / np.maximum(nrm, 1e-12), 1.0)
        emb = emb * fac[:, None].astype(np.float32)
        clip_value = clip
        scene_note = (f", clipped to norm {clip:.2f}: {int(over.sum())} "
                      f"of {len(nrm)} rows exceeded it (max {nrm.max():.1f})")
    tab = {str(s): emb[i] for i, s in enumerate(z["sid"])}
    return {"tab": tab, "dim": int(emb.shape[1]), "n": len(tab), "note": scene_note, "clip": clip_value,
            "encoder": getattr(cfg, "scene_encoder", "") or "?"}


# ----------------------------------------------------------------------------------------------------------- #
# the hooks
# ----------------------------------------------------------------------------------------------------------- #
@dataclass
class PtVScaffold:
    """Everything ``PtVSamplerHooks.prepare`` derives from the spec before the population is drawn."""
    N: int
    T: int
    T_req: int
    Tw: int
    k: int
    active: np.ndarray
    mat: np.ndarray
    scene: Dict[str, Any]
    static: Any
    act_w: Any
    mat_codes: Any
    gmask: Any


class PtVSamplerHooks:
    """gem.benchmark.SamplerHooks for Protect the Village (module docstring).

    ``model``: the energy (GEMv2 or its LegacyEnergyAdapter; ``build_static`` and ``cfg.win_h / win_stride / k_max``
    are read), ``space``: PtVDesignSpace, ``obj``: PtVObjective; ``k`` overrides the tier's k_max (--k), ``scaffold_frames``
    truncates the scaffold (smoke), ``scene_tab`` is ``load_scene_table(...)["tab"]`` for scene-conditioned checkpoints.
    ``Candidate.ctx`` carries ``act_w`` [Tw,N] and ``mat_codes`` (what PtVObjective reads), ``x0`` is None (PtV has no
    clean prefix; all frames are noised)."""

    def __init__(self, axis: str, model: Any = None, space: Optional[PtVDesignSpace] = None,
                 obj: Optional[PtVObjective] = None, device: str = "cpu", *, k: int = 0, scaffold_frames: int = 0,
                 scene_tab: Optional[Mapping[str, np.ndarray]] = None, log=print):
        self.axis = axis
        self.model = model
        self.space = space if space is not None else PtVDesignSpace(axis)
        self.obj = obj if obj is not None else PtVObjective(axis)
        self.device = str(device)
        self.k = int(k or 0)
        self.scaffold_frames = int(scaffold_frames or 0)
        self.scene_tab = scene_tab
        self.log = log
        self._scaffolds: Dict[str, PtVScaffold] = {}

    # -- the scaffold (cached per instance) ----------------------------------------------------------------------
    def prepare(self, inst: Instance) -> PtVScaffold:
        iid = str(inst.instance_id)
        sc = self._scaffolds.get(iid)
        if sc is not None:
            return sc
        import torch
        model, ds, device, axis = self.model, self.space, self.device, self.axis
        spec = inst.scene
        dn = (inst.ref or {}).get("do_nothing_metrics")
        T = int(spec["horizon"])
        N, active, mat = instance_arrays(dict(spec), dn)
        # window-aligned scaffold: frames past the last (H, stride) window carry no flow patch and no module
        # window, i.e. no energy gradient at all -- instantiating them would feed pure noise to J_soft, to the
        # ranking and to E_glob's pooled statistics.
        H, ws = int(model.cfg.win_h), int(model.cfg.win_stride)
        T_req = min(int(self.scaffold_frames or T), T)
        assert T_req >= H, f"scaffold needs >= one window (H={H}), got {T_req}"
        Tw = ((T_req - H) // ws) * ws + H
        if Tw != T_req:
            self.log(f"[design] scaffold {T_req} -> {Tw} frames "
                     f"(window-aligned; {T_req - Tw} uncovered tail frames dropped)")
        k = int(self.k or spec["k_max"])
        assert 1 <= k <= min(ds.k_max, model.cfg.k_max), (k, ds.k_max, model.cfg.k_max)
        # scene k_max is the AXIS design-space cap, exactly as the trainer builds it (PtVPipeline.get: "k_max":
        # self.ds.k_max) -- the denominator of E_glob's K/k_max conditioning feature.
        scene: Dict[str, Any] = {"axis": axis, "material": mat,
                                 "rheology": spec["disaster"].get("rheology"),
                                 "k_max": ds.k_max, "horizon": T, "active": active}
        if self.scene_tab is not None:
            v = self.scene_tab.get(iid)
            if v is None:
                raise KeyError(
                    f"no scene embedding for held-out instance {iid}; the "
                    f"table must cover the reference rollouts of this tier")
            scene["scene_vec"] = v
        static = model.build_static(scene).to(device)
        act_w = (torch.arange(N)[None, :]
                 < torch.from_numpy(active[:Tw])[:, None]).float().to(device)
        mat_codes = (torch.from_numpy(mat.astype(np.int64)).to(device)
                     if axis == "material" else None)
        gmask = torch.ones(k, dtype=torch.bool, device=device)
        sc = PtVScaffold(N=int(N), T=T, T_req=int(T_req), Tw=int(Tw), k=k, active=active, mat=mat, scene=scene,
                         static=static, act_w=act_w, mat_codes=mat_codes, gmask=gmask)
        self._scaffolds[iid] = sc
        return sc

    def instance_info(self, inst: Instance) -> Dict[str, Any]:
        """The instance-level keys of the design JSON."""
        sc = self.prepare(inst)
        spec = inst.scene
        return {"axis": self.axis, "tier": (spec.get("extra") or {}).get("tier"),
                "seed": int(spec["seed"]), "k": sc.k, "k_max": self.space.k_max, "N": sc.N, "T": sc.T,
                "scaffold_frames": sc.Tw, "scaffold_frames_requested": sc.T_req,
                "smoke": bool(sc.T_req < sc.T)}

    # -- SamplerHooks ---------------------------------------------------------------------------------------------
    def outer_plans(self, inst: Instance) -> Sequence[Mapping]:
        return [{}]

    def population_split(self, inst: Instance, plans: Sequence[Mapping], P: int) -> List[int]:
        return [int(P) // len(plans)] * len(plans)

    def init_candidates(self, inst: Instance, plan: Mapping, P: int, gen) -> List[Candidate]:
        """The initial population: P x ``randn((Tw, N, 3))`` FIRST, then P x ``project_z(randn((k, 5)))`` -- the
        generator draw order is part of the seed contract (changing it changes every seeded result)."""
        import torch
        sc = self.prepare(inst)
        device = self.device
        Xs = [torch.randn((sc.Tw, sc.N, 3), generator=gen, device=device) for _ in range(int(P))]
        Gs = [project_z(torch.randn((sc.k, 5), generator=gen, device=device), sc.gmask, self.axis)
              for _ in range(int(P))]
        ctx = {"act_w": sc.act_w, "mat_codes": sc.mat_codes, "Tw": sc.Tw, "k": sc.k}
        return [Candidate(static=sc.static, x0=None, X=Xs[p], z=Gs[p], zmask=sc.gmask, n=sc.N, ctx=ctx)
                for p in range(int(P))]

    def rebuild(self, cand: Candidate, X, z, lvl: int, gen):
        return None

    def project_x(self, cand: Candidate, X):
        return X.clamp(0.0, 1.0)                        # the unit-box clamp

    def decode(self, cand: Candidate, z_np: np.ndarray, zmask_np: np.ndarray) -> Tuple[Any, bool]:
        """``ds.project(ds.decode(z, mask))`` and ``ds.check`` on the benchmark form."""
        g_np = self.space.project_gamma(self.space.decode(z_np, zmask_np))
        return g_np, bool(self.space.check(g_np))

    def final_fields(self, cand: Candidate) -> Dict[str, Any]:
        """The PtV readouts next to the generic row: both J aggregations and the design penalty.
        Called by the Sampler under ``torch.no_grad`` with the candidate's state on the device."""
        j_tail = self.obj.cost(cand.X, cand.z, cand.zmask, cand, mode="tail_mean")
        j_peak = self.obj.cost(cand.X, cand.z, cand.zmask, cand, mode="peak_lse")
        R = self.obj.penalty(cand.z, cand.zmask, cand)
        return {"j_tail": round(float(j_tail), 6), "j_peak": round(float(j_peak), 6), "r_design": round(float(R), 6)}

    def select(self, finals: Sequence[Dict[str, Any]], K_v: int) -> List[Dict[str, Any]]:
        return rank_finals(finals, K_v)

    def __repr__(self) -> str:
        return "PtVSamplerHooks(axis=%r, device=%r, k=%d, scaffold_frames=%d, scene_tab=%s)" % (
            self.axis, self.device, self.k, self.scaffold_frames, "yes" if self.scene_tab is not None else "no")


# ----------------------------------------------------------------------------------------------------------- #
# Submission with the PtV top-level keys
# ----------------------------------------------------------------------------------------------------------- #
PTV_EXTRA_KEYS: Tuple[str, ...] = (
    "axis", "tier", "seed", "k", "k_max", "N", "T", "scaffold_frames", "scaffold_frames_requested", "smoke",
    "scene_const", "scene_clip",
)


def ptv_submission(sampler: Sampler, res: SampleResult, inst: Instance, *, checkpoint: Optional[str],
                   scene_const: bool = False, scene_clip: Optional[float] = None, spec_file: Optional[str] = None,
                   provenance: Optional[Mapping[str, Any]] = None, method: str = "gem") -> Submission:
    """``sampler.submit`` plus the PtV keys: the instance block from ``hooks.instance_info`` (axis, tier, seed = the
    SPEC's seed, k, k_max, N, T, scaffold_frames*, smoke), ``scene_const`` / ``scene_clip``, ``j_mode`` in the sampler
    dials, and ``spec_file`` when given. ``gem.verify.to_ptv_design_json`` of the result is the PtV design JSON
    that design.py writes and the rerun module reads."""
    info = dict(res.info)
    if not info:
        info = sampler.hooks.instance_info(inst)
    extra: Dict[str, Any] = {k: info[k] for k in PTV_EXTRA_KEYS if k in info}
    extra["scene_const"] = bool(scene_const)
    extra["scene_clip"] = scene_clip
    if spec_file is not None:
        extra["spec_file"] = str(spec_file)
    return sampler.submit(res, inst, method=method, checkpoint=checkpoint, extra=extra,
                          sampler_extra={"j_mode": sampler.obj.j_mode}, provenance=provenance)
