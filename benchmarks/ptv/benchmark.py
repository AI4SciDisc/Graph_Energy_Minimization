"""Protect the Village -- the ``Benchmark`` implementation (protocol in ``gem/benchmark.py``). Env: gem.

``import benchmarks.ptv.benchmark`` is torch-free: ``graph_spec()``, ``instances()``, ``paper_config()`` and the
constant tables work in every environment. Everything that touches the energy model imports torch lazily and
runs in the ``gem`` env only:

    build_static(scene)        -> GEMv2.build_static (benchmarks/ptv/gem_v2.py)
    legacy_energy(preset)      -> a fresh GEMv2 built from a models.registry preset (GEM-DS/192 = the paper's model)
    load_legacy(ckpt_dict)     -> the checkpoint layouts written by the PtV trainers + this benchmark's BACKFILL table
    design_space() / objective()  wrap benchmarks/ptv/design_space.py and benchmarks/ptv/objective.py

The PtV model families are realised here, not in models/: importing this module registers the builders of family
"gem_v2" (``gem_v2_config`` / GEMv2, benchmarks/ptv/gem_v2.py) and family "gns"
(benchmarks.ptv.backbones.gns.surrogate_config / GNSSurrogate) with ``models.registry.register_family_builder``, so
``models.registry.build_config / build_model / build_energy_modules`` work for the PtV presets.

The training and sampling hooks live in ``benchmarks/ptv/train_hooks.py`` and ``benchmarks/ptv/sampler_hooks.py``
(used by ``benchmarks/ptv/{train,design}.py``). ``featurizer()`` is ``None``: PtV runs its own energy class (GEMv2)
behind ``gem.energy.LegacyEnergyAdapter`` instead of the generic ``FactorGraphEnergy``.

Layering: imports ``gem.*``, ``models.registry`` (torch-free) and ``benchmarks.ptv.*`` (the torch modules lazily);
never another benchmark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from gem.benchmark import Instance
from gem.graph import FactorGraphSpec, RelationSpec
from models import registry as _model_registry

from benchmarks.ptv import common as D

__all__ = [
    "PtVBenchmark", "PtVDesignSpace", "PtVObjective", "PTV_BACKFILL", "PTV_FORMATS",
    "ELEM_DIM", "FLOW_TER_DIM", "MOD_TER_DIM", "PAIR_GEOM_DIM", "GLOB_FEAT_DIM", "RHEO_DIM", "ROW_DIM", "TAU_EMB",
    "graph_spec_for", "gem_v2_config", "register_model_families",
]

# feature widths of the GEMv2 slice factor graph (the same values as the constants of benchmarks/ptv/gem_v2.py, kept
# here as literals so that this module stays torch-free)
ELEM_DIM = 14            # xloc(3) + v(3) + speed + w + tphase + mat feats(5)
FLOW_TER_DIM = 11        # 9 relative heights + 2 slopes
MOD_TER_DIM = 10         # 9 relative heights + centre height
PAIR_GEOM_DIM = 12       # relative geometry of an ordered wall pair
GLOB_FEAT_DIM = 21       # pooled stats(12) + scalars(3) + rheology(6)
RHEO_DIM = 6             # 2 * N_MATERIALS
ROW_DIM = 5              # design row (x_hat, y_hat, cos, sin, len_hat)
TAU_EMB = 32             # GEMv2Config.tau_emb default
WINDOW_H, WINDOW_STRIDE = 32, 16   # == benchmarks/ptv/io.py WINDOW_H / WINDOW_STRIDE == GEMv2Config win_h / win_stride

# the checkpoint formats this benchmark loads (``load_legacy``) and the BACKFILL applied before Config(**cfg)
PTV_FORMATS: Tuple[str, ...] = ("gem_v2",)     # + the tag-less GNS exports and the resume layouts
PTV_BACKFILL: Dict[str, Dict[str, Any]] = {
    "gns": {"backbone": "gns"},   # the GNSConfig default; older GNS exports have no `backbone` key
    "gem_v2": {},                 # GEMv2Config defaults cover the fields older exports lack (slice_knn, scene_*)
}


def graph_spec_for(axis: str, *, tau_emb: int = TAU_EMB, scene_dim: int = 0) -> FactorGraphSpec:
    """The FactorGraphSpec of GEMv2 on ``axis``. ``cond_dim`` is the width of each relation's conditioning
    vector as GEMv2.__init__ builds it: flow ``1 + FLOW_TER_DIM + tau_emb + RHEO_DIM + scene_dim``,
    unit ``1 + 5 + MOD_TER_DIM + tau_emb + RHEO_DIM + scene_dim``; for the two vector relations it is the head's input
    width (pair ``PAIR_GEOM_DIM + tau_emb``, global ``GLOB_FEAT_DIM + tau_emb + scene_dim``). Calibrations follow
    the paper's ``eq:impl-calibration``: /c_p and /c_w (coverage), /(K-1) (pairs), once (global)."""
    if axis not in D.K_MAX:
        raise ValueError("unknown PtV axis %r (choose one of %s)" % (axis, D.AXES))
    te, sd = int(tau_emb), int(scene_dim)
    rels = (
        RelationSpec("flow", "set", elem_dim=ELEM_DIM, cond_dim=1 + FLOW_TER_DIM + te + RHEO_DIM + sd,
                     pos_cols=(0, 3), calibration="coverage"),
        RelationSpec("unit", "set", elem_dim=ELEM_DIM, cond_dim=1 + 5 + MOD_TER_DIM + te + RHEO_DIM + sd,
                     pos_cols=(0, 3), calibration="coverage"),
        RelationSpec("pair", "vector", cond_dim=PAIR_GEOM_DIM + te, calibration="pairs"),
        RelationSpec("global", "vector", cond_dim=GLOB_FEAT_DIM + te + sd, calibration="once"),
    )
    name = "ptv/%s@gem_v2" % axis if sd == 0 else "ptv/%s@gem_v2+scene%d" % (axis, sd)
    return FactorGraphSpec(name=name, dim=3, row_dim=ROW_DIM, k_max=D.K_MAX[axis], relations=rels,
                           window_h=WINDOW_H, window_stride=WINDOW_STRIDE)


# ----------------------------------------------------------------------------------------------------------- #
# the PtV model families (realised by this benchmark, registered with models.registry)
# ----------------------------------------------------------------------------------------------------------- #
def gem_v2_config(preset: Any = None, **overrides: Any):
    """GEMv2Config of a models.registry preset of family "gem_v2" (default GEM-DS/192). Precedence: overrides >
    preset.extra > preset fields (encoder / hidden / vec_dim / elem_layers) > GEMv2Config defaults; unknown field
    names raise ValueError naming the valid fields. torch."""
    from benchmarks.ptv.gem_v2 import GEMv2Config
    R = _model_registry
    p = R.get_preset(preset or D.DEFAULT_MODEL)
    if R.family_of(p) != R.FAMILY_GEM_V2:
        raise ValueError("%s is not a PtV energy preset (family %s); PtV uses the gem_v2 family"
                         % (p.name, R.family_of(p)))
    kw = R.preset_fields(p)
    kw.update(overrides)
    return GEMv2Config(**R.validate_fields(GEMv2Config, kw, p))


def _gem_v2_model(cfg, preset=None, bench_opts=None):
    from benchmarks.ptv.gem_v2 import GEMv2
    return GEMv2(cfg)


def _surrogate_config(preset: Any = None, **overrides: Any):
    """GNSConfig of a models.registry SURROGATES preset (family "gns"; default GNS-128x7): preset fields (backbone =
    preset.encoder, hidden) + preset.extra + overrides, validated against GNSConfig with the preset's name in the
    error, built by benchmarks.ptv.backbones.gns.surrogate_config. torch."""
    from benchmarks.ptv.backbones.gns import GNSConfig, surrogate_config
    R = _model_registry
    p = R.get_preset(preset or "GNS-128x7")
    if R.family_of(p) != R.FAMILY_SURROGATE:
        raise ValueError("%s is not a surrogate preset (family %s)" % (p.name, R.family_of(p)))
    kw = R.preset_fields(p)
    kw.update(overrides)
    return surrogate_config(R.validate_fields(GNSConfig, kw, p))


def _surrogate_model(cfg, preset=None, bench_opts=None):
    from benchmarks.ptv.backbones.gns import GNSSurrogate
    return GNSSurrogate(cfg)


def register_model_families() -> None:
    """Register the PtV families with models.registry (idempotent; done once at import of this module)."""
    R = _model_registry
    R.register_family_builder(R.FAMILY_GEM_V2, config=gem_v2_config, model=_gem_v2_model, provider=__name__)
    R.register_family_builder(R.FAMILY_SURROGATE, config=_surrogate_config, model=_surrogate_model, provider=__name__)


register_model_families()


def _sampler_hooks():
    """benchmarks.ptv.sampler_hooks (torch; imported lazily: it imports this module). Provides ``project_z`` and
    ``instance_arrays``."""
    from benchmarks.ptv import sampler_hooks as H
    return H


# ----------------------------------------------------------------------------------------------------------- #
# DesignSpace / Objective wrappers (the gem.benchmark protocols)
# ----------------------------------------------------------------------------------------------------------- #
class PtVDesignSpace:
    """gem.benchmark.DesignSpace over benchmarks/ptv/design_space.DesignSpace (benchmark form [K,4] <-> diffusion
    form [k_max,5] in [-1,1], padded + mask). ``project`` is sampler_hooks.project_z (the DesignSpace law in
    diffusion coordinates), ``renorm_noised`` the (cos, sin) renormalisation + padded-row zeroing applied to a noised
    design. Every PtV column is noised (``noised_cols = None``)."""

    row_dim = ROW_DIM
    noised_cols = None

    def __init__(self, axis: str):
        from benchmarks.ptv.design_space import DesignSpace as _DS   # numpy only
        self.axis = axis
        self.inner = _DS(axis)
        self.k_max = int(self.inner.k_max)

    # numpy side (dataset / decode)
    def encode(self, design):
        return self.inner.encode(design)

    def decode(self, z, zmask):
        return self.inner.decode(z, zmask)

    def sample(self, rng, k: int):
        return self.inner.sample(rng, k)

    def check(self, design) -> bool:
        return bool(self.inner.check(design))

    def project_gamma(self, gamma):
        """DesignSpace.project on the benchmark form (bounds clip, yaw fold, budget rescale)."""
        return self.inner.project(gamma)

    def boundary_nodes(self, gamma):
        return self.inner.boundary_nodes(gamma)

    # torch side (sampler)
    def project(self, z, zmask, cand=None):
        return _sampler_hooks().project_z(z, zmask, self.axis)

    def renorm_noised(self, z, zmask):
        import torch
        cs = z[:, 2:4]
        cs = cs / cs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        g = torch.cat([z[:, :2], cs, z[:, 4:]], dim=-1)
        return torch.where(zmask[:, None], g, torch.zeros_like(g))

    def __repr__(self) -> str:
        return "PtVDesignSpace(axis=%r, k_max=%d, row_dim=%d)" % (self.axis, self.k_max, self.row_dim)


class PtVObjective:
    """gem.benchmark.Objective: ``cost`` = objective.j_soft (lower is better, the method minimises it),
    ``penalty`` = objective.design_penalty. The candidate supplies the per-frame activity weights ``act_w`` [H,N] and,
    on the material axis, ``mat_codes`` [N] through ``cand.ctx`` (filled by PtVSamplerHooks.init_candidates); a plain
    mapping with those keys is accepted too."""

    def __init__(self, axis: str, j_mode: Optional[str] = None, beta: float = 64.0):
        self.axis = axis
        self.j_mode = j_mode or D.J_MODE_BY_AXIS[axis]        # the "auto" rule: peak_lse on parts, tail_mean elsewhere
        self.beta = float(beta)

    @staticmethod
    def _ctx(cand) -> Mapping[str, Any]:
        ctx = getattr(cand, "ctx", None)
        if ctx is None and isinstance(cand, Mapping):
            ctx = cand
        if ctx is None or "act_w" not in ctx:
            raise KeyError("PtVObjective needs cand.ctx['act_w'] ([H,N] activity weights)")
        return ctx

    def cost(self, x0_hat, z0_hat, zmask, cand, *, mode: Optional[str] = None):
        from benchmarks.ptv.objective import j_soft
        ctx = self._ctx(cand)
        return j_soft(self.axis, x0_hat, ctx["act_w"], ctx.get("mat_codes"), mode=mode or self.j_mode, beta=self.beta)

    def penalty(self, z0_hat, zmask, cand):
        from benchmarks.ptv.objective import design_penalty
        return design_penalty(z0_hat, zmask, self.axis)

    def __repr__(self) -> str:
        return "PtVObjective(axis=%r, j_mode=%r, beta=%g)" % (self.axis, self.j_mode, self.beta)


# ----------------------------------------------------------------------------------------------------------- #
# the Benchmark
# ----------------------------------------------------------------------------------------------------------- #
class PtVBenchmark:
    """Protect the Village for one generalization axis (``parts`` / ``scale`` / ``material``; ``time`` experimental)."""

    name = "ptv"
    envs = {"learn": "gem", "sim": "ptv_sim"}
    verifier = "benchmarks.ptv.sim.verifier:PtVVerifier"       # wraps sim/rerun.py eval_submission + best_of (ptv_sim)
    visualizer = "benchmarks.ptv.visualize:PtVVisualizer"      # the visualization module is not part of this release
    AXES = D.AXES
    PAPER_AXES = D.PAPER_AXES
    TIERS = D.TIERS
    K_MAX = D.K_MAX
    default_model = D.DEFAULT_MODEL

    def __init__(self, axis: str, *, splits: Optional[Path] = None, j_mode: Optional[str] = None, beta: float = 64.0):
        if axis not in D.K_MAX:
            raise ValueError("unknown PtV axis %r (choose one of %s)" % (axis, D.AXES))
        self.axis = axis
        self.splits = Path(splits) if splits is not None else D.SPLITS_TEST
        self.j_mode = j_mode or D.J_MODE_BY_AXIS[axis]
        self.beta = float(beta)
        self._energy = None            # the last GEMv2 built or loaded (build_static needs one; params irrelevant)
        self._design_space: Optional[PtVDesignSpace] = None

    # -- identity ----------------------------------------------------------------------------------------------
    @property
    def full_name(self) -> str:
        return "ptv/%s" % self.axis

    @property
    def k_max(self) -> int:
        return D.K_MAX[self.axis]

    @property
    def tiers(self) -> Tuple[str, ...]:
        return D.TIERS[self.axis]

    @property
    def in_paper(self) -> bool:
        return self.axis in D.PAPER_AXES

    def __repr__(self) -> str:
        return "PtVBenchmark(axis=%r, k_max=%d, tiers=%s)" % (self.axis, self.k_max, list(self.tiers))

    # -- CLI (the benchmark owns --axis / --tier; gem.cli never sees them) ------------------------------------
    @classmethod
    def add_args(cls, parser: argparse.ArgumentParser, *, tier: bool = True, axis_required: bool = True) -> None:
        g = parser.add_argument_group("benchmark", "Protect the Village")
        g.add_argument("--axis", required=axis_required, choices=list(D.AXES),
                       help="generalization axis (parts | scale | material; time is experimental, not in the paper)")
        if tier:
            g.add_argument("--tier", default=None,
                           help="test tier: parts k4..k8, scale 2x..6x, material ternary|pair, time T600")

    @classmethod
    def model_choices(cls) -> List[str]:
        """The ``models.registry`` presets a PtV entry accepts for ``--model``: the ``gem_v2`` family only (GEMv2 on the
        slice factor graph, what ``legacy_energy`` enforces). Presets of any other family (e.g. the surrogates) are
        refused at argument parsing rather than deep inside models.registry. Torch-free."""
        from models.registry import MODELS, family_of, FAMILY_GEM_V2
        return sorted(n for n in MODELS if family_of(n) == FAMILY_GEM_V2)

    @classmethod
    def check_tier(cls, axis: str, tier: Optional[str]) -> str:
        if tier is None:
            raise SystemExit("--tier is required (axis %s has %s)" % (axis, ", ".join(D.TIERS[axis])))
        if tier not in D.TIERS[axis]:
            raise SystemExit("tier %r is not one of axis %s's tiers %s" % (tier, axis, list(D.TIERS[axis])))
        return tier

    # -- paper settings (configs/<axis>.yaml) -------------------------------------------------------------------
    def paper_config(self, path: Optional[str] = None) -> Dict[str, Any]:
        return D.load_config(self.axis, path)

    def stage_regimes(self, stage: int) -> Tuple[str, ...]:
        """The training regimes of ``stage`` on this axis (the STAGE_REGIMES table of benchmarks/ptv/common.py)."""
        return D.STAGE_REGIMES[(int(stage), "material" if self.axis == "material" else "default")]

    # -- factor graph -------------------------------------------------------------------------------------------
    def graph_spec(self, *, tau_emb: int = TAU_EMB, scene_dim: int = 0) -> FactorGraphSpec:
        return graph_spec_for(self.axis, tau_emb=tau_emb, scene_dim=scene_dim)

    def featurizer(self):
        return None                    # PtV uses GEMv2 behind LegacyEnergyAdapter, not FactorGraphEnergy

    # -- energy (torch) -----------------------------------------------------------------------------------------
    def legacy_energy(self, preset: Any = None):
        """A fresh GEMv2 for ``preset`` (a models.registry name or ModelPreset; default GEM-DS/192) on this axis:
        ``axis`` / ``k_max`` from the benchmark, ``checkpoint=False`` as benchmarks/ptv/train.py sets it (activation
        checkpointing trades memory for time). CPU, train mode (fresh init)."""
        from models.registry import build_model, family_of, get_preset, FAMILY_GEM_V2
        p = get_preset(preset or self.default_model)
        if family_of(p) != FAMILY_GEM_V2:
            raise ValueError("%s is not a PtV energy preset (family %s); PtV uses the gem_v2 family"
                             % (p.name, family_of(p)))
        model = build_model(p, axis=self.axis, k_max=self.k_max, checkpoint=False)
        self._energy = model
        return model

    def build_static(self, scene: Mapping[str, Any], model=None):
        """GEMv2.build_static(scene), with scene = ``{"axis", "material" np[N] int8, "rheology" dict|None,
        "k_max" (the AXIS cap, not the instance's K), "horizon", "active" np[T]}``. Uses ``model`` if given, else the
        last loaded / built energy, else a fresh GEM-DS/192 (build_static reads only cfg + the world terrain)."""
        m = model if model is not None else (self._energy or self.legacy_energy())
        scene = dict(scene)
        scene.setdefault("axis", self.axis)
        scene.setdefault("k_max", self.k_max)
        return m.build_static(scene)

    def scene_of(self, inst: Instance) -> Dict[str, Any]:
        """The build_static scene dict of a test instance, assembled as PtVSamplerHooks.prepare does: N / active /
        material from instance_arrays(spec, do_nothing_metrics)."""
        H = _sampler_hooks()
        spec = dict(inst.scene)
        dn = (inst.ref or {}).get("do_nothing_metrics")
        N, active, mat = H.instance_arrays(spec, dn)
        return {"axis": self.axis, "material": mat, "rheology": (spec.get("disaster") or {}).get("rheology"),
                "k_max": self.k_max, "horizon": int(spec["horizon"]), "active": active, "N": int(N)}

    # -- checkpoints written by the PtV trainers -----------------------------------------------------------------
    def load_legacy(self, ckpt: Any):
        """Dispatch a raw checkpoint dict (one without the ``gem.checkpoint`` envelope); returns ``(module, meta)``
        or ``None`` when it is not this benchmark's. Dispatch key = (format, cfg keys):

          gem_v2 export (``{"format": "gem_v2", "cfg", "state", "meta"}``, gem_v2.save_gem_v2) -> GEMv2
          trainer resume layout (``cfg_kwargs`` with `win_h` + `axis`, and ``model`` / ``ema``)
              -> GEMv2 with the EMA weights (EMA over raw, the rule of gem_v2.load_gem_v2)
          tag-less GNS export (``cfg`` + ``state``, backbones.gns.save_gns) / resume (``cfg`` + ``model`` / ``ema``),
          recognised by `c_hist` in cfg
              -> GNSSurrogate; BACKFILL backbone="gns" when the key is missing; tuple fields restored as load_gns does
          a `bench` field, cfg keys of another benchmark (`lattice_lo`, `feat_version`), any other format tag, or an
          unknown layout -> None

        Modules are built on CPU in eval mode; the caller moves them. A checkpoint of another PtV axis raises."""
        if not isinstance(ckpt, Mapping):
            return None
        meta_in = ckpt.get("meta") if isinstance(ckpt.get("meta"), Mapping) else {}
        cfg_any = ckpt.get("cfg") if isinstance(ckpt.get("cfg"), Mapping) else ckpt.get("cfg_kwargs")
        if ckpt.get("bench") or meta_in.get("bench") or (
                isinstance(cfg_any, Mapping) and ("lattice_lo" in cfg_any or "feat_version" in cfg_any)):
            return None                                        # another benchmark's checkpoint
        fmt = ckpt.get("format")
        if fmt == "gem_v2":
            return self._load_gem_v2(ckpt, dict(ckpt["cfg"]), ckpt["state"], "export", meta_in)
        if fmt is not None:
            return None                                        # any other format tag: not PtV's
        kw = ckpt.get("cfg_kwargs")
        if isinstance(kw, Mapping):                            # trainer resume layouts
            if "win_h" in kw and "axis" in kw:
                return self._load_gem_v2(ckpt, dict(kw), self._resume_state(ckpt), "resume", meta_in)
            return None
        cfg = ckpt.get("cfg")
        if isinstance(cfg, Mapping) and "c_hist" in cfg:
            if "state" in ckpt:
                return self._load_gns(ckpt, dict(cfg), ckpt["state"], "export")
            return self._load_gns(ckpt, dict(cfg), self._resume_state(ckpt), "resume")
        return None

    @staticmethod
    def _resume_state(ckpt: Mapping[str, Any]) -> Dict[str, Any]:
        """EMA weights over raw ones (cast to the raw dtype), the same rule as gem_v2.load_gem_v2."""
        raw = ckpt.get("model") or {}
        ema = ckpt.get("ema") or {}
        if raw:
            return {k: (ema[k].to(v.dtype) if k in ema else v) for k, v in raw.items()}
        return dict(ema)

    def _check_axis(self, cfg: Mapping[str, Any], what: str) -> None:
        ax = cfg.get("axis")
        if ax is not None and str(ax).lower() != self.axis:
            raise ValueError("%s checkpoint is for axis %r, this benchmark is %r (use PtVBenchmark(%r))"
                             % (what, ax, self.axis, ax))

    def _meta(self, kind: str, ckpt: Mapping[str, Any], layout: str, cfg: Mapping[str, Any],
              backfill: Mapping[str, Any], meta_in: Mapping[str, Any], weights: str) -> Dict[str, Any]:
        from gem.checkpoint import json_safe
        return {"kind": kind, "format": ckpt.get("format"), "layout": layout, "weights": weights,
                "backfill": dict(backfill), "axis": cfg.get("axis", self.axis), "step": json_safe(ckpt.get("step")),
                "meta": json_safe(meta_in), "benchmark": self.full_name,
                "loader": "benchmarks.ptv.benchmark.PtVBenchmark.load_legacy"}

    def _load_gem_v2(self, ckpt, cfg, state, layout, meta_in):
        from benchmarks.ptv.gem_v2 import GEMv2, GEMv2Config
        self._check_axis(cfg, "gem_v2")
        backfill = {k: v for k, v in PTV_BACKFILL["gem_v2"].items() if k not in cfg}
        cfg.update(backfill)
        m = GEMv2(GEMv2Config(**cfg))
        m.load_state_dict(state)
        m.eval()
        self._energy = m
        weights = "state" if layout == "export" else ("ema" if ckpt.get("ema") else "model")
        return m, self._meta("gem_v2", ckpt, layout, cfg, backfill, meta_in, weights)

    def _load_gns(self, ckpt, cfg, state, layout):
        from benchmarks.ptv.backbones.gns import GNSConfig, GNSSurrogate
        self._check_axis(cfg, "GNS")
        backfill = {k: v for k, v in PTV_BACKFILL["gns"].items() if k not in cfg}
        cfg.update(backfill)
        cfg["disp_std"] = tuple(cfg.get("disp_std", ()))                        # lists -> tuples, as load_gns does
        cfg["disp_mean"] = tuple(tuple(v) for v in cfg.get("disp_mean", ()))
        cfg["acc_mean"] = tuple(cfg.get("acc_mean", (0.0, 0.0, 0.0)))
        m = GNSSurrogate(GNSConfig(**cfg))
        m.load_state_dict(state)
        m.eval()
        weights = "state" if layout == "export" else ("ema" if ckpt.get("ema") else "model")
        return m, self._meta("gns", ckpt, layout, cfg, backfill, ckpt.get("extra") or {}, weights)

    # -- design space / objective -------------------------------------------------------------------------------
    def design_space(self) -> PtVDesignSpace:
        if self._design_space is None:
            self._design_space = PtVDesignSpace(self.axis)
        return self._design_space

    def objective(self, j_mode: Optional[str] = None, beta: Optional[float] = None) -> PtVObjective:
        return PtVObjective(self.axis, j_mode or self.j_mode, self.beta if beta is None else beta)

    # -- test instances (shipped splits) ---------------------------------------------------------------------------
    def spec_paths(self, tier: str) -> List[Path]:
        tier = self.check_tier(self.axis, tier)
        d = self.splits / self.axis / tier
        if not d.is_dir():
            raise FileNotFoundError("no shipped specs at %s" % d)
        return sorted(d.glob("*.json"))          # sorted scene_id order, the order of the paper's tables

    def paper_instances(self, tier: str) -> List[Dict[str, Any]]:
        """``splits/paper_instances.json`` rows of (axis, tier): ``[{"scene_id", "in_paper"}, ...]`` in table order."""
        pi = D.read_paper_instances()
        return list(pi["axes"].get(self.axis, {}).get(tier, []))

    def instances(self, tier: str, limit: Optional[int] = None, *, ids: Optional[Sequence[str]] = None,
                  paper_only: bool = False) -> List[Instance]:
        """Test instances of ``tier`` in sorted scene_id order (the order the paper uses).
        ``ids`` filters by substring (design.py --instances), ``paper_only`` keeps the
        paper_instances.json rows, ``limit`` truncates (--limit)."""
        paper = {r["scene_id"]: (i, bool(r["in_paper"])) for i, r in enumerate(self.paper_instances(tier))}
        out: List[Instance] = []
        for p in self.spec_paths(tier):
            iid = p.stem
            if ids and not any(k in iid for k in ids):
                continue
            if paper_only and iid not in paper:
                continue
            payload = json.loads(p.read_text())
            rank, in_paper = paper.get(iid, (None, False))
            meta = {"axis": self.axis, "tier": tier, "scene_id": iid, "spec_file": str(p),
                    "paper_rank": rank, "in_paper": in_paper}
            out.append(Instance(instance_id=iid, tier=tier, scene=payload["spec"],
                                ref=dict(payload.get("references") or {}), meta=meta))
        if limit:
            out = out[: int(limit)]
        return out
