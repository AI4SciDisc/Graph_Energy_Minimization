"""The energy interface: ``EnergyModel`` protocol, ``intensive`` readout, ``LegacyEnergyAdapter``,
``FactorGraphEnergy`` (the generic implementation) and ``create_energy``.

``import gem.energy`` is torch-free: the adapter only
forwards calls to the wrapped module, and ``FactorGraphEnergy`` -- an ``nn.Module`` -- is materialised on first
access (PEP 562 ``__getattr__``; ``from gem.energy import FactorGraphEnergy`` works as usual) from the torch-free
method body ``_FactorGraphEnergyBody`` below, which fetches torch through ``_T()``.
"""
from __future__ import annotations

import inspect
import itertools
from functools import partial
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, Tuple, runtime_checkable, Protocol

from gem.checkpoint import Checkpoint
from gem.graph import CODE_KEY, RELATIONS, FactorGraphSpec, GraphConfig, Relation, code_keys
# gem.primitives imports torch at module level, so it is imported inside the methods that use it (torch-free import)

if TYPE_CHECKING:
    from torch import Tensor, nn

__all__ = ["EnergyModel", "intensive", "LegacyEnergyAdapter", "FactorGraphEnergy", "create_energy", "graph_config_from"]


@runtime_checkable
class EnergyModel(Protocol):          # satisfied by FactorGraphEnergy, LegacyEnergyAdapter and PtV's GEMv2
    cfg: Any

    def energy(self, static, X, t0: int, z, zmask, tau) -> Tuple["Tensor", int]: ...                       # extensive E, n_active
    def energy_subsampled(self, static, X, t0, z, zmask, tau, particle_idx) -> Tuple["Tensor", int]: ...
    def energy_terms(self, static, X, t0, z, zmask, tau, particle_idx=None,
                     relations: Optional[Sequence[Relation]] = None) -> Dict[str, Tuple["Tensor", int]]: ...
        # relations = None: every relation; otherwise only the named ones (paper names or code keys) are returned
# build_static is deliberately NOT here: it is Benchmark.build_static.


def intensive(E, n_active, denom: str = "n_active"):
    """Intensive readout E / max(n_active, 1), used for the NCE logits and for ranking candidates.
    ``E`` may be a tensor (gradient kept) or a float.
    ``denom="none"`` returns E unchanged (an extensive readout)."""
    if denom == "n_active":
        return E / max(float(n_active), 1.0)
    if denom in ("none", "extensive"):
        return E
    raise ValueError("unknown intensive denominator %r (n_active | none)" % (denom,))


class LegacyEnergyAdapter:            # plain object, NOT an nn.Module: no "inner." prefix can leak into a state_dict
    """Wraps a benchmark-specific energy module (e.g. Protect the Village's GEMv2) behind ``EnergyModel``.

    ``energy`` / ``energy_subsampled`` are forwarded verbatim (numerics untouched). ``energy_terms(relations=...)``
    passes ``slices=CODE_KEY[...]`` when the wrapped module accepts that keyword, otherwise it
    computes every term and selects (GEMv2). Keys of the returned dict are the module's own code keys
    (``flow / mod / pair / glob``, plus any extra the module defines), never renamed. Optimizer / EMA / save_*
    operate on ``.module``, so checkpoint keys are unchanged; every other attribute (``build_static``, ``parameters``, ...) is delegated.
    """

    def __init__(self, inner: "nn.Module", spec: Optional[FactorGraphSpec] = None):
        for name in ("energy", "energy_subsampled", "energy_terms"):
            if not callable(getattr(inner, name, None)):
                raise TypeError("%s has no %s(); it is not an energy module this adapter can wrap" % (type(inner).__name__, name))
        self.module = inner                                       # = inner; optimizer / EMA / save_* operate on it
        self.spec = spec
        try:
            self._accepts_slices = "slices" in inspect.signature(inner.energy_terms).parameters
        except (TypeError, ValueError):
            self._accepts_slices = False

    # -- EnergyModel --------------------------------------------------------------------------------------------
    @property
    def cfg(self) -> Any:
        return self.module.cfg

    def energy(self, static, X, t0: int, z, zmask, tau) -> Tuple["Tensor", int]:
        return self.module.energy(static, X, t0, z, zmask, tau)

    def energy_subsampled(self, static, X, t0, z, zmask, tau, particle_idx) -> Tuple["Tensor", int]:
        return self.module.energy_subsampled(static, X, t0, z, zmask, tau, particle_idx)

    def energy_terms(self, static, X, t0, z, zmask, tau, particle_idx=None,
                     relations: Optional[Sequence[Relation]] = None) -> Dict[str, Tuple["Tensor", int]]:
        if relations is None:
            return self.module.energy_terms(static, X, t0, z, zmask, tau, particle_idx)
        codes = code_keys(relations)
        if self._accepts_slices:
            return self.module.energy_terms(static, X, t0, z, zmask, tau, particle_idx, slices=codes)
        terms = self.module.energy_terms(static, X, t0, z, zmask, tau, particle_idx)
        return {c: terms[c] for c in codes}

    def intensive(self, E, n_active, denom: str = "n_active"):
        return intensive(E, n_active, denom)

    # -- delegation ---------------------------------------------------------------------------------------------
    def to(self, *args, **kwargs) -> "LegacyEnergyAdapter":
        self.module.to(*args, **kwargs)
        return self

    def eval(self) -> "LegacyEnergyAdapter":
        self.module.eval()
        return self

    def train(self, mode: bool = True) -> "LegacyEnergyAdapter":
        self.module.train(mode)
        return self

    def parameters(self, *args, **kwargs):
        return self.module.parameters(*args, **kwargs)

    def named_parameters(self, *args, **kwargs):
        return self.module.named_parameters(*args, **kwargs)

    def state_dict(self, *args, **kwargs):
        return self.module.state_dict(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        return self.module.load_state_dict(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:            # only reached when normal lookup fails
        if name in ("module", "spec", "_accepts_slices") or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.module, name)

    def __repr__(self) -> str:
        return "LegacyEnergyAdapter(%s, spec=%s)" % (type(self.module).__name__,
                                                     self.spec.name if self.spec is not None else None)


# ----------------------------------------------------------------------- #
# FactorGraphEnergy: the generic bipartite slice factor graph over z = (X, rows)
# ----------------------------------------------------------------------- #
_TORCH: Any = None


def _T() -> Any:
    """torch, imported on first use (``import gem.energy`` stays torch-free, see the module docstring)."""
    global _TORCH
    if _TORCH is None:
        import torch
        import torch.utils.checkpoint  # noqa: F401  (loads the submodule so torch.utils.checkpoint.checkpoint resolves)
        _TORCH = torch
    return _TORCH


def _embed_width(enc: Any) -> int:
    """Width of ``enc.embed`` outputs: ``enc.hidden`` (models.heads encoders) or the last Linear of ``enc.elem``
    (models.encoders DeepSetsSliceEncoder / GraphSliceEncoder expose no attribute)."""
    h = getattr(enc, "hidden", None)
    if isinstance(h, int) and h > 0:
        return h
    elem = getattr(enc, "elem", None)
    if elem is not None and hasattr(elem, "modules"):
        for m in reversed(list(elem.modules())):
            of = getattr(m, "out_features", None)
            if isinstance(of, int) and of > 0:
                return of
    raise TypeError("set encoder %s exposes neither .hidden nor an .elem stack of Linear layers"
                    % type(enc).__name__)


# the only calibration law FactorGraphEnergy realises per relation (RelationSpec.calibration must declare it)
_CALIBRATION_OF: Dict[str, str] = {"flow": "coverage", "unit": "coverage", "pair": "pairs", "global": "once"}


def _shape_check(t: Any, shape: Tuple[Optional[int], ...], what: str) -> Any:
    got = tuple(int(s) for s in t.shape) if hasattr(t, "shape") else None
    ok = got is not None and len(got) == len(shape) and all(e is None or e == g for e, g in zip(shape, got))
    if not ok:
        raise ValueError("%s: expected shape %s, got %s" % (what, tuple("*" if e is None else e for e in shape), got))
    return t


class _FactorGraphEnergyBody:
    """Bipartite slice factor-graph energy over z = (X, rows), declared by a ``FactorGraphSpec`` and featurised by a
    benchmark ``Featurizer`` (gem/benchmark.py). ``FactorGraphEnergy`` = this body + ``torch.nn.Module``.

    The method owns the same parts as Protect the Village's GEMv2: the PoU lattice stencil with exact overlap coverage
    (``_flow_scan``, ``_flow_energy``), the 2-slot temporal windows, occupancy compaction and
    activation checkpointing, the unit window loop with the temporal coverage law c_m (``_unit_call``,
    ``_unit_energy``), the pair symmetrisation / (K-1), the global pooling, the
    norm form E_f = ||v_f||^2 with the mass gate, and the summation order flow, unit, pair, global (RELATIONS).
    The benchmark owns every feature: what a particle carries (velocities, material, ...), the design rows'
    meaning (unit frames, membership windows, pair geometry), the terrain / scene conditioning.

    Featurizer contract (signatures in gem/benchmark.py; tensor conventions fixed here, D = spec.dim, F = base width):
      lattice(static)                           -> (cell_coverage [n_cells] f32, stride: float, (jmin, n_slots)); the
                                                   lattice is the same in every dimension, n_cells = n_slots ** D, flat
                                                   cell id row-major (gem.primitives.lattice_geometry / lattice_coverage)
      element_features(static, X_win, t0)       -> base [Tw, N, F]  per (frame, particle) benchmark features
      active_mask(static, X_win, t0)            -> [Tw, N] {0,1}    OPTIONAL (default: all active); spawning schedules
      flow_cond(static, cell_ids [nI], t0)      -> [nI, c_flow]     per flow-instance conditioning
      unit_frames(static, rows [K,row_dim], mask [K] all True) -> frames (opaque, differentiable in rows). Note: the
                                                   method indexes z[zmask] FIRST and hands over the ACTIVE rows only, so
                                                   padded rows are never read (pad-inertness holds by construction)
      unit_membership(static, X_win, frames, k) -> [Tw, N', 1 + D]: col 0 = membership weight w in [0,1] (C^2 in X and
                                                   in rows, exactly 0 outside the unit's support), cols 1: = the unit's
                                                   local coordinates; called on subsets of particles (N' <= N)
      unit_cond(static, frames, k, t0)          -> [c_unit]
      pair_features(static, frames, a, b)       -> [P, c_pair]      the method symmetrises (a,b) and (b,a)
      global_features(static, rows, mask)       -> [c_global]       must accept K = 0
    Element layout of a set factor: [local coordinates (D) | base (F) | w | tph]  (elem_dim = D + F + 2, pos_cols
    (0, D)); conditioning: [log1p(mass) | featurizer cond | tau_e]; pair input: [pair features | tau_e]; global
    input: [mean_x (D), std_x (D), fill (1) | global features | tau_e]  (gem.primitives.relation_io_dims).

    State-dict keys: the relation modules are registered as DIRECT children under MODULE_ATTR names
    (flow_enc / mod_enc / pair_head / glob_head), the same prefixes as GEMv2. ``cfg`` is the GraphConfig
    (``unit_plateau`` is consumed by the benchmark's window profile, gem.primitives.window_1d); ``tau_emb`` is a
    model width (preset), read from ``relation_models.tau_emb`` when not given.
    """

    def __init__(self, spec: FactorGraphSpec, featurizer: Any, relation_models: Any, cfg: GraphConfig, *,
                 tau_emb: Optional[int] = None):
        super().__init__()
        if featurizer is None:
            raise NotImplementedError("FactorGraphEnergy needs a Featurizer: the benchmark returned None "
                                      "from featurizer(), i.e. it has no generic featurisation -- run its own "
                                      "energy class through LegacyEnergyAdapter instead")
        if not isinstance(spec, FactorGraphSpec):
            raise TypeError("spec must be a gem.graph.FactorGraphSpec, got %s" % type(spec).__name__)
        if not isinstance(cfg, GraphConfig):
            raise TypeError("cfg must be a gem.graph.GraphConfig, got %s" % type(cfg).__name__)
        if relation_models is None:
            raise ValueError("FactorGraphEnergy needs the relation modules (an nn.ModuleDict keyed by "
                             "flow_enc / mod_enc / pair_head / glob_head; models.registry.build_fg_modules builds them)")
        if cfg.win_h != 2 * cfg.win_stride:
            raise ValueError("win_h must be 2*win_stride (2-slot windows), got %d / %d" % (cfg.win_h, cfg.win_stride))
        if (spec.window_h, spec.window_stride) != (cfg.win_h, cfg.win_stride):
            raise ValueError("spec %r declares windows (%d, %d) but cfg has (%d, %d)"
                             % (spec.name, spec.window_h, spec.window_stride, cfg.win_h, cfg.win_stride))
        if not (0.0 < cfg.unit_plateau < 1.0):
            raise ValueError("unit_plateau must be in (0,1)")
        if cfg.unit_readout not in ("pool", "moments"):
            raise ValueError("unit_readout must be 'pool' or 'moments', got %r" % (cfg.unit_readout,))
        if cfg.unit_readout == "moments" and int(cfg.unit_slots) <= 0:
            raise ValueError("unit_readout 'moments' needs unit_slots > 0 (members per unit slot)")
        te = tau_emb if tau_emb is not None else getattr(relation_models, "tau_emb", None)
        if te is None:
            te = 32                                                        # GEMv2Config.tau_emb default
        te = int(te)
        from gem.primitives import relation_io_dims
        dims = relation_io_dims(spec, te)                                  # validates kinds (NotImplementedError)
        for r in spec.relations:
            if r.form != "norm":
                raise NotImplementedError("relation %r form %r: FactorGraphEnergy implements the norm form only"
                                          % (r.name, r.form))
            if r.folds_into is not None:
                raise NotImplementedError("relation %r folds_into %r: folding relations is not supported"
                                          % (r.name, r.folds_into))
            # RelationSpec.calibration is a DECLARATION, never read by the energy below: the normalisation is fixed
            # per relation (set relations /c_p, /c_m = "coverage"; pair /(K-1) = "pairs"; global "once"). A spec that
            # declares anything else would silently get these laws, so it is refused until the method reads the field.
            want_cal = _CALIBRATION_OF[r.name]
            if r.calibration != want_cal:
                raise NotImplementedError("relation %r declares calibration %r, but FactorGraphEnergy implements %r for "
                                          "it (set relations 'coverage', pair 'pairs', global 'once')"
                                          % (r.name, r.calibration, want_cal))
        # NOTE (graph encoders): the flow scan always groups a flow slice's elements by instance slot (_flow_scan:
        # ``flow_enc.embed(feats, slot_k)``). The deep-sets heads of models.heads ignore the grouping; a graph
        # encoder used here gets one segment per space-time patch (slot x frame grouping is not implemented).
        self.spec = spec
        self.cfg = cfg
        self.tau_emb = te
        object.__setattr__(self, "featurizer", featurizer)                # plain attribute: never a registered child
        nn = _T().nn
        keys = list(relation_models.keys()) if hasattr(relation_models, "keys") else []
        wanted = [r.module_attr for r in spec.relations]
        for r in spec.relations:
            attr = r.module_attr
            try:
                mod = relation_models[attr]
            except (KeyError, TypeError):
                raise KeyError("relation modules lack %r for relation %r (keys: %s)" % (attr, r.name, keys)) from None
            if not isinstance(mod, nn.Module):
                raise TypeError("relation module %r must be an nn.Module, got %s" % (attr, type(mod).__name__))
            setattr(self, attr, mod)                                       # direct child -> state_dict prefix "<attr>."
        extra = [k for k in keys if k not in wanted]
        if extra:
            raise ValueError("relation modules carry keys %s that spec %r does not declare (relations %s)"
                             % (extra, spec.name, list(spec.relation_names)))
        self._dims = dims
        self._by_code: Dict[str, Any] = {r.code: r for r in spec.relations}

    # ------------------------------------------------------------------ #
    # public energies (same semantics as GEMv2)
    # ------------------------------------------------------------------ #
    def energy(self, static, X, t0: int, z, zmask, tau) -> Tuple["Tensor", int]:
        """Extensive E over the window plus the active factor count (intensive readout: E / n_active)."""
        terms = self.energy_terms(static, X, t0, z, zmask, tau)
        E = sum(e for e, _ in terms.values())
        n = int(sum(n for _, n in terms.values()))
        return E, n

    def energy_subsampled(self, static, X, t0, z, zmask, tau, particle_idx) -> Tuple["Tensor", int]:
        """Only the FLOW factors touching ``particle_idx``; every design-side factor (unit windows of every unit,
        pairs, global) in full, each retained factor with ALL its members (grad w.r.t. X[:, particle_idx] and w.r.t.
        the rows equal the full computation's)."""
        terms = self.energy_terms(static, X, t0, z, zmask, tau, particle_idx=particle_idx)
        E = sum(e for e, _ in terms.values())
        n = int(sum(n for _, n in terms.values()))
        return E, n

    def energy_terms(self, static, X, t0: int, z, zmask, tau, particle_idx=None,
                     relations: Optional[Sequence[Relation]] = None) -> Dict[str, Tuple["Tensor", int]]:
        """Per-relation ``{code: (E, n_active)}`` in RELATIONS order (flow, mod, pair, glob), restricted to
        ``relations`` (paper names or code keys) when given -- only those are computed."""
        torch = _T()
        from gem.primitives import tau_embedding
        spec, cfg = self.spec, self.cfg
        D = int(spec.dim)
        if X.dim() != 3 or int(X.shape[-1]) != D:
            raise ValueError("X must be [Tw, N, %d], got %s" % (D, tuple(X.shape)))
        if X.dtype != torch.float32:
            raise ValueError("FactorGraphEnergy is fp32-only")
        Tw, N, _ = X.shape
        t0 = int(t0)
        zmask = zmask.bool().reshape(-1)
        if z.dim() != 2 or int(z.shape[1]) != int(spec.row_dim) or int(z.shape[0]) != int(zmask.numel()):
            raise ValueError("z shape %s vs row_dim %d / zmask %d" % (tuple(z.shape), spec.row_dim, int(zmask.numel())))
        dev = X.device
        tau_t = torch.as_tensor(tau, dtype=torch.float32, device=dev)
        tau_e = tau_embedding(tau_t, self.tau_emb)
        rows = z[zmask]                                          # padded design rows are never read (index FIRST)

        codes = spec.codes if relations is None else code_keys(relations)
        for c in codes:
            if c not in self._by_code:
                raise KeyError("relation %r is not declared by spec %r (codes %s)" % (c, spec.name, spec.codes))
        want = [CODE_KEY[r] for r in RELATIONS if CODE_KEY[r] in codes]     # summation order (bitwise)

        act = self._active(static, X, t0)                        # [Tw, N] float
        base = None
        if any(self._by_code[c].kind == "set" for c in want):
            base = self.featurizer.element_features(static, X, t0)
            fdim = next(d["base_dim"] for d in self._dims.values() if d["kind"] == "set")
            _shape_check(base, (int(Tw), int(N), fdim), "Featurizer.element_features")
            if base.dtype != X.dtype:
                base = base.to(X.dtype)
        sub_mask = None
        if particle_idx is not None:
            sub_mask = torch.zeros(N, dtype=torch.bool, device=dev)
            sub_mask[particle_idx.reshape(-1).long()] = True

        out: Dict[str, Tuple[Any, int]] = {}
        for c in want:
            r = self._by_code[c]
            if c == "flow":
                E, n = self._flow_energy(static, X, base, act, tau_e, t0, sub_mask)
            elif c == "mod":
                E, n = self._unit_energy(static, X, base, act, rows, tau_e, t0)
            elif c == "pair":
                E, n = self._pair_energy(static, rows, tau_e)
            else:
                E, n = self._global_energy(static, X, act, rows, tau_e)
            if r.weight != 1.0:
                E = E * float(r.weight)
            out[c] = (E, n)
        return out

    def intensive(self, E, n_active, denom: str = "n_active"):
        return intensive(E, n_active, denom)

    def config_dict(self) -> Dict[str, Any]:
        """The ``cfg`` block of an envelope: GraphConfig fields + tau_emb + the spec's name and hash
        (``graph_config_from`` reads the GraphConfig half back; ``create_energy`` the tau_emb)."""
        d = self.cfg.to_dict()
        d["tau_emb"] = int(self.tau_emb)
        d["fg_spec"] = self.spec.name
        d["fg_spec_hash"] = self.spec.hash()
        return d

    def extra_repr(self) -> str:
        return "spec=%r, relations=%s, dim=%d, tau_emb=%d" % (self.spec.name, list(self.spec.relation_names),
                                                            self.spec.dim, self.tau_emb)

    # ------------------------------------------------------------------ #
    # featurizer calls with shape checks
    # ------------------------------------------------------------------ #
    def _active(self, static, X, t0: int):
        fn = getattr(self.featurizer, "active_mask", None)
        if fn is None:
            return X.new_ones(X.shape[:2])
        act = _shape_check(fn(static, X, t0), (int(X.shape[0]), int(X.shape[1])), "Featurizer.active_mask")
        return act.to(X.dtype)

    def _lattice(self, static, D: int):
        res = self.featurizer.lattice(static)
        try:
            cell_cov, stride, geom = res
            jmin, n_slots = (int(g) for g in geom)
        except (TypeError, ValueError):
            raise ValueError("Featurizer.lattice must return (cell_coverage, stride, (jmin, n_slots)), got %r"
                             % (type(res).__name__,)) from None
        cell_cov = _shape_check(cell_cov, (n_slots ** D,), "Featurizer.lattice cell_coverage")
        return cell_cov, float(stride), jmin, n_slots

    def _unit_frames(self, static, rows):
        torch = _T()
        ones = torch.ones(int(rows.shape[0]), dtype=torch.bool, device=rows.device)
        return self.featurizer.unit_frames(static, rows, ones)

    def _unit_membership(self, static, X, frames, k: int):
        D = int(self.spec.dim)
        m = self.featurizer.unit_membership(static, X, frames, k)
        return _shape_check(m, (int(X.shape[0]), int(X.shape[1]), 1 + D), "Featurizer.unit_membership")

    # ------------------------------------------------------------------ #
    # E_flow -- fixed space-time lattice, PoU stencil
    # ------------------------------------------------------------------ #
    def _flow_scan(self, static, Xc, Bc, actc, c0: int, M: int, compact_map, n_out: int, embed: bool,
                   stride: float, jmin: int, n_slots: int, hidden: int):
        """One frame-chunk pass of the P2G-style stencil (2^D offsets x 2 temporal slots). Xc [Tc, N, D]; Bc [Tc, N, F];
        actc [Tc, N] {0,1}; frames c0.. relative to the evaluated window. Scatters PoU-weighted element embeddings
        (and masses) into ``n_out`` instance slots via ``compact_map`` (dense [M*n_cells] -> slot, -1 = skip; None =
        identity). ``embed=False``: masses only (occupancy prepass)."""
        torch = _T()
        from gem.primitives import pou_1d
        cfg = self.cfg
        Tc, N, D = Xc.shape
        dev = Xc.device
        jmax = jmin + n_slots - 1
        n_cells = n_slots ** D
        ws = cfg.win_stride

        u = Xc / stride                                          # [Tc, N, D]
        b = u.detach().floor().clamp(min=jmin + 1, max=jmax)     # no grad
        frames = torch.arange(Tc, device=dev) + c0               # [Tc]
        Fd = int(Bc.shape[-1])

        mass = Xc.new_zeros(n_out)
        pooled = Xc.new_zeros((n_out, hidden)) if embed else None

        for off_t in itertools.product((0, 1), repeat=D):         # same nesting order as GEMv2's (ox, oy, oz) loops
            off = torch.tensor(off_t, device=dev, dtype=b.dtype)
            j = b - 1 + off                                      # [Tc, N, D]
            xi = u - j
            w = pou_1d(xi[..., 0])
            for d in range(1, D):
                w = w * pou_1d(xi[..., d])
            w = w * actc                                         # [Tc, N]
            xloc = xi - 1.0                                      # [-1, 1]^D
            i = (j - jmin).long()
            cell = i[..., 0]
            for d in range(1, D):
                cell = cell * n_slots + i[..., d]                # [Tc, N]
            for q in (0, 1):
                m = torch.div(frames, ws, rounding_mode="floor") - q
                valid_t = (m >= 0) & (m < M)                     # [Tc]
                tph = ((frames - ws * m).to(Xc.dtype) / float(cfg.win_h))
                inst = m.clamp(min=0, max=M - 1)[:, None] * n_cells + cell
                slot = compact_map[inst] if compact_map is not None else inst
                keep = (valid_t[:, None] & (w > 0) & (slot >= 0))
                idx = keep.reshape(-1).nonzero(as_tuple=False)[:, 0]
                if idx.numel() == 0:
                    continue
                slot_k = slot.reshape(-1)[idx]
                w_k = w.reshape(-1)[idx]
                mass = mass.index_add(0, slot_k, w_k)
                if not embed:
                    continue
                ti = torch.div(idx, N, rounding_mode="floor")
                feats = torch.cat([
                    xloc.reshape(-1, D)[idx],
                    Bc.reshape(-1, Fd)[idx],
                    w_k[:, None],
                    tph[ti][:, None],
                ], dim=-1)                                       # [nk, D + F + 2]
                # one slice = one space-time patch = one segment
                e = self.flow_enc.embed(feats, slot_k)
                pooled = pooled.index_add(0, slot_k, w_k[:, None] * e)
                del feats, e, idx, slot_k, w_k, ti
            del w, xloc, cell
        return mass, pooled

    def _flow_energy(self, static, X, base, act, tau_e, t0: int, sub_mask) -> Tuple[Any, int]:
        torch = _T()
        from gem.primitives import gate, n_windows, window_coverage
        cfg = self.cfg
        Tw, N, D = X.shape
        dev = X.device
        zero = X.new_zeros(())
        M = n_windows(int(Tw), cfg.win_h, cfg.win_stride)
        if M == 0 or N == 0:
            return zero, 0
        cell_cov, stride, jmin, n_slots = self._lattice(static, int(D))
        n_cells = n_slots ** int(D)
        hidden = _embed_width(self.flow_enc)
        geom = dict(stride=stride, jmin=jmin, n_slots=n_slots, hidden=hidden)

        # occupancy prepass (no grad): dense masses over (window, cell); for the subsampled energy the scan is
        # restricted to the sampled particles -- touched (nonzero membership) => occupied
        with torch.no_grad():
            actp = act if sub_mask is None else act * sub_mask.to(X.dtype)[None, :]
            dense = X.new_zeros(M * n_cells)
            for c0 in range(0, Tw, cfg.chunk_frames):
                c1 = min(c0 + cfg.chunk_frames, Tw)
                dm, _ = self._flow_scan(static, X[c0:c1], base[c0:c1], actp[c0:c1], c0, M, None,
                                        M * n_cells, False, **geom)
                dense += dm
            inst_ids = (dense > 0).nonzero(as_tuple=False)[:, 0]
            nI = int(inst_ids.numel())
            if nI == 0:
                return zero, 0
            compact = torch.full((M * n_cells,), -1, dtype=torch.long, device=dev)
            compact[inst_ids] = torch.arange(nI, device=dev)
            inst_win = torch.div(inst_ids, n_cells, rounding_mode="floor")
            inst_cell = inst_ids - inst_win * n_cells

        use_ckpt = (cfg.checkpoint and torch.is_grad_enabled() and (X.requires_grad or base.requires_grad))
        mass = X.new_zeros(nI)
        pooled = X.new_zeros((nI, hidden))
        for c0 in range(0, Tw, cfg.chunk_frames):
            c1 = min(c0 + cfg.chunk_frames, Tw)
            # partial binds every non-differentiated input at creation time (checkpoint recomputes AFTER the loop
            # moves on -- a closure would late-bind to the last chunk)
            call = partial(self._flow_scan, static, actc=act[c0:c1], c0=c0, M=M, compact_map=compact, n_out=nI,
                           embed=True, **geom)
            if use_ckpt:
                dm, dp = torch.utils.checkpoint.checkpoint(call, X[c0:c1], base[c0:c1], use_reentrant=False)
            else:
                dm, dp = call(X[c0:c1], base[c0:c1])
            mass = mass + dm
            pooled = pooled + dp

        mean = pooled / (mass[:, None] + cfg.eps_mass)
        fcond = self.featurizer.flow_cond(static, inst_cell, t0)
        fcond = _shape_check(fcond, (nI, self._dims["flow_enc"]["cond_dim"]), "Featurizer.flow_cond").to(dev)
        cond = torch.cat([torch.log1p(mass)[:, None], fcond, tau_e[None, :].expand(nI, -1)], dim=-1)
        vec = self.flow_enc.head(mean, cond)                     # [nI, vec]
        e_inst = gate(mass, cfg.gate_mass) * (vec ** 2).sum(-1)

        # exact per-instance overlap multiplicity: spatial (per-dim mean coverage product) x temporal coverage
        cov_t = window_coverage(M, dev, X.dtype)
        c_p = cell_cov.to(dev)[inst_cell] * cov_t[inst_win]
        return (e_inst / c_p).sum(), nI

    # ------------------------------------------------------------------ #
    # E_unit -- oriented smooth window in the unit's local frame
    # ------------------------------------------------------------------ #
    def _unit_call(self, static, Xk, Bk, rows, *, k: int, actk, tau_e, win_mask, M: int, t0: int):
        """Energy of one unit's window slices over its member particles. Xk [Tw, nk, D]; Bk [Tw, nk, F];
        actk [Tw, nk]; win_mask bool [M] selects the windows to instantiate. Returns (sum energy, occupied count).
        The frames are recomputed from ``rows`` inside (design gradients flow through checkpoint)."""
        torch = _T()
        from gem.primitives import gate, window_coverage
        cfg = self.cfg
        dev = Xk.device
        ws, H = cfg.win_stride, cfg.win_h
        frames = self._unit_frames(static, rows)
        memb = self._unit_membership(static, Xk, frames, k)      # [Tw, nk, 1 + D]
        w = memb[..., 0] * actk                                  # [Tw, nk]
        loc = memb[..., 1:]                                      # [Tw, nk, D]
        cond_k = self.featurizer.unit_cond(static, frames, k, t0)
        cond_k = _shape_check(cond_k.reshape(-1), (self._dims["mod_enc"]["cond_dim"],), "Featurizer.unit_cond")
        cond_tail = torch.cat([cond_k.to(dev), tau_e], 0)
        tph_col = (torch.arange(H, device=dev, dtype=Xk.dtype) / float(H))[:, None]          # [H, 1]
        # temporal coverage normalisation: windows half-overlap, so an interior frame belongs to TWO
        # unit slices at inference while training only ever instantiates one
        cov_t = window_coverage(M, dev, Xk.dtype)
        e_sum = Xk.new_zeros(())
        n_occ = torch.zeros((), dtype=torch.long, device=dev)
        for m in range(M):
            if not bool(win_mask[m]):
                continue
            sl = slice(m * ws, m * ws + H)
            wm = w[sl]                                           # [H, nk]
            mass = wm.sum()
            feats = torch.cat([
                loc[sl],
                Bk[sl],
                wm[..., None],
                tph_col[:, None, :].expand(H, wm.shape[1], 1),
            ], dim=-1)                                           # [H, nk, D + F + 2]
            if cfg.unit_readout == "moments":
                # optional readout: per-member temporal moments of the RAW unit-local coordinates and their frame
                # differences (mean and std of each), members kept in fixed slots, then mod_enc.moments -> head
                L = loc[sl]
                V = L[1:] - L[:-1]
                sd = lambda A: (A.var(0, unbiased=False) + 1e-6).sqrt()      # std() of a constant (root member) -> NaN grad
                f = torch.cat([L.mean(0), sd(L), V.mean(0), sd(V)], -1)        # [nk, 4 D]
                slots = f.new_zeros(int(cfg.unit_slots), f.shape[-1])
                slots[: f.shape[0]] = f[: int(cfg.unit_slots)]
                mean = self.mod_enc.moments(slots.reshape(-1))
            else:
                seg_m = torch.arange(feats.shape[0], device=dev)[:, None].expand(feats.shape[:2])
                e = self.mod_enc.embed(feats, seg_m)
                mean = (wm[..., None] * e).reshape(-1, e.shape[-1]).sum(0) / (mass + cfg.eps_mass)
            cond = torch.cat([torch.log1p(mass).reshape(1), cond_tail])
            vec = self.mod_enc.head(mean[None, :], cond[None, :])[0]
            e_sum = e_sum + (gate(mass, cfg.gate_mass) * (vec ** 2).sum()) / cov_t[m]
            n_occ = n_occ + (mass > 0).long()
        return e_sum, n_occ

    def _unit_energy(self, static, X, base, act, rows, tau_e, t0: int) -> Tuple[Any, int]:
        """Unit energy: a FULL evaluation even under subsampling (the design-gradient equality contract)."""
        torch = _T()
        from gem.primitives import n_windows
        cfg = self.cfg
        Tw, N, _ = X.shape
        dev = X.device
        zero = X.new_zeros(())
        K = int(rows.shape[0])
        M = n_windows(int(Tw), cfg.win_h, cfg.win_stride)
        if K == 0 or M == 0 or N == 0:
            return zero, 0
        ws, H = cfg.win_stride, cfg.win_h
        total, n_act = zero, 0
        use_ckpt = (cfg.checkpoint and torch.is_grad_enabled()
                    and (X.requires_grad or rows.requires_grad or base.requires_grad))
        with torch.no_grad():
            frames0 = self._unit_frames(static, rows)
        for k in range(K):
            with torch.no_grad():
                w0 = self._unit_membership(static, X, frames0, k)[..., 0] * act
                members = (w0.amax(dim=0) > 0)                   # [N]
                # window occupancy is decided by ALL members, never by the subsample
                win_mask = torch.zeros(M, dtype=torch.bool, device=dev)
                for m in range(M):
                    win_mask[m] = bool(w0[m * ws:m * ws + H].sum() > 0)
                idx_k = members.nonzero(as_tuple=False)[:, 0]
            if idx_k.numel() == 0 or not bool(win_mask.any()):
                continue
            Xk = X.index_select(1, idx_k)
            Bk = base.index_select(1, idx_k)
            actk = act.index_select(1, idx_k)
            call = partial(self._unit_call, static, k=k, actk=actk, tau_e=tau_e, win_mask=win_mask, M=M, t0=t0)
            if use_ckpt:
                ek, occ = torch.utils.checkpoint.checkpoint(call, Xk, Bk, rows, use_reentrant=False)
            else:
                ek, occ = call(Xk, Bk, rows)
            total = total + ek
            n_act += int(occ)
        return total, n_act

    # ------------------------------------------------------------------ #
    # E_pair -- all masked pairs, symmetrised, mean-inside
    # ------------------------------------------------------------------ #
    def _pair_energy(self, static, rows, tau_e) -> Tuple[Any, int]:
        torch = _T()
        K = int(rows.shape[0])
        if K < 2:
            return rows.new_zeros(()), 0
        dev = rows.device
        frames = self._unit_frames(static, rows)
        jj, kk = torch.triu_indices(K, K, offset=1, device=dev)
        P = int(jj.numel())
        cd = self._dims["pair_head"]["cond_dim"]
        g_ab = _shape_check(self.featurizer.pair_features(static, frames, jj, kk), (P, cd), "Featurizer.pair_features")
        g_ba = _shape_check(self.featurizer.pair_features(static, frames, kk, jj), (P, cd), "Featurizer.pair_features")
        te = tau_e[None, :].expand(P, -1)
        v_ab = self.pair_head(torch.cat([g_ab, te], -1))
        v_ba = self.pair_head(torch.cat([g_ba, te], -1))
        e_pairs = 0.5 * ((v_ab ** 2).sum(-1) + (v_ba ** 2).sum(-1))
        return e_pairs.sum() / float(K - 1), P

    # ------------------------------------------------------------------ #
    # E_global -- trajectory summary + benchmark globals, once per scene
    # ------------------------------------------------------------------ #
    def _global_energy(self, static, X, act, rows, tau_e) -> Tuple[Any, int]:
        torch = _T()
        Tw, N, D = X.shape
        w = act[..., None]                                       # [Tw, N, 1]
        denom = w.sum().clamp_min(1.0)
        mean_x = (X * w).sum((0, 1)) / denom
        var_x = (((X - mean_x) ** 2) * w).sum((0, 1)) / denom
        fill = (denom / float(max(int(Tw) * int(N), 1))).reshape(1)
        ones = torch.ones(int(rows.shape[0]), dtype=torch.bool, device=rows.device)
        gf = self.featurizer.global_features(static, rows, ones)
        gf = _shape_check(gf.reshape(-1), (self._dims["glob_head"]["cond_dim"],), "Featurizer.global_features")
        feats = torch.cat([mean_x, torch.sqrt(var_x + 1e-8), fill, gf.to(X.device), tau_e], 0)
        vec = self.glob_head(feats[None, :])[0]
        return (vec ** 2).sum(), 1


_FGE_CLS: Any = None


def _factor_graph_energy_cls() -> Any:
    """``FactorGraphEnergy`` = ``_FactorGraphEnergyBody`` + ``torch.nn.Module``, created on first use."""
    global _FGE_CLS
    if _FGE_CLS is None:
        nn = _T().nn
        ns = {"__doc__": _FactorGraphEnergyBody.__doc__, "__module__": __name__, "__qualname__": "FactorGraphEnergy"}
        _FGE_CLS = type("FactorGraphEnergy", (_FactorGraphEnergyBody, nn.Module), ns)
    return _FGE_CLS


def __getattr__(name: str) -> Any:   # PEP 562: `from gem.energy import FactorGraphEnergy` without eager torch
    if name == "FactorGraphEnergy":
        cls = _factor_graph_energy_cls()
        globals()["FactorGraphEnergy"] = cls
        return cls
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


# stored config field -> GraphConfig field (GEMv2Config.mod_plateau is GraphConfig.unit_plateau)
_GRAPH_CONFIG_RENAMES: Dict[str, str] = {"mod_plateau": "unit_plateau"}


def graph_config_from(cfg: Optional[Dict[str, Any]]) -> GraphConfig:
    """The ``GraphConfig`` half of a stored ``cfg`` dict (an envelope's ``cfg`` may be a full GEMv2Config
    dump): known renames are applied, benchmark-side fields (axis, k_max, hidden, ...) are dropped.
    ``patch_size`` has no default, so a cfg without one raises ``ValueError`` naming the key."""
    cfg = dict(cfg or {})
    names = GraphConfig.field_names()
    kw: Dict[str, Any] = {}
    for k, v in cfg.items():
        k2 = _GRAPH_CONFIG_RENAMES.get(k, k)
        if k2 in names and k2 not in kw:
            kw[k2] = v
    if "patch_size" not in kw:
        raise ValueError("checkpoint cfg has no patch_size (GraphConfig needs it); cfg keys: %s" % sorted(cfg))
    return GraphConfig(**kw)


def _legacy_of(modules: Any) -> Any:
    """The assembled benchmark energy behind a ``models.registry.RelationModules`` (its ``legacy`` attribute), or None
    for a plain ModuleDict / None. Duck-typed on purpose: gem never imports models."""
    if modules is None:
        return None
    legacy = getattr(modules, "legacy", None)
    return legacy if legacy is not None and hasattr(legacy, "energy") else None


def _build_factor_graph(bench: Any, spec: FactorGraphSpec, modules: Any, cfg: Any, *,
                        state: Optional[Mapping[str, Any]] = None, tau_emb: Optional[int] = None,
                        meta: Optional[Mapping[str, Any]] = None) -> Any:
    """The generic path of ``create_energy``: ``FactorGraphEnergy(spec, bench.featurizer(), modules, cfg)``.
    A benchmark without a Featurizer (``featurizer()`` returns None) raises NotImplementedError; missing relation
    modules or a missing GraphConfig raise ValueError naming what to pass."""
    feat = bench.featurizer() if (bench is not None and hasattr(bench, "featurizer")) else None
    if feat is None:
        raise NotImplementedError("%s has no Featurizer (featurizer() returned None) and no benchmark-specific energy "
                                  "for this checkpoint: the generic FactorGraphEnergy path needs a Featurizer"
                                  % (type(bench).__name__ if bench is not None else "benchmark"))
    if modules is None:
        raise ValueError("create_energy: FactorGraphEnergy needs relation modules; build them with the model "
                         "registry's build_fg_modules(preset, bench.graph_spec()) and pass modules=")
    if cfg is None:
        gc = getattr(bench, "graph_config", None)
        cfg = gc() if callable(gc) else None
    if cfg is None:
        raise ValueError("create_energy: FactorGraphEnergy needs a GraphConfig (patch_size has no default): "
                         "pass cfg= or give the benchmark a graph_config() method")
    if isinstance(cfg, Mapping):
        cfg = graph_config_from(cfg)
    if meta and meta.get("fg_spec_hash") and meta["fg_spec_hash"] != spec.hash():
        raise ValueError("checkpoint was trained on factor graph %r (hash %s) but %s declares %r (hash %s)"
                         % (meta.get("benchmark"), meta["fg_spec_hash"], type(bench).__name__, spec.name, spec.hash()))
    E = _factor_graph_energy_cls()(spec, feat, modules, cfg, tau_emb=tau_emb)
    if state is not None:
        E.load_state_dict(state)
    return E


def create_energy(bench: Any, ck: Optional[Checkpoint] = None, modules: Any = None, preset: Any = None,
                  cfg: Any = None) -> Any:
    """Build the EnergyModel an entry script runs::

        ck = find_checkpoint(args.ckpt, legacy=bench.load_legacy)   # envelope or the benchmark's own checkpoint loader
        E = create_energy(bench, ck, modules=build_energy_modules(...) if not ck.module else None)

    * ``ck.module`` set (the benchmark's loader already built its energy, e.g. GEMv2): wrap it in
      ``LegacyEnergyAdapter``.
    * ``ck`` in a benchmark-specific format without a module (``find_checkpoint`` was called without ``legacy=``): ask
      ``bench.load_legacy(ck.raw)``; ``None`` means the checkpoint is not this benchmark's.
    * ``ck`` an envelope: ``modules`` carrying an assembled benchmark energy
      (``models.registry.RelationModules.legacy``,
      e.g. the GEMv2 whose state_dict keys equal the ModuleDict's) -> ``ck.state`` is loaded into it and it is
      wrapped; otherwise the generic path: ``FactorGraphEnergy(spec, bench.featurizer(), modules, cfg)`` with
      ``cfg`` = the explicit argument, else the envelope's ``cfg`` (GraphConfig half + ``tau_emb``), the state loaded
      strictly, ``meta.fg_spec_hash`` checked against ``spec.hash()``.
    * no ``ck``: ``modules`` with ``.legacy`` -> that energy wrapped (fresh, for training); other ``modules`` ->
      a fresh FactorGraphEnergy (``cfg`` explicit or ``bench.graph_config()``); else ``bench.legacy_energy(preset)``
      (a fresh benchmark energy such as GEMv2, for training) wrapped, or -- when the benchmark returns ``None`` -- the
      generic path again (which needs ``modules``).

    A benchmark whose ``featurizer()`` returns None cannot take the generic path: NotImplementedError. ``modules``
    is duck-typed (an object with a ``legacy`` attribute that has ``energy``, or a Mapping of relation modules);
    gem never imports models.
    """
    spec = bench.graph_spec() if bench is not None and hasattr(bench, "graph_spec") else None
    if ck is not None:
        if ck.module is not None:
            return LegacyEnergyAdapter(ck.module, spec)
        if ck.is_legacy:
            if bench is None or not hasattr(bench, "load_legacy"):
                raise ValueError("checkpoint %s is in a benchmark-specific format and needs a benchmark with load_legacy()" % ck.path)
            res = bench.load_legacy(ck.raw)
            if res is None:
                raise ValueError("%s: Benchmark.load_legacy declined the checkpoint (format %r)" % (ck.path, ck.format))
            module = res[0] if isinstance(res, tuple) else res
            ck.module = module
            if isinstance(res, tuple) and len(res) > 1:
                ck.legacy_meta = dict(res[1] or {})
            return LegacyEnergyAdapter(module, spec)
        # envelope: a benchmark energy assembled by models.registry (RelationModules.legacy) takes the state
        legacy = _legacy_of(modules)
        if legacy is not None:
            if ck.state is not None:
                legacy.load_state_dict(ck.state)
            ck.module = legacy
            return LegacyEnergyAdapter(legacy, spec)
        # envelope -> generic energy: the GraphConfig half of the stored cfg (a full GEMv2Config dump is fine)
        if spec is None:
            raise ValueError("an envelope checkpoint needs a benchmark with graph_spec()")
        stored = dict(ck.cfg or {})
        E = _build_factor_graph(bench, spec, modules, cfg if cfg is not None else stored, state=ck.state,
                                tau_emb=stored.get("tau_emb"), meta=ck.meta)
        ck.module = E
        return E
    if modules is not None:
        legacy = _legacy_of(modules)
        if legacy is not None:
            return LegacyEnergyAdapter(legacy, spec)
        if spec is None:
            raise ValueError("relation modules need a benchmark with graph_spec()")
        return _build_factor_graph(bench, spec, modules, cfg)
    if bench is None or not hasattr(bench, "legacy_energy"):
        raise ValueError("create_energy needs a checkpoint, relation modules or a benchmark with legacy_energy()")
    inner = bench.legacy_energy(preset)
    if inner is None:
        if spec is None:
            raise ValueError("%s.legacy_energy returned None and it has no graph_spec()" % type(bench).__name__)
        return _build_factor_graph(bench, spec, None, cfg)
    return LegacyEnergyAdapter(inner, spec)
