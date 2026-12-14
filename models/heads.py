"""models.heads -- relation heads and the small set encoder of the generic energy (``gem.energy.FactorGraphEnergy``).

    mlp                     SiLU MLP, optional zero-initialised last layer (the norm form's zero floor:
                            E_f = ||v_f||^2 starts at 0); the same function as models.encoders._mlp
    NormHead                a vector relation's module (pair_head / glob_head): the ``mlp`` as an nn.Sequential, so its
                            state_dict keys are GEMv2's (``pair_head.0.weight`` ... ``pair_head.4.bias``)
    DeepSetsSetEncoder      a set relation's module (flow_enc / mod_enc): per-element MLP -> caller-owned PoU-weighted
                            MEAN pool -> MLP head; the DeepSetsSliceEncoder contract and layer layout (``elem.*`` /
                            ``post.*`` keys, same init draws under the same seed), plus ``hidden`` and the class
                            variables SUPPORTS / NEEDS_POSITIONS / TWICE_DIFFERENTIABLE
    build_relation_modules  nn.ModuleDict keyed by MODULE_ATTR values, sized by gem.primitives.relation_io_dims (the
                            layout FactorGraphEnergy feeds), modules created in RELATIONS order; ``.tau_emb`` set on the
                            dict for FactorGraphEnergy

The graph slice encoders (GEM-GNS/... presets, models/encoders.py) are not wired into the generic energy
(FactorGraphEnergy would have to pass the GEM_FLOW_SEG segment grouping to ``embed``), so ``SET_ENCODERS`` lists
"deepsets" only. Layering: torch, gem.graph, gem.primitives, models.* only. Importing this module loads torch;
models.registry imports it inside build_fg_modules.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import torch
import torch.nn as nn

from gem.graph import RELATIONS, FactorGraphSpec
from gem.primitives import relation_io_dims

__all__ = ["mlp", "NormHead", "DeepSetsSetEncoder", "SET_ENCODERS", "build_relation_modules"]


def mlp(dims: Iterable[int], zero_last: bool = False) -> nn.Sequential:
    """SiLU MLP over ``dims`` (Linear between consecutive widths, SiLU after every layer but the last); with
    ``zero_last`` the last layer's weight and bias are zero-initialised."""
    dims = list(dims)
    layers = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            layers.append(nn.SiLU())
    if zero_last:
        last = layers[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    return nn.Sequential(*layers)


class NormHead(nn.Sequential):
    """Vector relation head: ``v = mlp([in_dim, hidden, hidden, vec_dim], zero_last=True)(features)``; the method
    computes the norm-form energy ||v||^2 (nonnegative, zero floor, cross-type comparable). An
    nn.Sequential so the state_dict keys equal GEMv2's ``pair_head.N.*`` / ``glob_head.N.*``."""

    SUPPORTS = frozenset({"vector"})
    NEEDS_POSITIONS = 0
    TWICE_DIFFERENTIABLE = True

    def __init__(self, in_dim: int, hidden: int, vec_dim: int):
        super().__init__(*mlp([int(in_dim), int(hidden), int(hidden), int(vec_dim)], zero_last=True))
        self.in_dim, self.hidden, self.vec_dim = int(in_dim), int(hidden), int(vec_dim)


class DeepSetsSetEncoder(nn.Module):
    """per-element MLP -> PoU-weighted MEAN pool (done by the caller, which owns the membership weights / scatter
    indices) -> MLP head to the norm-form vector (final layer zero-init). ``embed`` maps per-element features to the
    pre-pool representation (width ``hidden``); ``head`` maps (pooled representation, conditioning) to the vector.
    Same layers, keys (``elem.*``, ``post.*``) and init draws as models.encoders.DeepSetsSliceEncoder."""

    SUPPORTS = frozenset({"set"})
    NEEDS_POSITIONS = 0          # deepsets never reads positions (the graph encoders read feats[..., :3])
    TWICE_DIFFERENTIABLE = True  # DSM backprops through grad E with create_graph=True

    def __init__(self, elem_in: int, cond_in: int, hidden: int, vec_dim: int, elem_layers: int = 2, moments_in: int = 0):
        super().__init__()
        if int(moments_in) > 0:        # GraphConfig.unit_readout == "moments": raw per-member temporal moments -> hidden (gem/energy.py _unit_call)
            self.moments = nn.Sequential(nn.Linear(int(moments_in), int(hidden)), nn.SiLU(), nn.Linear(int(hidden), int(hidden)))
        self.moments_in = int(moments_in)
        layers = []
        d = int(elem_in)
        for _ in range(max(int(elem_layers), 1)):
            layers += [nn.Linear(d, int(hidden)), nn.SiLU()]
            d = int(hidden)
        self.elem = nn.Sequential(*layers)
        self.post = mlp([int(hidden) + int(cond_in), int(hidden), int(hidden), int(vec_dim)], zero_last=True)
        self.elem_in, self.cond_in, self.hidden, self.vec_dim = int(elem_in), int(cond_in), int(hidden), int(vec_dim)
        self.elem_layers = int(elem_layers)

    def embed(self, feats: torch.Tensor, seg: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.elem(feats)                 # per-element; `seg` unused

    def head(self, pooled: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.post(torch.cat([pooled, cond], dim=-1))


SET_ENCODERS: Dict[str, Any] = {"deepsets": DeepSetsSetEncoder}


def build_relation_modules(spec: FactorGraphSpec, *, hidden: int, vec_dim: int, tau_emb: int,
                           elem_layers: int = 2, encoder: str = "deepsets", unit_moments_in: int = 0) -> nn.ModuleDict:
    """The relation modules of ``spec`` for ``FactorGraphEnergy``: an nn.ModuleDict keyed by ``RelationSpec.module_attr``
    (flow_enc / mod_enc / pair_head / glob_head), set relations -> ``SET_ENCODERS[encoder]``, vector relations ->
    ``NormHead``, input widths from ``gem.primitives.relation_io_dims`` (the layout the method feeds). Modules are
    created in RELATIONS order (deterministic init draws); ``tau_emb`` is recorded on the dict."""
    dims = relation_io_dims(spec, tau_emb)
    cls = SET_ENCODERS.get(str(encoder).lower())
    if cls is None:
        raise NotImplementedError("set encoder %r is not available in models.heads (have %s); the graph slice encoders "
                                  "(models/encoders.py) are not wired into the generic energy yet"
                                  % (encoder, sorted(SET_ENCODERS)))
    mods: Dict[str, nn.Module] = {}
    for name in RELATIONS:
        try:
            r = spec.relation(name)
        except KeyError:
            continue
        d = dims[r.module_attr]
        if d["kind"] == "set":
            if name == "unit" and int(unit_moments_in) > 0:
                mods[r.module_attr] = cls(d["elem_in"], d["cond_in"], int(hidden), int(vec_dim), int(elem_layers), moments_in=int(unit_moments_in))
            else:
                mods[r.module_attr] = cls(d["elem_in"], d["cond_in"], int(hidden), int(vec_dim), int(elem_layers))
        else:
            mods[r.module_attr] = NormHead(d["in"], int(hidden), int(vec_dim))
    md = nn.ModuleDict(mods)
    md.tau_emb = int(tau_emb)      # read by gem.energy.FactorGraphEnergy when no tau_emb is passed explicitly
    return md
