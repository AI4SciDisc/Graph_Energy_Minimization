"""models.encoders -- GEM's slice encoders and their registry.

    _mlp                    SiLU MLP with an optional zero-initialised last layer (the norm form's zero floor);
                            NOT models.blocks._mlp, the surrogate stack's LayerNorm variant
    DeepSetsSliceEncoder    per-element MLP -> caller-owned PoU-weighted mean pool -> head
    _RG_SCALE               (-1,1)^3 -> (0,1.2)^3 for the radius-graph hash
    _FLOW_SEG_SLICE         the GEM_FLOW_SEG switch (slice vs slice x frame grouping of the flow elements fed to
                            ``embed(feats, seg)``); read ONCE, when this module is imported
    GraphSliceEncoder       message passing inside a slice with one surrogate backbone's block (k-NN, radius
                            prefiltered)
    _graph_encoder_factory, ENCODERS, register_encoder, _build_encoder

``_build_encoder(cfg, elem_in, cond_in)`` reads only ``cfg.encoder / hidden / vec_dim / elem_layers / slice_knn``; its
``cfg: GEMv2Config`` annotation is a string under ``from __future__ import annotations`` (GEMv2Config is the PtV config,
benchmarks/ptv/gem_v2.py) and is never evaluated. Layering: stdlib + torch + models.* only (no ``import gem``).
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


def _mlp(dims, zero_last: bool = False) -> nn.Sequential:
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


# ----------------------------------------------------------------------- #
# slice encoders (the swappable layer; see docs/adding_a_model.md)
# ----------------------------------------------------------------------- #
class DeepSetsSliceEncoder(nn.Module):
    """per-particle MLP -> PoU-weighted MEAN pool -> MLP -> vec head.

    ``embed`` maps per-element features to the pre-pool representation;
    ``head`` maps (pooled representation, conditioning) to the norm-form
    vector (final layer zero-init). Pooling itself is done by the caller
    (it owns the membership weights / scatter indices).
    """


    def __init__(self, elem_in: int, cond_in: int, hidden: int, vec_dim: int,
                 elem_layers: int = 2):
        super().__init__()
        layers = []
        d = elem_in
        for _ in range(max(elem_layers, 1)):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        self.elem = nn.Sequential(*layers)
        self.post = _mlp([hidden + cond_in, hidden, hidden, vec_dim],
                         zero_last=True)

    def embed(self, feats: torch.Tensor,
              seg: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.elem(feats)                 # per-element; `seg` unused

    def head(self, pooled: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.post(torch.cat([pooled, cond], dim=-1))


# (-1,1)^3 -> (0,1.2)^3, the domain radius_graph's grid hash is sized for.
_RG_SCALE = 0.6

# Group a flow slice's elements by slice (space-time) rather than by
# (slice, frame). The GEM_FLOW_SEG override exists for diagnostics only;
# the default is the slice grouping.
_FLOW_SEG_SLICE = os.environ.get("GEM_FLOW_SEG", "slice") == "slice"


class GraphSliceEncoder(nn.Module):
    """Message passing INSIDE a slice, using one surrogate backbone's block.

    Same contract as DeepSetsSliceEncoder -- variable-size set in, per-element
    representation out, the caller owns the PoU pooling -- so GEM's factor
    graph, calibration law, objective and sampler are untouched and only the
    plug-in changes.

    Locality is unaffected: the scope is already bounded by the membership
    rules outside the network, and ``seg`` keeps every edge inside one slice
    (and one frame), so message passing cannot widen a factor's scope.
    """


    # FIXED DEGREE, not a fixed radius. A radius ball cannot define a
    # neighbourhood on a diffusion schedule: measured on real parts data at
    # n_sub=1024 with r_c=0.90, the realised degree is 2.70 at tau level 95
    # (the noised particles are scattered) and 219.3 at level 5 (they have
    # collapsed into the physical configuration and the slice is near
    # complete) -- an 80x swing in receptive field driven by nothing but the
    # noise level, with the cost exploding exactly where the energy has to be
    # sharpest. An r_c tuned at high tau under-serves low tau and one tuned at
    # low tau is absurd at high tau.
    #
    # k-NN inside the slice fixes both: the edge budget is k * n_elem at every
    # noise level, and the neighbourhood means the same thing throughout.
    # ``r_c`` survives only as a cheap PREFILTER -- the k nearest are chosen
    # among the r-ball candidates, which at these occupancies is the whole
    # slice at low tau and everything there is at high tau. Slices with fewer
    # than k+1 members yield their whole membership; ``last_degree_stats``
    # records how often.
    def __init__(self, elem_in: int, cond_in: int, hidden: int, vec_dim: int,
                 elem_layers: int = 2, backbone: str = "gns",
                 rounds: int = 2, r_c: float = 0.90, knn: int = 4,
                 max_edges: int = 1_000_000):
        super().__init__()
        from models.blocks import _BACKBONES
        self.backbone, self.rounds = backbone, rounds
        self.r_c, self.max_edges, self.knn = r_c, max_edges, knn
        self.last_degree_stats: Dict[str, float] = {}
        layers, d = [], elem_in
        for _ in range(max(elem_layers, 1)):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        self.elem = nn.Sequential(*layers)
        self.edge_enc = _mlp([4, hidden, hidden])
        self.blocks = nn.ModuleList(_BACKBONES[backbone](hidden)
                                    for _ in range(rounds))
        self.post = _mlp([hidden + cond_in, hidden, hidden, vec_dim],
                         zero_last=True)

    @torch.no_grad()
    def _knn_from_candidates(self, snd: torch.Tensor, rcv: torch.Tensor,
                             pos: torch.Tensor
                             ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Keep each node's ``knn`` nearest incoming candidates.

        The candidates come from the radius prefilter, so this is k-nearest
        *within* r_c. Ties broken by index order, which makes the selection
        deterministic: the backward recomputes this forward under activation
        checkpointing and must reproduce the same graph.
        """
        if snd.numel() == 0 or self.knn <= 0:
            return snd, rcv
        d = (pos[snd] - pos[rcv]).norm(dim=-1)
        # sort by distance, then STABLE-sort by destination: within each
        # destination the candidates end up in increasing distance order
        order = torch.argsort(d)
        order = order[torch.argsort(rcv[order], stable=True)]
        r_sorted = rcv[order]
        n = int(pos.shape[0])
        counts = torch.bincount(r_sorted, minlength=n)
        start = torch.cumsum(counts, 0) - counts
        rank = (torch.arange(r_sorted.numel(), device=snd.device)
                - start[r_sorted])
        keep = order[rank < self.knn]
        deg = counts.clamp(max=self.knn).float()
        occupied = counts > 0
        self.last_degree_stats = {
            "n_nodes": float(n),
            "mean_degree": float(deg[occupied].mean()) if bool(occupied.any()) else 0.0,
            "frac_below_k": float((counts[occupied] < self.knn).float().mean())
            if bool(occupied.any()) else 0.0,
            "edges": float(keep.numel()),
        }
        return snd[keep], rcv[keep]

    def embed(self, feats: torch.Tensor,
              seg: Optional[torch.Tensor] = None) -> torch.Tensor:
        from models.blocks import radius_graph
        h = self.elem(feats)
        if seg is None:
            return h                              # falls back to per-element
        shp = h.shape
        hf = h.reshape(-1, shp[-1])
        pos = feats[..., :3].reshape(-1, 3).contiguous()
        b = seg.reshape(-1).long()
        with torch.no_grad():
            # radius_graph's grid hash spans [-r, -r + 1.2); slice-local
            # coordinates are (-1,1)^3, so everything below -r would land in
            # the clamped corner cell and be dropped there once it overflows
            # max_per_cell. Map into the hash's own domain first -- a
            # similarity transform, so the r-ball edge set is unchanged.
            snd, rcv = radius_graph((pos.detach() + 1.0) * _RG_SCALE,
                                    self.r_c * _RG_SCALE, b)
            snd, rcv = self._knn_from_candidates(snd, rcv, pos.detach())
            if snd.numel() > self.max_edges:
                # Safety valve only: k-NN already bounds edges to k * n_elem
                # (<= 0.5M at the largest observed call, k=4). If it ever
                # binds, subsample DETERMINISTICALLY -- `torch.randperm` here
                # would give the backward a different edge set than the
                # forward under cfg.checkpoint, and would break same-seed
                # reproducibility at any setting.
                step = snd.numel() / float(self.max_edges)
                keep = (torch.arange(self.max_edges, device=snd.device,
                                     dtype=torch.float32) * step
                        ).long().clamp_(max=snd.numel() - 1)
                snd, rcv = snd[keep], rcv[keep]
        if snd.numel() == 0:
            return h
        rel = pos[snd] - pos[rcv]
        e0 = self.edge_enc(torch.cat(
            [rel / self.r_c, rel.norm(dim=-1, keepdim=True) / self.r_c], -1))
        if self.backbone == "gns":
            e = e0
            for blk in self.blocks:
                hf, e = blk(hf, e, snd, rcv)
        elif self.backbone in ("in", "nri"):
            for blk in self.blocks:
                hf = blk(hf, e0, snd, rcv)
        else:                                     # dpi
            part_enc, eff = hf, hf
            for blk in self.blocks:
                eff = blk(eff, part_enc, e0, snd, rcv)
            hf = eff
        return hf.reshape(shp)

    def head(self, pooled: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.post(torch.cat([pooled, cond], dim=-1))


def _graph_encoder_factory(bb: str):
    def make(elem_in, cond_in, hidden, vec_dim, elem_layers=2):
        return GraphSliceEncoder(elem_in, cond_in, hidden, vec_dim,
                                 elem_layers, backbone=bb)
    return make


# name -> encoder class; 'settransformer' / 'invariant' are reserved names
# without an implementation — register one via register_encoder().
ENCODERS: Dict[str, Optional[type]] = {
    "deepsets": DeepSetsSliceEncoder,
    "settransformer": None,
    "invariant": None,
    # GEM with each surrogate architecture as the slice encoder
    "gns": _graph_encoder_factory("gns"),
    "in": _graph_encoder_factory("in"),
    "nri": _graph_encoder_factory("nri"),
    "dpi": _graph_encoder_factory("dpi"),
}


def register_encoder(name: str, cls: type) -> None:
    """Register a slice-encoder class (must expose embed()/head() with the
    DeepSetsSliceEncoder signature and satisfy the eligibility conditions:
    variable-size set input, twice-differentiable, mean/attention pooling)."""
    ENCODERS[name.lower()] = cls


def _build_encoder(cfg: GEMv2Config, elem_in: int, cond_in: int) -> nn.Module:
    cls = ENCODERS.get(cfg.encoder)
    if cls is None:
        raise NotImplementedError(
            f"slice encoder {cfg.encoder!r} is a registered hook without an "
            f"implementation yet; register one via "
            f"models.encoders.register_encoder")
    enc = cls(elem_in, cond_in, cfg.hidden, cfg.vec_dim, cfg.elem_layers)
    if hasattr(enc, "knn"):            # deepsets has no k-NN
        enc.knn = int(cfg.slice_knn)
    return enc
