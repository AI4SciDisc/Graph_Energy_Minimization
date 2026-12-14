"""models.blocks -- the message-passing blocks of the four surrogate backbones.

    radius_graph   grid-hash radius graph (pure torch, GPU-friendly)
    _mlp           the SiLU MLP of the surrogate stack, LayerNorm-terminated (NOT the zero-init ``_mlp`` of
                   models/encoders.py: a different layout and init)
    GNSBlock / INBlock / NRIBlock / DPIBlock, _BACKBONES
    MPStack        ``layers`` blocks of one backbone plus the backbone dispatch (GNSSurrogate and GraphSliceEncoder
                   spell the same dispatch out themselves)

Users: the PtV forward surrogate (benchmarks/ptv/backbones/gns.py) and the GEM graph slice encoders
(models/encoders.py). Layering: stdlib + torch only (no ``import gem``); kept to the torch 1.13 API and py3.9 syntax.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


# ----------------------------------------------------------------------- #
# radius graph via grid hash (pure torch, GPU-friendly)
# ----------------------------------------------------------------------- #
def radius_graph(pos: torch.Tensor, r: float,
                 batch: Optional[torch.Tensor] = None,
                 max_per_cell: int = 64,
                 pt_chunk: int = 131072) -> Tuple[torch.Tensor, torch.Tensor]:
    """(senders, receivers) with ||p_s - p_r|| <= r, s != r, both directions.

    Grid-hash: bucket points into r-sized cells, scan the 27 neighbour
    cells. ``batch`` [M] int64 keeps candidate sets disjoint (union graphs).
    Cells overflowing ``max_per_cell`` drop the excess.
    """
    M = pos.shape[0]
    dev = pos.device
    if batch is None:
        batch = torch.zeros(M, dtype=torch.int64, device=dev)
    nc = int(math.ceil(1.2 / r)) + 4
    cell = ((pos + r) / r).floor().long().clamp_(0, nc - 1)   # margin >= 1
    key = ((batch * nc + cell[:, 0]) * nc + cell[:, 1]) * nc + cell[:, 2]

    order = torch.argsort(key)
    ks = key[order]
    uniq, inv_sorted, counts = torch.unique_consecutive(
        ks, return_inverse=True, return_counts=True)
    first = torch.zeros_like(counts)
    first[1:] = torch.cumsum(counts, 0)[:-1]
    rank = torch.arange(M, device=dev) - first[inv_sorted]
    table = torch.full((uniq.shape[0], max_per_cell), -1,
                       dtype=torch.int64, device=dev)
    ok = rank < max_per_cell
    table[inv_sorted[ok], rank[ok]] = order[ok]
    key_of_point = torch.empty_like(key)
    key_of_point.copy_(key)

    offs = torch.tensor([(ox * nc + oy) * nc + oz
                         for ox in (-1, 0, 1) for oy in (-1, 0, 1)
                         for oz in (-1, 0, 1)], dtype=torch.int64, device=dev)
    send: List[torch.Tensor] = []
    recv: List[torch.Tensor] = []
    for lo in range(0, M, pt_chunk):
        hi = min(lo + pt_chunk, M)
        k_i = key_of_point[lo:hi]
        p_i = pos[lo:hi]
        idx_i = torch.arange(lo, hi, device=dev)[:, None]
        for off in offs:
            nk = k_i + off
            j = torch.searchsorted(uniq, nk).clamp(max=uniq.shape[0] - 1)
            hit = uniq[j] == nk
            cand = torch.where(hit[:, None], table[j],
                               table.new_full((1, 1), -1))
            valid = cand >= 0
            cnd = cand.clamp(min=0)
            d2 = (pos[cnd] - p_i[:, None, :]).pow(2).sum(-1)
            keep = valid & (d2 <= r * r) & (cnd != idx_i)
            if bool(keep.any()):
                send.append(cnd[keep])
                recv.append(idx_i.expand_as(cnd)[keep])
    if not send:
        e = torch.zeros(0, dtype=torch.int64, device=dev)
        return e, e
    return torch.cat(send), torch.cat(recv)


# ----------------------------------------------------------------------- #
# the four surrogate backbones' blocks (+ their SiLU MLP)
# ----------------------------------------------------------------------- #
def _mlp(i: int, h: int, o: int, ln: bool = True) -> nn.Sequential:
    layers = [nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
              nn.Linear(h, o)]
    if ln:
        layers.append(nn.LayerNorm(o))
    return nn.Sequential(*layers)


class GNSBlock(nn.Module):
    """GraphNetLayer: residual edge/node updates, LayerNorm-terminated,
    plain-sum aggregation (Sanchez-Gonzalez 2020)."""

    def __init__(self, d: int):
        super().__init__()
        self.edge_mlp = _mlp(3 * d, d, d)
        self.node_mlp = _mlp(2 * d, d, d)

    def forward(self, h, e, s, r):
        e = e + self.edge_mlp(torch.cat([e, h[s], h[r]], dim=-1))
        agg = torch.zeros_like(h)
        agg.index_add_(0, r, e)
        h = h + self.node_mlp(torch.cat([h, agg], dim=-1))
        return h, e


class INBlock(nn.Module):
    """Interaction Network block (Battaglia 2016): relations are STATIC
    attributes — the fixed edge encoding is reused every round, no
    persistent edge state; node residual retained for stack stability."""

    def __init__(self, d: int):
        super().__init__()
        self.edge_mlp = _mlp(3 * d, d, d)
        self.node_mlp = _mlp(2 * d, d, d)

    def forward(self, h, e0, s, r):
        if s.shape[0] == 0:
            return h + self.node_mlp(torch.cat([h, torch.zeros_like(h)],
                                               dim=-1))
        msg = self.edge_mlp(torch.cat([e0, h[s], h[r]], dim=-1))
        agg = torch.zeros_like(h)
        agg.index_add_(0, r, msg)
        return h + self.node_mlp(torch.cat([h, agg], dim=-1))


class NRIBlock(nn.Module):
    """Neural Relational Inference block (Kipf 2018): K latent edge types
    inferred per edge (continuous relaxation) modulate K per-type message
    MLPs; node update with residual."""

    def __init__(self, d: int, n_edge_types: int = 2):
        super().__init__()
        self.n_edge_types = n_edge_types
        self.enc = _mlp(3 * d, d, n_edge_types, ln=False)
        self.msg = nn.ModuleList(_mlp(2 * d, d, d)
                                 for _ in range(n_edge_types))
        self.node_mlp = _mlp(2 * d, d, d)

    def forward(self, h, e0, s, r):
        if s.shape[0] == 0:
            return h + self.node_mlp(torch.cat([h, torch.zeros_like(h)],
                                               dim=-1))
        pre = torch.cat([h[s], h[r]], dim=-1)
        z = torch.softmax(self.enc(torch.cat([pre, e0], dim=-1)), dim=-1)
        agg = torch.zeros_like(h)
        for i in range(self.n_edge_types):
            agg.index_add_(0, r, self.msg[i](pre) * z[..., i:i + 1])
        return h + self.node_mlp(torch.cat([h, agg], dim=-1))


class DPIBlock(nn.Module):
    """DPI-Net propagation round (Li 2019): relation propagator over
    (static relation encoding, receiver/sender effects), aggregation, then
    a particle propagator with residual over (static particle encoding,
    aggregate) — stacking L blocks is DPI's pstep loop."""

    def __init__(self, d: int):
        super().__init__()
        self.rel_prop = _mlp(3 * d, d, d)
        self.par_prop = _mlp(2 * d, d, d)

    def forward(self, eff, part_enc, e0, s, r):
        if s.shape[0] == 0:
            return eff + self.par_prop(torch.cat(
                [part_enc, torch.zeros_like(eff)], dim=-1))
        eff_rel = self.rel_prop(torch.cat([e0, eff[r], eff[s]], dim=-1))
        agg = torch.zeros_like(eff)
        agg.index_add_(0, r, eff_rel)
        return eff + self.par_prop(torch.cat([part_enc, agg], dim=-1))


_BACKBONES = {"gns": GNSBlock, "in": INBlock, "nri": NRIBlock,
              "dpi": DPIBlock}


class MPStack(nn.Module):
    """``layers`` message-passing blocks of ONE surrogate backbone plus the backbone dispatch.

        gns       evolves an edge state           h, e = blk(h, e, senders, receivers)
        in, nri   reuse the static edge encoding  h = blk(h, e, senders, receivers)
        dpi       propagates effects against the  eff = blk(eff, h0, e, senders, receivers), h0 = the input encoding
                  fixed particle encoding

    ``forward(h, e, senders, receivers) -> h`` returns the node features after the last block. The parameters live in
    ``self.blocks`` (state_dict keys ``blocks.<i>.*``), the layout of GNSSurrogate.blocks and GraphSliceEncoder.blocks,
    so their state loads into an MPStack, which computes the same features as those classes' own dispatch."""

    def __init__(self, backbone: str, d: int, layers: int):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"unknown backbone {backbone!r}; choose one of {sorted(_BACKBONES)}")
        if int(layers) < 1:
            raise ValueError(f"layers must be >= 1, got {layers}")
        self.backbone = backbone
        self.blocks = nn.ModuleList(_BACKBONES[backbone](d) for _ in range(int(layers)))

    def forward(self, h: torch.Tensor, e: torch.Tensor, senders: torch.Tensor,
                receivers: torch.Tensor) -> torch.Tensor:
        if self.backbone == "gns":
            for blk in self.blocks:
                h, e = blk(h, e, senders, receivers)
        elif self.backbone in ("in", "nri"):
            for blk in self.blocks:
                h = blk(h, e, senders, receivers)
        else:                                     # dpi
            part_enc, eff = h, h
            for blk in self.blocks:
                eff = blk(eff, part_enc, e, senders, receivers)
            h = eff
        return h
