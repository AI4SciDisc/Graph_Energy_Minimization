"""GNS-family forward surrogate for Protect the Village (torch env).

A faithful Sanchez-Gonzalez-2020-style graph network surrogate of the MLS-MPM
forward dynamics, adapted to the PtV records:

* nodes = dynamic particles (+ analytic barrier boundary nodes, 57/unit, the
  SAME representation GEM's module factors and the dataset use);
* edges = radius graph rebuilt every step (grid-hash, pure torch — the kNN
  machinery lives only here, never in GEM);
* static world geometry (terrain / houses / basin dikes) is FIXED across the
  whole benchmark, so nodes carry absolute position + analytic terrain
  features and the network memorizes the fixed obstacles from data;
* four interchangeable message-passing backbones (``models/blocks.py``:
  "gns" | "in" | "nri" | "dpi") and two prediction modes:
    "1step"  predicts the next-frame acceleration; autoregressive rollout
             with random-walk noise injection at training time;
    "multi"  predicts the next H frames' cumulative displacements in one
             forward; chunked rollout (fewer autoregressive applications;
             particles born mid-chunk join at the next chunk boundary).

Rollouts are differentiable w.r.t. the design gamma (barrier nodes are an
analytic transform of gamma; edge sets are treated as constant per step,
gradients flow through edge/node features). The surrogate never produces a
reported number: designs are always re-run in the true simulator. The same
network is also usable as a frozen scene encoder (``encode_scene``,
``scene_embed.py``). This module holds the model, the rollout and the
checkpoint I/O; no surrogate trainer is shipped.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from benchmarks.ptv.spec import BOUNDARY_TEMPLATE
from models.blocks import _BACKBONES, _mlp, radius_graph

# world constants (must equal those of benchmarks/ptv/world.py)
BASE_H, PLATEAU_H = 0.075, 0.40
CHANNEL_DEPTH, CHANNEL_HALF_W = 0.085, 0.15
BARRIER_HALF_TH, BARRIER_HALF_H, EMBED = 0.021, 0.046, 0.016

N_MAT = 3          # engine codes: 0 water / 1 snow(goop) / 2 rock(sand)


def terrain_h(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Analytic base-valley terrain (torch, differentiable). No gullies —
    the benchmark's fixed world (the torch twin of world.make_terrain)."""
    t = ((x - 0.38) / 0.52).clamp(0.0, 1.0)
    out = BASE_H + PLATEAU_H * t * t * (3.0 - 2.0 * t)
    ramp = ((x - 0.28) / 0.45).clamp(0.0, 1.0)
    return out - CHANNEL_DEPTH * torch.exp(-((y - 0.5) / CHANNEL_HALF_W) ** 2) * ramp


def terrain_feats(pos: torch.Tensor) -> torch.Tensor:
    """[M, 3] (clearance, dh/dx, dh/dy) — analytic, differentiable."""
    x, y = pos[..., 0], pos[..., 1]
    h = terrain_h(x, y)
    eps = 4e-3
    dhx = (terrain_h(x + eps, y) - terrain_h(x - eps, y)) / (2 * eps)
    dhy = (terrain_h(x, y + eps) - terrain_h(x, y - eps)) / (2 * eps)
    return torch.stack([pos[..., 2] - h, dhx, dhy], dim=-1)


def boundary_nodes_torch(gamma: torch.Tensor) -> torch.Tensor:
    """gamma [K, 4] real-space rows (cx, cy, yaw_deg, half_len) ->
    [K * M, 3] barrier surface nodes; differentiable in every entry
    (mirrors DesignSpace.boundary_nodes / spec.BOUNDARY_TEMPLATE)."""
    tmpl = torch.as_tensor(BOUNDARY_TEMPLATE, dtype=gamma.dtype,
                           device=gamma.device)               # [M, 3]
    cx, cy, yaw, hl = gamma[:, 0], gamma[:, 1], gamma[:, 2], gamma[:, 3]
    a = torch.deg2rad(yaw)
    ca, sa = torch.cos(a), torch.sin(a)
    ex1 = terrain_h(cx - hl * ca, cy - hl * sa)
    ex2 = terrain_h(cx + hl * ca, cy + hl * sa)
    cz = torch.minimum(ex1, ex2) + BARRIER_HALF_H - EMBED
    he = torch.stack([hl,
                      torch.full_like(hl, BARRIER_HALF_TH),
                      torch.full_like(hl, BARRIER_HALF_H)], dim=-1)  # [K, 3]
    p = tmpl[None] * he[:, None, :]                           # [K, M, 3]
    px = p[..., 0] * ca[:, None] - p[..., 1] * sa[:, None] + cx[:, None]
    py = p[..., 0] * sa[:, None] + p[..., 1] * ca[:, None] + cy[:, None]
    pz = p[..., 2] + cz[:, None]
    return torch.stack([px, py, pz], dim=-1).reshape(-1, 3)


# ----------------------------------------------------------------------- #
# model (radius_graph, the SiLU _mlp, the four blocks and _BACKBONES: models/blocks.py)
# ----------------------------------------------------------------------- #
@dataclass
class GNSConfig:
    axis: str = "parts"
    mode: str = "1step"            # "1step" | "multi"
    backbone: str = "gns"          # "gns" | "in" | "nri" | "dpi"
    hidden: int = 128
    layers: int = 5
    r_c: float = 0.016
    c_hist: int = 3                # velocity history length
    h_multi: int = 10              # frames per "multi" forward
    noise_std: float = 0.0         # random-walk noise (set by the trainer)
    # normalization stats (set by the trainer; persisted in the ckpt)
    vel_std: float = 1.0
    acc_mean: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    acc_std: float = 1.0
    disp_mean: Tuple[Tuple[float, float, float], ...] = ()
    disp_std: Tuple[float, ...] = ()


class GNSSurrogate(nn.Module):
    # node feats: vel hist C*3 + material 1h 3 + type 1h 2 + terrain 3 + pos 3
    def __init__(self, cfg: GNSConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden
        n_in = cfg.c_hist * 3 + N_MAT + 2 + 3 + 3
        self.node_enc = _mlp(n_in, d, d)
        self.edge_enc = _mlp(7, d, d)
        bcls = _BACKBONES[cfg.backbone]
        self.blocks = nn.ModuleList(bcls(d) for _ in range(cfg.layers))
        n_out = 3 if cfg.mode == "1step" else 3 * cfg.h_multi
        self.dec = _mlp(d, d, n_out, ln=False)

    def forward(self, pos: torch.Tensor, vel_hist: torch.Tensor,
                mat_1h: torch.Tensor, type_1h: torch.Tensor,
                senders: torch.Tensor, receivers: torch.Tensor
                ) -> torch.Tensor:
        """pos [M,3]; vel_hist [M,C,3] (raw units); mat/type one-hots.
        Returns normalized predictions for ALL nodes (caller masks)."""
        cfg = self.cfg
        vh = (vel_hist / max(cfg.vel_std, 1e-9)).reshape(pos.shape[0], -1)
        feats = torch.cat([vh, mat_1h, type_1h, terrain_feats(pos) * 10.0,
                           pos], dim=-1)
        h = self.node_enc(feats)
        d = pos[senders] - pos[receivers]
        dist = d.norm(dim=-1, keepdim=True)
        dv = vel_hist[senders, -1] - vel_hist[receivers, -1]
        e = self.edge_enc(torch.cat([d / cfg.r_c, dist / cfg.r_c,
                                     dv / max(cfg.vel_std, 1e-9)], dim=-1))
        # backbone dispatch:
        # gns evolves edge state; in/nri reuse the static edge encoding;
        # dpi propagates effects against fixed particle/relation encodings.
        if cfg.backbone == "gns":
            for blk in self.blocks:
                h, e = blk(h, e, senders, receivers)
        elif cfg.backbone in ("in", "nri"):
            for blk in self.blocks:
                h = blk(h, e, senders, receivers)
        else:                                     # dpi
            part_enc, eff = h, h
            for blk in self.blocks:
                eff = blk(eff, part_enc, e, senders, receivers)
            h = eff
        return self.dec(h)

    @torch.no_grad()
    def encode_scene(self, pos: torch.Tensor, vel_hist: torch.Tensor,
                     mat_1h: torch.Tensor, type_1h: torch.Tensor,
                     senders: torch.Tensor, receivers: torch.Tensor
                     ) -> torch.Tensor:
        """Mean-pooled node embedding before the decoder: this backbone's own
        learned representation of a scene, usable as frozen scene
        conditioning.  Same graph and features as forward()."""
        cfg = self.cfg
        vh = (vel_hist / max(cfg.vel_std, 1e-9)).reshape(pos.shape[0], -1)
        feats = torch.cat([vh, mat_1h, type_1h, terrain_feats(pos) * 10.0,
                           pos], dim=-1)
        h = self.node_enc(feats)
        d = pos[senders] - pos[receivers]
        dist = d.norm(dim=-1, keepdim=True)
        dv = vel_hist[senders, -1] - vel_hist[receivers, -1]
        e = self.edge_enc(torch.cat([d / cfg.r_c, dist / cfg.r_c,
                                     dv / max(cfg.vel_std, 1e-9)], dim=-1))
        if cfg.backbone == "gns":
            for blk in self.blocks:
                h, e = blk(h, e, senders, receivers)
        elif cfg.backbone in ("in", "nri"):
            for blk in self.blocks:
                h = blk(h, e, senders, receivers)
        else:
            part_enc, eff = h, h
            for blk in self.blocks:
                eff = blk(eff, part_enc, e, senders, receivers)
            h = eff
        return h.mean(0)


# ----------------------------------------------------------------------- #
# rollout
# ----------------------------------------------------------------------- #
def _floor_clamp(pos: torch.Tensor, r0: float = 0.004) -> torch.Tensor:
    h = terrain_h(pos[..., 0], pos[..., 1]) + r0
    z = torch.maximum(pos[..., 2], h)
    return torch.cat([pos[..., :2].clamp(0.0, 1.0),
                      z[..., None].clamp(0.0, 1.0)], dim=-1)


def rollout(model: GNSSurrogate,
            spawn_pos: torch.Tensor,      # [B, N, 3]
            spawn_vel: torch.Tensor,      # [B, N, 3]
            active: torch.Tensor,         # [T] int64 cumulative counts
            mat_1h: torch.Tensor,         # [B, N, N_MAT]
            gamma: Optional[torch.Tensor],  # [B, K, 4] real-space or None
            T: int,
            grad_ckpt: bool = False) -> torch.Tensor:
    """Batched surrogate rollout -> positions [T, B, N, 3].

    Frame 0 = spawn/pinned state. Particle i activates at the first frame t
    with i < active[t] (birth-ordered); before that it sits pinned at spawn
    and outside the graph. Barrier nodes come from gamma via the analytic
    template (differentiable). ``grad_ckpt`` recomputes the network (and
    the edge sets) in backward, which makes backpropagation through
    hundreds of frames fit in memory.
    """
    cfg = model.cfg
    dev = spawn_pos.device
    B, N, _ = spawn_pos.shape
    C = cfg.c_hist
    tb = torch.searchsorted(active, torch.arange(N, device=dev),
                            right=True)                     # birth frame [N]
    x = _floor_clamp(spawn_pos)
    vel_hist = spawn_vel[:, :, None, :].expand(B, N, C, 3).contiguous()

    n_bar = 0
    bar = None
    if gamma is not None and gamma.shape[1] > 0:
        bar = torch.stack([boundary_nodes_torch(g) for g in gamma])  # [B,Kb,3]
        n_bar = bar.shape[1]
    bidx = torch.arange(B, device=dev)
    z_mat = torch.zeros(B, n_bar, N_MAT, device=dev, dtype=mat_1h.dtype)
    step_h = 1 if cfg.mode == "1step" else cfg.h_multi

    def net_step(p_all_flat, vh_flat, m1h_flat, t1h_flat, batch_flat):
        with torch.no_grad():
            s, r = radius_graph(p_all_flat.detach(), cfg.r_c, batch_flat)
        return model(p_all_flat, vh_flat, m1h_flat, t1h_flat, s, r)

    out: List[torch.Tensor] = [x]
    t = 0
    while t < T - 1:
        n_emit = min(step_h, T - 1 - t)
        act = tb <= t                                        # [N] active now
        if not bool(act.any()):
            out.extend([x] * n_emit)
            t += n_emit
            continue
        ia = torch.nonzero(act, as_tuple=False)[:, 0]        # [Na]
        Na = int(ia.shape[0])
        p_dyn = x[:, ia]                                     # [B, Na, 3]
        p_all = torch.cat([p_dyn, bar], dim=1) if n_bar else p_dyn
        Mn = p_all.shape[1]
        flat = p_all.reshape(B * Mn, 3)
        batch = bidx[:, None].expand(B, Mn).reshape(-1)
        vh = vel_hist[:, ia]
        if n_bar:
            vh = torch.cat([vh, torch.zeros(B, n_bar, C, 3, device=dev,
                                            dtype=vh.dtype)], dim=1)
        vh_flat = vh.reshape(B * Mn, C, 3)
        m1h = torch.cat([mat_1h[:, ia], z_mat], dim=1).reshape(B * Mn, N_MAT)
        t1h = torch.zeros(B, Mn, 2, device=dev, dtype=x.dtype)
        t1h[:, :Na, 0] = 1.0
        t1h[:, Na:, 1] = 1.0
        t1h = t1h.reshape(B * Mn, 2)
        if grad_ckpt:
            pred = checkpoint(net_step, flat, vh_flat, m1h, t1h, batch,
                              use_reentrant=False)
        else:
            pred = net_step(flat, vh_flat, m1h, t1h, batch)
        pred = pred.reshape(B, Mn, -1)[:, :Na]               # dynamic only

        if cfg.mode == "1step":
            am = flat.new_tensor(cfg.acc_mean)
            acc = pred * cfg.acc_std + am
            v_new = vel_hist[:, ia, -1] + acc
            x_new = _floor_clamp(p_dyn + v_new)
            v_new = x_new - p_dyn
            x = x.index_copy(1, ia, x_new)
            vel_hist = vel_hist.index_copy(
                1, ia, torch.cat([vel_hist[:, ia, 1:],
                                  v_new[:, :, None, :]], dim=2))
            out.append(x)
            t += 1
        else:
            dm = flat.new_tensor(cfg.disp_mean)              # [H, 3]
            dstd = flat.new_tensor(cfg.disp_std)             # [H]
            disp = (pred.reshape(B, Na, cfg.h_multi, 3)
                    * dstd[None, None, :, None] + dm[None, None])
            xs = _floor_clamp(p_dyn[:, :, None, :] + disp)   # [B, Na, H, 3]
            for hh in range(n_emit):
                x = x.index_copy(1, ia, xs[:, :, hh])
                out.append(x)
            v_last = xs[:, :, n_emit - 1] - (
                xs[:, :, n_emit - 2] if n_emit >= 2 else p_dyn)
            vel_hist = vel_hist.index_copy(
                1, ia, torch.cat([vel_hist[:, ia, 1:],
                                  v_last[:, :, None, :]], dim=2))
            t += n_emit
    return torch.stack(out)                                  # [T, B, N, 3]


# ----------------------------------------------------------------------- #
# persistence
# ----------------------------------------------------------------------- #
def save_gns(path: Path, model: GNSSurrogate, extra: Optional[Dict] = None
             ) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"cfg": dataclasses.asdict(model.cfg),
               "state": model.state_dict(), "extra": extra or {}}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_gns(path: Path, device: str = "cpu") -> GNSSurrogate:
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg_d = dict(payload["cfg"])
    cfg_d["disp_std"] = tuple(cfg_d.get("disp_std", ()))
    cfg_d["disp_mean"] = tuple(tuple(v) for v in cfg_d.get("disp_mean", ()))
    cfg_d["acc_mean"] = tuple(cfg_d.get("acc_mean", (0.0, 0.0, 0.0)))
    model = GNSSurrogate(GNSConfig(**cfg_d)).to(device)
    model.load_state_dict(payload["state"])
    model.eval()
    return model


# ----------------------------------------------------------------------- #
# surrogate presets -> GNSConfig (models/ never imports this benchmark, so the PtV benchmark realises its
# surrogate presets -- benchmarks/ptv/benchmark.py registers the family builder with models.registry)
# ----------------------------------------------------------------------- #
def surrogate_config(fields, **overrides) -> GNSConfig:
    """GNSConfig from a surrogate preset's fields (``models.registry.preset_fields``: backbone = preset.encoder, hidden,
    then preset.extra, e.g. layers 7 / r_c 0.016 for ``<BACKBONE>-128x7``) with ``overrides`` on top. Unknown field
    names raise ValueError naming the valid fields.

    A checkpoint config WITHOUT ``backbone`` is a loader concern: ``load_gns`` and the PtV checkpoint loader
    (``PtVBenchmark``) fill the GNSConfig default "gns"."""
    kw = dict(fields)
    kw.update(overrides)
    names = {f.name for f in dataclasses.fields(GNSConfig)}
    bad = sorted(set(kw) - names)
    if bad:
        raise ValueError(f"unknown GNSConfig field(s) {bad}; fields: {sorted(names)}")
    return GNSConfig(**kw)
