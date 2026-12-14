"""Frozen scene conditioning: a trained surrogate backbone as a scene encoder.

Every PtV instance is a different scene.  A trained surrogate
(``gns.GNSSurrogate``) can serve as a frozen scene encoder: the backbone
runs its message passing on the radius graph of the scene's initial particle
state and the mean-pooled node embedding becomes a per-scene vector, e.g.
the ``scene_dim > 0`` conditioning of the GEMv2 energy
(``benchmarks/ptv/gem_v2.py``).

The embedding is design-independent by construction (it is computed from the
initial particle state only) and frozen, so it reuses the representation the
surrogate already learned.  It differs per backbone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from models.blocks import radius_graph

C_HIST = 3          # velocity-history length the surrogates expect


@torch.no_grad()
def embed_scene(model, pos0: np.ndarray, vel0: np.ndarray,
                mat: np.ndarray, device: str,
                n_sub: int = 4000,
                rng: Optional[np.random.Generator] = None) -> torch.Tensor:
    """Mean-pooled backbone embedding of one scene's initial state -> [d]."""
    N = pos0.shape[0]
    if rng is None:
        rng = np.random.default_rng(0)
    idx = (np.arange(N) if N <= n_sub
           else np.sort(rng.choice(N, size=n_sub, replace=False)))
    p = torch.from_numpy(np.ascontiguousarray(pos0[idx])).float().to(device)
    v = torch.from_numpy(np.ascontiguousarray(vel0[idx])).float().to(device)
    vh = v[:, None, :].expand(-1, C_HIST, -1).contiguous()
    m = torch.from_numpy(mat[idx].astype(np.int64)).to(device)
    m1h = torch.zeros(len(idx), 3, device=device)
    m1h[torch.arange(len(idx), device=device), m.clamp(0, 2)] = 1.0
    t1h = torch.zeros(len(idx), 2, device=device)
    t1h[:, 0] = 1.0                                   # all dynamic particles
    snd, rcv = radius_graph(p, model.cfg.r_c)
    return model.encode_scene(p, vh, m1h, t1h, snd, rcv).detach()


@torch.no_grad()
def embed_record(model, npz_path: Path, device: str, n_sub: int = 4000,
                 rng: Optional[np.random.Generator] = None
                 ) -> Optional[torch.Tensor]:
    """Scene embedding of a stored record, from its frame-0 state."""
    try:
        z = np.load(npz_path)
        P, mat = z["positions"], z["material"]
    except (OSError, KeyError):
        return None
    if P.shape[0] < 2:
        return None
    return embed_scene(model, P[0], P[1] - P[0], mat, device, n_sub, rng)
