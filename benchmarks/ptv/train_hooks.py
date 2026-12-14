"""Protect the Village -- the training-side hooks of the benchmark (``gem.benchmark.TrainHooks``). Env: gem.

    RecordEntry / PtVPipeline      the manifest-driven record sampler with its LRU cache
    terrain_height                 the analytic terrain height fn (taichi import stays lazy)
    _neg_*                         the five InfoNCE negatives families
    load_scene_emb                 the frozen scene-vector table + whitening
    PtVWindow                      gem.benchmark.Window + the PtV extras the negatives need (the numpy window view,
                                   the encoded design, K / regime, the subsample pool)
    PtVTrainHooks                  noise_x / noise_z (gem.diffusion.noise_window / noise_gamma), negatives, loss_terms =
                                   [dsm_x, dsm_z(w_d), info_nce(w=nce, temp)], and the data seam gem.train.Trainer reads
                                   (sample_record / window / subsample_pool / log_fields / row_keys / io_stats / describe)

Layering: gem.*, benchmarks.ptv.*, numpy / torch; the record I/O (benchmarks/ptv/io.py) and the world geometry
(benchmarks/ptv/design_space.world) are imported lazily.
"""
from __future__ import annotations

import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from gem.benchmark import LossTerm, Window
from gem import diffusion as DF
from benchmarks.ptv.benchmark import WINDOW_H

__all__ = [
    "RecordEntry", "PtVPipeline", "terrain_height", "load_scene_emb", "PtVWindow", "PtVTrainHooks", "NEGATIVE_FAMILIES",
    "_neg_temporal_shuffle", "_neg_terrain_sink", "_neg_local_corrupt", "_neg_wrong_design", "_neg_unit_swap",
]

NEGATIVE_FAMILIES: Tuple[str, ...] = ("wrong_design", "temporal_shuffle", "terrain_sink", "local_corrupt", "unit_swap")


def _io():
    """benchmarks/ptv/io.py (numpy only): record loading, manifests, WindowView. Lazy."""
    from benchmarks.ptv import io as IO
    return IO


# ----------------------------------------------------------------------- #
# data pipeline
# ----------------------------------------------------------------------- #
class RecordEntry:
    """One cached record: arrays + encoded design + precomputed StaticCtx."""

    __slots__ = ("scene_id", "regime", "positions", "active", "K",
                 "gamma_z", "gmask", "window_starts", "static")

    def __init__(self, scene_id, regime, positions, active, K,
                 gamma_z, gmask, window_starts, static):
        self.scene_id = scene_id
        self.regime = regime
        self.positions = positions
        self.active = active
        self.K = K
        self.gamma_z = gamma_z
        self.gmask = gmask
        self.window_starts = window_starts
        self.static = static


class PtVPipeline:
    """Manifest-driven record sampler with an LRU cache of RecordEntry.

    ``build_static`` runs once per cached record (the LRU bounds both the
    decompressed positions memory and StaticCtx device memory).
    """

    def __init__(self, root: str, axis: str, regimes: Tuple[str, ...],
                 model, ds, device: str,
                 limit_records: int = 0, lru: int = 32,
                 scene_emb: Optional[Dict[str, np.ndarray]] = None):
        IO = _io()
        self.root, self.axis, self.regimes = root, axis, regimes
        # sid -> already-whitened frozen scene vector; None disables the
        # side-input conditioning (the paper's model)
        self.scene_emb = scene_emb
        self.model, self.ds, self.device = model, ds, device
        self.lru = int(lru)
        rows = [r for r in IO.iter_manifest(IO.manifest_path(root, axis))
                if r["regime"] in regimes]
        if not rows:
            raise SystemExit(f"no manifest rows for axis={axis} regimes={regimes}")
        if limit_records and limit_records < len(rows):
            # round-robin across regimes so a tiny smoke still sees every regime
            by_reg = {rg: [r for r in rows if r["regime"] == rg] for rg in regimes}
            picked, i = [], 0
            while len(picked) < limit_records:
                got = False
                for rg in regimes:
                    if i < len(by_reg[rg]) and len(picked) < limit_records:
                        picked.append(by_reg[rg][i])
                        got = True
                if not got:
                    break
                i += 1
            rows = picked
        self.rows = rows
        self.cache: "OrderedDict[str, RecordEntry]" = OrderedDict()
        self.load_time = 0.0
        self.static_time = 0.0
        self.n_loads = 0
        # rolling gamma buffer for the wrong-design NCE negative
        self.gamma_buffer: deque = deque(maxlen=16)

    def sample(self, rng: np.random.Generator) -> RecordEntry:
        row = self.rows[int(rng.integers(len(self.rows)))]
        return self.get(row)

    def get(self, row: Dict) -> RecordEntry:
        IO = _io()
        sid = row["scene_id"]
        ent = self.cache.get(sid)
        if ent is not None:
            self.cache.move_to_end(sid)
            return ent
        t0 = time.perf_counter()
        base = IO.record_dir(self.root, self.axis, row["regime"]) / f"{sid}.npz"
        rec = IO.load_record(base)
        t1 = time.perf_counter()
        gamma_z, gmask = self.ds.encode(rec.spec.gamma)
        scene = {
            "axis": self.axis,
            "material": rec.material,
            "rheology": rec.spec.disaster.get("rheology"),
            "k_max": self.ds.k_max,
            "horizon": int(rec.spec.horizon),
            "active": rec.active,
        }
        if self.scene_emb is not None:
            v = self.scene_emb.get(sid)
            if v is None:
                raise KeyError(
                    f"no scene embedding for {sid}; the table was built from a "
                    f"different manifest than this run is training on")
            scene["scene_vec"] = v
        static = self.model.build_static(scene).to(self.device)
        t2 = time.perf_counter()
        ent = RecordEntry(
            scene_id=sid, regime=row["regime"],
            positions=rec.positions, active=rec.active.astype(np.int64),
            K=int(rec.spec.K), gamma_z=gamma_z, gmask=gmask,
            window_starts=IO.WindowView(rec).starts, static=static)
        self.load_time += t1 - t0
        self.static_time += t2 - t1
        self.n_loads += 1
        self.cache[sid] = ent
        while len(self.cache) > self.lru:
            self.cache.popitem(last=False)
        if ent.K > 0:
            self.gamma_buffer.append((sid, gamma_z.copy(), gmask.copy(), ent.K))
        return ent


_H_FN = None


def terrain_height():
    """Analytic terrain height fn (torch-env safe: taichi import is lazy)."""
    global _H_FN
    if _H_FN is None:
        from benchmarks.ptv.design_space import world
        _H_FN = world().make_terrain()
    return _H_FN


def load_scene_emb(path: str) -> Tuple[Dict[str, np.ndarray], Dict]:
    """Load precomputed frozen scene vectors and WHITEN them here.

    ``path`` is an npz with ``emb`` [n, d], ``mu`` / ``sd`` [d] and ``sid`` [n].
    The statistics travel with the table and are computed over the training
    regimes only, so held-out scenes get the identical transform. They are
    also written into GEMv2Config (``scene_stats``), which is what the
    checkpoint stores, so inference whitens with the training statistics.
    """
    z = np.load(path, allow_pickle=False)
    mu, sd = z["mu"].astype(np.float32), z["sd"].astype(np.float32)
    emb = (z["emb"].astype(np.float32) - mu) / sd
    table = {str(s): emb[i] for i, s in enumerate(z["sid"])}
    meta = {"dim": int(emb.shape[1]), "mu": mu, "sd": sd,
            "n": int(emb.shape[0])}
    return table, meta


# ----------------------------------------------------------------------- #
# InfoNCE negatives (docs/method.md §3)
# ----------------------------------------------------------------------- #
def _neg_temporal_shuffle(Xw: np.ndarray, rng) -> np.ndarray:
    return Xw[rng.permutation(Xw.shape[0])]


def _neg_terrain_sink(Xw: np.ndarray, idx: np.ndarray, rng,
                      frac: float = 0.25, depth: float = 0.03) -> np.ndarray:
    """Translate a subset of the sampled particles under the terrain surface."""
    h = terrain_height()
    pick = idx[rng.random(idx.shape[0]) < frac]
    if pick.size == 0:
        pick = idx[:1]
    X = Xw.copy()
    X[:, pick, 2] = h(X[:, pick, 0], X[:, pick, 1]).astype(np.float32) - depth
    return X


def _neg_local_corrupt(Xw: np.ndarray, idx: np.ndarray, rng,
                       frac: float = 0.10, scale: float = 0.03) -> np.ndarray:
    """Perturb whole window trajectories of a subset of sampled particles."""
    pick = idx[rng.random(idx.shape[0]) < frac]
    if pick.size == 0:
        pick = idx[:1]
    X = Xw.copy()
    X[:, pick, :] += scale * rng.standard_normal(
        X[:, pick, :].shape).astype(np.float32)
    return X


def _neg_wrong_design(ent, pipe, ds, rng) -> Tuple[np.ndarray, np.ndarray]:
    """Swap in a gamma from another record (batch-swap analogue); fall back
    to a fresh uniform valid design when no foreign gamma is buffered.
    ``ent`` is anything with ``scene_id`` and ``K`` (a RecordEntry or a PtVWindow)."""
    for sid, gz, gmask, _K in reversed(pipe.gamma_buffer):
        if sid != ent.scene_id:
            return gz, gmask
    K = max(1, ent.K)
    return ds.encode(ds.sample(rng, K))


def _neg_unit_swap(gz: np.ndarray, gmask: np.ndarray
                   ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """gamma_k swapped between units (needs K >= 2)."""
    act = np.nonzero(gmask)[0]
    if act.size < 2:
        return None
    g = gz.copy()
    g[act] = gz[np.roll(act, 1)]
    return g, gmask


# ----------------------------------------------------------------------- #
# the Window and the hooks
# ----------------------------------------------------------------------- #
@dataclass
class PtVWindow(Window):
    """gem.benchmark.Window (static, X [H,N,3], t0, z [k_max,5], zmask, x_noised = spawned rows [H,N], z_noised_cols =
    all True, record_id = scene_id) + what the PtV negatives and logs need: the numpy window view ``X_np`` (the
    negatives are built in numpy), the encoded design arrays, K / regime, and ``n_pool`` = particles spawned
    at the window's last frame (the pool gem.train.micro_step subsamples from)."""
    X_np: Any = None
    gamma_z_np: Any = None
    gmask_np: Any = None
    K: int = 0
    regime: str = ""
    n_pool: int = 0
    ent: Any = field(default=None, repr=False)

    @property
    def scene_id(self) -> str:
        return self.record_id


class PtVTrainHooks:
    """gem.benchmark.TrainHooks for Protect the Village + the data seam of gem.train.Trainer (its module docstring)."""

    row_keys: Tuple[str, ...] = ("regime", "K")

    def __init__(self, pipe: PtVPipeline, ds, device: str = "cpu", *, w_dsm: float = 1.0, w_nce: float = 0.5,
                 nce_temp: float = 1.0):
        self.pipe, self.ds, self.device = pipe, ds, str(device)
        self.w_dsm, self.w_nce, self.nce_temp = float(w_dsm), float(w_nce), float(nce_temp)
        self._terms = [
            LossTerm("dsm_x", weight=1.0),                                   # DSM on the trajectory block
            LossTerm("dsm_z", weight=self.w_dsm),                            # w_d * DSM on the design block
            LossTerm("info_nce", weight=self.w_nce, temp=self.nce_temp, negatives="all"),   # all five families
        ]

    # -- TrainHooks (gem.benchmark) -------------------------------------------------------------------------
    def loss_terms(self) -> Sequence[LossTerm]:
        return list(self._terms)

    def noise_x(self, w: Window, sqrt_a, sigma, eps):
        return DF.noise_window(w.X, w.x_noised, sqrt_a, sigma, eps)

    def noise_z(self, w: Window, sqrt_a, sigma, eps):
        return DF.noise_gamma(w.z, w.zmask, sqrt_a, sigma, eps)

    def negatives(self, family: str, w: Window, rng, idx: Optional[np.ndarray] = None
                  ) -> List[Tuple[Any, Any, Any]]:
        """``[(X_c, z_c, zmask_c), ...]`` on the device, in the order of NEGATIVE_FAMILIES: wrong design, temporal
        shuffle, terrain sink, local corruption, unit swap (K >= 2 only). ``family`` = "all" or a comma-separated
        subset of NEGATIVE_FAMILIES (built in the order given, so the rng draw order follows it). ``idx`` = the
        subsampled particle set the terrain-sink / local-corruption negatives act on (default: all particles)."""
        import torch
        fams = NEGATIVE_FAMILIES if family in (None, "", "all") else tuple(f.strip() for f in family.split(","))
        bad = [f for f in fams if f not in NEGATIVE_FAMILIES]
        if bad:
            raise ValueError("unknown PtV negatives family %s (choose from %s)" % (bad, NEGATIVE_FAMILIES))
        if idx is None:
            idx = np.arange(int(w.X.shape[1]), dtype=np.int64)
        dev = self.device
        Xw_np = w.X_np if getattr(w, "X_np", None) is not None else w.X.detach().cpu().numpy()
        gz_np = w.gamma_z_np if getattr(w, "gamma_z_np", None) is not None else w.z.detach().cpu().numpy()
        gm_np = w.gmask_np if getattr(w, "gmask_np", None) is not None else w.zmask.detach().cpu().numpy()

        def to_t(a):
            return torch.from_numpy(np.ascontiguousarray(a)).to(dev)

        negs: List[Tuple[Any, Any, Any]] = []
        for f in fams:
            if f == "wrong_design":
                wg, wm = _neg_wrong_design(w, self.pipe, self.ds, rng)
                negs.append((w.X, to_t(wg), to_t(wm)))
            elif f == "temporal_shuffle":
                negs.append((to_t(_neg_temporal_shuffle(Xw_np, rng)), w.z, w.zmask))
            elif f == "terrain_sink":
                negs.append((to_t(_neg_terrain_sink(Xw_np, idx, rng)), w.z, w.zmask))
            elif f == "local_corrupt":
                negs.append((to_t(_neg_local_corrupt(Xw_np, idx, rng)), w.z, w.zmask))
            elif f == "unit_swap":
                sw = _neg_unit_swap(gz_np, gm_np)
                if sw is not None:
                    negs.append((w.X, torch.from_numpy(sw[0]).to(dev), torch.from_numpy(sw[1]).to(dev)))
        return negs

    # -- data seam (gem.train.Trainer) ----------------------------------------------------------------------
    def sample_record(self, rng) -> RecordEntry:
        return self.pipe.sample(rng)

    def window(self, ent: RecordEntry, rng) -> PtVWindow:
        """Draw a window start (up to 4 tries until a spawned particle exists at its last frame) and
        build the tensors. The subsample itself is drawn by gem.train.micro_step (next rng draw)."""
        import torch
        H = WINDOW_H
        N = ent.positions.shape[1]
        n_pool = 0
        t0 = 0
        for _try in range(4):
            t0 = int(ent.window_starts[int(rng.integers(len(ent.window_starts)))])
            a_cnt = ent.active[t0:t0 + H]                      # [H] nondecreasing
            n_pool = int(a_cnt[-1])
            if n_pool > 0:
                break
        Xw_np = ent.positions[t0:t0 + H]                       # [H, N, 3] view
        act_full_np = np.arange(N)[None, :] < a_cnt[:, None]   # [H, N]
        dev = self.device
        Xw = torch.from_numpy(np.ascontiguousarray(Xw_np)).to(dev)
        act_full = torch.from_numpy(act_full_np).to(dev)
        gz = torch.from_numpy(ent.gamma_z).to(dev)
        gmask = torch.from_numpy(ent.gmask).to(dev)
        return PtVWindow(static=ent.static, X=Xw, t0=t0, z=gz, zmask=gmask, x_noised=act_full,
                         z_noised_cols=torch.ones(int(gz.shape[-1]), dtype=torch.bool, device=dev),
                         record_id=ent.scene_id, X_np=Xw_np, gamma_z_np=ent.gamma_z, gmask_np=ent.gmask,
                         K=int(ent.K), regime=ent.regime, n_pool=n_pool, ent=ent)

    def subsample_pool(self, w: PtVWindow) -> int:
        return int(getattr(w, "n_pool", 0) or 0)

    def log_fields(self, w: PtVWindow) -> Dict[str, Any]:
        return {"regime": w.regime, "scene_id": w.record_id, "K": int(w.K)}

    def io_stats(self) -> Dict[str, Any]:
        return {"loads": self.pipe.n_loads,
                "load_s": round(self.pipe.load_time, 2),
                "static_s": round(self.pipe.static_time, 2)}

    def describe(self) -> str:
        p = self.pipe
        return "axis=%s regimes=%s records=%d" % (p.axis, tuple(p.regimes), len(p.rows))
