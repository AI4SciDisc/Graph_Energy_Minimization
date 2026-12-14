"""Analytic-SDF scene helpers and a stand-alone scene runner for the MLS-MPM engine (env ptv_sim).

Drives :class:`benchmarks.ptv.sim.mpm.MLSMPMSim` directly (3D, unit box, z-up,
gravity -z) with analytic-SDF solid geometry, an optional timed-emission
schedule (``bump_active``), per-target metrics, and a matplotlib 3D preview
(frames / strip / GIF / hero shot; matplotlib and PIL are imported only when
``render=True``).

The benchmark itself uses the geometry helpers (``box``, ``scene_sdf``,
``rasterize``, ``seed_block``, ``MATERIALS``); ``run_demo`` runs one hand-built
``DemoScene`` and is what ``benchmarks/ptv/axes/melt_world.py`` calls.

Engine facts that shape the API:
  * n_grid=64, N=13.5k, T=80  ->  ~45 s on one CPU thread.
  * Solid collision is a grid-cell BC: keep slabs >= 0.04 total thickness
    (~2.5 cells) or particles visually sink into them.
  * One global (E, nu) per scene; per-particle material only picks the
    constitutive model (liquid / jelly=goop / snow=sand).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[3]

from benchmarks.ptv.sim.mpm import (  # noqa: E402
    MAT_JELLY,
    MAT_LIQUID,
    MAT_SNOW,
    MLSMPMConfig,
    MLSMPMSim,
)

MATERIALS = {"water": MAT_LIQUID, "goop": MAT_JELLY, "sand": MAT_SNOW}
MATERIAL_COLORS = {"water": "#4C78A8", "sand": "#E0A458", "goop": "#B265C8"}
BLOB_COLORS = ["#4C78A8", "#E45756", "#54A24B", "#EECA3B", "#B265C8",
               "#FF9DA6", "#72B7B2", "#9D755D"]

SDF = Callable[[np.ndarray], np.ndarray]  # [M,3] points -> [M] signed distance


# --------------------------------------------------------------------------- #
# analytic SDF shape builders (approximate SDFs are fine: only the zero set and
# near-surface gradient direction matter for the grid mask + separating BC)
# --------------------------------------------------------------------------- #
def _rot(yaw_deg: float = 0.0, pitch_deg: float = 0.0, roll_deg: float = 0.0
         ) -> np.ndarray:
    """World->local rotation. yaw: about z; pitch: about y; roll: about x."""
    cz, sz = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    cy, sy = np.cos(np.deg2rad(pitch_deg)), np.sin(np.deg2rad(pitch_deg))
    cx, sx = np.cos(np.deg2rad(roll_deg)), np.sin(np.deg2rad(roll_deg))
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def box(center: Sequence[float], half: Sequence[float], *, yaw_deg: float = 0.0,
        pitch_deg: float = 0.0, roll_deg: float = 0.0) -> SDF:
    """Oriented box; ``pitch_deg`` tilts it in the x-z plane (a chute)."""
    c = np.asarray(center, np.float32)
    h = np.asarray(half, np.float32)
    R = _rot(yaw_deg, pitch_deg, roll_deg)

    def f(pts: np.ndarray) -> np.ndarray:
        d = (pts - c) @ R
        q = np.abs(d) - h
        return (np.linalg.norm(np.maximum(q, 0.0), axis=-1)
                + np.minimum(q.max(axis=-1), 0.0))
    return f


def floor_plane(height: float) -> SDF:
    def f(pts: np.ndarray) -> np.ndarray:
        return pts[:, 2] - np.float32(height)
    return f


def funnel(center_xy: Sequence[float], z_top: float, z_bot: float,
           r_top: float, r_bot: float, wall: float = 0.022) -> SDF:
    """Conical shell (open top and bottom): drains toward the bottom hole."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    zt, zb = float(z_top), float(z_bot)

    def f(pts: np.ndarray) -> np.ndarray:
        rho = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        t = np.clip((pts[:, 2] - zb) / max(zt - zb, 1e-6), 0.0, 1.0)
        r_at = r_bot + (r_top - r_bot) * t
        shell = np.abs(rho - r_at) - wall
        zs = np.maximum(zb - pts[:, 2], pts[:, 2] - zt)
        return np.maximum(shell, zs)
    return f


def wedge(center: Sequence[float], half_y: float, half_w: float,
          height: float, yaw_deg: float = 0.0) -> SDF:
    """Triangular-prism splitter ridge, apex up, splitting along local x."""
    c = np.asarray(center, np.float32)      # center of the BASE rectangle
    R = _rot(yaw_deg, 0.0, 0.0)
    slope = np.hypot(half_w, height)
    nx, nz = height / slope, half_w / slope  # outward normals of the two faces

    def f(pts: np.ndarray) -> np.ndarray:
        d = (pts - c) @ R
        f1 = nx * d[:, 0] + nz * d[:, 2] - nz * height        # +x face
        f2 = -nx * d[:, 0] + nz * d[:, 2] - nz * height       # -x face
        fy = np.abs(d[:, 1]) - half_y
        fz = -d[:, 2]                                          # below base
        return np.maximum.reduce([f1, f2, fy, fz])
    return f


def open_box(lo: Sequence[float], hi: Sequence[float], wall: float = 0.024
             ) -> SDF:
    """Open-top container: outer box minus inner cavity (also open above)."""
    lo = np.asarray(lo, np.float32)
    hi = np.asarray(hi, np.float32)
    c = (lo + hi) / 2
    h = (hi - lo) / 2
    hi_in = h - wall
    hi_in[2] = h[2] + wall  # inner cavity pierces the top face -> open box

    def f(pts: np.ndarray) -> np.ndarray:
        d = pts - c
        q = np.abs(d) - h
        outer = (np.linalg.norm(np.maximum(q, 0.0), axis=-1)
                 + np.minimum(q.max(axis=-1), 0.0))
        d_in = d.copy()
        d_in[:, 2] -= wall  # shift cavity up so the floor keeps thickness
        qi = np.abs(d_in) - hi_in
        inner = (np.linalg.norm(np.maximum(qi, 0.0), axis=-1)
                 + np.minimum(qi.max(axis=-1), 0.0))
        return np.maximum(outer, -inner)
    return f


def scene_sdf(shapes: List[SDF]) -> SDF:
    def f(pts: np.ndarray) -> np.ndarray:
        if not shapes:
            return np.full(pts.shape[0], 1e9, np.float32)
        return np.minimum.reduce([s(pts) for s in shapes])
    return f


def rasterize(shapes: List[SDF], n_grid: int) -> Tuple[np.ndarray, np.ndarray]:
    """Grid mask (1=solid) + outward normals from the continuous SDF gradient."""
    f = scene_sdf(shapes)
    ax = (np.arange(n_grid, dtype=np.float32) + 0.5) / n_grid
    cc = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    mask = (f(cc) < 0.0).reshape((n_grid,) * 3).astype(np.int32)
    h = 0.5 / n_grid
    g = np.stack([(f(cc + e) - f(cc - e)) / (2 * h)
                  for e in (np.eye(3, dtype=np.float32) * h)], -1)
    nrm = np.linalg.norm(g, axis=-1, keepdims=True)
    g = np.where(nrm > 1e-6, g / np.maximum(nrm, 1e-9), 0.0)
    normals = (g.reshape((n_grid,) * 3 + (3,)) * mask[..., None]).astype(np.float32)
    return mask, normals


def surface_points(mask: np.ndarray) -> np.ndarray:
    """Solid cells adjacent to free cells -> [M,3] centers (for rendering).

    Cells outside the domain count as solid, so slabs resting against the
    domain wall don't get their hidden faces marked (keeps renders clean).
    """
    padded = np.pad(mask, 1, constant_values=1)
    surf = np.zeros_like(mask, bool)
    for axis in range(3):
        for shift in (-1, 1):
            neigh = np.roll(padded, shift, axis=axis)[1:-1, 1:-1, 1:-1]
            surf |= (mask == 1) & (neigh == 0)
    idx = np.argwhere(surf)
    return ((idx + 0.5) / mask.shape[0]).astype(np.float32)


# --------------------------------------------------------------------------- #
# particle seeding
# --------------------------------------------------------------------------- #
def seed_block(lo: Sequence[float], hi: Sequence[float], spacing: float,
               shapes: Optional[List[SDF]] = None, clearance: float = 0.008,
               jitter: float = 0.15, seed: int = 0) -> np.ndarray:
    """Grid-seed a block, rejecting points within ``clearance`` of any solid."""
    rng = np.random.default_rng(seed)
    axes = [np.arange(l + spacing / 2, h, spacing) for l, h in zip(lo, hi)]
    pts = np.stack([m.ravel() for m in np.meshgrid(*axes, indexing="ij")],
                   1).astype(np.float32)
    pts += (rng.random(pts.shape).astype(np.float32) - 0.5) * spacing * jitter
    if shapes:
        pts = pts[scene_sdf(shapes)(pts) > clearance]
    return pts


def seed_ball(center: Sequence[float], radius: float, spacing: float,
              jitter: float = 0.15, seed: int = 0) -> np.ndarray:
    c = np.asarray(center, np.float32)
    pts = seed_block(c - radius, c + radius, spacing, None, jitter=jitter, seed=seed)
    return pts[np.linalg.norm(pts - c, axis=1) <= radius]


# --------------------------------------------------------------------------- #
# scene + runner
# --------------------------------------------------------------------------- #
@dataclass
class ParticleGroup:
    """One material blob: positions [n,3], one velocity, a material, a color."""
    pos: np.ndarray
    velocity: Sequence[float]
    material: str                      # "water" | "sand" | "goop"
    color: Optional[str] = None        # default: MATERIAL_COLORS[material]
    label: str = ""


@dataclass
class DemoScene:
    name: str
    groups: List[ParticleGroup]
    shapes: List[SDF] = field(default_factory=list)
    horizon: int = 120
    n_grid: int = 64
    E: float = 400.0
    nu: float = 0.2
    gravity: float = 49.0
    snow_hardening: float = 3.0
    # jelly stiffness multiplier (lower -> slush) and snow/sand plastic clamp —
    # engine defaults; override per scene for material-behaviour tuning.
    jelly_softness: float = 0.3
    snow_clamp_lo: float = 1.0 - 2.5e-2
    snow_clamp_hi: float = 1.0 + 4.5e-3
    # Per-material-ID rheology (index = MAT code: 0 water, 1 goop, 2 sand).
    # constitutive (0,0,0) runs every ID on the fluid branch ("fluidized"
    # slush/debris); rho scales particle mass; visc = Newtonian viscosity on
    # the fluid branch (stable <~0.4 at dt=1e-4/n_grid=64). Defaults keep the
    # classic three-model behaviour.
    material_constitutive: Tuple[int, int, int] = (0, 1, 2)
    material_rho: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    material_visc: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    solid_friction: float = 0.3
    dt: float = 1.0e-4
    steps_per_frame: int = 20
    # emission: reveal particles in seeding order (groups are birth-ordered).
    # {"start_active": int, "per_frame": int | [horizon] ints}
    emission: Optional[Dict] = None
    targets: Dict[str, Tuple[Sequence[float], Sequence[float]]] = field(default_factory=dict)
    camera: Tuple[float, float] = (16.0, -58.0)
    # "cpu" (deterministic single-thread) or "cuda" (~100x faster,
    # rerun deviation ~1e-6..1e-5).
    arch: str = "cpu"
    # Time-varying solids (e.g. controllable spillway gates): a callable
    # frame -> Optional[(mask, normals)]. Return None when nothing changed
    # (cheap); return new arrays only on gate-schedule knots — rasterize is
    # ~0.2 s on CPU, so keep the number of change frames small (<= ~30).
    dynamic_solids: Optional[Callable[[int], Optional[Tuple[np.ndarray, np.ndarray]]]] = None

    @property
    def spacing(self) -> float:
        return 0.5 / self.n_grid


def run_demo(scene: DemoScene, out_dir: Path, *, render: bool = True,
             gif: bool = True, keyframes: int = 7,
             hero_frame: Optional[int] = None,
             limits: Optional[Sequence[Tuple[float, float]]] = None,
             point_size: Optional[float] = None,
             dump_full: bool = True) -> Dict:
    """Simulate, score, render. Returns (and writes) the summary dict.

    ``dump_full`` additionally writes ``traj_full.npz`` (float32 positions for
    EVERY frame + per-particle material/color + solid mask) and
    ``render_meta.json`` — a self-contained bundle for an external renderer.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    x0 = np.concatenate([g.pos for g in scene.groups]).astype(np.float32)
    v0 = np.concatenate([np.tile(np.asarray(g.velocity, np.float32)[None, :],
                                 (len(g.pos), 1)) for g in scene.groups])
    mat = np.concatenate([np.full(len(g.pos), MATERIALS[g.material], np.int32)
                          for g in scene.groups])
    colors = sum([[g.color or MATERIAL_COLORS[g.material]] * len(g.pos)
                  for g in scene.groups], [])
    N = len(x0)

    cfg = MLSMPMConfig(dim=3, n_grid=scene.n_grid, dt=scene.dt,
                       steps_per_frame=scene.steps_per_frame, E=scene.E,
                       nu=scene.nu, gravity=scene.gravity,
                       snow_hardening=scene.snow_hardening,
                       jelly_softness=scene.jelly_softness,
                       snow_clamp_lo=scene.snow_clamp_lo,
                       snow_clamp_hi=scene.snow_clamp_hi,
                       material_constitutive=scene.material_constitutive,
                       material_rho=scene.material_rho,
                       material_visc=scene.material_visc,
                       solid_friction=scene.solid_friction,
                       deterministic=(scene.arch == "cpu"), arch=scene.arch)
    sim = MLSMPMSim(cfg, max_particles=N)
    mask = np.zeros((scene.n_grid,) * 3, np.int32)
    if scene.shapes:
        mask, normals = rasterize(scene.shapes, scene.n_grid)
        sim.set_solids(mask, normals)
    n_active0 = N if scene.emission is None else int(scene.emission["start_active"])
    sim.set_particles(x0, v0, mat, n_active_init=n_active0)

    per_frame = None
    if scene.emission is not None:
        pf = scene.emission["per_frame"]
        per_frame = (np.full(scene.horizon, int(pf))
                     if np.isscalar(pf) else np.asarray(pf, int))

    T = scene.horizon
    pos = np.zeros((T, N, 3), np.float32)
    active = np.zeros(T, np.int64)
    pos[0] = x0
    active[0] = n_active0
    t0 = time.time()
    nonfinite = False
    for t in range(1, T):
        if per_frame is not None:
            sim.bump_active(int(per_frame[t]))
        if scene.dynamic_solids is not None:
            upd = scene.dynamic_solids(t)
            if upd is not None:
                mask = upd[0]              # keep the final mask for scoring
                sim.set_solids(upd[0], upd[1])
        for _ in range(scene.steps_per_frame):
            sim.step()
        xs, _ = sim.get_full_state(N)
        if not np.isfinite(xs).all():
            nonfinite = True
            xs = np.nan_to_num(xs)
        pos[t] = xs
        active[t] = int(sim.n_active[None])
        if t % 25 == 0:
            print(f"[{scene.name}] frame {t}/{T}  ({time.time()-t0:.0f}s)", flush=True)
    wall = time.time() - t0

    summary = _score(scene, pos, active, mat, wall, not nonfinite)
    np.savez_compressed(
        out / "traj.npz", pos=pos[::2].astype(np.float16), active=active[::2],
        material=mat.astype(np.int8), solid_mask=mask.astype(np.int8))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if dump_full:
        rgb = np.array([_hex_to_rgb(c) for c in colors], np.uint8)
        np.savez_compressed(
            out / "traj_full.npz", pos=pos, active=active,
            material=mat.astype(np.int8), color=rgb,
            solid_mask=mask.astype(np.int8))
        meta = {
            "case": scene.name, "n_grid": scene.n_grid, "horizon": int(T),
            "spacing": float(scene.spacing),
            "material_constitutive": [int(c) for c in scene.material_constitutive],
            "material_rho": [float(r) for r in scene.material_rho],
            "material_visc": [float(m) for m in scene.material_visc],
            "camera": [float(scene.camera[0]), float(scene.camera[1])],
            "limits": ([[float(a), float(b)] for a, b in limits]
                       if limits is not None else None),
            "hero_frame": int(hero_frame if hero_frame is not None else T * 0.62),
            "targets": {k: [[float(x) for x in lo], [float(x) for x in hi]]
                        for k, (lo, hi) in scene.targets.items()},
        }
        (out / "render_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{scene.name}] " + json.dumps({k: summary[k] for k in
          ("finite", "runtime_s", "penetration_frac", "targets")}, default=str))
    if render:
        render_demo(scene, pos, active, colors, out, gif=gif, keyframes=keyframes,
                    hero_frame=hero_frame, limits=limits, point_size=point_size)
    return summary


def _score(scene: DemoScene, pos: np.ndarray, active: np.ndarray,
           mat: np.ndarray, wall: float, finite: bool) -> Dict:
    final = pos[-1]
    na = int(active[-1])
    live = final[:na]
    live_mat = mat[:na]
    targets = {}
    for name, (lo, hi) in scene.targets.items():
        lo = np.asarray(lo, np.float32)
        hi = np.asarray(hi, np.float32)
        inside = np.all((live >= lo) & (live <= hi), axis=1)
        per_mat = {mname: (float(inside[live_mat == code].mean())
                           if (live_mat == code).any() else 0.0)
                   for mname, code in MATERIALS.items()}
        targets[name] = {"frac_all": float(inside.mean()), "per_material": per_mat,
                         "count": int(inside.sum())}
    pen = 0.0
    if scene.shapes:
        pen = float((scene_sdf(scene.shapes)(live) < -0.75 / scene.n_grid).mean())
    return {"name": scene.name, "n_particles": int(pos.shape[1]),
            "horizon": int(scene.horizon), "finite": bool(finite),
            "runtime_s": round(wall, 1), "penetration_frac": round(pen, 4),
            "final_active": na, "targets": targets}


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def _draw_frame(ax, scene: DemoScene, pts: np.ndarray, colors: np.ndarray,
                surf: Optional[np.ndarray], *,
                limits: Optional[Sequence[Tuple[float, float]]] = None,
                point_size: Optional[float] = None) -> None:
    """Draw one frame.

    limits: optional ((x0,x1),(y0,y1),(z0,z1)) crop for tighter framing;
            None (default) shows the full unit box.
    point_size: particle marker size; None (default) uses 2.4.
    """
    xl, yl, zl = ((0.0, 1.0),) * 3 if limits is None else \
        tuple(tuple(float(v) for v in ax_) for ax_ in limits)
    ps = 2.4 if point_size is None else float(point_size)

    def _crop(a: np.ndarray) -> np.ndarray:
        """Mask of points inside the crop (mpl3d does not clip, so we do)."""
        return ((a[:, 0] >= xl[0]) & (a[:, 0] <= xl[1])
                & (a[:, 1] >= yl[0]) & (a[:, 1] <= yl[1])
                & (a[:, 2] >= zl[0]) & (a[:, 2] <= zl[1]))

    if surf is not None and len(surf):
        s = surf if limits is None else surf[_crop(surf)]
        if len(s):
            ax.scatter(s[:, 0], s[:, 1], s[:, 2], s=7.5, c="#c4c4c4",
                       alpha=0.35, marker="s", linewidths=0, depthshade=False)
    if len(pts):
        p, c = pts, colors
        if limits is not None:
            m = _crop(pts)
            p, c = pts[m], np.asarray(colors)[m]
        if len(p):
            ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=ps, c=c,
                       alpha=0.9, linewidths=0, depthshade=True)
    for name, (lo, hi) in scene.targets.items():
        lo = np.asarray(lo, float)
        hi = np.asarray(hi, float)
        xs = [lo[0], hi[0]]
        ys = [lo[1], hi[1]]
        zs = [lo[2], hi[2]]
        for s_, e_ in _box_edges(xs, ys, zs):
            ax.plot(*zip(s_, e_), color="#2E9E62", lw=1.1, ls="--", alpha=0.9)
    # bounding wireframe (unit box, or the crop box when limits are given)
    for s_, e_ in _box_edges(list(xl), list(yl), list(zl)):
        ax.plot(*zip(s_, e_), color="#dddddd", lw=0.6)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_zlim(*zl)
    ax.set_box_aspect((xl[1] - xl[0], yl[1] - yl[0], zl[1] - zl[0]))
    ax.view_init(elev=scene.camera[0], azim=scene.camera[1])
    ax.set_axis_off()


def _box_edges(xs, ys, zs):
    import itertools
    corners = list(itertools.product(xs, ys, zs))
    edges = []
    for a in corners:
        for b in corners:
            if sum(u != v for u, v in zip(a, b)) == 1 and a < b:
                edges.append((a, b))
    return edges


def render_demo(scene: DemoScene, pos: np.ndarray, active: np.ndarray,
                colors: List[str], out: Path, *, gif: bool = True,
                keyframes: int = 7, hero_frame: Optional[int] = None,
                limits: Optional[Sequence[Tuple[float, float]]] = None,
                point_size: Optional[float] = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = np.asarray(colors)
    surf = surface_points(np.asarray(
        rasterize(scene.shapes, scene.n_grid)[0])) if scene.shapes else None
    T = pos.shape[0]

    def frame_png(t: int, path: Path, figsize=(5.4, 5.4), dpi=115):
        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection="3d")
        na = int(active[t])
        _draw_frame(ax, scene, pos[t, :na], colors[:na], surf,
                    limits=limits, point_size=point_size)
        ax.set_title(f"{scene.name}   t={t}/{T-1}", fontsize=9, color="#555555")
        fig.tight_layout(pad=0.1)
        fig.savefig(path, facecolor="white")
        plt.close(fig)

    # keyframe strip
    ks = np.unique(np.linspace(0, T - 1, keyframes).astype(int))
    fig = plt.figure(figsize=(3.1 * len(ks), 3.3), dpi=125)
    for i, t in enumerate(ks):
        ax = fig.add_subplot(1, len(ks), i + 1, projection="3d")
        na = int(active[t])
        _draw_frame(ax, scene, pos[t, :na], colors[:na], surf,
                    limits=limits, point_size=point_size)
        ax.set_title(f"{scene.name}  t={t}" if i == 0 else f"t={t}",
                     fontsize=8, color="#555555")
    fig.tight_layout(pad=0.15)
    fig.savefig(out / "strip.png", facecolor="white")
    plt.close(fig)

    hero = hero_frame if hero_frame is not None else int(T * 0.62)
    frame_png(hero, out / "hero.png", figsize=(6.5, 6.5), dpi=130)

    if gif:
        try:
            from PIL import Image
            step = max(1, T // 48)
            frames = []
            tmp = out / "_gif_tmp.png"
            for t in range(0, T, step):
                frame_png(t, tmp, figsize=(4.4, 4.4), dpi=95)
                frames.append(Image.open(tmp).convert("P",
                              palette=Image.ADAPTIVE, colors=160))
            frames[0].save(out / "anim.gif", save_all=True,
                           append_images=frames[1:], duration=90, loop=0)
            tmp.unlink(missing_ok=True)
        except Exception as e:  # GIF is a nice-to-have; never fail the demo
            print(f"[{scene.name}] gif skipped: {e}")


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# --------------------------------------------------------------------------- #
def ballistic_velocity(p0: Sequence[float], p1: Sequence[float],
                       flight_time: float, gravity: float = 49.0) -> np.ndarray:
    """Initial velocity so a projectile from p0 lands at p1 after flight_time."""
    p0 = np.asarray(p0, np.float32)
    p1 = np.asarray(p1, np.float32)
    v = (p1 - p0) / flight_time
    v[2] += 0.5 * gravity * flight_time
    return v.astype(np.float32)
