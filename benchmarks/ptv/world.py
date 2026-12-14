"""The shared "Protect the Village" world.

One mountain-valley village world reused by all four generalization axes
(parts / time / scale / material). Holds the terrain
family (base valley + optional side gullies), the
village + retention basin layout, wall anchoring rules, seeding helpers,
region metrics, and the structure dump of a render bundle.

The axis modules import from here and add only: their water/debris source,
their horizon/emission schedule, and their barrier DESIGNS. Keep this module's
geometry stable — stored rollouts and the shipped test specs depend on it
(bump ``spec.WORLD_VERSION`` when it changes).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from benchmarks.ptv.sim.runner import box, seed_block  # noqa: E402

CASE_ROOT = Path(__file__).resolve().parents[2] / "results" / "ptv_demos"   # default output root for rollout bundles

# ----------------------------------------------------------------------- #
# world constants (z-up unit box; village west, mountain east)
# ----------------------------------------------------------------------- #
N_GRID = 64
SPACING = 0.5 / N_GRID
CAMERA = (31.0, 208.0)
EMBED = 0.016            # walls: bury one grid cell below lower end-terrain

PLATEAU_H = 0.40
BASE_H = 0.075
CHANNEL_DEPTH = 0.085
CHANNEL_HALF_W = 0.15

HOUSES = [  # (cx, cy, yaw_deg)
    (0.13, 0.46, 8.0), (0.13, 0.58, -14.0), (0.20, 0.40, 22.0),
    (0.20, 0.52, 0.0), (0.20, 0.64, 15.0), (0.27, 0.46, -9.0),
    (0.27, 0.58, 28.0),
]
HOUSE_HALF = (0.021, 0.021, 0.026)
VILLAGE_REGION = ([0.055, 0.33, 0.05], [0.33, 0.72, 0.22])

BASIN_REGION = ([0.10, 0.055, 0.05], [0.42, 0.28, 0.20])
BASIN_WALLS = [
    ((0.26, 0.045), (0.17, 0.021), 0.0),
    ((0.09, 0.16), (0.021, 0.12), 0.0),
    ((0.43, 0.16), (0.021, 0.12), 0.0),
]
BASIN_WALL_HH = 0.048

TREES = [
    (0.10, 0.80), (0.16, 0.88), (0.30, 0.84), (0.44, 0.90),
    (0.07, 0.30), (0.35, 0.75), (0.52, 0.88), (0.62, 0.12),
    (0.78, 0.18), (0.88, 0.30), (0.90, 0.75), (0.72, 0.86),
]

# main-channel dam-break source (the parts axis)
SRC_LO = (0.64, 0.40)
SRC_HI = (0.82, 0.62)
SRC_DEPTH = 0.105
SRC_KICK = (-0.55, 0.0, 0.0)

E_WATER = 400.0
FRICTION = 0.22

# A hand-designed 8-segment chain for the dam-break scene: the "adapted"
# reference design of the parts axis, tier k8 (testspecs.references_for).
V3_BARRIERS = [
    (0.540, 0.637, 69.1, 0.024),
    (0.526, 0.600, 69.1, 0.024),
    (0.507, 0.568, 53.0, 0.023),
    (0.482, 0.539, 41.8, 0.024),
    (0.434, 0.498, 40.7, 0.048),
    (0.374, 0.436, 50.0, 0.048),
    (0.331, 0.362, 69.0, 0.048),
    (0.310, 0.278, 84.2, 0.048),
]
BARRIER_HALF_TH = 0.021
BARRIER_HALF_H = 0.046
BUDGET_TOTAL_LEN = 0.58   # sum(2*half_len) for the standard barrier budget


# ----------------------------------------------------------------------- #
# terrain family
# ----------------------------------------------------------------------- #
def make_terrain(gullies: Sequence[Dict] = ()) -> Callable:
    """Base valley terrain, optionally cut by side gullies.

    A gully runs from (x_top, y_top) on the upper slope toward the main
    channel mouth, joining it near (x_join, 0.5):
        {"y_top": 0.85, "x_top": 0.80, "x_join": 0.42,
         "half_w": 0.07, "depth": 0.055}
    """
    gullies = [dict(g) for g in gullies]

    def h(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # NOTE: keep the float dtype of the inputs (no cast: float64 inputs
        # are evaluated in float64)
        t = np.clip((x - 0.38) / 0.52, 0.0, 1.0)
        out = BASE_H + PLATEAU_H * t * t * (3.0 - 2.0 * t)
        ramp = np.clip((x - 0.28) / 0.45, 0.0, 1.0)
        out = out - CHANNEL_DEPTH * np.exp(-((y - 0.5) / CHANNEL_HALF_W) ** 2) * ramp
        for g in gullies:
            s = np.clip((x - g["x_join"]) / max(g["x_top"] - g["x_join"], 1e-6),
                        0.0, 1.0)
            yc = 0.5 + (g["y_top"] - 0.5) * s          # path bends into channel
            act = np.clip((x - (g["x_join"] - 0.04)) / 0.08, 0.0, 1.0) \
                * np.clip((g["x_top"] + 0.10 - x) / 0.08, 0.0, 1.0)
            out = out - g["depth"] * np.exp(-((y - yc) / g["half_w"]) ** 2) \
                * np.clip(act, 0.0, 1.0)
        return out
    return h


def terrain_sdf_from(h_fn: Callable) -> Callable:
    def f(pts: np.ndarray) -> np.ndarray:
        return pts[:, 2] - h_fn(pts[:, 0], pts[:, 1]).astype(np.float32)
    return f


# ----------------------------------------------------------------------- #
# walls / shapes
# ----------------------------------------------------------------------- #
def wall_z(h_fn: Callable, cx, cy, yaw_deg, half_len, half_h) -> float:
    a = np.deg2rad(yaw_deg)
    ex = np.array([cx - half_len * np.cos(a), cx + half_len * np.cos(a)])
    ey = np.array([cy - half_len * np.sin(a), cy + half_len * np.sin(a)])
    return float(h_fn(ex, ey).min()) + half_h - EMBED


def standing_box(h_fn: Callable, cx, cy, yaw_deg, half_len, half_th, half_h):
    return box([cx, cy, wall_z(h_fn, cx, cy, yaw_deg, half_len, half_h)],
               [half_len, half_th, half_h], yaw_deg=yaw_deg)


def build_shapes(h_fn: Callable,
                 barriers: Sequence[Tuple] = (),
                 barrier_half_th: float = BARRIER_HALF_TH,
                 barrier_half_h: float = BARRIER_HALF_H,
                 extra_walls: Sequence[Dict] = ()) -> List:
    """Terrain + houses + basin dikes (+ barrier design + axis extras).

    ``extra_walls``: [{"center": (x, y), "yaw_deg": a, "half": (hl, ht, hh),
                       "kind": "checkdam"|...}]
    """
    shapes = [terrain_sdf_from(h_fn)]
    for (cx, cy, yaw) in HOUSES:
        z = float(h_fn(np.array([cx]), np.array([cy]))[0])
        shapes.append(box([cx, cy, z + HOUSE_HALF[2] * 0.85], list(HOUSE_HALF),
                          yaw_deg=yaw))
    for (c, hh, yaw) in BASIN_WALLS:
        shapes.append(standing_box(h_fn, c[0], c[1], yaw, hh[0], hh[1],
                                   BASIN_WALL_HH))
    for (cx, cy, yaw, hl) in barriers:
        shapes.append(standing_box(h_fn, cx, cy, yaw, hl,
                                   barrier_half_th, barrier_half_h))
    for w in extra_walls:
        shapes.append(standing_box(h_fn, w["center"][0], w["center"][1],
                                   w["yaw_deg"], *w["half"]))
    return shapes


def seed_on_terrain(h_fn: Callable, lo_xy, hi_xy, depth, shapes,
                    lift: float = 0.0, seed: int = 0) -> np.ndarray:
    """Seed a water/debris block resting on (or lifted above) the terrain."""
    z0 = float(h_fn(np.array([lo_xy[0]]),
                    np.array([(lo_xy[1] + hi_xy[1]) / 2]))[0]) + lift
    return seed_block([lo_xy[0], lo_xy[1], z0],
                      [hi_xy[0], hi_xy[1], z0 + depth + 0.06],
                      SPACING, shapes, clearance=0.010, seed=seed)


# ----------------------------------------------------------------------- #
# metrics
# ----------------------------------------------------------------------- #
def region_series(pos: np.ndarray, region, active: Optional[np.ndarray] = None,
                  step: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Fraction of (active) particles inside ``region`` over time."""
    lo = np.asarray(region[0], np.float32)
    hi = np.asarray(region[1], np.float32)
    T = pos.shape[0]
    ts = np.arange(0, T, step)
    fr = np.zeros(len(ts), np.float32)
    for i, t in enumerate(ts):
        p = pos[t] if active is None else pos[t][: int(active[t])]
        if len(p):
            fr[i] = float(np.all((p >= lo) & (p <= hi), axis=1).mean())
    return ts, fr


def flood_metrics(out_dir: Path) -> Dict:
    """Village/basin peak+final+integral metrics from a rollout bundle
    (``<out_dir>/traj_full.npz`` with ``pos`` and optionally ``active``)."""
    d = np.load(Path(out_dir) / "traj_full.npz")
    pos, active = d["pos"], d.get("active")
    ts, v = region_series(pos, VILLAGE_REGION, active)
    _, b = region_series(pos, BASIN_REGION, active)
    return {"village_peak": float(v.max()),
            "village_final": float(v[-1]),
            "village_time_integral": float(v.mean()),
            "basin_final": float(b[-1]),
            "village_peak_frame": int(ts[int(np.argmax(v))])}


# ----------------------------------------------------------------------- #
# sustained storm inflow (TIME / SCALE axes; PARTS keeps its dam-break)
# ----------------------------------------------------------------------- #
# One inlet site high in the channel ("the storm pours in from the upper
# valley"). Emission rate in particles/frame IS the axis knob:
#   TIME  : fixed rate, horizon grows  -> cumulative volume grows with T
#   SCALE : fixed horizon, rate ~ tier -> more interacting bodies (2x..6x)
STORM_INLET_LO = (0.80, 0.44)
STORM_INLET_HI = (0.88, 0.56)
STORM_INLET_LIFT = 0.04
STORM_INLET_ZJIT = 0.020
STORM_EMIT_V = (-1.3, 0.0, -0.3)

# Reduced segment count for the TIME / SCALE / MATERIAL axes (fewer
# plates; same total budget in fewer, longer pieces).
# PARTS keeps the 8-segment ladder — segment count is that axis's variable.
REDUCED_MAX_SEGS = 4
REDUCED_MAX_HALF_LEN = 0.0725      # 4 x 2 x 0.0725 = BUDGET_TOTAL_LEN


def emitter_seed(h_fn: Callable, per_frame,
                 lo_xy=STORM_INLET_LO, hi_xy=STORM_INLET_HI,
                 lift: float = STORM_INLET_LIFT,
                 zjit: float = STORM_INLET_ZJIT, seed: int = 0) -> np.ndarray:
    """Pre-seed emission batches in frame order.

    DemoScene.emission activates particles in seed order, so the batch for
    frame t becomes active at frame t. Pass the SAME array as
    ``emission={"start_active": int(per_frame[0]), "per_frame": per_frame}``.
    """
    rng = np.random.default_rng(seed)
    batches = []
    for k in np.asarray(per_frame, dtype=int):
        if k <= 0:
            continue
        x = rng.uniform(lo_xy[0], hi_xy[0], int(k)).astype(np.float32)
        y = rng.uniform(lo_xy[1], hi_xy[1], int(k)).astype(np.float32)
        z = (h_fn(x, y).astype(np.float32) + lift
             + rng.uniform(0.0, zjit, int(k)).astype(np.float32))
        batches.append(np.stack([x, y, z], axis=1))
    return np.concatenate(batches).astype(np.float32)


# ----------------------------------------------------------------------- #
# render bundle
# ----------------------------------------------------------------------- #
def dump_structures(out_dir: Path, h_fn: Callable,
                    barriers: Sequence[Tuple] = (),
                    barrier_half_th: float = BARRIER_HALF_TH,
                    barrier_half_h: float = BARRIER_HALF_H,
                    extra_walls: Sequence[Dict] = ()) -> None:
    g = np.linspace(0.0, 1.0, 129)
    H = h_fn(*np.meshgrid(g, g, indexing="ij"))
    walls = [{"center": [cx, cy, wall_z(h_fn, cx, cy, yaw, hl, barrier_half_h)],
              "yaw_deg": yaw, "half": [hl, barrier_half_th, barrier_half_h],
              "kind": "barrier"}
             for (cx, cy, yaw, hl) in barriers]
    walls += [{"center": [w["center"][0], w["center"][1],
                          wall_z(h_fn, w["center"][0], w["center"][1],
                                 w["yaw_deg"], w["half"][0], w["half"][2])],
               "yaw_deg": w["yaw_deg"],
               "half": list(w["half"]), "kind": w.get("kind", "barrier")}
              for w in extra_walls]
    walls += [{"center": [c[0], c[1],
                          wall_z(h_fn, c[0], c[1], yaw, hh[0], BASIN_WALL_HH)],
               "yaw_deg": yaw, "half": [hh[0], hh[1], BASIN_WALL_HH],
               "kind": "dike"} for (c, hh, yaw) in BASIN_WALLS]
    structures = {
        "terrain_grid": {"n": 129, "heights": np.round(H, 5).tolist()},
        "houses": [{"center": [cx, cy, float(h_fn(np.array([cx]),
                                                  np.array([cy]))[0])],
                    "half": list(HOUSE_HALF), "yaw_deg": yaw}
                   for (cx, cy, yaw) in HOUSES],
        "walls": walls,
        "trees": [{"center": [tx, ty, float(h_fn(np.array([tx]),
                                                 np.array([ty]))[0])]}
                  for (tx, ty) in TREES],
        "regions": {"village": VILLAGE_REGION, "basin": BASIN_REGION},
        "style": "semirealistic_village",
    }
    (Path(out_dir) / "structures.json").write_text(json.dumps(structures))
