"""SpringMelt: the world of the PtV MATERIAL axis (ternary material composition) and a CLI that runs one scene.

AXIS CLAIM (generalization to MORE MATERIALS): pairwise-trained material
combinations compose to an unseen TERNARY mixture. Training-style scenes
each contain at most TWO materials; the test scene is a spring-melt debris
flow with all THREE together — a combination never seen in training.

``benchmarks/ptv/axes/material.py`` imports this module as the single source
of the axis's lane geometry, rheology constants, seeders and per-material
metrics; the CLI below simulates one scene with ``sim.runner.run_demo``.

MATERIALS (fluidized): all three IDs run on the LIQUID constitutive branch
(``material_constitutive=(0,0,0)``) and differ ONLY by (visc, rho); the IDs
are kept so metrics and renderers still distinguish them. E is GLOBAL per
scene. The explicit stability bound visc <= 0.4*rho at dt=1e-4 holds.
    water      = "water" (ID 0, visc 0.00, rho 1.0 — inviscid meltwater)
    wet snow   = "goop"  (ID 1, visc 0.03, rho 0.9 — light slush,
                          near-white #EFF3F6)
    rock       = "sand"  (ID 2, visc 0.01, rho 1.8 — dense debris flow,
                          default #E0A458)
At these viscosities nothing arrests on the 39-47 deg band: every phase
reaches the wall as a thin streaming sheet, so material separation comes
from ROUTING (which side of the chain, basin capture) and arrival timing,
not from arrest distance. Higher viscosities (slush >= 0.05, debris >= 0.02)
make mounds / pastes instead of liquids.

SIDE-BY-SIDE LANES: one common x-band x=[0.60,0.78] on the steep
mid-channel (39-47 deg) and three fixed y-lanes spanning the wetted width:
    south  y=[0.37,0.46]  SNOW   (drape)     lane center 0.415
    center y=[0.46,0.54]  WATER  (pond)      lane center 0.500 (thalweg)
    north  y=[0.54,0.63]  ROCK   (drape)     lane center 0.585
Each lane is >= 5 grid cells (0.078) wide so adjacent materials do not
share grid velocities at the seams. Snow takes the south lane because
overflow routes must run south (the retention basin is SW) and rock talus
would clog a south corridor. The SAME lane geometry, depths, and rng seeds
are used in every scene; a pair scene is the ternary with one lane left
EMPTY, so per-lane particle sets are byte-identical across scenes:
    pair_watersand  water center + rock north
    pair_watersnow  water center + snow south
    pair_snowsand   snow south  + rock north
    ternary_melt    all three lanes

RELEASE: all materials AT REST at t=0 (no kick anywhere); on this 39-47 deg
band every phase mobilizes under gravity alone. Side-by-side lanes +
at-rest release keep the phases distinct in y while the chain-material
interaction separates them in x.

VOLUME: per-lane depths water 0.132, rock 0.108, snow 0.124;
N = 11103 (water 2901 / rock 3820 / snow 4382 = 26.1/34.4/39.5%).
HORIZON 240. Settling at T=240: chained scenes show late com_x drift
<= 5.2e-4 per 10 frames; the no-chain sheets still creep at the domain
wall (water 1.4e-4, rock 1.1e-4 per frame over the last 10 frames).

DEFENSE: ONE fixed 2-segment chain (``references/material.py: MELT_CHAIN``),
identical in all four scenes — a double-width face across the thalweg at
the channel mouth, x=0.38, halves overlapping ~1/3 cell mid-channel:
    south half-face  (0.38, 0.46,   90 deg, hl 0.0725)  y=[0.3875,0.5325]
    north half-face  (0.38, 0.60,   90 deg, hl 0.0725)  y=[0.5275,0.6725]
Leak routes: water OVERTOPS mid-channel (the crest is pinned by the wall
height rule whenever a segment touches the thalweg, so no K=2
translation/yaw raises it; ~24% of the water), rock end-arounds NORTH,
snow end-arounds SOUTH into the basin (by design).

MEASURED (final frame t=240, CPU, deterministic; each run's summary.json
is authoritative):
    ternary_melt  N=11103, village_final 0.1061, basin 0.1339
        water com=(0.378,0.454) vil 0.238 bas 0.000 wall 0.393
              h95 0.0654 aspect 0.70 arrival 78 (86% reach the wall)
        rock  com=(0.367,0.672) vil 0.050 bas 0.000 wall 0.421
              h95 0.0434 aspect 0.27 arrival 87 (82%)
        snow  com=(0.337,0.301) vil 0.069 bas 0.340 wall 0.629
              h95 0.0349 aspect 0.31 arrival 90 (85%)
    ("wall" = past_wall_frac, x < 0.38; "arrival" = median first
    frame in the wall zone x < 0.44; water's aspect 0.70 is the dammed
    reservoir depth, its free surface is flat.)
    deep_pen 0.0; max per-frame step 0.0104.
    MECHANISM: three thin streams race down the channel; water
    (arrival 78) sloshes up the face and overtops mid-channel — a
    steady spill over t~90-240 ending as a village skim; rock
    (dense, 87) dams against the face and its excess rounds the
    NORTH tip, piling on the north bank (final y p50 0.77, mostly
    OUTSIDE the village box); snow (90) streams around the SOUTH tip
    into the retention basin (34%).  DENSITY layers the reservoir
    pond (x 0.38-0.50, median height-above-bed): rock 0.009 at the
    bed < snow 0.010 < water 0.020 on top.
    COMPOSITION (pair vs ternary centres of mass, tol 0.05): 1/6 rows
    compose. Liquids relax into any vacant lane, so centre-of-mass
    composition holds only weakly in x (dx <= 0.027 in 4/6 rows) and not
    in y; the MATERIAL-axis claim rests on per-material ROUTING (water
    overtop / rock north dam / snow-to-basin) persisting from pair to
    ternary, which the destination fractions do support.
    NO-CHAIN delta (ternary_melt with vs without the chain):
    village_final 0.1061 vs 0.4229 (water 0.238 vs 0.712, rock 0.050
    vs 0.467, snow 0.069 vs 0.191 + basin 0.340 vs 0.406).
    Unchained, all three liquids inundate the village flat (peak
    0.509 at t=150); the chain converts that into a 10.6% skim — a
    4.0x reduction, visibly mostly water.

Run (env ptv_sim, from the repository root; output under
``results/ptv_demos/melt_<scene>`` unless ``--out-dir`` is given):
    python -m benchmarks.ptv.axes.melt_world --scene ternary_melt [--render]
    python -m benchmarks.ptv.axes.melt_world --scene ternary_melt --no-chain
    python -m benchmarks.ptv.axes.melt_world --scene ternary_melt --dry
    python -m benchmarks.ptv.axes.melt_world --compose   # pair-vs-ternary
Override flags (the defaults are the module constants):
    --visc-water --visc-snow --visc-rock --rho-water --rho-snow
    --rho-rock --horizon --dt --spf --out-dir --chain-json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from benchmarks.ptv.sim.runner import (  # noqa: E402
    MATERIALS,
    DemoScene,
    ParticleGroup,
    run_demo,
    scene_sdf,
    seed_block,
)
from benchmarks.ptv.world import (  # noqa: E402
    BASIN_REGION,
    BUDGET_TOTAL_LEN,
    CASE_ROOT,
    CAMERA,
    N_GRID,
    REDUCED_MAX_HALF_LEN,
    REDUCED_MAX_SEGS,
    SPACING,
    VILLAGE_REGION,
    build_shapes,
    dump_structures,
    flood_metrics,
    make_terrain,
    seed_on_terrain,
)

SCENES = ["pair_watersand", "pair_watersnow", "pair_snowsand", "ternary_melt"]

HORIZON = 240             # the chained scenes settle by t=240 (late
                          # com_x drift <= ~5e-5/frame); the no-chain
                          # sheets still creep at the domain wall at
                          # 1.1-1.4e-4/frame (docstring note)
E_MELT = 300.0            # ONE global E shared by all scenes
FRICTION = 0.30
# FLUIDIZED RHEOLOGY: all three materials run on the LIQUID constitutive
# branch and differ only by Newtonian viscosity and density.  The
# solid-branch parameters (jelly_softness / snow_hardening / snow_clamp_*)
# are IGNORED on the fluid branch and do not appear here.
FLUID_ALL = (0, 0, 0)     # every MAT id -> fluid branch (ids kept for
                          # metrics + rendering)
VISC = {"water": 0.0,     # meltwater: inviscid reference fluid
        "snow": 0.03,     # wet-snow slush: barely-viscous, light
        "rock": 0.01}     # rock-debris flow: near-inviscid, dense
RHO = {"water": 1.0,
       "snow": 0.90,
       "rock": 1.80}
VISC_STAB = 0.4           # explicit-integration bound: visc <= 0.4 * rho
DEEP_PEN_CELLS = 1.5      # sdf < -1.5 cells = "deep" penetration

# role -> (engine material name, render color); None = engine default
ROLE_MAT = {"water": ("water", None),
            "rock": ("sand", None),           # default #E0A458, granular
            "snow": ("goop", "#EFF3F6")}      # near-white wet snow


def rheology_tuples(visc: dict, rho: dict, dt: float = 1.0e-4):
    """Role-keyed dicts -> MAT-code-indexed tuples for DemoScene
    (index = MAT id: 0 water, 1 goop/snow, 2 sand/rock).  The explicit
    viscous stability bound visc <= 0.4*rho was measured at dt=1e-4 and
    scales ~1/dt."""
    v, r = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    for role, (mat_name, _c) in ROLE_MAT.items():
        code = MATERIALS[mat_name]
        v[code], r[code] = float(visc[role]), float(rho[role])
        assert v[code] <= VISC_STAB * r[code] * (1.0e-4 / dt) + 1e-9, \
            f"{role}: visc {v[code]} breaks explicit bound {VISC_STAB}*rho"
    return tuple(v), tuple(r)

# ----------------------------------------------------------------------- #
# side-by-side lanes: one common x-band, three fixed y-lanes.  All scenes
# share this geometry; a pair scene simply leaves one lane empty, so the
# per-lane particle sets are byte-identical between pair and ternary runs.
# ----------------------------------------------------------------------- #
X_BAND = (0.60, 0.78)
LANES = {"snow": (0.37, 0.46),     # south
         "water": (0.46, 0.54),    # center (thalweg)
         "rock": (0.54, 0.63)}     # north
WATER_SEED_X = X_BAND       # water pond fills the lane's downhill end
LANE_CENTER = {r: (lo + hi) / 2 for r, (lo, hi) in LANES.items()}
for _r, (_lo, _hi) in LANES.items():          # >= 5 grid cells wide
    assert _hi - _lo >= 5.0 / N_GRID - 1e-9, (_r, _hi - _lo)

# per-role depths (same in every scene); they keep every material within
# a 25-40% share of the particles.
DEPTHS = {"water": 0.132, "rock": 0.108, "snow": 0.124}
ROLE_SEED = {"water": 0, "rock": 1, "snow": 2}
SCENE_ROLES = {"pair_watersand": ("water", "rock"),
               "pair_watersnow": ("water", "snow"),
               "pair_snowsand": ("rock", "snow"),
               "ternary_melt": ("water", "rock", "snow")}

# release policy: EVERY material at rest (the 39-47 deg band mobilizes
# all three by itself)
V_REST = (0.0, 0.0, 0.0)

# ----------------------------------------------------------------------- #
# fixed defense (MELT_SEGS, MELT_CHAIN): defined in
# benchmarks/ptv/references/material.py and checked below at import
# ----------------------------------------------------------------------- #
from benchmarks.ptv.references.material import MELT_CHAIN, MELT_SEGS  # noqa: E402


def check_chain(chain) -> None:
    assert len(chain) <= REDUCED_MAX_SEGS
    assert all(hl <= REDUCED_MAX_HALF_LEN + 1e-9 for *_c, hl in chain)
    assert sum(2 * hl for *_c, hl in chain) <= BUDGET_TOTAL_LEN + 1e-9
    assert all(0.24 <= cx <= 0.63 for cx, *_c in chain)


assert len(MELT_CHAIN) == MELT_SEGS
check_chain(MELT_CHAIN)

# gates
COM_GAP = 0.04            # com_x mobility-separation threshold
LANE_TOL = 0.05           # |com_y(final) - lane_center| lane-fidelity tol
COMPOSE_TOL = 0.05        # |com(pair) - com(ternary)| per material, x and y


# ----------------------------------------------------------------------- #
# lane seeding
# ----------------------------------------------------------------------- #
def seed_drape(h_fn, lo_xy, hi_xy, depth, shapes, seed=0,
               clearance=0.010) -> np.ndarray:
    """Terrain-following blanket of uniform thickness ``depth`` (a snowpack
    or rock mantle draped on the slope, vs the flat-topped pond of
    seed_on_terrain)."""
    gx = np.linspace(lo_xy[0], hi_xy[0], 9)
    gy = np.linspace(lo_xy[1], hi_xy[1], 9)
    H = h_fn(*np.meshgrid(gx, gy, indexing="ij"))
    zlo, zhi = float(H.min()), float(H.max()) + depth + clearance
    pts = seed_block([lo_xy[0], lo_xy[1], zlo], [hi_xy[0], hi_xy[1], zhi],
                     SPACING, None, seed=seed)
    gap = pts[:, 2] - h_fn(pts[:, 0], pts[:, 1]).astype(np.float32)
    keep = ((gap > clearance) & (gap <= depth + clearance)
            & (scene_sdf(shapes)(pts) > clearance))
    return pts[keep]


def lane_region(role: str):
    lo_y, hi_y = LANES[role]
    xb = WATER_SEED_X if role == "water" else X_BAND
    return (xb[0], lo_y), (xb[1], hi_y)


def make_groups(scene: str, h_fn, shapes) -> dict:
    """Seed the lanes present in ``scene`` (identical per-lane sets in
    every scene: fixed region, depth, and rng seed per role)."""
    parts = {}
    for role in SCENE_ROLES[scene]:
        lo, hi = lane_region(role)
        if role == "water":       # pond: flat-topped wedge in the lane
            parts[role] = seed_on_terrain(h_fn, lo, hi, DEPTHS[role],
                                          shapes, seed=ROLE_SEED[role])
        else:                     # drape: uniform blanket on the slope
            parts[role] = seed_drape(h_fn, lo, hi, DEPTHS[role], shapes,
                                     seed=ROLE_SEED[role])
    return parts


# ----------------------------------------------------------------------- #
# per-material metrics
# ----------------------------------------------------------------------- #
def material_metrics(out_dir: Path, shapes, roles: dict, h_fn,
                     wall_x: float | None = None) -> dict:
    """Per-material final-frame metrics from traj_full.npz.

    ``roles``: role name -> engine material code (unique per scene).
    ``h_fn``: terrain height field (for height-above-terrain / aspect —
    the anti-slab gate).  ``wall_x``: chain face x (arrest bookkeeping);
    None when no chain (arrival/pond metrics then use the canonical
    MELT_CHAIN face x=0.38 as the reference plane so chained and
    no-chain timings are comparable)."""
    d = np.load(Path(out_dir) / "traj_full.npz")
    pos = d["pos"]
    final = pos[-1]
    mat = d["material"]
    wall_ref = wall_x if wall_x is not None else MELT_CHAIN[0][0]
    arrive_x = wall_ref + 0.06         # "wall zone": within ~4 cells uphill
    pond_zone = (wall_ref, wall_ref + 0.12)   # the pond behind the face

    def region_frac(p, region):
        lo = np.asarray(region[0], np.float32)
        hi = np.asarray(region[1], np.float32)
        return (float(np.all((p >= lo) & (p <= hi), axis=1).mean())
                if len(p) else 0.0)

    per = {}
    for role, code in roles.items():
        p = final[mat == code]
        com = p.mean(axis=0) if len(p) else np.zeros(3)
        spr = p.std(axis=0) if len(p) else np.zeros(3)
        lane_dev = abs(float(com[1]) - LANE_CENTER[role])
        # anti-slab gate: height above terrain (p95) vs horizontal spread.
        # Fluids sheet out (aspect << 1); an elastic slab stands at
        # aspect ~2.  Gate: aspect <= 2.
        if len(p):
            gap = p[:, 2] - h_fn(p[:, 0], p[:, 1]).astype(np.float32)
            h95 = float(np.percentile(gap, 95))
            spread_h = float(np.hypot(spr[0], spr[1]))
            aspect = h95 / max(spread_h, 1e-6)
        else:
            h95, spread_h, aspect = 0.0, 0.0, 0.0
        # LIQUID-FEEL diagnostics:
        # (a) streaming: first frame each particle enters the wall zone
        #     (x < wall_ref + 0.06) — median over arrivals = arrival timing;
        # (b) pond stratification: height-above-bed of the particles ponded
        #     just behind the face (x in pond_zone) at the final frame.
        sel = mat == code
        if sel.any():
            in_zone = pos[:, sel, 0] < arrive_x          # (T, n_role)
            ever = in_zone.any(axis=0)
            first = np.argmax(in_zone, axis=0)
            arr_med = (float(np.median(first[ever])) if ever.any() else None)
            arr_frac = float(ever.mean())
        else:
            arr_med, arr_frac = None, 0.0
        pz = p[(p[:, 0] >= pond_zone[0]) & (p[:, 0] <= pond_zone[1])] \
            if len(p) else p
        if len(pz):
            pgap = pz[:, 2] - h_fn(pz[:, 0], pz[:, 1]).astype(np.float32)
            pond = {"n": int(len(pz)),
                    "median_gap": round(float(np.median(pgap)), 4),
                    "p10_gap": round(float(np.percentile(pgap, 10)), 4),
                    "p90_gap": round(float(np.percentile(pgap, 90)), 4)}
        else:
            pond = {"n": 0, "median_gap": None, "p10_gap": None,
                    "p90_gap": None}
        per[role] = {
            "n": int(len(p)),
            "com": [round(float(v), 4) for v in com],
            "com_x": round(float(com[0]), 4),
            "com_y": round(float(com[1]), 4),
            "lane_center_y": LANE_CENTER[role],
            "lane_dev_y": round(lane_dev, 4),
            "lane_fidelity": bool(lane_dev <= LANE_TOL),
            "spread": [round(float(v), 4) for v in spr],
            "spread_x": round(float(spr[0]), 4),
            "spread_y": round(float(spr[1]), 4),
            "height_p95": round(h95, 4),
            "spread_h": round(spread_h, 4),
            "aspect": round(aspect, 4),
            "flows_not_slab": bool(aspect <= 2.0),
            "village_frac": round(region_frac(p, VILLAGE_REGION), 4),
            "basin_frac": round(region_frac(p, BASIN_REGION), 4),
            "upslope_frac": (round(float((p[:, 0] > 0.5).mean()), 4)
                             if len(p) else 0.0),
            "arrival_median_frame": (round(arr_med, 1)
                                     if arr_med is not None else None),
            "arrival_frac": round(arr_frac, 4),
            "pond": pond,
        }
        if wall_x is not None and len(p):
            per[role]["past_wall_frac"] = round(
                float((p[:, 0] < wall_x).mean()), 4)
    deep = float((scene_sdf(shapes)(final)
                  < -DEEP_PEN_CELLS / N_GRID).mean())
    # stability/settling: per-frame max particle displacement (explosion
    # check) and late com_x drift per material (drainage-by-horizon check)
    step = np.linalg.norm(np.diff(pos[:, :, :], axis=0), axis=2)
    max_step = step.max(axis=1)                       # per frame
    drift = {}
    for role, code in roles.items():
        sel = mat == code
        if sel.any():
            drift[role] = round(float(abs(pos[-1, sel, 0].mean()
                                          - pos[-11, sel, 0].mean())), 5)
    return {"per_material": per,
            "arrival_zone_x": round(float(arrive_x), 4),
            "pond_zone_x": [round(float(z), 4) for z in pond_zone],
            "deep_pen": round(deep, 5),
            "all_finite": bool(np.isfinite(final).all()),
            "max_step_disp": round(float(max_step.max()), 5),
            "final_step_disp": round(float(max_step[-1]), 5),
            "late_comx_drift_10f": drift}


def distinctness(per: dict) -> dict:
    """Lane-world distinctness: lane fidelity for >= 2 materials AND
    com_x mobility separation (>= 2 material pairs with gap >= COM_GAP)."""
    roles = sorted(per)
    gaps = {}
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            gaps[f"{a}-{b}"] = round(abs(per[a]["com_x"] - per[b]["com_x"]), 4)
    n_gap = sum(g >= COM_GAP for g in gaps.values())
    n_lane = sum(per[r]["lane_fidelity"] for r in roles)
    return {"com_x_gaps": gaps, "pairs_with_com_gap": n_gap,
            "lane_faithful_materials": n_lane,
            "distinct": bool(n_lane >= 2 and n_gap >= 2)}


def composition() -> dict:
    """Pair-vs-ternary deltas per material from the four melt bundles.

    THE COMPOSITION CLAIM: with identical lane seeds, each material keeps
    its lane behavior (|dcom_x|, |dcom_y| <= COMPOSE_TOL) when the unseen
    third material is added."""
    tern = json.loads(
        (CASE_ROOT / "melt_ternary_melt" / "summary.json").read_text()
    )["per_material"]
    rows, ok = [], True
    for scene in SCENES[:3]:
        pm = json.loads(
            (CASE_ROOT / f"melt_{scene}" / "summary.json").read_text()
        )["per_material"]
        for role in SCENE_ROLES[scene]:
            dx = abs(pm[role]["com_x"] - tern[role]["com_x"])
            dy = abs(pm[role]["com_y"] - tern[role]["com_y"])
            hold = dx <= COMPOSE_TOL and dy <= COMPOSE_TOL
            ok &= hold
            rows.append({
                "scene": scene, "material": role,
                "pair_com": [pm[role]["com_x"], pm[role]["com_y"]],
                "ternary_com": [tern[role]["com_x"], tern[role]["com_y"]],
                "dcom_x": round(dx, 4), "dcom_y": round(dy, 4),
                "composes": bool(hold)})
    return {"tol": COMPOSE_TOL, "rows": rows, "all_compose": bool(ok)}


# ----------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=SCENES)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--dry", action="store_true",
                    help="print per-lane N and exit (no simulation)")
    ap.add_argument("--no-chain", action="store_true",
                    help="ternary_melt without the defense chain "
                         "(bundle melt_ternary_nochain)")
    ap.add_argument("--compose", action="store_true",
                    help="pair-vs-ternary composition table from the four "
                         "existing bundles (no simulation)")
    # overrides (the defaults are the module constants)
    ap.add_argument("--visc-water", type=float, default=VISC["water"])
    ap.add_argument("--visc-snow", type=float, default=VISC["snow"])
    ap.add_argument("--visc-rock", type=float, default=VISC["rock"])
    ap.add_argument("--rho-water", type=float, default=RHO["water"])
    ap.add_argument("--rho-snow", type=float, default=RHO["snow"])
    ap.add_argument("--rho-rock", type=float, default=RHO["rock"])
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--dt", type=float, default=1.0e-4,
                    help="sweep only: substep dt (pair with --spf to keep "
                         "frame time dt*spf = 2e-3)")
    ap.add_argument("--spf", type=int, default=20,
                    help="sweep only: substeps per frame")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="sweep only: override the bundle directory")
    ap.add_argument("--chain-json", type=str, default=None,
                    help="sweep only: JSON [[cx,cy,yaw,half_len],...] "
                         "overriding MELT_CHAIN")
    args = ap.parse_args()

    if args.compose:
        comp = composition()
        (CASE_ROOT / "melt_ternary_melt" / "composition.json").write_text(
            json.dumps(comp, indent=2))
        print("[melt:compose] scene            material  d_com_x  d_com_y  ok")
        for r in comp["rows"]:
            print(f"[melt:compose] {r['scene']:<16s} {r['material']:<8s} "
                  f"{r['dcom_x']:7.4f}  {r['dcom_y']:7.4f}  {r['composes']}")
        print(f"[melt:compose] all_compose={comp['all_compose']} "
              f"(tol {COMPOSE_TOL})")
        return
    if not args.scene:
        ap.error("--scene is required unless --compose")
    if args.no_chain and args.scene != "ternary_melt":
        ap.error("--no-chain is only defined for ternary_melt")

    if args.chain_json is not None:
        custom = [tuple(map(float, seg)) for seg in json.loads(args.chain_json)]
        check_chain(custom)
    else:
        custom = None
    chain = [] if args.no_chain else (custom if custom is not None
                                      else MELT_CHAIN)
    h_fn = make_terrain()
    shapes = build_shapes(h_fn, chain)            # fixed static defense
    tag = "ternary_nochain" if args.no_chain else args.scene
    out_dir = args.out_dir if args.out_dir else CASE_ROOT / f"melt_{tag}"

    parts = make_groups(args.scene, h_fn, shapes)
    counts = {r: len(parts[r]) for r in parts}
    total = sum(counts.values())
    print(f"[melt:{tag}] N={total} " + json.dumps(counts))
    if args.dry:
        for role in SCENE_ROLES[args.scene]:
            (lo_x, lo_y), (hi_x, hi_y) = lane_region(role)
            print(f"[melt:{tag}] lane {role:6s} x=[{lo_x:.2f},{hi_x:.2f}] "
                  f"y=[{lo_y:.2f},{hi_y:.2f}] depth={DEPTHS[role]:.3f} "
                  f"n={counts[role]} ({counts[role] / total:.1%})")
        return

    groups, roles = [], {}
    for role in ("water", "rock", "snow"):        # birth order fixed
        if role not in parts or not len(parts[role]):
            continue
        mat_name, color = ROLE_MAT[role]
        groups.append(ParticleGroup(pos=parts[role], velocity=V_REST,
                                    material=mat_name, color=color,
                                    label=role))
        roles[role] = MATERIALS[mat_name]

    visc = {"water": args.visc_water, "snow": args.visc_snow,
            "rock": args.visc_rock}
    rho = {"water": args.rho_water, "snow": args.rho_snow,
           "rock": args.rho_rock}
    visc_t, rho_t = rheology_tuples(visc, rho, dt=args.dt)

    scene = DemoScene(
        name=f"melt_{tag}",
        groups=groups, shapes=shapes, horizon=args.horizon, n_grid=N_GRID,
        E=E_MELT, solid_friction=FRICTION, dt=args.dt,
        steps_per_frame=args.spf,
        material_constitutive=FLUID_ALL,
        material_visc=visc_t, material_rho=rho_t,
        targets={"village": VILLAGE_REGION, "basin": BASIN_REGION},
        camera=CAMERA)
    summary = run_demo(scene, out_dir, render=args.render)
    summary["flood"] = flood_metrics(out_dir)
    wall_x = chain[0][0] if chain else None
    summary.update(material_metrics(out_dir, shapes, roles, h_fn,
                                    wall_x=wall_x))
    summary["physics"] = {"E": E_MELT, "friction": FRICTION,
                          "constitutive": list(FLUID_ALL),
                          "visc": {r: visc[r] for r in sorted(visc)},
                          "rho": {r: rho[r] for r in sorted(rho)},
                          "horizon": args.horizon,
                          "chain": [list(seg) for seg in chain]}
    if args.scene == "ternary_melt":
        summary["distinctness"] = distinctness(summary["per_material"])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    dump_structures(out_dir, h_fn, chain)
    print(f"[melt:{tag}] flood " + json.dumps(summary["flood"]))
    print(f"[melt:{tag}] per_material "
          + json.dumps(summary["per_material"]))
    print(f"[melt:{tag}] deep_pen {summary['deep_pen']}")
    if "distinctness" in summary:
        print(f"[melt:{tag}] distinctness "
              + json.dumps(summary["distinctness"]))


if __name__ == "__main__":
    main()
