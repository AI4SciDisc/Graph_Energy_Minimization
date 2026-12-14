"""Taichi MLS-MPM engine of Protect the Village (2D + 3D, multi-material).

A direct, dim-generic adaptation of the canonical Taichi ``mpm99`` MLS-MPM
solver (Hu et al., "A Moving Least Squares Material Point Method with
Displacement Discontinuity and Two-Way Rigid Body Coupling", SIGGRAPH 2018).
Three material models cover the benchmark's material families:

    MAT_LIQUID (0)  weakly-compressible fluid     -> water-like domains
    MAT_JELLY  (1)  fixed-corotated elastic        -> goop / viscoelastic
    MAT_SNOW   (2)  elastoplastic (clamped SVD)     -> sand / granular proxy

The same kernels run on ``ti.cpu`` and ``ti.cuda`` unchanged.

Determinism: P2G uses parallel atomic adds whose float summation order is
thread-dependent. With ``deterministic=True`` the engine pins Taichi to a single
CPU thread, making rollouts bitwise-reproducible from a fixed initial state.

``taichi`` is imported lazily (only when :class:`MLSMPMSim` is constructed) so
that importing this module in an environment without taichi never fails.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

MAT_LIQUID = 0
MAT_JELLY = 1
MAT_SNOW = 2
MATERIAL_NAMES = {MAT_LIQUID: "liquid", MAT_JELLY: "jelly", MAT_SNOW: "snow"}


@dataclass
class MLSMPMConfig:
    """Solver parameters. Defaults follow mpm99 and are stable for debug scale."""

    dim: int = 2
    n_grid: int = 64
    dt: float = 1.0e-4
    steps_per_frame: int = 20          # substeps advanced per recorded frame
    p_rho: float = 1.0
    E: float = 400.0                   # Young's modulus
    nu: float = 0.2                    # Poisson ratio
    gravity: float = 9.8 * 5.0         # downward accel (mpm99-scaled units)
    bound: int = 3                     # boundary cells (separating domain walls)
    # snow/sand plasticity clamp on singular values
    snow_clamp_lo: float = 1.0 - 2.5e-2
    snow_clamp_hi: float = 1.0 + 4.5e-3
    # snow/sand hardening coefficient in h = exp(k*(1-Jp)). mpm99 uses 10 (snow
    # packs/stiffens when compressed). Lower -> more granular, less cohesive
    # (sand does not harden); 0 = no hardening.
    snow_hardening: float = 10.0
    # jelly stiffness multiplier (fixed-corotated h). mpm99 uses 0.3; lower ->
    # softer, more flowing viscoelastic (slush), higher -> stiffer rubber.
    jelly_softness: float = 0.3
    # Per-material-ID rheology (index = MAT_* code 0..2). `constitutive` remaps
    # an ID to another constitutive branch — e.g. (0, 0, 0) simulates all three
    # IDs as fluids ("fluidized" debris/slush) while keeping their IDs for
    # metrics/rendering. `rho` scales particle mass; `visc` adds a Newtonian
    # viscous stress mu*(grad v + grad v^T) on the LIQUID branch (explicit
    # stability at dt=1e-4, n_grid=64: visc <~ 0.4). Defaults reproduce the
    # classic three-model behaviour bitwise.
    material_constitutive: Tuple[int, int, int] = (MAT_LIQUID, MAT_JELLY, MAT_SNOW)
    material_rho: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    material_visc: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # static-solid grid BC: tangential retention under Coulomb friction.
    # 1.0 = frictionless slip, 0.0 = sticky (no-slip). Sand on ramps wants slip.
    solid_friction: float = 0.4
    deterministic: bool = True
    arch: str = "cpu"                  # "cpu" or "cuda"

    @property
    def dx(self) -> float:
        return 1.0 / self.n_grid

    @property
    def p_vol(self) -> float:
        return (self.dx * 0.5) ** self.dim

    @property
    def p_mass(self) -> float:
        return self.p_vol * self.p_rho


class MLSMPMSim:
    """Stateful MLS-MPM simulator over the unit box ``[0, 1]^dim``."""

    def __init__(self, cfg: MLSMPMConfig, max_particles: int):
        import taichi as ti  # lazy

        self.ti = ti
        self.cfg = cfg
        self.dim = cfg.dim
        self.max_particles = int(max_particles)
        self._n = 0
        self._n_total = 0

        os.environ.pop("TI_OFFLINE_CACHE", None)
        cache_dir = os.environ.get(
            "TI_OFFLINE_CACHE_FILE_PATH",
            os.path.join(os.environ.get("TMPDIR", "/tmp"), "taichi-ticache"),
        )
        os.makedirs(cache_dir, exist_ok=True)
        init_kw = dict(default_fp=ti.f32, random_seed=0, offline_cache=False,
                       offline_cache_file_path=cache_dir)
        if cfg.deterministic and cfg.arch == "cpu":
            init_kw["cpu_max_num_threads"] = 1
        arch = ti.cuda if cfg.arch == "cuda" else ti.cpu
        ti.init(arch=arch, **init_kw)

        dim, n_grid, mp = self.dim, cfg.n_grid, self.max_particles
        self.x = ti.Vector.field(dim, dtype=ti.f32, shape=mp)
        self.v = ti.Vector.field(dim, dtype=ti.f32, shape=mp)
        self.C = ti.Matrix.field(dim, dim, dtype=ti.f32, shape=mp)
        self.F = ti.Matrix.field(dim, dim, dtype=ti.f32, shape=mp)
        self.Jp = ti.field(dtype=ti.f32, shape=mp)
        self.material = ti.field(dtype=ti.i32, shape=mp)
        grid_shape = (n_grid,) * dim
        self.grid_v = ti.Vector.field(dim, dtype=ti.f32, shape=grid_shape)
        self.grid_m = ti.field(dtype=ti.f32, shape=grid_shape)
        self.gravity = ti.Vector.field(dim, dtype=ti.f32, shape=())
        # runtime active-particle count: padding slots (>= n_active) never enter
        # the P2G/G2P loops, so they exert no force and are not advected.
        self.n_active = ti.field(dtype=ti.i32, shape=())
        # external (time-varying) acceleration added in the grid update, e.g.
        # container shaking; default zero (set per-substep via set_ext_accel).
        self.ext_accel = ti.Vector.field(dim, dtype=ti.f32, shape=())
        # static solid mask on the grid (1 = solid/no-go); default all-free
        # (set per-scene via set_solids). Collision uses a separating BC with the
        # outward solid surface normal in grid_solid_normal + Coulomb friction.
        self.grid_solid = ti.field(dtype=ti.i32, shape=grid_shape)
        self.grid_solid_normal = ti.Vector.field(dim, dtype=ti.f32, shape=grid_shape)

        # Solver params live in FIELDS (not baked into the compiled kernel) so a
        # single compiled kernel serves records with different E / hardening /
        # friction. One Taichi runtime + one kernel are then reused across all
        # rollouts of a process (one ti.init per process, not per record).
        self.mu_0 = ti.field(dtype=ti.f32, shape=())
        self.lambda_0 = ti.field(dtype=ti.f32, shape=())
        self.snow_hardening = ti.field(dtype=ti.f32, shape=())
        self.solid_friction = ti.field(dtype=ti.f32, shape=())
        self.snow_clamp_lo = ti.field(dtype=ti.f32, shape=())
        self.snow_clamp_hi = ti.field(dtype=ti.f32, shape=())
        self.jelly_softness = ti.field(dtype=ti.f32, shape=())
        self.mat_constitutive = ti.field(dtype=ti.i32, shape=3)
        self.mat_rho = ti.field(dtype=ti.f32, shape=3)
        self.mat_visc = ti.field(dtype=ti.f32, shape=3)
        self.set_solver_params(cfg.E, cfg.nu, cfg.gravity, cfg.snow_hardening,
                               cfg.solid_friction, cfg.snow_clamp_lo, cfg.snow_clamp_hi,
                               cfg.jelly_softness)
        self.set_material_params(cfg.material_constitutive, cfg.material_rho,
                                 cfg.material_visc)

    def set_material_params(self, constitutive, rho, visc) -> None:
        """Upload per-material-ID rheology (see MLSMPMConfig docs)."""
        for i in range(3):
            self.mat_constitutive[i] = int(constitutive[i])
            self.mat_rho[i] = float(rho[i])
            self.mat_visc[i] = float(visc[i])

    def set_solver_params(self, E: float, nu: float, gravity: float,
                          snow_hardening: float, solid_friction: float,
                          clamp_lo: float, clamp_hi: float,
                          jelly_softness: float = 0.3) -> None:
        """Upload per-record solver params (no recompile)."""
        self.mu_0[None] = E / (2 * (1 + nu))
        self.lambda_0[None] = E * nu / ((1 + nu) * (1 - 2 * nu))
        self.snow_hardening[None] = snow_hardening
        self.jelly_softness[None] = jelly_softness
        self.solid_friction[None] = solid_friction
        self.snow_clamp_lo[None] = clamp_lo
        self.snow_clamp_hi[None] = clamp_hi
        g = np.zeros(self.dim, dtype=np.float32)
        g[-1] = -gravity
        self.gravity.from_numpy(g)

    # ------------------------------------------------------------------ #
    def set_particles(self, x0: np.ndarray, v0: np.ndarray,
                      material: np.ndarray, n_active_init: Optional[int] = None) -> None:
        """Load initial particle state. Shapes: x0/v0 [N, dim], material [N].

        ``n_active_init`` (default N) sets how many particles are initially live;
        inflow domains place all N at the inlet but start with a small active set
        and grow it via :meth:`bump_active`.
        """
        x0 = np.asarray(x0, dtype=np.float32)
        v0 = np.asarray(v0, dtype=np.float32)
        material = np.asarray(material, dtype=np.int32)
        n = x0.shape[0]
        if n > self.max_particles:
            raise ValueError(f"{n} particles > max_particles {self.max_particles}")
        if x0.shape[1] != self.dim or v0.shape != x0.shape:
            raise ValueError(f"bad particle shapes x0={x0.shape} v0={v0.shape} dim={self.dim}")
        self._n = n
        # Pad to max_particles (extra slots parked at box center, inert liquid
        # with zero velocity; they never receive forces that move them far, and
        # are sliced off in get_state()).
        pad = self.max_particles - n
        xb = np.full((self.max_particles, self.dim), 0.5, np.float32)
        vb = np.zeros((self.max_particles, self.dim), np.float32)
        mb = np.zeros(self.max_particles, np.int32)
        xb[:n] = x0
        vb[:n] = v0
        mb[:n] = material
        self.x.from_numpy(xb)
        self.v.from_numpy(vb)
        self.material.from_numpy(mb)
        self._n = n
        self._n_total = n
        self.n_active[None] = n if n_active_init is None else int(n_active_init)
        self._reset_deformation()

    def _reset_deformation(self):
        ti = self.ti
        eye = np.broadcast_to(np.eye(self.dim, dtype=np.float32),
                              (self.max_particles, self.dim, self.dim)).copy()
        self.F.from_numpy(eye)
        self.C.from_numpy(np.zeros((self.max_particles, self.dim, self.dim), np.float32))
        self.Jp.from_numpy(np.ones(self.max_particles, np.float32))
        self._build_kernels()

    def _build_kernels(self):
        if getattr(self, "_kernels_built", False):
            return
        ti = self.ti
        dim = self.dim
        n_grid = self.cfg.n_grid
        dx = self.cfg.dx
        inv_dx = float(n_grid)
        dt = self.cfg.dt
        p_vol = self.cfg.p_vol
        p_mass = self.cfg.p_mass
        bound = self.cfg.bound
        # solver params are read from FIELDS (set via set_solver_params) so the
        # kernel is compiled once and reused across records with different params.
        mu_0, lambda_0 = self.mu_0, self.lambda_0
        clamp_lo, clamp_hi = self.snow_clamp_lo, self.snow_clamp_hi
        snow_hardening, solid_friction = self.snow_hardening, self.solid_friction
        jelly_softness = self.jelly_softness
        mat_con, mat_rho, mat_visc = self.mat_constitutive, self.mat_rho, self.mat_visc

        x, v, C, F, Jp, material = self.x, self.v, self.C, self.F, self.Jp, self.material
        grid_v, grid_m, gravity, n_active = (
            self.grid_v, self.grid_m, self.gravity, self.n_active)
        ext_accel, grid_solid = self.ext_accel, self.grid_solid
        grid_solid_normal = self.grid_solid_normal

        @ti.kernel
        def substep():
            # clear grid
            for I in ti.grouped(grid_m):
                grid_v[I] = ti.Vector.zero(ti.f32, dim)
                grid_m[I] = 0.0
            # particle -> grid
            for p in range(n_active[None]):
                base = (x[p] * inv_dx - 0.5).cast(ti.i32)
                # defensive clamp: guarantee base..base+2 are in-grid so a stray
                # or non-finite position can never cause an out-of-bounds access.
                for d in ti.static(range(dim)):
                    base[d] = ti.min(ti.max(base[d], 0), n_grid - 3)
                fx = x[p] * inv_dx - base.cast(ti.f32)
                w = [0.5 * (1.5 - fx) ** 2,
                     0.75 - (fx - 1.0) ** 2,
                     0.5 * (fx - 0.5) ** 2]
                F[p] = (ti.Matrix.identity(ti.f32, dim) + dt * C[p]) @ F[p]
                # constitutive branch: remappable per material ID (fluidized
                # granular/slush keep their ID but run the LIQUID branch)
                con = mat_con[material[p]]
                h = ti.exp(snow_hardening[None] * (1.0 - Jp[p]))
                if con == MAT_JELLY:
                    h = jelly_softness[None]
                mu = mu_0[None] * h
                la = lambda_0[None] * h
                if con == MAT_LIQUID:
                    mu = 0.0
                U, sig, V = ti.svd(F[p])
                J = 1.0
                for d in ti.static(range(dim)):
                    new_sig = sig[d, d]
                    if con == MAT_SNOW:
                        new_sig = ti.min(ti.max(sig[d, d], clamp_lo[None]), clamp_hi[None])
                    Jp[p] *= sig[d, d] / new_sig
                    sig[d, d] = new_sig
                    J *= new_sig
                if con == MAT_LIQUID:
                    # reset deformation to a pure volume change: det must equal J,
                    # so scale identity by J**(1/dim) (sqrt in 2D, cbrt in 3D).
                    F[p] = ti.Matrix.identity(ti.f32, dim) * ti.pow(J, 1.0 / dim)
                elif con == MAT_SNOW:
                    F[p] = U @ sig @ V.transpose()
                stress = (2 * mu * (F[p] - U @ V.transpose()) @ F[p].transpose()
                          + ti.Matrix.identity(ti.f32, dim) * la * J * (J - 1))
                if con == MAT_LIQUID and mat_visc[material[p]] > 0:
                    # Newtonian viscous Cauchy stress mu_visc*(grad v + grad v^T);
                    # in MLS-MPM the APIC matrix C approximates grad v.
                    stress += mat_visc[material[p]] * (C[p] + C[p].transpose())
                stress = (-dt * p_vol * 4 * inv_dx * inv_dx) * stress
                pm = p_mass * mat_rho[material[p]]
                affine = stress + pm * C[p]
                for I in ti.static(ti.ndrange(*((3,) * dim))):
                    offset = ti.Vector(I)
                    dpos = (offset.cast(ti.f32) - fx) * dx
                    weight = 1.0
                    for d in ti.static(range(dim)):
                        weight *= w[I[d]][d]
                    grid_v[base + offset] += weight * (pm * v[p] + affine @ dpos)
                    grid_m[base + offset] += weight * pm
            # grid update + boundary conditions
            for I in ti.grouped(grid_m):
                if grid_m[I] > 0:
                    gv = grid_v[I] / grid_m[I]
                    gv += dt * (gravity[None] + ext_accel[None])
                    for d in ti.static(range(dim)):
                        if I[d] < bound and gv[d] < 0:
                            gv[d] = 0.0
                        if I[d] > n_grid - bound and gv[d] > 0:
                            gv[d] = 0.0
                    # static solids (ramps/floors/obstacles): separating BC with
                    # Coulomb friction. Cancel the velocity component going INTO
                    # the solid (along -normal); damp the remaining tangential
                    # velocity by friction*|v_normal_in| (Coulomb). A zero normal
                    # falls back to fully sticky (no-slip).
                    if grid_solid[I] == 1:
                        n = grid_solid_normal[I]
                        if n.norm() > 1e-6:
                            vn = gv.dot(n)
                            if vn < 0.0:
                                gv = gv - vn * n          # remove inward normal part
                                vt_norm = gv.norm()       # remaining = tangential
                                if vt_norm > 1e-9:
                                    # Coulomb: lose up to friction*|vn| of tangential
                                    scale = ti.max(0.0, 1.0 - solid_friction[None] * (-vn) / vt_norm)
                                    gv = gv * scale
                        else:
                            gv = ti.Vector.zero(ti.f32, dim)
                    grid_v[I] = gv
            # grid -> particle
            for p in range(n_active[None]):
                base = (x[p] * inv_dx - 0.5).cast(ti.i32)
                # defensive clamp: guarantee base..base+2 are in-grid so a stray
                # or non-finite position can never cause an out-of-bounds access.
                for d in ti.static(range(dim)):
                    base[d] = ti.min(ti.max(base[d], 0), n_grid - 3)
                fx = x[p] * inv_dx - base.cast(ti.f32)
                w = [0.5 * (1.5 - fx) ** 2,
                     0.75 - (fx - 1.0) ** 2,
                     0.5 * (fx - 0.5) ** 2]
                new_v = ti.Vector.zero(ti.f32, dim)
                new_C = ti.Matrix.zero(ti.f32, dim, dim)
                for I in ti.static(ti.ndrange(*((3,) * dim))):
                    offset = ti.Vector(I)
                    dpos = offset.cast(ti.f32) - fx
                    g_v = grid_v[base + offset]
                    weight = 1.0
                    for d in ti.static(range(dim)):
                        weight *= w[I[d]][d]
                    new_v += weight * g_v
                    new_C += 4 * inv_dx * weight * g_v.outer_product(dpos)
                v[p] = new_v
                C[p] = new_C
                x[p] += dt * new_v
                # keep particles inside the stencil-safe interior of the box
                for d in ti.static(range(dim)):
                    lo = bound * dx
                    hi = 1.0 - bound * dx
                    if x[p][d] < lo:
                        x[p][d] = lo
                    if x[p][d] > hi:
                        x[p][d] = hi

        self._substep = substep
        self._kernels_built = True

    # ------------------------------------------------------------------ #
    def step(self):
        self._substep()

    def set_ext_accel(self, accel: np.ndarray):
        """Set the external (time-varying) acceleration added in the grid update.

        Used for container shaking / box control: pass a length-``dim`` vector
        before each substep. Reset to zero to stop shaking.
        """
        a = np.zeros(self.dim, np.float32)
        a[:] = np.asarray(accel, np.float32).reshape(self.dim)
        self.ext_accel.from_numpy(a)

    def set_solids(self, solid_mask: np.ndarray,
                   solid_normal: Optional[np.ndarray] = None) -> None:
        """Set the static solid grid mask (1 = solid). Shape ``(n_grid,)*dim``.

        ``solid_normal`` (``(n_grid,)*dim + (dim,)``) is the outward surface
        normal per cell, used for the separating/slip BC. If omitted, a zero
        normal falls back to a sticky (no-slip) BC at those cells.
        """
        m = np.asarray(solid_mask, np.int32)
        if m.shape != (self.cfg.n_grid,) * self.dim:
            raise ValueError(f"solid mask shape {m.shape} != {(self.cfg.n_grid,)*self.dim}")
        self.grid_solid.from_numpy(m)
        if solid_normal is None:
            solid_normal = np.zeros((self.cfg.n_grid,) * self.dim + (self.dim,), np.float32)
        self.grid_solid_normal.from_numpy(np.asarray(solid_normal, np.float32))

    def bump_active(self, k: int) -> int:
        """Activate the next ``k`` pre-placed particles (inflow). Returns new count.

        Inflow domains pre-place all particles at the inlet (via
        :meth:`set_particles`) with the inflow velocity; this reveals them in
        scheduled batches so the active set grows over the rollout.
        """
        new = min(self._n_total, int(self.n_active[None]) + int(k))
        self.n_active[None] = new
        return new

    @property
    def n_total(self) -> int:
        return self._n_total

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (positions, velocities) for the active particles, [n_active, dim]."""
        na = int(self.n_active[None])
        xs = self.x.to_numpy()[:na]
        vs = self.v.to_numpy()[:na]
        return xs.astype(np.float32), vs.astype(np.float32)

    def get_full_state(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return state for the first ``n`` slots (active + parked), [n, dim].

        Inflow domains read a fixed ``n`` (= final particle count) every frame so
        the trajectory has a constant ``N``; parked (not-yet-born) particles sit
        at the inlet until activated by :meth:`bump_active`.
        """
        xs = self.x.to_numpy()[:n]
        vs = self.v.to_numpy()[:n]
        return xs.astype(np.float32), vs.astype(np.float32)

    def rollout(self, n_frames: int) -> Tuple[np.ndarray, np.ndarray, dict]:
        """Advance and record ``n_frames`` frames (frame 0 = initial state).

        Returns positions [n_frames, n, dim], velocities [n_frames, n, dim],
        and an ``info`` dict (finite flag, max speed, substep count).
        """
        spf = self.cfg.steps_per_frame
        n = self._n_total
        pos = np.zeros((n_frames, n, self.dim), np.float32)
        vel = np.zeros((n_frames, n, self.dim), np.float32)
        x0, v0 = self.get_full_state(n)
        pos[0], vel[0] = x0, v0
        nonfinite = False
        for t in range(1, n_frames):
            for _ in range(spf):
                self.step()
            xs, vs = self.get_full_state(n)
            if not (np.isfinite(xs).all() and np.isfinite(vs).all()):
                nonfinite = True
                xs = np.nan_to_num(xs)
                vs = np.nan_to_num(vs)
            pos[t], vel[t] = xs, vs
        info = {
            "finite": not nonfinite,
            "max_speed": float(np.abs(vel).max()) if vel.size else 0.0,
            "substeps": (n_frames - 1) * spf,
            "n_particles": n,
        }
        return pos, vel, info
