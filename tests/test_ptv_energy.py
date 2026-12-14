"""Contract tests of the Protect-the-Village energy (``benchmarks/ptv/gem_v2.py``: GEMv2, the slice factor graph).

Run with pytest, or directly: ``python tests/test_ptv_energy.py``.

Gates (tiny synthetic scene N=300, T=40, K=3; CPU, single-thread for the
bitwise checks):

  (a) subsampled-gradient EXACT equality — grad of energy_subsampled w.r.t.
      the sampled particles' coordinates == the full energy's grad at those
      coordinates (factor locality; atol 1e-6), AND the design gradient
      grad_gamma == the full energy's (the trainer regresses it against the
      full eps_g);
  (b) continuity — sweep one particle across flow-patch boundaries in 50
      steps: E has no jump, grad is finite everywhere sampled;
  (c) pad-inertness — garbage (NaN/±1e30) in masked gamma rows changes
      NOTHING (E bitwise-equal);
  (d) two readouts — a disjoint shifted duplicate of the particle set makes
      the EXTENSIVE E roughly double (new occupied factors) while the
      INTENSIVE E/n_active stays roughly constant;
  (e) double-backprop — DSM-style loss ||grad_z E - eps||^2 backward()
      produces finite parameter grads through checkpointed chunks;
  (f) NEVER-global-normalize — per-coordinate grad magnitudes on the original
      particles do NOT shrink ~1/(N*T) when N doubles;
  (g) module coverage law — E_mod divides by the same temporal window
      coverage as E_flow, so it scales with covered TIME, not with the number
      of half-overlapping windows (train M=1 vs inference M>>1).
"""

import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

torch.set_num_threads(1)          # bitwise determinism for gate (c)
torch.manual_seed(0)

from benchmarks.ptv.design_space import DesignSpace  # noqa: E402
from benchmarks.ptv.gem_v2 import GEMv2, GEMv2Config  # noqa: E402

N, T, K = 300, 40, 3
AXIS = "parts"
GAMMA = np.array([[0.35, 0.30, 20.0, 0.030],
                  [0.45, 0.25, 90.0, 0.040],
                  [0.50, 0.38, 150.0, 0.050]], np.float32)


def build_scene(n=N, t=T):
    rng = np.random.default_rng(0)
    material = rng.integers(0, 3, n).astype(np.int8)
    return {"axis": AXIS, "material": material,
            "rheology": {"water": [0.0, 1.0], "rock": [0.01, 1.8],
                         "snow": [0.03, 0.9]},
            "k_max": 8, "horizon": t,
            "active": np.full(t, n, np.int32)}


def build_traj(n=N, t=T):
    """Synthetic scaffold: drifting cloud over the valley + a few particles
    parked near each wall so module slices are occupied."""
    rng = np.random.default_rng(1)
    x0 = np.stack([rng.uniform(0.25, 0.60, n), rng.uniform(0.15, 0.45, n),
                   rng.uniform(0.10, 0.22, n)], 1)
    for k in range(K):
        sl = slice(20 * k, 20 * (k + 1))
        x0[sl, 0] = GAMMA[k, 0] + rng.normal(0, 0.04, 20)
        x0[sl, 1] = GAMMA[k, 1] + rng.normal(0, 0.04, 20)
    steps = rng.normal(0, 0.004, (t, n, 3)).cumsum(0)
    return torch.tensor(x0[None] + steps, dtype=torch.float32)


def build_model():
    cfg = GEMv2Config(axis=AXIS, hidden=32, vec_dim=4, tau_emb=16,
                      chunk_frames=16, k_max=8)
    model = GEMv2(cfg)
    # zero-init final layers give E == 0; de-zero them (seeded) so the
    # contract gates exercise a non-trivial landscape
    g = torch.Generator().manual_seed(7)
    for p in model.parameters():
        if p.abs().sum() == 0:
            with torch.no_grad():
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return model


MODEL = build_model()
DS = DesignSpace(AXIS)
Z_NP, MASK_NP = DS.encode(GAMMA)
GZ = torch.tensor(Z_NP)
GM = torch.tensor(MASK_NP)
TAU = torch.tensor(0.3)
STATIC = MODEL.build_static(build_scene())
X0 = build_traj()


def test_a_subsampled_grad_exact():
    # The subsample deliberately MISSES unit 0 entirely: every particle in it
    # stays farther than 0.20 from that unit's centre at every frame, well
    # past its reach (hl + mod_radius <= 0.164). A module window occupied
    # only by NON-sampled particles must still contribute its exact design
    # gradient, so this is the case that discriminates the contract.
    far = ((X0[:, :, :2] - torch.tensor(GAMMA[0, :2])).norm(dim=-1)
           .amin(dim=0) > 0.20)
    idx = far.nonzero(as_tuple=False)[:, 0]
    assert idx.numel() >= 8, int(idx.numel())
    X = X0.clone().requires_grad_(True)
    Gf = GZ.clone().requires_grad_(True)
    E, n_full = MODEL.energy(STATIC, X, 0, Gf, GM, TAU)
    g_full, gg_full = torch.autograd.grad(E, (X, Gf))

    Xs = X0.clone().requires_grad_(True)
    Gs = GZ.clone().requires_grad_(True)
    Es, n_sub = MODEL.energy_subsampled(STATIC, Xs, 0, Gs, GM, TAU, idx)
    g_sub, gg_sub = torch.autograd.grad(Es, (Xs, Gs))

    d = (g_sub[:, idx] - g_full[:, idx]).abs().max()
    dg = (gg_sub[GM] - gg_full[GM]).abs().max()
    assert torch.isfinite(E) and E >= 0, float(E)
    assert n_sub <= n_full, (n_sub, n_full)
    assert torch.allclose(g_sub[:, idx], g_full[:, idx], atol=1e-6), float(d)
    # untouched factors must not leak: coords of sampled particles get the
    # exact factor-local gradient, nothing more
    # ...and the DESIGN gradient must be exact too : the trainer
    # regresses grad_gamma of the SUBSAMPLED energy against the full eps_g,
    # so every occupied module window has to be instantiated regardless of
    # whether the subsample happens to touch it.
    assert float(gg_full[0].abs().max()) > 0, "design gradient is identically 0"
    assert torch.allclose(gg_sub[GM], gg_full[GM], atol=1e-6), float(dg)
    print(f"  (a) sub-grad max|diff| X={float(d):.2e} gamma={float(dg):.2e}  "
          f"(n_sub={int(idx.numel())} particles, none in unit 0) "
          f"n_active full={n_full} sub={n_sub}")


def _sweep(xvals, grad_every=0):
    Es = []
    for i, xv in enumerate(xvals):
        X = X0.clone()
        X[:, 299, 0] = float(xv)
        need_grad = grad_every and (i % grad_every == 0)
        X.requires_grad_(bool(need_grad))
        E, _ = MODEL.energy(STATIC, X, 0, GZ, GM, TAU)
        if need_grad:
            g = torch.autograd.grad(E, X)[0]
            assert torch.isfinite(g).all(), f"nonfinite grad at x={xv}"
        Es.append(float(E))
    return np.asarray(Es)


def test_b_continuity_across_patch_boundary():
    # particle 299 sweeps +x from inside the cloud into empty lattice cells,
    # crossing several patch boundaries (stride 0.125); occupancy changes
    # discretely but E must stay continuous with finite grads.
    # Continuity criterion: refine the sweep 50x around the largest step —
    # a smooth E shrinks the max delta ~linearly with step size, a jump
    # keeps it constant.
    xs = np.linspace(0.40, 0.70, 50)
    Es = _sweep(xs, grad_every=7)
    assert np.isfinite(Es).all()
    deltas = np.abs(np.diff(Es))
    rng_e = Es.max() - Es.min()
    i = int(deltas.argmax())
    fine = np.linspace(xs[i], xs[i + 1], 51)
    Ef = _sweep(fine, grad_every=10)
    df = np.abs(np.diff(Ef))
    shrink = df.max() / max(deltas.max(), 1e-12)
    assert deltas.max() <= 0.6 * rng_e + 1e-8, (deltas.max(), rng_e)
    assert shrink <= 0.25, \
        f"E jump at x=[{xs[i]:.4f},{xs[i+1]:.4f}]: refine shrink={shrink:.3f}"
    print(f"  (b) E range={rng_e:.4f}  max coarse delta={deltas.max():.5f}; "
          f"50x refinement shrinks it to {shrink:.1%} (smooth)")


def test_c_pad_inertness():
    E0, n0 = MODEL.energy(STATIC, X0.clone(), 0, GZ, GM, TAU)
    for garbage in (float("nan"), 1e30, -1e30, 123.456):
        gz = GZ.clone()
        gz[~GM] = garbage
        E1, n1 = MODEL.energy(STATIC, X0.clone(), 0, gz, GM, TAU)
        assert torch.equal(E0, E1), (garbage, float(E0), float(E1))
        assert n0 == n1
    # padded rows of the design gradient are exactly zero
    gz = GZ.clone().requires_grad_(True)
    E, _ = MODEL.energy(STATIC, X0.clone(), 0, gz, GM, TAU)
    gg = torch.autograd.grad(E, gz)[0]
    assert torch.equal(gg[~GM], torch.zeros_like(gg[~GM]))
    print(f"  (c) E bitwise-stable under pad garbage: E={float(E0):.6f}")


def _terms_and_grad(static, X, gz):
    X = X.clone().requires_grad_(True)
    terms = MODEL.energy_terms(static, X, 0, gz, GM, TAU)
    E = sum(e for e, _ in terms.values())
    n = int(sum(n for _, n in terms.values()))
    g = torch.autograd.grad(E, X, retain_graph=True)[0]
    g_flow = torch.autograd.grad(terms["flow"][0], X)[0]
    ef = {k: float(e) for k, (e, _) in terms.items()}
    nf = {k: int(n) for k, (_, n) in terms.items()}
    return float(E), n, g, g_flow, ef, nf


def test_d_f_two_readouts_and_no_global_normalization():
    # doubled scene: disjoint copy shifted by +0.5 in y (an integer number
    # of lattice strides, so its cell-occupancy pattern is an exact
    # translate) occupies FRESH flow patches. Doubling the particle content
    # doubles the FLOW factor set (the N-scaling factor type); the design
    # factors (mod/pair/glob) stay put because the design did not change.
    # So: extensive flow E ~x2, total E grows by exactly that flow delta,
    # and both intensive readouts (per active factor) stay ~constant.
    scene2 = build_scene(2 * N)
    scene2["material"] = np.concatenate([build_scene()["material"]] * 2)
    static2 = MODEL.build_static(scene2)
    X2 = torch.cat([X0, X0 + torch.tensor([0.0, 0.5, 0.0])], dim=1)

    E1, n1, g1, gf1, ef1, nf1 = _terms_and_grad(STATIC, X0, GZ)
    E2, n2, g2, gf2, ef2, nf2 = _terms_and_grad(static2, X2, GZ)
    flow_ext = ef2["flow"] / ef1["flow"]
    flow_int = (ef2["flow"] / nf2["flow"]) / (ef1["flow"] / nf1["flow"])
    ext_ratio = E2 / E1
    int_ratio = (E2 / n2) / (E1 / n1)
    print(f"  (d) flow E x{flow_ext:.2f} ({nf1['flow']}->{nf2['flow']} "
          f"factors, intensive x{flow_int:.2f}); total E {E1:.4f}->{E2:.4f} "
          f"(x{ext_ratio:.2f}), E/n_active x{int_ratio:.2f}")
    assert np.isfinite(E1 / n1) and np.isfinite(E2 / n2)
    assert 1.6 <= flow_ext <= 2.4, flow_ext          # extensive ~doubles
    assert 0.75 <= flow_int <= 1.33, flow_int        # intensive ~constant
    assert 1.3 <= ext_ratio <= 2.4, ext_ratio        # total: + flow delta
    assert 0.5 <= int_ratio <= 1.6, int_ratio

    # (f) NEVER normalize by the global factor count: the per-coordinate
    # score of the tiled factor type must be UNCHANGED on the original
    # coordinates when N doubles (the v1 1/(N*T) bug would halve it, since
    # n_active goes 89 -> ~165), and the composed grad must not collapse.
    mf1 = float(gf1.abs().median())
    mf2 = float(gf2[:, :N].abs().median())
    flow_g_ratio = mf2 / max(mf1, 1e-30)
    m1 = float(g1.abs().median())
    m2 = float(g2[:, :N].abs().median())
    tot_g_ratio = m2 / max(m1, 1e-30)
    print(f"  (f) flow-grad median ratio {flow_g_ratio:.4f} (must be ~1); "
          f"composed-grad ratio {tot_g_ratio:.3f}")
    assert 0.8 <= flow_g_ratio <= 1.25, flow_g_ratio
    # coarse backstop on the composed grad: the single glob factor mean-pools
    # over the scene (its own grads dilute ~1/N by design), so the composed
    # median may drop somewhat — but a global 1/factor-count normalization
    # would scale EVERY coordinate by ~n1/n2 and repeated doublings would
    # collapse the score; the sharp per-type fence above is flow_g_ratio.
    assert tot_g_ratio >= 0.45, tot_g_ratio


def test_e_double_backprop_dsm():
    X = X0.clone().requires_grad_(True)
    gz = GZ.clone().requires_grad_(True)
    E, _ = MODEL.energy(STATIC, X, 0, gz, GM, TAU)
    gX, gG = torch.autograd.grad(E, (X, gz), create_graph=True)
    g_eps = torch.Generator().manual_seed(11)
    eps_x = torch.randn(gX.shape, generator=g_eps)
    eps_g = torch.randn(gG.shape, generator=g_eps)
    loss = ((gX - eps_x) ** 2).mean() + ((gG[GM] - eps_g[GM]) ** 2).mean()
    loss.backward()
    n_par = n_grad = 0
    for p in MODEL.parameters():
        n_par += 1
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
            if p.grad.abs().sum() > 0:
                n_grad += 1
    assert n_grad >= n_par - 2, (n_grad, n_par)   # essentially all params live
    MODEL.zero_grad(set_to_none=True)
    print(f"  (e) DSM double-backprop: finite grads on {n_grad}/{n_par} "
          f"param tensors, loss={float(loss):.4f}")


def test_g_module_coverage_law():
    """E_mod divides by the SAME temporal window coverage as E_flow.

    On a time-constant scaffold every module window carries identical
    content, so the module energy must scale with COVERED TIME (~ the frame
    ratio), not with the number of half-overlapping windows: training only
    ever instantiates M=1, inference M >> 1, and an un-normalized sum would
    double every interior frame's module score at inference.
    """
    x1 = build_traj(t=1)[0]                       # [N, 3] single frame
    e_mod, n_win = {}, {}
    for t in (32, 96):
        X = x1[None].expand(t, -1, -1).contiguous()
        st = MODEL.build_static(build_scene(t=t))
        terms = MODEL.energy_terms(st, X, 0, GZ, GM, TAU)
        e_mod[t], n_win[t] = float(terms["mod"][0]), int(terms["mod"][1])
    assert e_mod[32] > 0, e_mod
    M = (96 - 32) // 16 + 1
    m = np.arange(M)
    cov = 0.5 * ((1.0 + (m > 0)) + (1.0 + (m < M - 1)))
    expect = float((1.0 / cov).sum())             # 2.833 for M=5
    ratio = e_mod[96] / e_mod[32]
    assert abs(ratio - expect) < 1e-3 * expect, (ratio, expect)
    assert ratio < 0.95 * M, (ratio, M)           # NOT the plain-sum ratio
    print(f"  (g) E_mod window coverage: T 32->96 scales x{ratio:.4f} "
          f"(covered-time law {expect:.4f}, plain sum would be "
          f"{n_win[96] / max(n_win[32], 1):.1f}x)")


if __name__ == "__main__":
    t0 = time.time()
    print(f"[gem-v2 contract] N={N} T={T} K={K} axis={AXIS} "
          f"params={sum(p.numel() for p in MODEL.parameters())}")
    test_c_pad_inertness()
    test_a_subsampled_grad_exact()
    test_e_double_backprop_dsm()
    test_b_continuity_across_patch_boundary()
    test_d_f_two_readouts_and_no_global_normalization()
    test_g_module_coverage_law()
    print(f"[gem-v2 contract] wall {time.time() - t0:.1f}s")
    print("PASS")
