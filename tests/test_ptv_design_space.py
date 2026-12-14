"""Contract tests: DesignSpace + SceneSpec/PtVRecord shapes.

Run with pytest, or directly: ``python tests/test_ptv_design_space.py``.
"""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from benchmarks.ptv.design_space import DesignSpace  # noqa: E402
from benchmarks.ptv.spec import BOUNDARY_M, PtVRecord, SceneSpec  # noqa: E402


def test_roundtrip():
    rng = np.random.default_rng(0)
    for axis in ("parts", "time", "scale", "material"):
        ds = DesignSpace(axis)
        for K in range(1, ds.k_max + 1):
            g = ds.sample(rng, K)
            z, mask = ds.encode(g)
            assert z.shape == (ds.k_max, 5) and mask.sum() == K
            assert np.all(z[K:] == 0.0), "padding must be zero"
            g2 = ds.decode(z, mask)
            assert np.allclose(g, g2, atol=2e-4), (axis, K, np.abs(g - g2).max())
    # yaw wraparound: 179.9 must survive the circle
    ds = DesignSpace("parts")
    g = np.array([[0.4, 0.5, 179.9, 0.03]], np.float32)
    z, m = ds.encode(g)
    g2 = ds.decode(z, m)
    assert abs((g2[0, 2] - g[0, 2] + 90) % 180 - 90) < 1e-3


def test_mask_invariance():
    """Appending padded rows never changes the decoded design."""
    ds = DesignSpace("time")
    rng = np.random.default_rng(1)
    g = ds.sample(rng, 2)
    z, mask = ds.encode(g)
    z_noise = z.copy()
    z_noise[~mask] = 123.0          # garbage in padded rows
    g2 = ds.decode(z_noise, mask)
    assert np.allclose(g, g2, atol=2e-4)


def test_projections_idempotent():
    rng = np.random.default_rng(2)
    ds = DesignSpace("scale")
    raw = np.stack([rng.uniform(-1, 2, 4), rng.uniform(-1, 2, 4),
                    rng.uniform(-400, 400, 4), rng.uniform(0.01, 0.4, 4)], 1
                   ).astype(np.float32)
    p1 = ds.project(raw)
    p2 = ds.project(p1)
    assert np.allclose(p1, p2, atol=1e-6), "projection must be idempotent"
    assert ds.check(p1)


def test_sampler_validity():
    rng = np.random.default_rng(3)
    for axis in ("parts", "material"):
        ds = DesignSpace(axis)
        for _ in range(200):
            K = int(rng.integers(1, ds.k_max + 1))
            assert ds.check(ds.sample(rng, K))


def test_boundary_nodes_pose_smooth():
    """d(nodes)/d(yaw) exists and is bounded — the anti-raster guarantee."""
    ds = DesignSpace("parts")
    g = np.array([[0.45, 0.52, 63.0, 0.05]], np.float32)
    b0 = ds.boundary_nodes(g)
    assert b0.shape == (1, BOUNDARY_M, 3)
    eps = 1e-3
    for j, dg in enumerate([(eps, 0, 0, 0), (0, eps, 0, 0),
                            (0, 0, eps, 0), (0, 0, 0, eps)]):
        b1 = ds.boundary_nodes(g + np.asarray(dg, np.float32))
        d = np.abs(b1 - b0).max() / eps
        assert 0 < d < 50.0, (j, d)   # finite, nonzero sensitivity


def test_record_shapes():
    spec = SceneSpec(axis="parts", regime="pair_k2", horizon=6, seed=7,
                     disaster={"kind": "dam_break"},
                     gamma=np.array([[0.4, 0.5, 90.0, 0.04],
                                     [0.5, 0.45, 45.0, 0.03]], np.float32),
                     k_max=8)
    spec2 = SceneSpec.from_json(spec.to_json())
    assert spec2.scene_id() == spec.scene_id()
    ds = DesignSpace("parts")
    rec = PtVRecord(
        spec=spec,
        positions=np.zeros((6, 10, 3), np.float32),
        material=np.zeros(10, np.int8),
        active=np.full(6, 10, np.int32),
        boundary_nodes=ds.boundary_nodes(spec.gamma),
        metrics={"village_peak": 0.0})
    errs = rec.validate()
    assert not errs, errs
    bad = PtVRecord(spec=spec, positions=rec.positions.astype(np.float16),
                    material=rec.material, active=rec.active,
                    boundary_nodes=rec.boundary_nodes)
    assert bad.validate(), "f16 positions must be rejected"


if __name__ == "__main__":
    test_roundtrip()
    test_mask_invariance()
    test_projections_idempotent()
    test_sampler_validity()
    test_boundary_nodes_pose_smooth()
    test_record_shapes()
    print("PASS")
