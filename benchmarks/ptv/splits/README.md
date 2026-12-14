# Protect the Village -- test splits (shipped with the repository)

`test/<axis>/<tier>/<scene_id>.json` -- 260 spec-only test instances (13 tiers x 20 seeds), written by
`python -m benchmarks.ptv.testspecs --write-specs` (metrics filled by `--run`). `test/SHA256SUMS` is the manifest
(`sha256sum` format, paths relative to `test/`); `tests/test_ptv_benchmark.py` checks it. Every
`scene_id = sha1(SceneSpec.to_json())[:16]` is a content hash of the spec.

Layout of one file:

    {"spec": <SceneSpec.to_json() parsed>,
     "references": {"stale": [[x, y, yaw, half_len], ...] | null, "adapted": ... | null,
                    "do_nothing_metrics": {...}, "reference_metrics": {...}}}

The simulator-side modules read `<root>/<axis>/test/<tier>/*.json`; the entries (`design.py`, `evaluate.py`) copy the
tier they need into `<out>/_specs/<axis>/test/<tier>/` and pass that root (unless `--data-root` names one).

`paper_instances.json` -- for every (axis, tier) the first 5 scene_ids in sorted order, with `in_paper` = the instance
is one of those reported in the paper's tables. material/pair is 0/5 by construction (training-distribution tier,
no paper cell); time/T600 is experimental and not tabled.

Tiers: parts k4..k8 (T=170, K_max = tier), scale 2x..6x (T=360, K_max 4), material ternary + pair (T=240, K_max 4),
time T600 (T=600, K_max 4; experimental, not in the paper).
