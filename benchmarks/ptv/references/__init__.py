"""Reference designs of the PtV axes (constants only).

    time.py      TRAIN_BARRIERS, ADAPTED_BARRIERS
    scale.py     STALE_BARRIERS, ADAPTED_BARRIERS, TIER_INLET
    material.py  MELT_SEGS, MELT_CHAIN

PARTS has no entry: its reference chain is world.V3_BARRIERS (benchmarks/ptv/world.py). One module per axis because
TIME and SCALE both define ADAPTED_BARRIERS (a list vs a per-tier dict).
"""
