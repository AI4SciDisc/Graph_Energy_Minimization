"""SCALE-axis reference designs and the per-tier inlet table (FloodVolume).

Readers: ``axes/scale.py`` (``sample_near`` reference windows) and ``testspecs.py`` (the test tiers: inlet
footprint, stale / adapted references).

Designs are (center_x, center_y, yaw_deg, half_len) rows under the reduced budget (K <= 4, half_len <= 0.0725,
sum(2*half_len) <= 0.58).
"""

# Inlet density guard: the reference emission density is 28 particles/frame into 0.08 x 0.12, zjit 0.020.
# Per-tier (dx, dy, zjit) keeps the per-frame emission density rate/(dx*dy*zjit) <= ~1.15x that
# reference; the footprint is always centred on the fixed STORM site (y widened first, then x).
TIER_INLET = {
    "1x": (0.08, 0.12, 0.020),    # the standard inlet: ratio 0.75
    "2x": (0.08, 0.16, 0.020),    # ratio 1.125
    "3x": (0.10, 0.16, 0.024),    # ratio 1.125
    "4x": (0.10, 0.18, 0.028),    # ratio 1.143
    "5x": (0.12, 0.18, 0.030),    # ratio 1.111
    "6x": (0.12, 0.20, 0.032),    # ratio 1.125
}

# STALE = the 1x-optimal under the REDUCED caps, derived by a true-simulator
# sweep at 1x (81 designs: corridor perturbations + random chains).
# 37 designs tied at village_peak within the +-0.02 noise floor of the min
# (0.0014); the pick maximizes basin capture (0.558), then min length
# (0.521). A 4-segment tip-over-tail diagonal deflector along the
# world.V3_BARRIERS corridor: intercepts the channelized stream at x~0.52
# and walls it SW into the basin mouth.
STALE_BARRIERS = [
    (0.5174, 0.6034, 60.9, 0.0725),
    (0.4448, 0.5020, 47.5, 0.0714),
    (0.3749, 0.4375, 34.1, 0.0443),
    (0.3258, 0.3452, 74.2, 0.0725),
]

# Per-tier adapted designs. Selected from 61 candidate designs scored per
# tier in the true simulator (shared across tiers); rule: designs with
# village_peak within the +-0.02 noise floor of that tier's minimum are
# tied; among tied, max basin_final, then min total length.
# 1x: stale IS adapted (the 1x optimum).
# Motif progression with tier:
#   2x     stale chain, tail segment lengthened + moved north
#          (plugs the SE-corner lap; still all-to-basin routing)
#   3x     2-seg deflector (upper anchor raised) + 2 contiguous
#          village east-face walls y 0.33-0.62
#   4x     channel interceptor (0.46,0.52) + 3-face fortress
#          y 0.29-0.68 (starts shedding ~16% north)
#   5x/6x  interceptor + 2 max faces + north cap y 0.32-0.68:
#          full east-face fortress, ~22% sacrificial north shed
ADAPTED_BARRIERS = {
    "2x": [
        (0.5174, 0.6034, 60.9, 0.0725),
        (0.4448, 0.5020, 47.5, 0.0714),
        (0.3749, 0.4375, 34.1, 0.0443),
        (0.3300, 0.3900, 84.0, 0.0725),
    ],
    "3x": [
        (0.5250, 0.6100, 62.0, 0.0725),
        (0.4448, 0.5020, 47.5, 0.0714),
        (0.3350, 0.4050, 90.0, 0.0725),
        (0.3350, 0.5450, 90.0, 0.0725),
    ],
    "4x": [
        (0.4600, 0.5200, 45.0, 0.0714),
        (0.3350, 0.3550, 90.0, 0.0700),
        (0.3350, 0.4800, 90.0, 0.0700),
        (0.3350, 0.6050, 90.0, 0.0700),
    ],
    "5x": [
        (0.4448, 0.5020, 47.5, 0.0714),
        (0.3350, 0.3950, 90.0, 0.0725),
        (0.3350, 0.5350, 90.0, 0.0725),
        (0.3350, 0.6500, 90.0, 0.0300),
    ],
    "6x": [
        (0.4448, 0.5020, 47.5, 0.0714),
        (0.3350, 0.3950, 90.0, 0.0725),
        (0.3350, 0.5350, 90.0, 0.0725),
        (0.3350, 0.6500, 90.0, 0.0300),
    ],
}
