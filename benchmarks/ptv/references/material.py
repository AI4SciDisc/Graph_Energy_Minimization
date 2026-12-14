"""MATERIAL-axis reference design (SpringMelt): the fixed 2-segment defense chain.

Readers: ``axes/melt_world.py`` (re-exports both names and checks the chain against the budget at import) and,
through it, ``axes/material.py`` (the 20% ``sample_near`` reference and the past-wall plane). The lane geometry,
rheology and per-material metrics live in ``axes/melt_world.py``.
"""

# ----------------------------------------------------------------------- #
# fixed defense: exactly 2 segments under the reduced per-segment caps —
# ONE double-width face across the thalweg at the channel mouth (x=0.38),
# halves overlapping ~1/3 cell mid-channel (no raster notch), coverage
# y=[0.3875,0.6725].  Sited north so that near-inviscid rock cannot
# end-around the north tip into the village (rock village 0.050).
# Water OVERTOPS mid-channel (cross z p50 0.153 > crest 0.132; the crest
# is pinned by the wall-height rule (lower end-terrain) whenever a
# segment touches the thalweg, so no K=2 translation/yaw raises it) —
# the irreducible ~24%-of-water leak.  Snow end-arounds SOUTH into the
# retention basin by design.  SAME chain in all four scenes; the
# no-chain run passes [] instead.
# ----------------------------------------------------------------------- #
MELT_SEGS = 2
MELT_CHAIN = [
    (0.38, 0.46, 90.0, 0.0725),     # south half-face, y=[0.3875,0.5325]
    (0.38, 0.60, 90.0, 0.0725),     # north half-face, y=[0.5275,0.6725]
]
