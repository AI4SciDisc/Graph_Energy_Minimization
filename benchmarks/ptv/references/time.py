"""TIME-axis reference designs (StormHorizon; EXPERIMENTAL axis, not one of the paper's axes).

Readers: ``axes/time.py`` (the ``sample_near`` reference windows) and ``testspecs.py`` (the T600 tier's stale /
adapted references).

Designs are (center_x, center_y, yaw_deg, half_len) rows under the reduced budget (K <= 4, half_len <= 0.0725,
sum(2*half_len) <= 0.58).
"""

# train (T=150) sweep winner: a
# narrow 2-segment check dam plugging the channel core high in the valley
# (x=0.62, span y 0.417..0.583). Feasibility boundary measured: the same dam
# at total length 0.170 peaks 0.0208 (> 0.02); 0.174 passes at 0.0083.
TRAIN_BARRIERS = [
    (0.620, 0.46085, 90.0, 0.0435),
    (0.620, 0.53915, 90.0, 0.0435),
]
# adapted (T=600) sweep winner: 3-segment
# deflector chain mid-slope (catches the channel flow and hands it SW to the
# basin mouth) + a 4th wall on the village NE face covering the chain's
# measured north leak band.
ADAPTED_BARRIERS = [
    (0.4300, 0.5900, 105.0, 0.0725),
    (0.3800, 0.4600, 55.0, 0.0725),
    (0.3190, 0.3670, 62.0, 0.0725),
    (0.3350, 0.6300, 90.0, 0.0725),
]
