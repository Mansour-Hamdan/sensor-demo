"""Radar: group moving returns and report distance and radial speed.

Radial speed is speed ALONG the line from the sensor to the object. A car crossing
straight in front of you can show nearly 0 m/s even though it is moving.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import DBSCAN

MOVING = 0.8  # m/s; slower returns are treated as stationary


@dataclass
class RadarTarget:
    xy: np.ndarray
    distance: float
    speed: float  # + moving away, - approaching
    returns: int


def moving_targets(frame, max_range=80.0):
    r = frame.radar
    r = r[(np.abs(r[:, 3]) > MOVING) & (r[:, 0] > 0) & (frame.distance(r) < max_range)]
    if len(r) == 0:
        return []
    # Group by position and speed, so neighbours moving differently stay separate.
    labels = DBSCAN(eps=2.5, min_samples=2).fit_predict(np.c_[r[:, :2], r[:, 3]])
    out = []
    for k in range(labels.max() + 1):
        g = r[labels == k]
        out.append(RadarTarget(np.median(g[:, :2], 0), float(np.median(frame.distance(g))),
                               float(np.median(g[:, 3])), len(g)))
    return sorted(out, key=lambda t: t.distance)
