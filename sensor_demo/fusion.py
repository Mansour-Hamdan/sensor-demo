"""Late fusion: the camera names the object, LiDAR measures distance, radar adds speed.

For each camera box:
  * LiDAR points that land inside the box are grouped by depth. The densest group is the
    object; the others are usually background seen around it.
  * Radar returns inside the box count only if their distance agrees with LiDAR.
Simple and explainable. Production systems fuse learned features and track over time.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from lidar import height_above_ground, outside_own_car
from radar import MOVING

FUSE = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}


@dataclass
class FusedObject:
    detection: object
    distance: Optional[float] = None
    distance_from: str = "none"        # "LiDAR", "radar" or "none"
    speed: Optional[float] = None      # radial, m/s, from radar only
    lidar_points: Optional[np.ndarray] = None


def _inside(uv, depth, box, shrink=0.0):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
    return ((depth > 0.5) & (uv[:, 0] > x1 + dx) & (uv[:, 0] < x2 - dx)
            & (uv[:, 1] > y1 + dy) & (uv[:, 1] < y2 - dy))


def _main_depth_group(dist, gap=1.0):
    """Split sorted distances wherever there is a gap; return a mask of the largest group."""
    order = np.argsort(dist)
    group = np.cumsum(np.r_[0, np.diff(dist[order]) > gap])
    mask = np.zeros(len(dist), bool)
    mask[order[group == np.bincount(group).argmax()]] = True
    return mask


def fuse(frame, detections, plane):
    pts = frame.lidar
    pts = pts[(pts[:, 0] > 0) & outside_own_car(pts) & (height_above_ground(pts, plane) > 0.25)]
    uv, depth = frame.project(pts)
    dist = frame.distance(pts)
    radar = frame.radar
    ruv, rdepth = frame.project(radar)
    rdist = frame.distance(radar)

    out = []
    for det in detections:
        if det.label not in FUSE:
            continue
        obj = FusedObject(det)
        inside = np.flatnonzero(_inside(uv, depth, det.box, shrink=0.1))
        if len(inside) >= 4:
            main = inside[_main_depth_group(dist[inside])]
            if len(main) >= 4:
                obj.distance = float(np.percentile(dist[main], 20))
                obj.distance_from = "LiDAR"
                obj.lidar_points = pts[main]

        # Radar has almost no height information, so only the horizontal position is used.
        x1, _, x2, _ = det.box
        pad = 0.1 * (x2 - x1) + 4
        hit = (rdepth > 0.5) & (ruv[:, 0] > x1 - pad) & (ruv[:, 0] < x2 + pad)
        if obj.distance is not None:
            # Radar may reflect from any part of the object, so allow for its length.
            slack = {"person": 1.5, "bicycle": 2, "motorcycle": 2, "car": 4}.get(det.label, 9)
            hit &= (rdist > obj.distance - 2) & (rdist < obj.distance + slack)
            if hit.any():
                # Still returns in the box are often road or barrier. If at least two returns
                # move, use those, because only the object itself can produce them.
                speeds = radar[hit, 3]
                moving = speeds[np.abs(speeds) > MOVING]
                obj.speed = float(np.median(moving if len(moving) >= 2 else speeds))
        else:
            # No LiDAR to confirm: accept radar only if its returns agree with each other.
            hit &= np.abs(radar[:, 3]) > MOVING
            if hit.sum() >= 2 and np.ptp(rdist[hit]) < 5:
                obj.distance = float(rdist[hit].min())
                obj.distance_from = "radar"
                obj.speed = float(np.median(radar[hit, 3]))
        out.append(obj)
    return out
