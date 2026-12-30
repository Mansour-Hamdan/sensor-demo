"""LiDAR: find obstacles by geometry alone, on the CPU.

1. Keep points around the front of the car.  2. Fit the road plane (RANSAC) and drop it.
3. Group what is left (DBSCAN).  4. Fit a rotated box around each group.

This finds "something solid is here, this big". It does NOT know what the object is, and
it can merge neighbours or split one object. A trained 3D network does better.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.cluster import DBSCAN


@dataclass
class Obstacle:
    corners: np.ndarray  # 4 x 2 footprint in the car frame
    z_min: float
    z_max: float
    distance: float      # to the nearest point, from the camera
    points: int

    @property
    def center(self):
        return self.corners.mean(0)


def outside_own_car(p):
    return ~((p[:, 0] > -1.5) & (p[:, 0] < 4.2) & (np.abs(p[:, 1]) < 1.2))


def fit_ground(points, rounds=80, tolerance=0.15, seed=0):
    """Return (a, b, c) of the road plane z = a*x + b*y + c."""
    near = points[(np.abs(points[:, 2]) < 0.6) & (np.abs(points[:, 1]) < 15)
                  & (np.abs(points[:, 0]) < 35)][:, :3]
    if len(near) < 50:
        return np.zeros(3)
    rng = np.random.default_rng(seed)
    near = near[rng.choice(len(near), min(len(near), 4000), replace=False)]
    A = np.c_[near[:, :2], np.ones(len(near))]
    best, best_count = np.zeros(3), 0
    for _ in range(rounds):
        pick = rng.choice(len(near), 3, replace=False)
        try:
            plane = np.linalg.solve(A[pick], near[pick, 2])
        except np.linalg.LinAlgError:
            continue
        if np.hypot(*plane[:2]) > 0.12:  # roads are nearly flat; reject walls
            continue
        count = (np.abs(A @ plane - near[:, 2]) < tolerance).sum()
        if count > best_count:
            best, best_count = plane, count
    inliers = np.abs(A @ best - near[:, 2]) < tolerance
    return np.linalg.lstsq(A[inliers], near[inliers, 2], rcond=None)[0]


def height_above_ground(points, plane):
    return points[:, 2] - (points[:, :2] @ plane[:2] + plane[2])


def find_obstacles(frame, max_range=50.0, side=20.0):
    p = frame.lidar
    plane = fit_ground(p)
    h = height_above_ground(p, plane)
    keep = ((p[:, 0] > 0) & (p[:, 0] < max_range) & (np.abs(p[:, 1]) < side)
            & (h > 0.3) & (h < 3.5) & outside_own_car(p))
    pts, h = p[keep], h[keep]
    if len(pts) < 10:
        return [], plane
    # Points spread out with distance, so shrink far-away coordinates before grouping.
    # This is the same as letting the grouping radius grow with distance.
    scale = np.maximum(1.0, np.linalg.norm(pts[:, :2], axis=1) / 20.0)
    labels = DBSCAN(eps=0.6, min_samples=6).fit_predict(pts[:, :2] / scale[:, None])

    obstacles = []
    for k in range(labels.max() + 1):
        g = labels == k
        xy, hh = pts[g, :2], h[g]
        _, (length, width), _ = rect = cv2.minAreaRect(xy.astype(np.float32))
        long, short = max(length, width), min(length, width)
        # Drop walls and hedges (too long or wide) and flat scraps (too low).
        if long > 13 or short > 4 or long < 0.25 or hh.max() < 0.8:
            continue
        obstacles.append(Obstacle(cv2.boxPoints(rect), float(pts[g, 2].min()),
                                  float(pts[g, 2].max()), float(frame.distance(xy).min()),
                                  int(g.sum())))
    return obstacles, plane
