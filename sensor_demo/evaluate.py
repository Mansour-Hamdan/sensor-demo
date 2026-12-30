"""Measure each sensor against nuScenes' human-made 3D labels (keyframes only).

  python evaluate.py --dataroot D:/nuscenes                  one scene
  python evaluate.py --dataroot D:/nuscenes --scene all      all scenes in the split

A rough check for a demo, not the official nuScenes benchmark. "Seen" means:
  camera   YOLO drew a box overlapping the labelled object (IoU >= 0.4, any road-user class)
  lidar    at least 5 LiDAR points fell on the object
  cluster  our geometric method placed an obstacle on it
  radar    at least 1 radar return fell on the object (one scan)
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from nuscenes.utils.geometry_utils import BoxVisibility

from camera import CameraDetector
from dataset import open_dataset
from fusion import FUSE
from pipeline import Scene

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
ap.add_argument("--dataroot", required=True)
ap.add_argument("--scene", default="scene-0061")
ap.add_argument("--backend", choices=["auto", "vulkan", "cpu"], default="auto")
args = ap.parse_args()

WANTED = ("vehicle.car", "vehicle.truck", "vehicle.bus", "vehicle.motorcycle", "vehicle.bicycle",
          "human.pedestrian")
BINS = [(0, 15), (15, 30), (30, 60)]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-9)


nusc = open_dataset(args.dataroot)
detector = CameraDetector(args.backend)
names = [s["name"] for s in nusc.scene] if args.scene == "all" else [args.scene]
rows = []
for name in names:
    scene = Scene(nusc, name, detector)
    for i in range(len(scene)):
        if not scene.reader.records["CAM_FRONT"][i]["is_key_frame"]:
            continue
        f, r = scene.analyse(i)
        height, width = cv2.imread(f.image_path).shape[:2]
        ego_from_cam = np.linalg.inv(f.cam_from_ego)
        world_from_ego = scene.reader._poses(scene.reader.records["CAM_FRONT"][i])[1]
        _, boxes, _ = nusc.get_sample_data(f.camera_token, box_vis_level=BoxVisibility.ANY)
        matches = []
        for box in boxes:
            ann = nusc.get("sample_annotation", box.token)
            if not box.name.startswith(WANTED) or int(ann["visibility_token"]) < 2:
                continue  # skip other classes and objects less than 40% visible
            c = box.corners()
            if c[2].min() < 0.5:
                continue
            uv = (f.K @ c)[:2] / c[2]
            rect = np.r_[np.clip(uv.min(1), 0, [width, height]), np.clip(uv.max(1), 0, [width, height])]
            foot = (ego_from_cam @ np.r_[c, np.ones((1, 8))])[:2].T
            dist = f.distance(foot)
            center = foot.mean(0)
            v = nusc.box_velocity(box.token)  # world frame, NaN if unknown
            los = center - f.cam_xy
            true_v = float((np.linalg.inv(world_from_ego)[:3, :3] @ v)[:2] @ (los / np.linalg.norm(los)))
            hull = cv2.convexHull(foot.astype(np.float32))
            row = dict(scene=name, frame=i, category=box.name, distance=float(dist.mean()),
                       camera=False, lidar=ann["num_lidar_pts"] >= 5, radar=ann["num_radar_pts"] >= 1,
                       cluster=any(cv2.pointPolygonTest(hull, tuple(map(float, o.center)), True) > -1
                                   for o in r["obstacles"]),
                       distance_from="", distance_error="", speed_error="")
            rows.append(row)
            for k, o in enumerate(r["fused"]):
                overlap = iou(rect, o.detection.box)
                if overlap >= 0.4:
                    matches.append((overlap, len(rows) - 1, k, dist.min(), dist.max(), true_v))
        used_rows, used_dets = set(), set()  # one detection may match only one object
        for _, j, k, near, far, true_v in sorted(matches, reverse=True):
            if j in used_rows or k in used_dets:
                continue
            used_rows.add(j), used_dets.add(k)
            o = r["fused"][k]
            rows[j]["camera"] = True
            if o.distance is not None:
                rows[j]["distance_from"] = o.distance_from
                # 0 if the measured surface lies between the object's near and far corners
                rows[j]["distance_error"] = round(max(near - o.distance, o.distance - far, 0), 2)
            if o.speed is not None and np.isfinite(true_v):
                rows[j]["speed_error"] = round(abs(o.speed - true_v), 2)

rows = [r for r in rows if r["distance"] < BINS[-1][1]]
if not rows:
    raise SystemExit("No labelled road users in range.")
Path("output").mkdir(exist_ok=True)
with open("output/evaluation.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print(f"\n{'distance':>10} {'objects':>8} {'camera':>8} {'lidar':>8} {'cluster':>8} {'radar':>8}")
for lo, hi in BINS:
    b = [r for r in rows if lo <= r["distance"] < hi]
    if b:
        print(f"{lo:>4}-{hi:<3} m {len(b):>8} " + " ".join(
            f"{np.mean([r[k] for r in b]):>8.0%}" for k in ("camera", "lidar", "cluster", "radar")))
for key, unit in (("distance_error", "m"), ("speed_error", "m/s")):
    e = np.array([r[key] for r in rows if r[key] != ""], float)
    if len(e):
        print(f"Fusion {key.replace('_', ' ')}: median {np.median(e):.2f} {unit}, "
              f"90% below {np.percentile(e, 90):.2f} {unit} ({len(e)} objects)")
print("Details: output/evaluation.csv")
