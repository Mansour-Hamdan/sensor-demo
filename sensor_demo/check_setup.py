"""Check the installation, list GPUs, and time YOLO on CPU and on Vulkan.

  python check_setup.py
  python check_setup.py --dataroot D:/nuscenes
"""
import argparse
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dataroot")
args = ap.parse_args()

print("Python", sys.version.split()[0], "| numpy", np.__version__)
from camera import CameraDetector, vulkan_gpus  # noqa: E402

gpus = vulkan_gpus()
print("Vulkan GPUs:", ", ".join(n for _, n in gpus) or "none found (the CPU will be used)")
photo = np.random.default_rng(0).integers(0, 255, (900, 1600, 3), dtype=np.uint8)
for backend in ["cpu"] + (["vulkan"] if gpus else []):
    d = CameraDetector(backend)
    d(photo)  # warm-up
    t = time.perf_counter()
    for _ in range(10):
        d(photo)
    print(f"{d.description}: {(time.perf_counter() - t) * 100:.0f} ms per image")
if args.dataroot:
    from dataset import open_dataset
    nusc = open_dataset(args.dataroot)
    print(f"Dataset OK: {len(nusc.scene)} scenes, {len(nusc.sample)} keyframes")
