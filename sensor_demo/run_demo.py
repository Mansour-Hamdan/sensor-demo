"""Render one view of one scene, as a still picture or a short clip.

  python run_demo.py --dataroot D:/nuscenes --list
  python run_demo.py --dataroot D:/nuscenes --mode compare --still 60
  python run_demo.py --dataroot D:/nuscenes --mode fusion --seconds 10
"""
import argparse
from pathlib import Path

import cv2

from camera import CameraDetector
from dataset import list_scenes, open_dataset
from draw import SCENES
from pipeline import SOURCE_FPS, Scene, VideoWriter

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
ap.add_argument("--dataroot", required=True)
ap.add_argument("--scene", default="scene-0061")
ap.add_argument("--mode", choices=[*SCENES, "all"], default="compare")
ap.add_argument("--still", type=int, metavar="N", help="save camera frame N as a PNG")
ap.add_argument("--seconds", type=float, default=20)
ap.add_argument("--backend", choices=["auto", "vulkan", "cpu"], default="auto")
ap.add_argument("--list", action="store_true", help="list the scenes and stop")
args = ap.parse_args()

nusc = open_dataset(args.dataroot)
if args.list:
    list_scenes(nusc)
    raise SystemExit

detector = CameraDetector(args.backend)
print("Camera model:", detector.description)
scene = Scene(nusc, args.scene, detector)
out = Path("output")
out.mkdir(exist_ok=True)
for mode in SCENES if args.mode == "all" else [args.mode]:
    if args.still is not None:
        i = min(args.still, len(scene) - 1)
        path = out / f"{args.scene}_{mode}_{i:03d}.png"
        cv2.imwrite(str(path), cv2.cvtColor(scene.render(mode, i), cv2.COLOR_RGB2BGR))
        print("Saved", path)
    else:
        video = VideoWriter(out / f"{args.scene}_{mode}.mp4")
        for i in range(min(len(scene), int(args.seconds * SOURCE_FPS))):
            video.add(scene.render(mode, i))
        video.close()
