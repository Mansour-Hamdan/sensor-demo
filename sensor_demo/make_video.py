"""Build the complete ~113 second video from the storyboard in README.md.

  python make_video.py --dataroot D:/nuscenes
"""
import argparse
from pathlib import Path

from camera import CameraDetector
from dataset import open_dataset
from draw import CAM, DIM, FUS, INK, LID, RAD, card
from pipeline import SOURCE_FPS, Scene, VideoWriter

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
ap.add_argument("--dataroot", required=True)
ap.add_argument("--scene", default="scene-0061", help="daytime scene")
ap.add_argument("--night-scene", default="scene-1094", help="night scene, or 'none' to skip")
ap.add_argument("--backend", choices=["auto", "vulkan", "cpu"], default="auto")
ap.add_argument("--quick", action="store_true", help="1 second per section, to test the setup")
args = ap.parse_args()

nusc = open_dataset(args.dataroot)
detector = CameraDetector(args.backend)
print("Camera model:", detector.description)
Path("output").mkdir(exist_ok=True)
video = VideoWriter("output/how_self_driving_cars_see.mp4")


def seconds(s):
    return int((1 if args.quick else s) * SOURCE_FPS)


def play(scene, mode, length, **extra):
    print(f"Rendering {scene.name} {mode} ...", flush=True)
    n = min(seconds(length), len(scene))
    for i in range(n):
        video.add(scene.render(mode, i, **extra))


video.add(card([(340, "How Self-Driving Cars See", 84, INK, True),
                (450, "Camera vs. LiDAR vs. Radar", 56, CAM, True),
                (600, "One real street. Three sensors. The same moments.", 36, INK, False),
                (940, "Perception demo on recorded data. Not a self-driving system.", 28, DIM, False)]),
          seconds(5))
day = Scene(nusc, args.scene, detector)
for mode, length in (("camera", 18), ("lidar", 18), ("radar", 18), ("compare", 16)):
    play(day, mode, length)
if args.night_scene.lower() != "none":
    play(Scene(nusc, args.night_scene, detector), "compare", 10,
         compare_title="NOW AT NIGHT: WHAT CHANGES?")
play(day, "fusion", 14)
video.add(card([(300, "Why fuse sensors?", 72, INK, True),
                (440, "Camera: what is it?", 42, CAM, False),
                (520, "LiDAR: where exactly is it?", 42, LID, False),
                (600, "Radar: how fast is it closing in?", 42, RAD, False),
                (740, "They fail in different ways, so each can cover for the others.", 42, FUS, True)]),
          seconds(8))
video.add(card([(280, "Credits and limits", 60, INK, True),
                (400, "Data: nuScenes (Caesar et al., CVPR 2020), CC BY-NC-SA 4.0", 32, INK, False),
                (460, "Changes: detections, projections and graphics added", 32, INK, False),
                (520, "This video: CC BY-NC-SA 4.0, non-commercial", 32, INK, False),
                (580, "Camera model: Ultralytics YOLO26 (AGPL-3.0)", 32, INK, False),
                (700, "Not endorsed by the dataset's authors.", 28, DIM, False),
                (750, "Perception only: no prediction, planning or vehicle control.", 28, DIM, False)]),
          seconds(6))
video.close()
