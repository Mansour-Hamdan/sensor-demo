"""Runs the three sensor pipelines on one scene and writes video files."""
import subprocess

import cv2
import numpy as np

from dataset import SceneReader
from draw import SCENES, load_image
from fusion import fuse
from lidar import find_obstacles
from radar import moving_targets

SOURCE_FPS = 12  # nuScenes cameras record 12 images per second


class Scene:
    def __init__(self, nusc, name, detector):
        self.reader, self.detector, self.name = SceneReader(nusc, name), detector, name
        self.cache = {}

    def __len__(self):
        return len(self.reader)

    def analyse(self, i):
        """Each sensor is processed on its own; only 'fused' combines them."""
        if i not in self.cache:
            f = self.reader[i]
            obstacles, plane = find_obstacles(f)
            detections = self.detector(cv2.imread(f.image_path))
            self.cache[i] = f, dict(detections=detections, obstacles=obstacles,
                                    targets=moving_targets(f), fused=fuse(f, detections, plane))
        return self.cache[i]

    def render(self, mode, i, **extra):
        f, r = self.analyse(i)
        turn = 28 * np.sin(2 * np.pi * i / 200)  # slow camera swing so the 3D reads as 3D
        return SCENES[mode](f, load_image(f), dict(r, turn=turn, **extra))


class VideoWriter:
    """H.264 MP4 through the ffmpeg program bundled with imageio-ffmpeg."""

    def __init__(self, path, size=(1920, 1080)):
        import imageio_ffmpeg
        self.frames, self.path = 0, str(path)
        self.proc = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(SOURCE_FPS), "-i", "-",
             "-r", "24", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", self.path], stdin=subprocess.PIPE)

    def add(self, rgb, repeat=1):
        for _ in range(repeat):
            self.proc.stdin.write(rgb.tobytes())
        self.frames += repeat

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise SystemExit(f"ffmpeg could not write {self.path}")
        print(f"Saved {self.path}  ({self.frames / SOURCE_FPS:.0f} s)")
