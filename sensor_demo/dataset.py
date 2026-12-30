"""Read time-matched camera, LiDAR and radar data from nuScenes.

Every camera image (about 12 per second) is paired with the LiDAR sweep and radar
scans closest to it in time. All 3D points are moved into ONE coordinate system: the
car's body frame at the moment the photo was taken (x forward, y left, z up, metres).
Without that step the points would be shifted by however far the car had driven.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import RadarPointCloud
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion

CAMERA = "CAM_FRONT"
LIDAR = "LIDAR_TOP"
RADARS = ("RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT")
RADAR_SCANS = 3  # merge the last few scans, because one radar scan is very sparse


@dataclass
class Frame:
    image_path: str
    camera_token: str
    sample_token: str
    is_keyframe: bool          # only keyframes (2 per second) have human labels
    K: np.ndarray              # 3x3 camera intrinsics
    cam_from_ego: np.ndarray   # 4x4
    lidar: np.ndarray          # N x 4: x, y, z, intensity
    radar: np.ndarray          # M x 6: x, y, z, radial speed, vx, vy
    lidar_dt_ms: float         # time gap between photo and LiDAR sweep
    radar_dt_ms: float         # largest time gap between photo and newest radar scans

    @property
    def cam_xy(self):
        """Camera position in the car frame. All distances are measured from here."""
        return np.linalg.inv(self.cam_from_ego)[:2, 3]

    def distance(self, xy):
        return np.linalg.norm(np.atleast_2d(xy)[:, :2] - self.cam_xy, axis=1)

    def project(self, xyz):
        """Car-frame points -> pixel coordinates and depth in front of the camera."""
        pts = np.c_[xyz[:, :3], np.ones(len(xyz))] @ self.cam_from_ego.T
        depth = pts[:, 2]
        uv = pts[:, :3] @ self.K.T
        return uv[:, :2] / np.maximum(depth, 1e-6)[:, None], depth


def open_dataset(dataroot, version="v1.0-mini"):
    root = Path(dataroot).expanduser()
    if not (root / version).is_dir():
        raise SystemExit(
            f"Could not find '{root / version}'.\n"
            "--dataroot must be the folder that CONTAINS maps, samples, sweeps and "
            f"{version}. See the download step in README.md.")
    return NuScenes(version=version, dataroot=str(root), verbose=False)


def list_scenes(nusc):
    for s in nusc.scene:
        print(f"{s['name']}  {s['nbr_samples']:>3} keyframes  {s['description']}")


class SceneReader:
    def __init__(self, nusc, scene_name):
        names = [s["name"] for s in nusc.scene]
        if scene_name not in names:
            raise SystemExit(f"{scene_name} is not in this split. Available: {', '.join(names)}")
        self.nusc = nusc
        self.scene = nusc.scene[names.index(scene_name)]
        first = nusc.get("sample", self.scene["first_sample_token"])
        self.records = {ch: self._chain(first["data"][ch]) for ch in (CAMERA, LIDAR, *RADARS)}
        self.times = {ch: np.array([r["timestamp"] for r in rs])
                      for ch, rs in self.records.items()}

    def __len__(self):
        return len(self.records[CAMERA])

    def _chain(self, token):
        out = []
        while token:
            rec = self.nusc.get("sample_data", token)
            out.append(rec)
            token = rec["next"]
        return out

    def _poses(self, rec):
        cal = self.nusc.get("calibrated_sensor", rec["calibrated_sensor_token"])
        ego = self.nusc.get("ego_pose", rec["ego_pose_token"])
        ego_from_sensor = transform_matrix(cal["translation"], Quaternion(cal["rotation"]))
        world_from_ego = transform_matrix(ego["translation"], Quaternion(ego["rotation"]))
        return ego_from_sensor, world_from_ego, cal

    def _file(self, rec):
        return str(Path(self.nusc.dataroot) / rec["filename"])

    def __getitem__(self, i):
        cam = self.records[CAMERA][i]
        t = cam["timestamp"]
        ego_from_cam, world_from_ego, cal = self._poses(cam)
        ref_from_world = np.linalg.inv(world_from_ego)

        # LiDAR: x, y, z, intensity, ring index
        rec = self.records[LIDAR][int(np.abs(self.times[LIDAR] - t).argmin())]
        s, w, _ = self._poses(rec)
        raw = np.fromfile(self._file(rec), dtype=np.float32).reshape(-1, 5)
        M = ref_from_world @ w @ s
        lidar = np.c_[raw[:, :3] @ M[:3, :3].T + M[:3, 3], raw[:, 3]].astype(np.float32)
        lidar_dt = (rec["timestamp"] - t) / 1000

        parts, radar_dt = [], 0.0
        for ch in RADARS:
            newest = int(np.abs(self.times[ch] - t).argmin())
            radar_dt = max(radar_dt, abs(self.times[ch][newest] - t) / 1000)
            for j in range(max(0, newest - RADAR_SCANS + 1), newest + 1):
                rec = self.records[ch][j]
                s, w, _ = self._poses(rec)
                M = ref_from_world @ w @ s
                parts.append(self._read_radar(self._file(rec), M))
        radar = np.vstack(parts).astype(np.float32)

        return Frame(self._file(cam), cam["token"], cam["sample_token"], cam["is_key_frame"],
                     np.array(cal["camera_intrinsic"]), np.linalg.inv(ego_from_cam),
                     lidar, radar, lidar_dt, radar_dt)

    @staticmethod
    def _read_radar(path, M):
        # The devkit's default filters drop returns flagged invalid or ambiguous.
        p = RadarPointCloud.from_file(path).points
        if p.shape[1] == 0:
            return np.zeros((0, 6))
        xyz = p[:3].T
        # Rows 8 and 9 are velocity with the car's own motion already removed.
        vel = np.c_[p[8], p[9], np.zeros(p.shape[1])]
        line_of_sight = xyz[:, :2] / np.maximum(np.linalg.norm(xyz[:, :2], axis=1), 0.1)[:, None]
        radial = (vel[:, :2] * line_of_sight).sum(1)  # + moving away, - approaching
        v = vel @ M[:3, :3].T
        return np.c_[xyz @ M[:3, :3].T + M[:3, 3], radial, v[:, :2]]
