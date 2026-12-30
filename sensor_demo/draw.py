"""All drawing. Uses OpenCV and Pillow only, so no OpenGL or GPU is needed."""
from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lidar import outside_own_car

W, H = 1920, 1080
# Colours are RGB
BG, PANEL, INK, DIM = (13, 17, 23), (20, 26, 34), (236, 240, 245), (150, 160, 173)
CAM, LID, RAD, FUS = (255, 184, 77), (77, 208, 225), (240, 98, 146), (156, 220, 120)
TOWARD, AWAY, STILL = (255, 92, 92), (92, 160, 255), (135, 145, 158)
CREDIT = "Data: nuScenes, CC BY-NC-SA 4.0, non-commercial use   |   Perception demo, not a self-driving system"


@lru_cache(None)
def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf" / name), size)


def text(img, items, avoid_overlap=False):
    """items: (x, y, string, size, colour, bold, anchor[, background]). Edits img in place.
    With avoid_overlap, a label that would cover an earlier one is left out."""
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    used = []
    for x, y, s, size, colour, bold, anchor, *bg in items:
        l, t, r, b = d.textbbox((x, y), s, font=font(size, bold), anchor=anchor)
        if avoid_overlap:
            if any(l - 8 < r0 and r + 8 > l0 and t - 7 < b0 and b + 7 > t0 for l0, t0, r0, b0 in used):
                continue
            used.append((l - 6, t - 5, r + 6, b + 5))
        if bg:
            d.rectangle((l - 6, t - 5, r + 6, b + 5), fill=bg[0])
        d.text((x, y), s, font=font(size, bold), fill=colour, anchor=anchor)
    img[:] = np.asarray(pil)


def canvas(title, subtitle, colour):
    img = np.full((H, W, 3), BG, np.uint8)
    cv2.rectangle(img, (0, 0), (14, 92), colour, -1)
    text(img, [(44, 48, title, 42, INK, True, "lm"), (W - 40, 48, subtitle, 25, DIM, False, "rm"),
               (W // 2, H - 24, CREDIT, 19, DIM, False, "mm")])
    return img


def paste(img, panel, x, y):
    img[y:y + panel.shape[0], x:x + panel.shape[1]] = panel


def speed_colour(v):
    return STILL if abs(v) < 0.8 else (TOWARD if v < 0 else AWAY)


def speed_text(v):
    if abs(v) < 0.8:
        return "no radial motion"
    return f"{abs(v):.1f} m/s {'closer' if v < 0 else 'away'}"


def load_image(frame):
    return cv2.cvtColor(cv2.imread(frame.image_path), cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- camera
def camera_panel(photo, dets, w, h, size=20):
    s = w / photo.shape[1]
    img = cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    labels = []
    for d in sorted(dets, key=lambda d: -np.prod(d.box[2:] - d.box[:2])):  # largest first
        x1, y1, x2, y2 = (d.box * s).astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), CAM, 3)
        labels.append((x1 + 5, max(y1 - 6, 24), f"{d.label} {d.score:.0%}", size, BG, True, "ls", CAM))
    text(img, labels, avoid_overlap=True)
    return img


# ---------------------------------------------------------------- LiDAR
def lidar_panel(frame, obstacles, w, h, turn=0.0, labels=True):
    """3D view from a virtual camera behind and above the car. turn is in degrees."""
    yaw, pitch = np.radians(turn), np.radians(23)
    target = np.array([12.0, 0, 0])
    forward = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
    right = np.array([np.sin(yaw), -np.cos(yaw), 0])
    R = np.stack([right, np.cross(forward, right), forward])
    eye, f = target - 32 * forward, 0.95 * w

    def project(p):
        c = (p[:, :3] - eye) @ R.T
        return np.c_[f * c[:, 0] / np.maximum(c[:, 2], .1) + w / 2,
                     f * c[:, 1] / np.maximum(c[:, 2], .1) + h * .5], c[:, 2]

    img = np.full((h, w, 3), PANEL, np.uint8)
    points = frame.lidar[outside_own_car(frame.lidar)]  # hide reflections from our own roof
    uv, depth = project(points)
    ok = (depth > 1) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 2) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 2)
    height = np.clip((points[ok, 2] + 0.3) / 3.5, 0, 1)
    rgb = cv2.applyColorMap((40 + height * 215).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[:, 0, ::-1]
    order = np.argsort(-depth[ok])  # draw far points first so near ones cover them
    u, v = uv[ok].astype(int)[order].T
    size = 2 if w > 1100 else 1
    for dx in range(size):
        for dy in range(size):
            img[v + dy, u + dx] = rgb[order]

    def lines(p, pairs, colour, thick):
        q, z = project(np.asarray(p, float))
        for a, b in pairs:
            if z[a] > 1 and z[b] > 1:
                cv2.line(img, tuple(q[a].astype(int).tolist()), tuple(q[b].astype(int).tolist()),
                         colour, thick, cv2.LINE_AA)
        return q

    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]

    def box(corners, z0, z1, colour, thick):
        return lines(np.vstack([np.c_[corners, np.full(4, z)] for z in (z0, z1)]), edges, colour, thick)

    box(np.array([[-1, -.9], [3.8, -.9], [3.8, .9], [-1, .9]]), 0, 1.6, INK, 2)  # our own car
    items = []
    for i, o in enumerate(sorted(obstacles, key=lambda o: o.distance)):
        q = box(o.corners, o.z_min, o.z_max, LID, 2)
        if labels and i < 8:
            x, y = q[4:].mean(0)
            if 40 < x < w - 40 and 30 < y < h:
                items.append((x, y - 10, f"{o.distance:.0f} m", 20, BG, True, "ms", LID))
    text(img, items, avoid_overlap=True)
    return img


# ---------------------------------------------------------------- radar
def radar_panel(frame, targets, w, h, reach=60, max_labels=6):
    """Bird's-eye view: our car at the bottom, driving direction up."""
    img = np.full((h, w, 3), PANEL, np.uint8)
    scale, ox, oy = (h - 60) / reach, w / 2, h - 30
    cx, cy = frame.cam_xy

    def px(x, y):
        return int(ox - (y - cy) * scale), int(oy - (x - cx) * scale)

    items = []
    for r in range(10, reach + 1, 10):
        cv2.circle(img, px(cx, cy), int(r * scale), (44, 53, 65), 1, cv2.LINE_AA)
        items.append((ox + 6, oy - r * scale + 2, f"{r} m", 17, DIM, False, "lt"))
    for x, y, _, v, *_ in frame.radar:
        cv2.circle(img, px(x, y), 6 if abs(v) > .8 else 4, speed_colour(v), -1, cv2.LINE_AA)
    a, b = px(cx - 1, .9), px(cx + .6, -.9)
    cv2.rectangle(img, a, b, INK, -1)
    used = []
    for t in targets:
        p = px(*t.xy)
        if not (0 < p[0] < w and 0 < p[1] < h):
            continue
        cv2.circle(img, p, 15, speed_colour(t.speed), 2, cv2.LINE_AA)
        d = t.xy - frame.cam_xy
        tip = t.xy + d / max(np.linalg.norm(d), .1) * np.clip(t.speed, -12, 12)
        q = px(*tip)
        cv2.arrowedLine(img, p, q, speed_colour(t.speed), 3, cv2.LINE_AA,
                        tipLength=min(.5, 14 / max(np.hypot(q[0] - p[0], q[1] - p[1]), 1)))
        # Skip a label that would cover another one.
        left = p[0] > w * .68
        lx, ly = p[0] + (-24 if left else 24), int(np.clip(p[1], 20, h - 20))
        if len(used) < max_labels and all(abs(ly - y0) > 32 or abs(lx - x0) > 290 for x0, y0 in used):
            used.append((lx, ly))
            items.append((lx, ly, f"{t.distance:.0f} m, {speed_text(t.speed)}", 19, INK, True,
                          "rm" if left else "lm", BG))
    text(img, items)
    return img


def radar_on_photo(photo, frame, w, h):
    s = w / photo.shape[1]
    img = (cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA) * .75).astype(np.uint8)
    if len(frame.radar):
        uv, depth = frame.project(frame.radar)
        for (u, v), z, speed in zip(uv * s, depth, frame.radar[:, 3]):
            if z > 1 and 0 <= u < w and 0 <= v < h:
                cv2.circle(img, (int(u), int(v)), int(np.clip(140 / z, 4, 12)),
                           speed_colour(speed), -1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- fusion
def fusion_panel(photo, frame, objects, w, h):
    s = w / photo.shape[1]
    img = cv2.resize(photo, (w, h), interpolation=cv2.INTER_LINEAR)
    items = []
    objects = sorted(objects, key=lambda o: o.distance or 999)  # nearest gets its label first
    for o in objects:
        if o.lidar_points is not None:
            uv, _ = frame.project(o.lidar_points)
            for u, v in (uv * s).astype(int):
                cv2.circle(img, (int(u), int(v)), 2, LID, -1)
    for o in objects:
        x1, y1, x2, y2 = (o.detection.box * s).astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), FUS, 3)
        if x2 - x1 < 26:
            continue
        line = o.detection.label
        if o.distance is not None:
            line += f"  {o.distance:.0f} m"
        items.append((x1 + 5, max(y1 - 8, 26), line, 21, BG, True, "ls", FUS))
        if o.speed is not None and abs(o.speed) >= .8:
            items.append((x1 + 5, min(y2 + 8, h - 28), speed_text(o.speed), 19, INK, True, "lt",
                          BG))
    text(img, items, avoid_overlap=True)
    return img


# ---------------------------------------------------------------- full 1920 x 1080 scenes
def scene_camera(f, photo, r):
    img = canvas("CAMERA", "Knows WHAT things are. Distance is not measured directly.", CAM)
    paste(img, camera_panel(photo, r["detections"], 1648, 927), 136, 98)
    return img


def scene_lidar(f, photo, r):
    img = canvas("LiDAR", "Measures WHERE things are, in 3D. Boxes are found by geometry, no labels.", LID)
    paste(img, lidar_panel(f, r["obstacles"], 1840, 927, r["turn"]), 40, 98)
    paste(img, cv2.resize(photo, (448, 252), interpolation=cv2.INTER_AREA), 1416, 114)
    text(img, [(1428, 356, "camera, for reference", 17, INK, False, "lb", BG)])
    return img


def scene_radar(f, photo, r):
    img = canvas("RADAR", "Measures DISTANCE and SPEED. Very sparse, almost no shape.", RAD)
    paste(img, radar_panel(f, r["targets"], 1010, 927), 40, 98)
    paste(img, radar_on_photo(photo, f, 816, 459), 1066, 98)
    text(img, [(1078, 545, "radar returns on the photo; their height is not reliable", 18, INK, False, "lb", BG),
               (1066, 620, "Speed along the line of sight", 28, INK, True, "lm"),
               (1110, 676, "coming closer", 25, INK, False, "lm"),
               (1110, 724, "moving away", 25, INK, False, "lm"),
               (1110, 772, "still, or moving sideways", 25, INK, False, "lm"),
               (1066, 850, "The car's own motion has been removed.", 23, DIM, False, "lm"),
               (1066, 890, "Last 3 scans from 3 front-facing radars.", 23, DIM, False, "lm")])
    for y, c in ((676, TOWARD), (724, AWAY), (772, STILL)):
        cv2.circle(img, (1080, y), 11, c, -1, cv2.LINE_AA)
    return img


def scene_compare(f, photo, r):
    img = canvas(r.get("compare_title", "SAME MOMENT, THREE SENSORS"),
                 f"LiDAR within {abs(f.lidar_dt_ms):.0f} ms and radar within {f.radar_dt_ms:.0f} ms of the photo", INK)
    cells = [("CAMERA", CAM, 40, 98, camera_panel(photo, r["detections"], 912, 513, 17)),
             ("LiDAR", LID, 968, 98, lidar_panel(f, r["obstacles"], 912, 513, 0)),
             ("RADAR", RAD, 40, 623, radar_panel(f, r["targets"], 912, 402, max_labels=4))]
    items = []
    for name, c, x, y, p in cells:
        paste(img, p, x, y)
        cv2.rectangle(img, (x, y), (x + p.shape[1] - 1, y + p.shape[0] - 1), c, 2)
        items.append((x + 14, y + 26, name, 22, BG, True, "lm", c))
    img[623:1025, 968:1880] = PANEL
    for x, s in ((1350, "Camera"), (1530, "LiDAR"), (1710, "Radar")):
        items.append((x, 664, s, 25, INK, True, "mm"))
    items.append((1000, 664, "Typical behaviour", 22, DIM, False, "lm"))
    table = [("What is it?", "strong", "weak", "poor"), ("How far?", "estimate", "strong", "strong"),
             ("Shape", "2D only", "strong", "poor"), ("Speed", "indirect", "indirect", "strong"),
             ("Darkness", "weak", "strong", "strong"), ("Rain and fog", "weak", "reduced", "strong")]
    shade = {"strong": FUS, "poor": TOWARD, "weak": TOWARD}
    for i, (q, *vals) in enumerate(table):
        y = 716 + i * 52
        items.append((1000, y, q, 24, INK, False, "lm"))
        items += [(x, y, v, 22, shade.get(v, CAM), True, "mm") for x, v in zip((1350, 1530, 1710), vals)]
    text(img, items)
    return img


def scene_fusion(f, photo, r):
    img = canvas("FUSION", "Name from camera + distance from LiDAR + speed from radar", FUS)
    paste(img, fusion_panel(photo, f, r["fused"], 1648, 927), 136, 98)
    return img


SCENES = {"camera": scene_camera, "lidar": scene_lidar, "radar": scene_radar,
          "compare": scene_compare, "fusion": scene_fusion}


def card(lines):
    """Full-screen text card. lines: (y, string, size, colour, bold)."""
    img = np.full((H, W, 3), BG, np.uint8)
    for i, c in enumerate((CAM, LID, RAD)):
        cv2.rectangle(img, (160 + i * 110, 150), (250 + i * 110, 160), c, -1)
    text(img, [(160, y, s, size, c, b, "lm") for y, s, size, c, b in lines])
    return img
