# How Self-Driving Cars See: Camera vs. LiDAR vs. Radar

The same driving scene seen by three sensors, processed separately and then fused, using real
time-matched recordings from the [nuScenes](https://www.nuscenes.org/nuscenes) dataset.

![Camera, LiDAR and radar views of the same moment](media/demo.gif)

> **Perception demo only.** This is not a self-driving system. It does no prediction, planning or control.

## What it does

| Stage | Method | Output |
|---|---|---|
| Camera | Pretrained YOLO26s | Named 2D boxes |
| LiDAR | RANSAC road removal, DBSCAN clustering, rotated boxes | 3D obstacles with distance, no class names |
| Radar | Radial speed with the car's own motion removed, clustering | Distance and speed of moving targets |
| Fusion | LiDAR and radar points matched to camera boxes | Name + distance + speed |

Each camera image is paired with the nearest LiDAR sweep and radar scans. All points are then moved
into the car's frame at the moment of the photo, so the views line up while the car is moving.

**No CUDA needed.** YOLO runs on the CPU, or on AMD, Intel and NVIDIA GPUs through NCNN/Vulkan.
Everything else runs on the CPU.

## Setup (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Then get the data, which is **not included** in this repository:

1. Create a free account at [nuscenes.org](https://www.nuscenes.org/nuscenes) and accept the terms.
2. Under *Full dataset (v1.0)*, download only **Mini** (`v1.0-mini.tgz`, about 4.2 GB).
3. Unpack it:

```powershell
mkdir C:\nuscenes
tar -xf "$HOME\Downloads\v1.0-mini.tgz" -C C:\nuscenes
```

## Run

```powershell
$py = ".\.venv\Scripts\python"
& $py check_setup.py --dataroot C:\nuscenes                              # GPU check and speed test
& $py run_demo.py --dataroot C:\nuscenes --list                          # list the 10 scenes
& $py run_demo.py --dataroot C:\nuscenes --mode compare --seconds 10     # side-by-side clip
& $py run_demo.py --dataroot C:\nuscenes --mode fusion --seconds 10      # fused view
& $py make_video.py --dataroot C:\nuscenes                               # full 113 s video
& $py evaluate.py --dataroot C:\nuscenes --scene all                     # compare with human labels
```

Results are written to `output/`. Add `--backend cpu` if the GPU causes trouble.

## Code

| File | Job |
|---|---|
| `dataset.py` | Time matching and coordinate transforms |
| `camera.py`, `lidar.py`, `radar.py` | One module per sensor |
| `fusion.py` | Late fusion |
| `draw.py`, `pipeline.py` | Rendering and video export |
| `run_demo.py`, `make_video.py`, `evaluate.py`, `check_setup.py`, `make_gif.py` | Commands |

## Limitations

- LiDAR boxes come from geometry alone. They can surround poles or barriers, merge neighbours, or split one object.
- Radar measures speed only along the line of sight, so sideways motion is missed.
- Every frame is processed independently, with no tracking, so boxes can flicker.
- The strengths table in the video shows typical sensor behaviour, not results measured here.
- `evaluate.py` is a rough check, not the official nuScenes benchmark.

## Licences and credits

- **Code:** [AGPL-3.0](LICENSE), because it builds on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics).
- **Demo media in `media/`:** derived from nuScenes and shared under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), non-commercial. Changes: detections and graphics added.
- **Dataset:** nuScenes, under CC BY-NC-SA 4.0 and its [terms of use](https://www.nuscenes.org/terms-of-use).
  This project is not affiliated with or endorsed by the dataset's owner.

H. Caesar et al., "nuScenes: A multimodal dataset for autonomous driving", CVPR 2020.
