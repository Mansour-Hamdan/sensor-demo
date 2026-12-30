# How Self-Driving Cars See: Camera vs. LiDAR vs. Radar

The same driving scene seen by three sensors at the same moment, using real recordings from the
[nuScenes](https://www.nuscenes.org/nuscenes) dataset.

![Camera, LiDAR and radar views of the same moment](demo.gif)

> **Perception demo only.** This is not a self-driving system. It does no prediction, planning or control.

## What you are looking at

| View | What it shows | Good at | Weak at |
|---|---|---|---|
| **Camera** | Objects found by a pretrained YOLO26 model | Naming things | Darkness, exact distance |
| **LiDAR** | A 3D point cloud with boxes around solid obstacles | Position and shape | Naming things |
| **Radar** | Distance and speed of moving objects, seen from above | Speed, bad weather | Shape, sideways motion |

The strengths and weaknesses are typical sensor behaviour, not results measured in this project.

## How it was made

1. **Match the sensors.** Each camera image is paired with the LiDAR sweep and radar scans closest to it in time.
2. **Align them.** All points are moved into the car's own coordinate frame at the moment of the photo.
3. **Process each sensor separately.**
   - Camera: object detection with YOLO26.
   - LiDAR: remove the road surface (RANSAC), group the remaining points (DBSCAN), and fit a 3D box to each group.
   - Radar: remove the car's own motion, then group the moving returns.
4. **Draw the views side by side** and export the video.

**Tools:** Python, Ultralytics YOLO26, NumPy, scikit-learn, OpenCV, nuScenes devkit.
Made on a Windows PC with an AMD GPU, without CUDA.

## Limitations

- LiDAR boxes come from geometry alone, so they can surround poles or barriers as well as vehicles.
- Radar measures speed only along its line of sight.
- Each frame is processed independently, so boxes can flicker.

This repository is a showcase. The source code and the dataset are not included.

## Credits and licence

- **Data:** H. Caesar et al., "nuScenes: A multimodal dataset for autonomous driving", CVPR 2020.
  Used under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and the
  [nuScenes terms of use](https://www.nuscenes.org/terms-of-use).
- **`demo.gif`:** derived from nuScenes, with detections and graphics added. Shared under CC BY-NC-SA 4.0, non-commercial use only.
- **Detection model:** [Ultralytics YOLO](https://github.com/ultralytics/ultralytics).

This project is not affiliated with or endorsed by the dataset's owner.
