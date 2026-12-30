"""Camera: 2D object detection with a pretrained YOLO26 model.

Backends
  cpu     PyTorch on the processor. Works on any PC.
  vulkan  NCNN on the GPU through Vulkan. Works with AMD cards; no CUDA or ROCm.
  auto    Vulkan if a real GPU is found, otherwise CPU.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMAGE_SIZE = (544, 960)  # height, width; multiples of 32 close to 16:9
# COCO class ids that matter on a road
CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
           9: "traffic light", 11: "stop sign"}


@dataclass
class Detection:
    box: np.ndarray  # x1, y1, x2, y2 in pixels
    label: str
    score: float


def vulkan_gpus():
    """Hardware Vulkan devices as (index, name). Software renderers are ignored."""
    try:
        import ncnn
        found = []
        for i in range(ncnn.get_gpu_count()):
            name = ncnn.get_gpu_info(i).device_name()
            if not any(s in name.lower() for s in ("llvmpipe", "swiftshader", "basic render")):
                found.append((i, name))
        # Prefer a discrete Radeon RX card over an integrated GPU.
        return sorted(found, key=lambda g: "rx" not in g[1].lower())
    except Exception as e:
        print(f"Vulkan check failed ({e}).")
        return []


class CameraDetector:
    def __init__(self, backend="auto", weights="yolo26s.pt", confidence=0.35):
        from ultralytics import YOLO
        gpus = vulkan_gpus() if backend in ("auto", "vulkan") else []
        if backend == "vulkan" and not gpus:
            print("No Vulkan GPU found, so using the CPU instead.")
        self.confidence = confidence
        if gpus:
            index, name = gpus[0]
            folder = Path(weights).with_name(Path(weights).stem + "_ncnn_model")
            if not folder.exists():
                print("First run: converting YOLO to NCNN format ...")
                try:
                    YOLO(weights).export(format="ncnn", imgsz=list(IMAGE_SIZE))
                except Exception as e:
                    print(f"Conversion failed ({e}). Using the CPU instead.")
                    gpus = []
        if gpus:
            self.model, self.device = YOLO(str(folder), task="detect"), f"vulkan:{index}"
            self.description = f"NCNN / Vulkan on {name}"
        else:
            self.model, self.device = YOLO(weights), "cpu"
            self.description = "PyTorch on CPU"

    def __call__(self, image_bgr):
        r = self.model.predict(image_bgr, imgsz=list(IMAGE_SIZE), conf=self.confidence,
                               classes=list(CLASSES), device=self.device, verbose=False)[0]
        return [Detection(b, CLASSES[int(c)], float(s)) for b, c, s in
                zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                    r.boxes.conf.cpu().numpy())]
