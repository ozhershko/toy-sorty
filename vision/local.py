"""Local Ultralytics inference. vision.perception adds identity and visibility."""

import os
from pathlib import Path

import cv2
import numpy as np

from integration.contracts import Fault


class LocalYOLO:
    def __init__(self, model: dict, classes: list[str], minimum: float):
        path = Path(model["path"]).resolve(strict=True)
        fmt = model["format"]
        if not (
            (fmt in ("pt", "onnx") and path.is_file() and path.suffix == "." + fmt)
            or (fmt == "ncnn" and path.is_dir() and path.name.endswith("_ncnn_model"))
        ):
            raise ValueError("unsupported local detector")
        # dataset_v1 was exported as 640x640 stretched images, so toys must be distorted the same way.
        self.resize = model["resize"]
        if self.resize not in ("stretch", "letterbox"):
            raise ValueError("model resize must match the training images")
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ["YOLO_OFFLINE"] = "true"
        from ultralytics import YOLO

        self.model = YOLO(str(path), task="detect")
        self.names = classes
        self.kwargs = dict(
            imgsz=model["size"], device=model["backend"], conf=minimum, verbose=False, save=False
        )

    def predict(self, bgr: np.ndarray) -> list[tuple]:
        height, width = bgr.shape[:2]
        size = self.kwargs["imgsz"]
        scale = np.ones(4)
        if self.resize == "stretch":
            bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
            scale = np.array([width / size, height / size] * 2)
        result = self.model.predict(source=bgr, **self.kwargs)[0]
        if [result.names[i] for i in range(len(result.names))] != self.names:
            raise Fault("model class order mismatch")
        boxes = result.boxes
        return [
            (self.names[int(i)], float(c), tuple(int(round(v)) for v in np.array(xy) * scale))
            for i, c, xy in zip(
                boxes.cls.cpu().tolist(),
                boxes.conf.cpu().tolist(),
                boxes.xyxy.cpu().tolist(),
                strict=True,
            )
        ]
