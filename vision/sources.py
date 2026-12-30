"""Optional device and local replay adapters. No camera opens on import."""

import json
from dataclasses import asdict
from pathlib import Path
from time import monotonic, time

import numpy as np

from integration.contracts import Cause, Fault, Frame, Intrinsics


def save_frame(f: Frame, path: Path) -> None:
    meta = dict(
        id=f.id, time=f.time, lens=asdict(f.lens), aligned=f.aligned, depth_time=f.depth_time
    )
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            bgr=f.bgr,
            meta=json.dumps(meta, allow_nan=False),
            **({} if f.depth is None else {"depth": f.depth}),
        )


class Replay:
    """Preserve capture times. Run against recorded time, never a live control clock."""

    def __init__(self, folder: Path):
        self.files = iter(sorted(folder.glob("*.npz")))
        self.time = float("-inf")

    def capture(self) -> Frame:
        path = next(self.files, None)
        if path is None:
            raise EOFError("recording ended")
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if not meta["time"] > self.time:
                raise Fault("recording order")
            self.time = meta["time"]
            lens = Intrinsics.parse(meta.pop("lens"))
            return Frame(lens=lens, bgr=data["bgr"], depth=data.get("depth"), **meta)


class RealSense:
    """Capture only. Check the final stream configuration and SDK distortion model."""

    def __init__(
        self,
        profile: str,
        width: int,
        height: int,
        fps: int,
        serial_number: str,
        max_latency_s: float = 0.15,
    ):
        import pyrealsense2 as rs

        if not serial_number or not profile:
            raise ValueError("select a specific camera and profile")
        self.profile = profile
        self.pipe = rs.pipeline()
        self.align = rs.align(rs.stream.color)
        cfg = rs.config()
        cfg.enable_device(serial_number)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.rs = rs
        self.pipe.start(cfg)
        self.last = -1
        self.max_latency = max_latency_s

    def exposure(self, rgb) -> float:
        """Monotonic exposure time.

        The SDK reports global time in host epoch milliseconds. Other domains cannot be converted,
        so assume the longest measured latency. That can only make a frame look older.
        """
        now = monotonic()
        if rgb.get_frame_timestamp_domain() != self.rs.timestamp_domain.global_time:
            return now - self.max_latency
        latency = time() - rgb.get_timestamp() / 1000
        if not -0.005 <= latency <= 2:
            raise Fault("camera clock", Cause.CAMERA)
        return now - max(0.0, latency)

    def capture(self) -> Frame:
        try:
            pair = self.align.process(self.pipe.wait_for_frames(500))
        except RuntimeError as exc:  # The SDK raises this for a timeout and for a lost device.
            raise Fault(f"camera: {exc}", Cause.CAMERA) from exc
        rgb, depth = pair.get_color_frame(), pair.get_depth_frame()
        if not rgb or not depth or rgb.get_frame_number() <= self.last:
            raise Fault("missing RGB-D pair", Cause.CAMERA)
        if rgb.get_frame_timestamp_domain() != depth.get_frame_timestamp_domain():
            raise Fault("clock domain")
        skew = (depth.get_timestamp() - rgb.get_timestamp()) / 1000
        if abs(skew) > 0.03:
            raise Fault("RGB-D skew", Cause.CAMERA)
        lens = rgb.profile.as_video_stream_profile().intrinsics
        models = self.rs.distortion
        # D435i color reports the inverse model with zero coefficients, which is a plain pinhole.
        # Nonzero inverse coefficients do not match cv2.undistortPoints in vision.geometry.ray.
        pinhole = lens.model == models.inverse_brown_conrady and not any(lens.coeffs)
        if lens.model not in (models.none, models.brown_conrady) and not pinhole:
            raise Fault("unsupported distortion")
        k = Intrinsics(
            self.profile,
            lens.width,
            lens.height,
            lens.fx,
            lens.fy,
            lens.ppx,
            lens.ppy,
            tuple(lens.coeffs),
        )
        exposed = self.exposure(rgb)
        self.last = rgb.get_frame_number()
        return Frame(
            self.last,
            exposed,
            k,
            np.asanyarray(rgb.get_data()).copy(),
            np.asanyarray(depth.get_data()).astype(np.float32) * depth.get_units(),
            True,
            exposed + skew,
        )

    def close(self) -> None:
        self.pipe.stop()
