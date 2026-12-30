import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from integration.contracts import Cause, Fault
from vision import capture
from vision.sources import RealSense


def camera(
    monkeypatch, model="none", coeffs=(0.0,) * 5, latency=0.04, skew=0.0, domain="global", wait=None
) -> RealSense:
    """RealSense adapter on a stand-in SDK that returns one aligned RGB-D pair."""
    lens = NS(width=4, height=3, fx=2.0, fy=2.0, ppx=2.0, ppy=1.5, model=model, coeffs=coeffs)
    profile = NS(as_video_stream_profile=lambda: NS(intrinsics=lens))

    def image(data, offset=0.0):
        return NS(
            get_data=lambda: data,
            get_frame_number=lambda: 1,
            get_timestamp=lambda: (time.time() - latency + offset) * 1000,
            get_frame_timestamp_domain=lambda: domain,
            get_units=lambda: 0.001,
            profile=profile,
        )

    rgb, depth = image(np.zeros((3, 4, 3), np.uint8)), image(np.full((3, 4), 400, np.uint16), skew)
    pair = NS(get_color_frame=lambda: rgb, get_depth_frame=lambda: depth)
    pipe = NS(start=lambda cfg: None, stop=lambda: None, wait_for_frames=wait or (lambda ms: pair))
    config = NS(enable_device=lambda s: None, enable_stream=lambda *a: None)
    names = ("none", "brown_conrady", "inverse_brown_conrady", "ftheta")
    sdk = NS(
        pipeline=lambda: pipe,
        align=lambda stream: NS(process=lambda frames: frames),
        config=lambda: config,
        stream=NS(color=0, depth=1),
        format=NS(bgr8=0, z16=1),
        timestamp_domain=NS(global_time="global"),
        distortion=NS(**{n: n for n in names}),
    )
    monkeypatch.setitem(sys.modules, "pyrealsense2", sdk)
    return RealSense("test", 4, 3, 30, "serial")


@pytest.mark.parametrize(
    "model,coeffs",
    [
        ("inverse_brown_conrady", [0.0] * 5),
        ("brown_conrady", [0.1, 0, 0, 0, 0]),
        ("none", [0.0] * 5),
    ],
)
def test_supported_lens(monkeypatch, model, coeffs):
    f = camera(monkeypatch, model, coeffs).capture()
    assert f.lens.distortion == tuple(coeffs) and np.allclose(f.depth, 0.4)


@pytest.mark.parametrize(
    "model,coeffs", [("inverse_brown_conrady", [0.1, 0, 0, 0, 0]), ("ftheta", [0.0] * 5)]
)
def test_unsupported_lens(monkeypatch, model, coeffs):
    with pytest.raises(Fault, match="distortion"):
        camera(monkeypatch, model, coeffs).capture()


@pytest.mark.parametrize("domain,delay", [("global", 0.04), ("system", 0.15)])
def test_frame_time_is_the_exposure(monkeypatch, domain, delay):
    """Without a device clock, assume the longest latency. Never report the arrival time."""
    f = camera(monkeypatch, domain=domain).capture()
    assert time.monotonic() - f.time == pytest.approx(delay, abs=0.02)


def test_transient_camera_faults(monkeypatch):
    def lost(ms):
        raise RuntimeError("Frame didn't arrive within 500")

    for cam in (
        camera(monkeypatch, wait=lost),
        camera(monkeypatch, skew=0.05),
        camera(monkeypatch, latency=5),
    ):
        with pytest.raises(Fault) as caught:
            cam.capture()
        assert caught.value.cause == Cause.CAMERA
    cam = camera(monkeypatch)
    cam.capture()
    with pytest.raises(Fault, match="missing"):  # The same frame number again.
        cam.capture()


def test_capture_warm_up_and_folder(monkeypatch, tmp_path):
    settings = tmp_path / "capture.json"
    settings.write_text("{}")
    monkeypatch.setattr(capture, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["capture", str(settings), "s1", "--warm-up", "3"])
    frame = camera(monkeypatch).capture()
    calls = []

    def shoot():
        calls.append(1)
        if len(calls) == 1:
            raise Fault("missing", Cause.CAMERA)
        return frame

    def broken(**config):
        raise RuntimeError("no device")

    monkeypatch.setattr(capture, "RealSense", broken)
    with pytest.raises(RuntimeError):
        capture.main()
    assert not (tmp_path / "local").exists()  # The session name stays usable.
    monkeypatch.setattr(
        capture, "RealSense", lambda **config: NS(capture=shoot, close=lambda: None)
    )
    capture.main()
    assert len(calls) == 5 and len(list((tmp_path / "local/s1").glob("*.npz"))) == 1
