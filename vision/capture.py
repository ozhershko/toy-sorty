"""Manual capture only. This module does not control the robot."""

import json
from argparse import ArgumentParser
from pathlib import Path

import cv2

from vision.common import PROJECT_ROOT
from integration.contracts import Cause, Fault
from vision.sources import RealSense, save_frame


def warm_up(cam: RealSense, frames: int) -> None:
    """Let exposure and white balance settle, and prove that the camera delivers frames."""
    failures = 0
    while frames > 0:
        try:
            cam.capture()
            frames -= 1
        except Fault as exc:
            failures += 1
            if exc.cause != Cause.CAMERA or failures > 5:
                raise


def main() -> None:
    cli = ArgumentParser()
    cli.add_argument("settings", type=Path)
    cli.add_argument("session")
    cli.add_argument("--count", type=int, default=1)
    cli.add_argument("--warm-up", type=int, default=30, help="frames to discard first")
    args = cli.parse_args()
    if not args.session.isidentifier() or args.count <= 0 or args.warm_up < 1:
        cli.error("use a session identifier and positive counts")
    folder = PROJECT_ROOT / "local" / args.session
    config = json.loads(args.settings.read_text())
    if folder.exists():
        raise FileExistsError(folder)
    cam = RealSense(**config)
    try:
        warm_up(cam, args.warm_up)
        folder.mkdir(parents=True, exist_ok=False)
        for i in range(args.count):
            f = cam.capture()
            save_frame(f, folder / f"{i:06}.npz")
            if not cv2.imwrite(str(folder / f"{i:06}.png"), f.bgr):
                raise OSError("preview write failed")
    finally:
        cam.close()


if __name__ == "__main__":
    main()
