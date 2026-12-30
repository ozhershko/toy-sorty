"""Fit private correspondence files or extract an optical point from an aligned capture."""

import json
from argparse import ArgumentParser
from pathlib import Path
from time import time

import yaml

from integration.contracts import Intrinsics
from vision.geometry import CalibrationRecord, Geometry
from vision.sources import Replay


def main() -> None:
    cli = ArgumentParser()
    sub = cli.add_subparsers(dest="action", required=True)
    a = sub.add_parser("fit")
    a.add_argument("input", type=Path)
    a.add_argument("output", type=Path)
    a = sub.add_parser("point")
    a.add_argument("config", type=Path)
    a.add_argument("capture_dir", type=Path)
    a.add_argument("u", type=int)
    a.add_argument("v", type=int)
    args = cli.parse_args()
    if args.action == "point":
        g = Geometry(yaml.safe_load(args.config.read_text())["camera"])
        frame = Replay(args.capture_dir).capture()
        u, v = args.u, args.v
        print(json.dumps(g.optical(frame, (u - 3, v - 3, u + 4, v + 4))))
    else:
        data = json.loads(args.input.read_text())
        record = CalibrationRecord.solve(
            Intrinsics.parse(data["lens"]),
            data["camera_serial"],
            data["mount"],
            time(),
            data["T_arm_base"],
            data["train"],
            data["held"],
            data["workspace"],
        )
        record.save(args.output)
        print(json.dumps({"rms_m": record.rms, "held_max_m": record.held_max}))


if __name__ == "__main__":
    main()
