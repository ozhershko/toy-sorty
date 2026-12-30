"""Read-only perception preview with independent calibration checks and no actuator access."""

import argparse
import json
from pathlib import Path
from time import time

import yaml

from integration.contracts import Camera, Detector, Fault, Intrinsics
from navigation.feedback import destination
from navigation.zones import TapeZones
from vision.common import SORT_THRESHOLD, UNSORTED_MIN_THRESHOLD
from vision.geometry import CalibrationRecord, Geometry
from vision.local import LocalYOLO
from vision.perception import Perception
from vision.sources import Replay
from vision.tracking import GroundTracker


def checked_geometry(camera: dict, record: CalibrationRecord, survey: dict, now: float) -> Geometry:
    if not record.valid(
        Intrinsics.parse(camera),
        survey["camera_serial"],
        survey["mount"],
        now,
        survey["max_age_seconds"],
        survey["tolerance_m"],
        survey["check"],
    ):
        raise Fault("calibration or reference check failed")
    return Geometry({**camera, "T_base_cam": record.base_cam, "T_arm_base": record.arm_base})


def preview(camera: Camera, detector: Detector, geometry: Geometry, config: dict):
    zones = TapeZones(geometry, config["zones"], config["tape"])
    while True:
        try:
            f = camera.capture()
        except EOFError:
            return
        found = zones.detect(f)
        rows = []
        for d in detector.detect(f):
            if d.frame_id != f.id or d.time != f.time:
                raise Fault("mismatched prediction")
            p = geometry.point(f, d.box)
            rows.append(
                dict(
                    track=d.track,
                    label=d.label,
                    confidence=d.confidence,
                    box=d.box,
                    visibility=d.visible,
                    policy_color=destination(d, config),
                    base_m=p,
                    arm_m=None if p is None else geometry.arm_point(p),
                )
            )
        yield dict(
            frame=f.id,
            time=f.time,
            preview_only=True,
            detections=rows,
            outlines=[dict(color=z.color, base_m=z.center, quality=z.quality) for z in found],
        )


def main() -> None:
    cli = argparse.ArgumentParser()
    for key in ["profile", "fit", "survey", "recording"]:
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    config = yaml.safe_load(args.profile.read_text(encoding="utf8"))
    p = config.setdefault("policy", {})
    p.setdefault("minimum", UNSORTED_MIN_THRESHOLD)
    p.setdefault("sort", SORT_THRESHOLD)
    geometry = checked_geometry(
        config["camera"],
        CalibrationRecord.load(args.fit),
        json.loads(args.survey.read_text()),
        time(),
    )
    model = LocalYOLO(config["model"], list(config["classes"]), p["minimum"])
    motion = config["navigation"]
    detector = Perception(
        lambda f: model.predict(f.bgr),
        geometry,
        GroundTracker(motion["yaw_rad_per_ms"], motion["m_per_ms"]),
        config["footprints"],
        p["minimum"],
    )
    for row in preview(Replay(args.recording), detector, geometry, config):
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
