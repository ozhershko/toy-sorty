"""Deterministic RGB-D fixture for any camera mount. Only this adapter knows the scene truth."""

import argparse
import json
from collections import Counter
from math import atan, cos, dist, exp, radians, sin
from pathlib import Path

import cv2
import numpy as np

from integration.config import load
from integration.contracts import (
    ArmObservation,
    Cause,
    Detection,
    Fault,
    Frame,
    Grasp,
    PathPlan,
    Point,
    Zone,
)
from integration.mission import Devices, Mission
from integration.serial_link import SimLink
from manipulation.faults import PAYLOAD_MISSING, ArmFaultDetector
from manipulation.planner import LoadAwareMotionPlanner, moments
from navigation.coverage import SectorCoverage
from navigation.feedback import Feedback
from navigation.zones import TapeZones
from vision.geometry import Geometry, transform
from vision.perception import Perception
from vision.tracking import GroundTracker


class World:
    """Scene truth, imperfect sensors and imperfect actuators on a synthetic clock."""

    def __init__(self, c: dict, fault: str = ""):
        if c.get("mode") != "simulation":
            raise Fault("simulation only")
        self.c, self.fault = c, fault
        self.w = w = c["world"]
        self.g = Geometry(c["camera"])
        self.planner = LoadAwareMotionPlanner(c["arm"])
        self.toys = w["toys"]
        self.zones = w["zones"]
        self.rng = np.random.default_rng(w["seed"])
        self.pose = np.zeros(2)
        self.yaw = self.t = 0.0
        self.seq = 0
        self.actual: dict[str, str] = {}
        self.locations: dict[str, tuple] = {}
        self.holding: str | None = None
        self.link = SimLink(self.now, self.move, c["serial"]["watchdog_ms"])
        self.rows: list[tuple] = []
        self.names: list[str] = []
        self.identity: dict[str, str] = {}  # Track to toy. Used for scoring only.
        self.picked: dict[str, str] = {}
        self.acts = 0
        self.tool = np.array(c["arm"]["carry"], float) + w["arm"]["bias"]
        lens = self.g.lens
        self.scan = SectorCoverage(1.8 * atan(lens.width / 2 / lens.fx))
        grid = np.stack(np.meshgrid(np.arange(lens.width), np.arange(lens.height)), -1)
        self.pixels = grid.reshape(-1, 2)
        self.floor = self.surface(0.0)[1]
        self.top_xy, self.top = self.surface(w["toy_height"])
        n = c["navigation"]
        self.perception = Perception(
            lambda f: self.rows,
            self.g,
            GroundTracker(n["yaw_rad_per_ms"], n["m_per_ms"]),
            c["footprints"],
            c["policy"]["minimum"],
        )

    def surface(self, z: float) -> tuple[np.ndarray, np.ndarray]:
        """Base XY and optical depth of a horizontal plane per pixel, zero where no ray meets it."""
        points, depth = self.g.plane_points(self.pixels, z)
        shape = self.g.lens.height, self.g.lens.width
        return np.nan_to_num(points[:, :2]).reshape(*shape, 2), np.nan_to_num(depth).reshape(shape)

    def now(self) -> float:
        return self.t

    def verify(self) -> bool:
        return self.fault != "calibration"

    def arm_point(self, base: Point) -> Point:
        return self.g.arm_point(base)

    def arm_grasp(self, base: Grasp) -> Grasp:
        return self.g.arm_grasp(base)

    def clear(self, frame: Frame, direction: str) -> bool:
        clearance = None if self.fault == "blind" else (0.03 if self.fault == "obstacle" else 1.0)
        return (
            frame.id == self.seq
            and clearance is not None
            and clearance > self.c["navigation"]["min_clearance"]
        )

    def begin_scan(self) -> None:
        self.scan.begin()

    def coverage(self) -> bool:
        return self.scan.complete() and self.fault != "coverage"

    def stop(self) -> None:
        self.link.stop()

    def keepalive(self, seconds: float) -> None:
        self.link.keepalive(seconds)

    def command(self, op: str, value: int = 0) -> str:
        if self.fault == "disconnect":
            raise OSError("link disconnected")
        return self.link.command(op, value)

    def move(self, op: str, value: int) -> None:
        self.t += value / 1000
        if op in ("LEFT", "RIGHT"):
            step = radians(0.3 * value) * self.w["yaw_gain"]
            self.yaw += step if op == "LEFT" else -step
        else:
            step = value * 0.0004 * self.w["forward_gain"]
            self.pose = self.pose + self.rotation()[:, 0] * step * (1 if op == "FWD" else -1)

    def rotation(self) -> np.ndarray:
        return np.array([[cos(self.yaw), -sin(self.yaw)], [sin(self.yaw), cos(self.yaw)]])

    def project(self, corners, z: float) -> np.ndarray | None:
        """Pixels of world XY corners, or None behind the robot or outside the image."""
        base = (np.asarray(corners, float) - self.pose) @ self.rotation()
        if np.any(base[:, 0] <= 0):
            return None
        return self.g.project(np.c_[base, np.full(len(base), z)])

    def visible_part(self, name: str) -> float:
        """Share of the toy that nothing covers."""
        if self.w.get("reveal", {}).get(name) in self.actual:
            return 1.0
        return self.toys[name][4]

    def capture(self) -> Frame:
        self.seq += 1
        self.t += 0.01
        exposed = self.t
        self.t += self.w["camera_latency_s"]
        if self.fault == "camera":
            raise OSError("camera disconnected")
        if self.fault == "transient" and self.seq <= self.c["limits"]["camera_retries"] + 1:
            raise Fault("missing pair", Cause.CAMERA)
        if self.fault == "dropped" and self.seq % 9 == 0:
            raise Fault("missing pair", Cause.CAMERA)
        if self.fault == "sdk" and self.seq == 5:
            raise RuntimeError("unexpected SDK error")
        bgr, depth = self.render()
        self.scan.add(self.yaw)
        if self.fault == "depth":
            depth.fill(0)
        time = exposed - (self.fault == "stale")
        return Frame(self.seq, time, self.g.lens, bgr, depth, True, time)

    def render(self) -> tuple[np.ndarray, np.ndarray]:
        lens = self.g.lens
        size = np.array([lens.width, lens.height])
        bgr = np.full((lens.height, lens.width, 3), 75, np.uint8)
        depth = self.floor.copy()
        for color, xy in self.zones.items():
            if self.fault == "lost_zone" or color not in self.c["zones"]:
                continue
            s = self.c["tape"]["half_side"]
            square = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * s
            corners = self.project(np.array(xy) + square, 0)
            if corners is None or np.abs(corners).max() > 5000:
                continue
            hue = sum(a[0] for a in self.c["zones"][color]) // 2
            rgb = cv2.cvtColor(np.uint8([[[hue, 230, 230]]]), cv2.COLOR_HSV2BGR)
            cv2.polylines(bgr, [corners.round().astype(int)], True, rgb[0, 0].tolist(), 4)
        self.rows, self.names = [], []
        s = self.w["toy_side"] / 2
        for name, (x, y, label, confidence, _) in self.toys.items():
            if name == self.holding or (self.fault == "lost_target" and self.seq > 1):
                continue
            # A cover hides one side of the toy, so the detector sees a smaller box.
            edge = 2 * s * self.visible_part(name) - s
            top = np.array([[-s, -s], [edge, -s], [edge, s], [-s, s]])
            middle = np.array(self.locations.get(name, (x, y)))
            corners = self.project(middle + top, self.w["toy_height"])
            if corners is None or np.any(corners < 2) or np.any(corners > size - 3):
                continue
            # Only pixel centres on the toy count, so its size in the image is not biased.
            u, v = np.floor(corners.min(0)).astype(int)
            r, b = np.ceil(corners.max(0)).astype(int) + 1
            local = self.top_xy[v:b, u:r] @ self.rotation().T + self.pose - middle
            mask = np.all((local >= -s) & (local <= [edge, s]), axis=-1)
            if not mask.any():
                continue
            depth[v:b, u:r][mask] = self.top[v:b, u:r][mask]
            bgr[v:b, u:r][mask] = 180
            u0, v0, w, h = cv2.boundingRect(mask.astype(np.uint8))
            box = (int(u + u0), int(v + v0), int(u + u0 + w), int(v + v0 + h))
            self.rows.append((label, confidence, box))
            self.names.append(name)
        if self.fault == "duplicate" and self.rows:
            label, confidence, box = self.rows[0]
            self.rows.append((label, confidence - 0.05, box))
        if self.fault == "two_classes" and self.rows:
            self.rows += [("domino", 0.3, r[2]) for r in self.rows if r[0] == "block"]
        depth += self.rng.normal(0, self.w["depth_noise_m"], depth.shape) * (depth > 0)
        depth[(depth < self.w["sensor_min_z"]) | (depth > 3)] = 0
        return bgr, depth.astype(np.float32)

    def detect(self, f: Frame) -> list[Detection]:
        self.t += self.w["inference_s"]
        found = self.perception.detect(f)
        for d in found:
            for name, (_, _, box) in zip(self.names, self.rows):
                if box == d.box:
                    self.identity[d.track] = name
        return found

    def anchor(self, zones: list[Zone]) -> None:
        self.perception.anchor(zones)

    def moved(self, op: str, ms: int) -> None:
        self.perception.moved(op, ms)

    def relocated(self, track: str, base: Point) -> None:
        self.perception.relocated(track, base)

    def plan(self, target: Point, place: bool = False, grasp: Grasp | None = None) -> PathPlan:
        if self.fault == "unreachable":
            raise ValueError("unreachable")
        if place:
            # Search interior slots in the simulated fixture. Real occupancy needs sensing.
            origin = transform(np.linalg.inv(self.g.A), target)
            for dx, dy in ((0, 0), (0.031, 0), (-0.031, 0), (0, 0.031), (0, -0.031)):
                offset = self.rotation().T @ [dx, dy]
                proposed = origin + np.r_[offset, 0.0]
                world = self.rotation() @ proposed[:2] + self.pose
                if all(dist(world, xy) > 0.026 for xy in self.locations.values()):
                    return self.planner.plan(self.arm_point(proposed), True)
            raise Fault("no clear slot")
        return self.planner.plan(target, False, self.c["limits"]["hold_s"], grasp)

    def execute(self, plan: PathPlan, track: str, place: bool) -> None:
        if not self.link.armed:
            raise Fault("drive disarmed")
        self.acts += 1
        if self.fault == "timeout":
            raise Fault("command timeout")
        # The claw closes beside the toy. Only the payload observation can tell.
        miss = self.fault == "grasp" or (self.fault == "retry" and self.acts == 1)
        guard = ArmFaultDetector(self.c["arm"], self.c["limits"]["arm_age"])
        model = self.w["arm"]
        start = self.t
        sag = 0.0
        for i, (q, t) in enumerate(zip(plan.samples, plan.times, strict=True)):
            step = start + float(t) - self.t
            self.t = start + float(t)
            self.link.tick()
            torque, ends, _ = moments(
                self.c["arm"], q, self.c["arm"]["payload"][1] if self.holding else 0.0
            )
            expected = tuple(ends[-1].tolist())
            # The pose follows with a lag, bends under load and has a constant assembly error.
            goal = ends[-1] + model["bias"]
            goal[2] -= model["compliance_m_per_nm"] * abs(torque[1])
            self.tool = goal + (self.tool - goal) * exp(-step / model["lag_s"])
            if self.fault == "sag" and i > plan.contact and not place:
                sag += 0.002
                self.tool[2] -= sag
            if i == plan.contact + 1:  # The dwell has passed and the claw has moved.
                self.contact(track, place, miss)
                miss = not place and self.holding is None
            if self.fault == "drop" and i == plan.contact + 3 and not place:
                self.holding = None
            if miss:
                continue
            loaded = (i <= plan.contact) if place else (i > plan.contact)
            problem = guard.check(self.observe(), self.t, expected, loaded)
            if problem:
                raise Fault(problem)

    def contact(self, track: str, place: bool, miss: bool) -> None:
        """Use the real tool position, not the planned one."""
        world = self.rotation() @ transform(np.linalg.inv(self.g.A), self.tool)[:2] + self.pose
        if place:
            if self.holding is None:
                raise Fault(PAYLOAD_MISSING)
            name, self.holding = self.holding, None
            self.locations[name] = tuple(world)
            if self.fault == "placement":
                return
            matches = [
                zone
                for zone, xy in self.zones.items()
                if dist(world, xy) < self.c["tape"]["half_side"] - self.c["tape"]["clearance"]
            ]
            if len(matches) == 1:
                self.actual[name] = matches[0]
        elif not miss:
            for name, toy in self.toys.items():
                if dist(world, self.locations.get(name, toy[:2])) <= 0.015:
                    self.holding = self.picked[track] = name

    def observe(self) -> ArmObservation:
        tool = self.tool + self.rng.normal(0, self.w["arm"]["noise_m"], 3)
        return ArmObservation(
            self.t,
            None if self.fault == "pose" else tuple(tool.tolist()),
            None if self.fault == "payload" else self.holding is not None,
            stalled=self.fault == "stall",
        )

    def placed(self, track: str, color: str) -> bool:
        return self.actual.get(self.picked[track]) == color


def simulate(c: dict, fault: str = "", world: type[World] = World) -> dict:
    w = world(c, fault)
    d = Devices(
        w,
        w,
        w.g,
        w,
        Feedback(c["navigation"]),
        TapeZones(w.g, c["zones"], c["tape"]),
        w,
        w,
        w,
        w.now,
    )
    result = Mission(c, d).run()
    w.identity.update(w.picked)
    tracks = Counter(w.identity.values())
    # Report toy names instead of tracks, and count how often the tracker lost an identity.
    result.update(
        {
            key: {w.identity[k]: v for k, v in result[key].items() if k in w.identity}
            for key in ("placed", "remaining", "unfinished")
        },
        simulation=True,
        truth=w.actual,
        unmoved=sorted(set(w.toys) - w.actual.keys()),
        armed=w.link.armed,
        identity_splits=sum(n - 1 for n in tracks.values()),
    )
    return result


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--config", type=Path)
    a.add_argument(
        "--fault",
        default="",
        choices=[
            "",
            "calibration",
            "blind",
            "obstacle",
            "coverage",
            "disconnect",
            "camera",
            "transient",
            "dropped",
            "sdk",
            "lost_zone",
            "lost_target",
            "depth",
            "duplicate",
            "two_classes",
            "stale",
            "unreachable",
            "timeout",
            "placement",
            "grasp",
            "retry",
            "drop",
            "sag",
            "pose",
            "payload",
            "stall",
        ],
    )
    a.add_argument("--trace", action="store_true")
    args = a.parse_args()
    result = simulate(load(args.config) if args.config else load(), args.fault)
    events = result.pop("events")
    if args.trace:
        for event in events:
            print(json.dumps(event))
    print(json.dumps(result))
    # 0: every eligible toy was sorted. 3: the search ended with unfinished toys. 2: stopped.
    code = {"complete": 0, "incomplete": 3}.get(result["state"], 2)
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
