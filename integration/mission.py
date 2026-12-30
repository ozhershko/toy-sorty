"""Bounded stop-and-observe controller. Device adapters must also bound every blocking call."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum, auto
from math import dist, hypot

import numpy as np

from integration.contracts import (
    Calibration,
    Camera,
    Cause,
    Detection,
    Detector,
    Fault,
    Frame,
    Grasp,
    Localizer,
    Manipulation,
    Navigation,
    PathPlan,
    Point,
    RobotTransport,
    Safety,
    Zone,
    ZoneDetector,
)
from manipulation.faults import PAYLOAD_MISSING, ArmFaultDetector, RecoveryController
from navigation.feedback import destination


class State(StrEnum):
    INIT = auto()
    HANDSHAKE = auto()
    CALIBRATE = auto()
    SCAN = auto()
    SELECT = auto()
    APPROACH = auto()
    ALIGN = auto()
    PLAN = auto()
    PICK_LIFT = auto()
    VERIFY_GRASP = auto()
    SEARCH_ZONE = auto()
    TRANSPORT = auto()
    PLACE = auto()
    VERIFY_PLACE = auto()
    RESCAN = auto()
    FAULT = auto()
    RECOVER = auto()
    STOP = auto()
    COMPLETE = auto()
    INCOMPLETE = auto()  # Search finished, but toys that should be sorted remain.


ENDED = (State.STOP, State.COMPLETE, State.INCOMPLETE)

# The configured policy leaves these objects alone. Any other skipped toy is unfinished work.
BY_POLICY = {"below floor or no reject zone", "inside zone"}


@dataclass
class Devices:
    camera: Camera
    detector: Detector
    localizer: Localizer
    calibration: Calibration
    navigation: Navigation
    zones: ZoneDetector
    safety: Safety
    link: RobotTransport
    arm: Manipulation
    now: Callable[[], float]


class Mission:
    target: Detection
    color: str
    point: Point
    grasp: Grasp
    plan: PathPlan
    frame: Frame
    release: Point

    def __init__(self, c: dict, devices: Devices):
        self.c, self.d = c, devices
        self.n, self.l = c["navigation"], c["limits"]
        self.guard = ArmFaultDetector(c["arm"], self.l["arm_age"])
        self.recovery = RecoveryController(self.l["retries_per_toy"], self.l["camera_recoveries"])
        self.start = devices.now()
        self.events: list[dict] = []
        self.placed: dict[str, str] = {}
        self.skips: dict[str, str] = {}
        self.blocked: set[str] = set()
        self.settled: set[str] = set()  # Sorted toys seen inside a zone during this scan.
        self.frames = self.scans = self.search = self.moves = self.misses = 0
        self.last_id = -1
        self.last_time = float("-inf")
        self.held_since: float | None = None
        self.still_at = float("-inf")  # Earliest exposure time that shows the stopped robot.
        self.blind = 0
        self.turned = 0.0  # Commanded rotation since the grasp geometry was last updated.
        self.payload: bool | None = None  # Last independent observation, never an assumption.
        self.error = ""
        self.cause = Cause.OTHER
        self.counts = {"picks": 0, "grasp_verified": 0, "places": 0, "place_verified": 0}
        self.enter(State.INIT)

    def log(self, event: str, **data) -> None:
        self.events.append(
            dict(t=round(self.d.now() - self.start, 5), state=self.state.value, event=event, **data)
        )

    def enter(self, state: State) -> None:
        self.state = state
        self.deadline = self.d.now() + self.l["state_s"]
        self.log("enter", deadline=round(self.deadline - self.start, 5))

    def check_time(self, f: Frame | None = None) -> None:
        t = self.d.now()
        if t > self.deadline or t - self.start > self.l["mission_s"]:
            raise Fault("timeout")
        if self.held_since is not None and t - self.held_since > self.l["hold_s"]:
            raise Fault("hold timeout")
        if f and not 0 <= t - f.time <= self.l["age"]:
            raise Fault("stale frame")

    def observe(self, loaded: bool) -> None:
        actual = self.d.arm.observe()
        self.payload = actual.payload
        problem = self.guard.check(actual, self.d.now(), self.c["arm"]["carry"], loaded)
        if problem:
            raise Fault(problem)

    def capture(self) -> Frame:
        """Return the first frame exposed after the robot came to rest.

        Buffered frames can show the scene before or during the last motion. A dropped pair is
        harmless here because the base stands still.
        """
        failures = 0
        while True:
            try:
                f = self.d.camera.capture()
            except Fault as exc:
                failures += 1
                if exc.cause != Cause.CAMERA or failures > self.l["camera_retries"]:
                    raise
                self.log("camera retry", reason=str(exc))
                self.check_time()
                continue
            if f.id <= self.last_id or f.time <= self.last_time:
                raise Fault("repeated frame")
            self.last_id, self.last_time = f.id, f.time
            self.frames += 1
            if f.time >= self.still_at:
                self.check_time(f)
                return f
            # A picture buffered during a long arm motion is old, not a fault. Skip it.
            self.check_time()

    def view(self) -> Frame:
        f = self.capture()
        camera = self.c["camera"]
        if (
            f.depth is None
            or not f.aligned
            or not np.any((f.depth >= camera["min_z"]) & (f.depth <= camera["max_z"]))
        ):
            raise Fault("depth unavailable")
        self.observe(self.held_since is not None)
        return f

    def drive(self, f: Frame, op: str, ms: int) -> None:
        if not self.d.safety.clear(f, op):
            raise Fault("obstacle or missing clearance")
        self.check_time(f)
        self.observe(self.held_since is not None)
        self.check_time(f)
        try:
            if self.d.link.command(op, ms) != "DONE":
                raise Fault("pulse incomplete")
        finally:
            # A failed pulse may still have moved the base.
            self.still_at = self.d.now() + self.l["settle_s"]
        self.d.detector.moved(op, ms)
        if op in ("LEFT", "RIGHT"):
            self.turned += self.n["yaw_rad_per_ms"] * ms * (1 if op == "LEFT" else -1)
        self.log("pulse stopped", op=op, ms=ms)
        self.check_time()

    def skip(self, key: str, reason: str) -> None:
        if self.skips.get(key) != reason:
            self.log("skip", track=key, reason=reason)
        self.skips[key] = reason

    def candidates(self, f: Frame) -> dict[str, tuple[Detection, str, Point, Grasp | None]]:
        zones = self.d.zones.detect(f)
        self.d.detector.anchor(zones)
        found = {}
        seen = set()
        for d in self.d.detector.detect(f):
            k = d.track
            if d.frame_id != f.id or d.time != f.time:
                raise Fault("stale detection")
            if not k or k in seen:
                raise Fault("ambiguous identity")
            seen.add(k)
            if d.sorted or k in self.blocked:
                continue
            if k in self.placed:
                self.recheck(f, d, zones)
                continue
            color = destination(d, self.c)
            if color is None:
                self.skip(k, "below floor or no reject zone")
                continue
            point = self.d.localizer.point(f, d.box)
            clear = d.visible is not None and self.c["policy"]["visible"] <= d.visible <= 1
            if (point is None or not clear) and (near := self.blind_target(f, d)) is not None:
                found[k] = (d, color, near, None)
                continue
            if d.visible is None:
                self.skip(k, "visibility unknown")
                continue
            if not clear:
                self.skip(k, "visibility")
                continue
            if (
                point is None
                or point[0] <= 0
                or not self.c["camera"]["surface_z"][0]
                <= point[2]
                <= self.c["camera"]["surface_z"][1]
            ):
                self.skip(k, "invalid depth or position")
                continue
            if any(dist(point[:2], z.center[:2]) <= z.radius for z in zones):
                self.blocked.add(k)
                self.skip(k, "inside zone")
                continue
            grasp = self.d.localizer.grasp(f, d.box)
            if grasp is None:
                self.skip(k, "grasp geometry unknown")
                continue
            found[k] = (d, color, point, grasp)
            self.skips.pop(k, None)
        self.check_time(f)
        return found

    def recheck(self, f: Frame, d: Detection, zones: list[Zone]) -> None:
        """Believe that a toy is sorted because of where it lies, not because of its identity.

        A wrong match could otherwise hide an unsorted toy behind the name of a sorted one.
        """
        if d.track in self.settled:
            return
        height = self.c["tape"]["floor"] + self.c["tape"]["release_height"]
        point = self.d.localizer.point(f, d.box) or self.d.localizer.blind_point(f, d.box, height)
        if point and any(dist(point[:2], z.center[:2]) <= z.radius for z in zones):
            self.settled.add(d.track)
            self.skips.pop(d.track, None)
        else:
            self.skip(d.track, "sorted toy seen outside its zone")

    def blind_target(self, f: Frame, d: Detection) -> Point | None:
        """Track the selected toy by RGB for the last centimetres, below the depth range.

        Only a toy with an accepted depth measurement in this approach qualifies. Its height is
        known then, and the position must continue from the last one.
        """
        if (
            self.state not in (State.APPROACH, State.ALIGN)
            or d.track != self.target.track
            or self.blind >= self.n["blind_steps"]
        ):
            return None
        point = self.d.localizer.blind_point(f, d.box, self.point[2])
        if point is None or point[0] <= 0:
            return None
        return point if dist(point, self.point) <= self.n["blind_shift"] else None

    def aim(self, d: Detection, grasp: Grasp | None) -> None:
        """Keep the last measured size and height, and update the position in every frame."""
        if grasp is not None:
            offsets = self.c["grasp_offset_z"]
            x, y, z = grasp.point
            z += offsets.get(d.label, offsets["default"])
            self.grasp = replace(grasp, point=(x, y, z))
            self.blind = 0
        else:
            self.blind += 1
            # Small commanded turns since the last frame rotate the toy in the base frame.
            height, yaw = self.grasp.point[2], self.grasp.yaw
            if yaw is not None:
                yaw = yaw - self.turned if abs(self.turned) <= 0.3 else None
            self.grasp = replace(self.grasp, point=(*self.point[:2], height), yaw=yaw)
            self.log("blind approach", track=d.track, step=self.blind)
        self.turned = 0.0

    def scan(self) -> None:
        f = self.view()
        choices = self.candidates(f)
        if choices:
            self.target, self.color, self.point, grasp = min(
                choices.values(),
                key=lambda v: (
                    v[1] == self.c.get("unsorted"),
                    hypot(*v[2][:2]),
                    -v[0].confidence,
                    v[0].track,
                ),
            )
            self.log(
                "select",
                track=self.target.track,
                label=self.target.label,
                confidence=self.target.confidence,
                zone=self.color,
            )
            self.misses = self.moves = self.scans = self.blind = 0
            self.aim(self.target, grasp)
            self.enter(State.APPROACH)
            return
        self.scans += 1
        if self.scans >= self.n["scan_views"] * self.n["empty_sweeps"]:
            if not self.d.safety.coverage():
                raise Fault("coverage unknown")
            self.enter(State.INCOMPLETE if self.unfinished() else State.COMPLETE)
        else:
            self.drive(f, "LEFT", self.n["scan_ms"])
            self.enter(State.SCAN)

    def approach(self) -> None:
        f = self.view()
        key = self.target.track
        match = self.candidates(f).get(key)
        if not match or match[1] != self.color or match[0].label != self.target.label:
            self.misses += 1
            if self.misses > self.n["reacquire"]:
                self.skip(key, "lost or changed target")
                self.blocked.add(key)
                self.enter(State.RESCAN)
            return
        self.misses = 0
        self.point = match[2]
        self.aim(match[0], match[3])
        pulse = self.d.navigation.pulse(self.point)
        if pulse:
            self.moves += 1
            if self.moves > self.n["align_steps"]:
                self.blocked.add(key)
                self.skip(key, "approach limit")
                self.enter(State.RESCAN)
                return
            self.drive(f, *pulse)
            self.enter(State.APPROACH)
        elif self.state == State.APPROACH:
            self.enter(State.ALIGN)
        else:
            self.frame = f
            self.enter(State.PLAN)

    def transport(self) -> None:
        f = self.view()
        zones = self.d.zones.detect(f)
        self.d.detector.anchor(zones)
        matches = [z for z in zones if z.color == self.color]
        if len(matches) > 1:
            raise Fault("ambiguous destination")
        if not matches:
            if self.search >= self.n["scan_views"]:
                raise Fault("destination lost")
            self.search += 1
            self.drive(f, "LEFT", self.n["scan_ms"])
            self.enter(State.SEARCH_ZONE)
            return
        zone = matches[0]
        pulse = self.d.navigation.pulse(zone.center)
        if pulse:
            self.moves += 1
            if self.moves > self.n["align_steps"]:
                raise Fault("transport limit")
            self.drive(f, *pulse)
            self.enter(State.TRANSPORT)
        else:
            if zone.radius < self.c["tape"]["clearance"]:
                raise Fault("zone too small")
            self.frame = f
            self.release = zone.center
            self.plan = self.d.arm.plan(self.d.calibration.arm_point(zone.center), True)
            self.enter(State.PLACE)

    def act(self, place: bool) -> None:
        if not self.d.safety.clear(self.frame, "ARM"):
            raise Fault("arm sweep unknown")
        self.observe(place)
        self.check_time(self.frame)
        if not place:
            self.held_since = self.d.now()
        if self.plan.seconds > self.deadline - self.d.now():
            raise Fault("path timeout")
        if self.d.now() + self.plan.seconds - self.held_since > self.l["hold_s"]:
            raise Fault("hold timeout")
        self.counts["places" if place else "picks"] += 1
        self.d.link.keepalive(self.plan.seconds + self.l["step_s"])
        try:
            self.d.arm.execute(self.plan, self.target.track, place)
        finally:
            self.still_at = self.d.now() + self.l["settle_s"]
        self.check_time()
        self.log("path", peak=self.plan.peak, seconds=self.plan.seconds)
        self.enter(State.VERIFY_PLACE if place else State.VERIFY_GRASP)

    def step(self) -> None:
        d = self.d
        match self.state:
            case State.INIT:
                d.link.stop()
                self.enter(State.HANDSHAKE)
            case State.HANDSHAKE:
                if d.link.command("HELLO") != "DONE":
                    raise Fault("handshake")
                self.enter(State.CALIBRATE)
            case State.CALIBRATE:
                if not d.calibration.verify():
                    raise Fault("calibration")
                self.observe(False)
                d.safety.begin_scan()
                if d.link.command("ARM") != "DONE":
                    raise Fault("not armed")
                self.enter(State.SCAN)
            case State.SCAN:
                self.enter(State.SELECT)
            case State.SELECT:
                self.scan()
            case State.APPROACH | State.ALIGN:
                self.approach()
            case State.PLAN:
                try:
                    grasp = d.calibration.arm_grasp(self.grasp)
                    self.plan = d.arm.plan(grasp.point, False, grasp)
                except ValueError as err:
                    self.skip(self.target.track, str(err))
                    self.blocked.add(self.target.track)
                    self.enter(State.RESCAN)
                else:
                    self.enter(State.PICK_LIFT)
            case State.PICK_LIFT:
                self.act(False)
            case State.VERIFY_GRASP:
                try:
                    self.observe(True)
                except Fault as exc:
                    # An empty gripper at the carry pose is a missed grasp, not a lost payload.
                    if str(exc) == PAYLOAD_MISSING:
                        raise Fault("missed grasp", Cause.MISSED_GRASP) from exc
                    raise
                self.counts["grasp_verified"] += 1
                self.search = self.moves = 0
                self.enter(State.SEARCH_ZONE)
            case State.SEARCH_ZONE | State.TRANSPORT:
                self.transport()
            case State.PLACE:
                self.act(True)
            case State.VERIFY_PLACE:
                self.observe(False)
                key = self.target.track
                if d.arm.placed(key, self.color) is not True:
                    raise Fault("placement unverified")
                self.held_since = None
                self.counts["place_verified"] += 1
                self.placed[key] = self.color
                d.detector.relocated(key, self.release)
                self.skips.pop(key, None)
                self.log("placed", track=key, zone=self.color)
                self.enter(State.RESCAN)
            case State.RESCAN:
                self.scans = 0
                self.settled.clear()
                d.safety.begin_scan()
                self.enter(State.SCAN)
            case State.FAULT:
                self.enter(State.RECOVER)
            case State.RECOVER:
                if self.recovery.resume(
                    self.cause,
                    self.target.track if self.cause == Cause.MISSED_GRASP else "",
                    d.arm.observe(),
                    d.now(),
                    self.guard,
                    self.c["arm"]["carry"],
                    d.calibration.verify,
                ):
                    self.held_since = None
                    self.enter(State.HANDSHAKE)
                else:
                    self.enter(State.STOP)

    def stop(self) -> bool:
        """Request a stop. An unconfirmed one ends the mission."""
        try:
            self.d.link.stop()
            return True
        except Exception as exc:
            self.error = "stop unconfirmed"
            self.log("failure", reason=str(exc), kind=type(exc).__name__)
            self.enter(State.STOP)
            return False

    def unfinished(self) -> dict[str, str]:
        return {k: why for k, why in self.skips.items() if why not in BY_POLICY}

    def payload_report(self) -> dict:
        """Tell the operator what the gripper may still hold after the mission ended."""
        if self.held_since is None and self.payload is False:
            return dict(state="empty", track=None, held_s=0.0, operator="none")
        held = self.held_since is not None
        try:
            self.payload = self.d.arm.observe().payload
        except Exception:
            self.payload = None
        return dict(
            state={True: "held", False: "missing" if held else "empty", None: "unknown"}[
                self.payload
            ],
            track=self.target.track if held else None,
            held_s=round(self.d.now() - self.held_since, 5) if held else 0.0,
            operator="Support the arm and any toy before removing power. STOP does not release it. "
            "Then clear the gripper by hand and restart from the empty reference pose.",
        )

    def run(self) -> dict:
        try:
            for _ in range(self.l["steps"]):
                if self.state in ENDED:
                    break
                try:
                    if self.state not in (State.FAULT, State.RECOVER):
                        self.check_time()
                        # The heartbeat outlives this deadline only if the loop comes back here.
                        self.d.link.keepalive(self.l["step_s"])
                    self.step()
                except Exception as exc:
                    # Any escape would skip the report of a held toy. Unknown errors never retry.
                    self.error = str(exc) or type(exc).__name__
                    self.cause = exc.cause if isinstance(exc, Fault) else Cause.OTHER
                    self.log("failure", reason=self.error, kind=type(exc).__name__)
                    if not self.stop():
                        break
                    self.enter(State.STOP if self.state == State.RECOVER else State.FAULT)
            else:
                self.error = "step limit"
                self.enter(State.STOP)
        finally:
            self.stop()
        return dict(
            state=self.state.value,
            payload=self.payload_report(),
            unfinished=self.unfinished(),
            attempts=self.counts,
            placed=self.placed,
            remaining=self.skips,
            last_fault=self.error,
            frames=self.frames,
            events=self.events,
            elapsed=round(self.d.now() - self.start, 5),
        )
