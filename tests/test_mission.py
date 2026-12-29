from collections import Counter
from dataclasses import replace
from math import atan2, cos, hypot, radians, sin
from pathlib import Path

import numpy as np
import pytest
from test_geometry import tilted

from integration.config import load
from integration.contracts import Detection, Fault
from integration.simulate import World, main, simulate
from navigation.feedback import Feedback, destination

SORTED = {"a": "blue", "b": "green", "c": "yellow", "d": "pink", "e": "pink"}


def only(*names: str, **changes) -> dict:
    c = load()
    c["world"]["toys"] = {k: c["world"]["toys"][k] for k in names}
    c["world"].update(changes)
    return c


def test_mixed():
    result = simulate(load())
    assert result["state"] == "complete"
    assert result["placed"] == result["truth"] == SORTED
    assert result["remaining"] == {"f": "below floor or no reject zone"}
    assert result["identity_splits"] == 0 and result["payload"]["state"] == "empty"


@pytest.mark.parametrize(
    "changes",
    [
        dict(yaw_gain=0.8),
        dict(yaw_gain=1.25),
        dict(forward_gain=1.3),
        dict(depth_noise_m=0.004, seed=3),
        dict(inference_s=0.6),
    ],
)
def test_sensor_and_drive_errors(changes):
    c = load()
    c["world"].update(changes)
    r = simulate(c)
    assert r["state"] == "complete" and r["truth"] == SORTED and r["identity_splits"] == 0


@pytest.mark.parametrize("pitch,height,forward", [(60, 0.45, 0.0), (45, 0.4, -0.1)])
def test_tilted_camera(pitch, height, forward):
    r = simulate(tilted(load(), pitch, height, forward))
    assert r["state"] == "complete" and r["truth"] == SORTED


def test_final_approach_below_depth_range():
    c = tilted(load(), 60, 0.45, 0.0, min_z=0.5)
    c["world"]["sensor_min_z"] = 0.5
    r = simulate(c)
    assert r["state"] == "complete" and r["truth"] == SORTED
    assert any(e["event"] == "blind approach" for e in r["events"])
    c["navigation"]["blind_steps"] = 0
    r = simulate(c)
    assert r["state"] == "incomplete" and r["truth"] != SORTED


def test_blind_approach_needs_continuity():
    """A box that jumps while depth is missing must not be followed."""
    c = tilted(only("a"), 60, 0.45, 0.0, min_z=0.5)
    c["world"]["sensor_min_z"] = 0.5
    c["navigation"]["blind_shift"] = 0.0
    r = simulate(c)
    assert not r["attempts"]["picks"] and r["state"] == "incomplete"


def test_empty():
    result = simulate(only())
    assert result["state"] == "complete" and result["frames"] >= 26


def test_modes():
    with pytest.raises(Fault):
        load(Path("configs/hardware.yaml"))
    c = load()
    del c["classes"]["domino"]
    r = simulate(c)
    assert r["truth"] == r["placed"] == {**SORTED, "c": "pink"}
    c["unsorted"] = None
    r = simulate(c)
    assert r["truth"] == r["placed"] == {"a": "blue", "b": "green"}
    assert r["unmoved"] == ["c", "d", "e", "f"] and r["state"] == "complete"


def test_thresholds():
    c = load()
    for confidence, color in [(0.2499, None), (0.25, "pink"), (0.8499, "pink"), (0.85, "blue")]:
        assert destination(Detection("a", "block", confidence, (1, 2, 3, 4), 1, 1, 0), c) == color


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("sag", "sag"),
        ("stall", "stall"),
        ("drop", "payload missing"),
        ("pose", "unknown pose"),
        ("payload", "unknown payload"),
        ("timeout", "command timeout"),
        ("depth", "depth unavailable"),
        ("blind", "obstacle or missing clearance"),
        ("obstacle", "obstacle or missing clearance"),
        ("stale", "stale frame"),
        ("calibration", "calibration"),
        ("camera", "camera disconnected"),
        ("sdk", "unexpected SDK error"),
        ("disconnect", "link disconnected"),
        ("lost_zone", "destination lost"),
        ("grasp", "missed grasp"),
        ("placement", "placement unverified"),
    ],
)
def test_stop(fault, reason):
    r = simulate(load(), fault)
    assert r["state"] == "stop" and r["last_fault"] == reason
    assert not r["armed"] and not r["placed"] and r["frames"] < 60
    if fault == "grasp":
        assert sum(e["event"] == "failure" for e in r["events"]) == 2


@pytest.mark.parametrize(
    "fault,held", [("lost_zone", "held"), ("sag", "held"), ("drop", "missing")]
)
def test_report_of_a_held_toy(fault, held):
    r = simulate(load(), fault)
    assert r["payload"]["state"] == held and r["payload"]["track"]
    assert "Support the arm" in r["payload"]["operator"] and r["payload"]["held_s"] > 0


@pytest.mark.parametrize("fault", ["retry", "transient"])
def test_resume(fault):
    r = simulate(only("a"), fault)
    assert r["state"] == "complete" and r["placed"] == {"a": "blue"}
    assert sum(e["state"] == "calibrate" for e in r["events"]) == 2


def test_every_toy_has_its_own_retry():
    class Clumsy(World):
        def contact(self, track, place, miss):
            first = not place and track not in self.missed
            self.missed.add(track)
            super().contact(track, place, miss or first)

        missed: set = set()

    Clumsy.missed = set()
    r = simulate(only("a", "b"), "", Clumsy)
    assert r["state"] == "complete" and r["attempts"]["picks"] == 4


def test_dropped_frames_do_not_stop_the_mission():
    r = simulate(only("a"), "dropped")
    assert r["state"] == "complete" and any(e["event"] == "camera retry" for e in r["events"])
    assert not r["last_fault"]


@pytest.mark.parametrize("fault,zone", [("duplicate", "blue"), ("two_classes", "pink")])
def test_overlapping_hypotheses(fault, zone):
    """Two classes on one toy make it uncertain. They do not stop the mission."""
    r = simulate(only("a"), fault)
    assert r["state"] == "complete" and r["truth"] == {"a": zone}


def test_unsorted_toys_are_not_completion(monkeypatch, capsys):
    r = simulate(only("a"), "unreachable")
    assert r["state"] == "incomplete" and r["unfinished"] == {"a": "unreachable"}
    r = simulate(load(), "lost_target")
    assert r["state"] == "incomplete" and r["unfinished"]["a"] == "lost or changed target"
    c = only("a")
    c["footprints"] = {"kapla": 0.001}
    r = simulate(c)
    assert r["state"] == "incomplete" and r["unfinished"] == {"a": "visibility unknown"}
    monkeypatch.setattr("sys.argv", ["simulate", "--fault", "unreachable"])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 3 and "unfinished" in capsys.readouterr().out


def test_toy_already_in_a_zone():
    c = only("a")
    c["world"]["zones"]["blue"] = c["world"]["toys"]["a"][:2]
    r = simulate(c)
    assert not r["placed"] and r["remaining"] == {"a": "inside zone"} and r["state"] == "complete"


def test_sorted_toy_outside_its_zone_is_reported():
    """The identity alone must not hide a toy that is no longer in a zone."""

    class Moved(World):
        def relocated(self, track, base):
            super().relocated(track, base)
            self.locations["a"] = (0.40, 0.05)
            self.perception.tracker.relocated(track, (*self.locate((0.40, 0.05)), 0.016))

        def locate(self, xy):
            return tuple(self.rotation().T @ (np.array(xy) - self.pose))

    r = simulate(only("a"), "", Moved)
    assert r["state"] == "incomplete"
    assert r["unfinished"] == {"a": "sorted toy seen outside its zone"}


def test_bounds_and_coverage():
    c = only()
    assert simulate(c, "coverage")["last_fault"] == "coverage unknown"
    c["limits"]["steps"] = 5
    assert simulate(c)["last_fault"] == "step limit"
    c = only()
    c["navigation"]["scan_views"] = 4  # 180 degrees in two sweeps do not cover the room.
    assert simulate(c)["last_fault"] == "coverage unknown"


def test_hold_limit():
    c = load()
    c["limits"]["hold_s"] = 0.1
    r = simulate(c)
    assert r["last_fault"] == "hold timeout" and not r["attempts"]["picks"]


def test_frames_from_before_the_stop_are_discarded():
    """The camera delivers each picture one frame late, with its true exposure time."""

    class Buffered(World):
        queue = None

        def capture(self):
            f = super().capture()
            scene = (f, self.rows, self.names)
            old, self.queue = self.queue or scene, scene
            _, self.rows, self.names = old
            return replace(old[0], id=self.seq, time=old[0].time - (old is scene) * 1e-3)

        def clear(self, frame, direction):
            return True

    r = simulate(only("a"), "", Buffered)
    assert r["state"] == "complete" and r["truth"] == {"a": "blue"}


def test_hung_step_ends_the_heartbeat():
    class Slow(World):
        def detect(self, f):
            self.t += 0.0 if self.seq < 6 else 2.0
            return super().detect(f)

    c = load()
    c["limits"]["age"] = 1.4
    r = simulate(c, "", Slow)
    assert r["state"] == "stop" and not r["armed"]

    class NoHeartbeat(World):
        def __init__(self, *args):
            super().__init__(*args)
            self.link.heartbeat = False

    assert simulate(load(), "", NoHeartbeat)["last_fault"] == "watchdog"


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda d: replace(d, frame_id=d.frame_id - 1), "stale detection"),
        (lambda d: replace(d, time=d.time - 0.01), "stale detection"),
        (lambda d: replace(d, track=""), "ambiguous identity"),
        (lambda d: replace(d, track="same"), "ambiguous identity"),
    ],
)
def test_detections_must_belong_to_the_frame(change, reason):
    class Bad(World):
        def detect(self, f):
            return [change(d) for d in super().detect(f)]

    assert simulate(load(), "", Bad)["last_fault"] == reason


def test_repeated_frame():
    class Frozen(World):
        def capture(self):
            f = super().capture()
            return replace(f, id=1)

    assert simulate(load(), "", Frozen)["last_fault"] == "repeated frame"


def test_every_motion_needs_clearance():
    """Refuse one direction at a time, so no caller can skip the check."""
    for refused in ("LEFT", "FWD", "ARM"):

        class Blocked(World):
            def clear(self, frame, direction):
                return direction != refused

            def move(self, op, value):
                assert op != refused
                super().move(op, value)

            def execute(self, *args):
                assert refused != "ARM"
                super().execute(*args)

        r = simulate(load(), "", Blocked)
        assert r["state"] == "stop" and "clear" in r["last_fault"] or "sweep" in r["last_fault"]


@pytest.mark.parametrize(
    "extra,reason", [(True, "ambiguous destination"), (False, "zone too small")]
)
def test_destination_checks(monkeypatch, extra, reason):
    from integration import simulate as module

    class Zones(module.TapeZones):
        def detect(self, f):
            found = super().detect(f)
            if extra:
                return [z for z in found for _ in range(2)]
            return [replace(z, radius=0.02) for z in found]

    monkeypatch.setattr(module, "TapeZones", Zones)
    assert simulate(only("a"))["last_fault"] == reason


def approach(c: dict, x: float, y: float, yaw_gain=1.0, gain=1.0) -> tuple[bool, Counter]:
    n = c["navigation"]
    f = Feedback(n)
    used = Counter()
    for _ in range(n["align_steps"]):
        pulse = f.pulse((x, y, 0))
        if pulse is None:
            return True, used
        op, ms = pulse
        used[op] += 1
        if op in ("LEFT", "RIGHT"):
            a = -n["yaw_rad_per_ms"] * ms * yaw_gain * (1 if op == "LEFT" else -1)
            x, y = x * cos(a) - y * sin(a), x * sin(a) + y * cos(a)
        else:
            x -= n["m_per_ms"] * ms * gain * (1 if op == "FWD" else -1)
    return False, used


@pytest.mark.parametrize("yaw_gain", [0.6, 1.0, 1.5])
@pytest.mark.parametrize("distance", [0.1, 0.5, 1.2, 2.0])
def test_steering_converges(yaw_gain, distance):
    for angle in np.radians(np.linspace(-20, 20, 21)):
        done, used = approach(load(), distance * cos(angle), distance * sin(angle), yaw_gain)
        assert done and (used["BACK"] > 0) == (distance < 0.16)


def test_steering_rejects_targets_behind():
    f = Feedback(load()["navigation"])
    for target in [(-0.1, 0, 0), (float("nan"), 0, 0)]:
        with pytest.raises(Fault):
            f.pulse(target)
    op, ms = f.pulse((0.3, 0.1, 0))
    assert op == "LEFT" and radians(0.3) * ms < atan2(0.1, 0.3) and hypot(0.3, 0.1) > 0.2


def test_repeat():
    assert simulate(only("a", "b")) == simulate(only("a", "b"))


def test_heartbeat_is_bounded(monkeypatch):
    """A hung step must run into the watchdog, so no request may authorize pings for long."""
    asked = []
    original = World.keepalive

    def keepalive(self, seconds: float) -> None:
        asked.append(seconds)
        original(self, seconds)

    monkeypatch.setattr(World, "keepalive", keepalive)
    c = only("a")
    assert simulate(c)["state"] == "complete"
    limits = c["limits"]
    assert min(asked) == limits["step_s"]
    assert max(asked) <= limits["step_s"] + limits["state_s"]
