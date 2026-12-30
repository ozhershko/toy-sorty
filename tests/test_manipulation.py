from dataclasses import replace

import numpy as np
import pytest

from integration.config import load
from integration.contracts import ArmObservation, Cause, Grasp
from manipulation.faults import ArmFaultDetector, RecoveryController
from manipulation.planner import LoadAwareMotionPlanner, moments, wrist_for, yaw_inertia
from manipulation.servo import FRAME_MS, ArmDriver, ServoMap, frames

TARGET = (0.18, 0, 0.016)


def arm() -> dict:
    return load()["arm"]


def test_joint_moments():
    c = arm()
    m, p, t = moments(c, np.zeros(3), 0.06)
    assert m[0] == 0
    assert m[1] == pytest.approx(-9.81 * (0.06 * 0.05 + 0.185 * 0.045 + 0.265 * 0.06))
    assert m[2] == pytest.approx(-9.81 * (0.055 * 0.045 + 0.135 * 0.06))
    assert t == pytest.approx(abs(m[1]))
    assert np.allclose(p[-1], [0.265, 0, 0.1])


def test_safe_trajectory():
    c = arm()
    planner = LoadAwareMotionPlanner(c)
    plan = planner.plan(TARGET)
    assert np.allclose(moments(c, plan.samples[plan.contact], 0)[1][-1], TARGET)
    assert max(plan.peak) < 1 and plan.tool == pytest.approx(c["carry"])
    assert abs(np.diff(plan.samples, axis=0)).max() <= c["max_step"]
    assert planner.plan(TARGET, hold_s=2).score > plan.score
    with pytest.raises(ValueError):
        planner.plan((0.5, 0, 0))


def test_peak_includes_margin_dynamics_and_payload():
    """Recompute the static load without the planner. Every safety factor must be on top of it."""
    c = arm()
    plan = LoadAwareMotionPlanner(c).plan(TARGET)
    load_kg = c["payload"][1] + c["uncertainty"]
    static = max(
        abs(moments(c, q, load_kg if i >= plan.contact else 0)[0][1]) / c["torque"][1]
        for i, q in enumerate(plan.samples)
    )
    assert plan.peak[1] > 1.05 * c["margin"] * static
    assert plan.peak[1] < 1.5 * c["margin"] * static
    # A place path carries the toy first and returns empty, so its load is not zero either.
    place = LoadAwareMotionPlanner(c).plan(TARGET, True)
    loaded = max(
        abs(moments(c, q, load_kg)[0][1]) / c["torque"][1] for q in place.samples[: place.contact]
    )
    assert place.peak[1] > c["margin"] * loaded


def test_loaded_phase_follows_the_task():
    c = arm()
    planner = LoadAwareMotionPlanner(c)
    qs = [planner.ik(c, p, -1) for p in (c["carry"], (0.12, 0, 0.12), (0.2, 0, 0.12))]
    # Only the far waypoint is heavy. Reaching it after a release must cost less.
    released = planner.score(qs, 1, True).peak[1]
    carried = planner.score(qs, 1, False).peak[1]
    assert carried > released * 1.2


def test_base_joint_needs_torque_to_turn():
    c = arm()
    planner = LoadAwareMotionPlanner(c)
    assert planner.plan(TARGET).peak[0] == 0
    side = planner.plan((0.15, 0.08, 0.016))
    assert side.peak[0] > 0.005
    q = np.zeros(3)
    assert yaw_inertia(c, q, 0.05) == pytest.approx(
        0.05 * 0.13**2 + 0.045 * 0.25**2 + 0.05 * 0.265**2
    )
    c["torque"] = [side.peak[0] * c["torque"][0] * 0.9, *c["torque"][1:]]
    with pytest.raises(ValueError):
        LoadAwareMotionPlanner(c).plan((0.15, 0.08, 0.016))


@pytest.mark.parametrize(
    "key,value",
    [
        ("torque", [0.3, 0.02, 0.3]),
        ("max_moment", 0.01),
        ("payload", None),
        ("mass", [1, 1, 1]),
        ("axes", [[0, 0, 0]] * 3),
        ("bounds", [[-1, 1]] * 3),
        ("payload", [0, 0]),
        ("min_link_z", 0.05),
        ("workspace", [[0.08, -0.09, 0.03], [0.24, 0.09, 0.26]]),
        ("grip_s", 0),
        ("jaw", None),
        ("wrist", [1, -1]),
    ],
)
def test_reject_load(key, value):
    c = arm()
    c[key] = value
    with pytest.raises(ValueError):
        LoadAwareMotionPlanner(c).plan(TARGET)


def test_grip_events_and_dwell():
    c = arm()
    planner = LoadAwareMotionPlanner(c)
    pick, place = planner.plan(TARGET), planner.plan(TARGET, True)
    assert [(e.index, e.close) for e in pick.events] == [(0, False), (pick.contact, True)]
    assert [(e.index, e.close) for e in place.events] == [(place.contact, False)]
    for plan in (pick, place):
        assert np.all(np.diff(plan.times) >= 0) and plan.times[-1] == pytest.approx(plan.seconds)
        for e in plan.events:
            assert plan.times[e.index + 1] - plan.times[e.index] == pytest.approx(c["grip_s"])
            assert np.allclose(plan.samples[e.index], plan.samples[e.index + 1])


def test_jaw_limits_and_wrist():
    c = arm()
    planner = LoadAwareMotionPlanner(c)
    small = Grasp(TARGET, 0.03, 0.045, 0.0)
    plan = planner.plan(TARGET, grasp=small)
    roll, span = wrist_for(c, plan.samples[plan.contact], small)
    assert span <= c["jaw"][1] and plan.wrist == roll
    for bad, reason in [
        (replace(small, width=0.06, length=0.08), "wider"),
        (replace(small, width=0.004), "narrow"),
        (replace(small, yaw=None), "wider"),  # The diagonal does not fit.
    ]:
        with pytest.raises(ValueError, match=reason):
            planner.plan(TARGET, grasp=bad)


def servo_map() -> dict:
    joint = dict(sign=1, offset=90, low=0, high=180)
    return dict(
        joints=[dict(joint) for _ in range(4)], claw=dict(open=90, closed=150, low=80, high=160)
    )


class Link:
    def __init__(self):
        self.sent = []

    def command(self, op, value=0):
        self.sent.append((op, value))
        return "DONE"


def test_servo_frames():
    c = arm()
    c["carry"] = [0.14, 0, 0.14]
    plan = LoadAwareMotionPlanner(c).plan(TARGET)
    m = servo_map()
    m["joints"][2]["offset"] = 180 if plan.samples[0][2] < 0 else 0
    servos = ServoMap(m)
    path = list(frames(plan, servos, False))
    claw = [angles[4] for _, angles, _ in path]
    assert claw[-1] == 1500 and min(claw) == 900
    contact = plan.times[plan.contact]
    assert all(a == 900 for (t, *_), a in zip(path, claw) if 0.6 < t < contact)
    link, seen = Link(), []
    ArmDriver(link, servos).execute(plan, False, seen.append)
    assert len(seen) == len(path) and link.sent[5] == ("MOVE", FRAME_MS)
    assert seen[-1] == pytest.approx(plan.seconds)

    # One joint beyond its limit later in the path: nothing may be sent.
    m["joints"][1]["high"] = 95
    link = Link()
    with pytest.raises(ValueError, match="servo"):
        ArmDriver(link, ServoMap(m)).execute(plan, False, seen.append)
    assert not link.sent


def test_failed_check_stops_the_stream():
    plan = LoadAwareMotionPlanner(arm()).plan(TARGET)
    m = servo_map()
    m["joints"][2]["offset"] = 180 if plan.samples[0][2] < 0 else 0
    link = Link()

    def sag(time):
        raise RuntimeError("sag")

    with pytest.raises(RuntimeError):
        ArmDriver(link, ServoMap(m)).execute(plan, False, sag)
    assert len(link.sent) == 6


@pytest.mark.parametrize("missing", ["joints", "claw", "offset", "sign"])
def test_unmeasured_servos_stay_locked(missing):
    m = servo_map()
    if missing in m:
        m[missing] = None
    else:
        m["joints"][0][missing] = None
    with pytest.raises(ValueError, match="not measured"):
        ServoMap(m)


def test_fault_limits():
    c = arm()
    ref = tuple(c["carry"])
    x, y, z = ref
    g = ArmFaultDetector(c, 0.2)
    ok = ArmObservation(1, ref, False, voltage=5.0, current=1.0, temperature=30.0)
    assert g.check(ok, 1, ref, False) is None
    # Normal noise and deflection must not raise an alarm. Slightly more must.
    assert g.check(replace(ok, tool=(x, y, z - 0.008)), 1, ref, False) is None
    assert g.check(replace(ok, tool=(x, y, z - 0.010)), 1, ref, False) == "sag"
    assert g.check(replace(ok, tool=(x + 0.011, y, z)), 1, ref, False) is None
    assert g.check(replace(ok, tool=(x + 0.013, y, z)), 1, ref, False) == "pose mismatch"
    assert g.check(replace(ok, payload=True), 1, ref, False) == "unexpected payload"
    assert g.check(ok, 1, ref, True) == "payload missing"
    assert g.check(ok, 1.3, ref, False) == "stale arm"
    assert g.check(replace(ok, connected=False), 1, ref, False) == "arm link"


def test_recovery_evidence():
    c = arm()
    ref = c["carry"]
    o = ArmObservation(1, ref, False)
    g = ArmFaultDetector(c, 0.2)
    r = RecoveryController(1, 2)

    def resume(r, cause, toy, o, verify=lambda: True):
        return r.resume(cause, toy, o, 1, g, ref, verify)

    assert resume(r, Cause.MISSED_GRASP, "a", o)
    assert not resume(r, Cause.MISSED_GRASP, "a", o)
    assert resume(r, Cause.MISSED_GRASP, "b", o)
    assert resume(r, Cause.CAMERA, "", o) and resume(r, Cause.CAMERA, "", o)
    assert not resume(r, Cause.CAMERA, "", o)
    assert not resume(RecoveryController(9, 9), Cause.OTHER, "a", o)
    for bad in [
        replace(o, tool=None),
        replace(o, payload=True),
        replace(o, voltage=3),
        replace(o, time=0),
        replace(o, current=3),
        replace(o, temperature=80),
        replace(o, timed_out=True),
    ]:
        assert not resume(RecoveryController(1, 1), Cause.MISSED_GRASP, "a", bad)
    assert not resume(RecoveryController(1, 1), Cause.MISSED_GRASP, "a", o, lambda: False)
    assert g.check(replace(o, stalled=True), 1, ref, False) == "stall"
    assert g.check(replace(o, stalled=True), 1, ref, False) == "repeated stall"
    assert g.check(replace(o, joints=(1.0,)), 1, ref, False, (0.0,)) == "joint mismatch"
