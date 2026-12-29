from collections.abc import Callable

import numpy as np

from integration.contracts import ArmObservation, Cause, Point


PAYLOAD_MISSING = "payload missing"


class ArmFaultDetector:
    """Observations must be independent of setpoints. Report symptoms only."""

    def __init__(self, arm: dict, age: float):
        self.c, self.age = arm, age
        self.stalls = 0

    def check(
        self,
        o: ArmObservation,
        now: float,
        expected: Point,
        loaded: bool,
        joints: tuple[float, ...] | None = None,
    ) -> str | None:
        if not o.connected:
            return "arm link"
        if o.timed_out:
            return "command timeout"
        if not 0 <= now - o.time <= self.age:
            return "stale arm"
        if o.stalled:
            self.stalls += 1
            return "repeated stall" if self.stalls > 1 else "stall"
        for value, key in [
            (o.current, "max_current"),
            (o.temperature, "max_temperature"),
            (o.voltage, "min_voltage"),
        ]:
            if value is not None and (
                not np.isfinite(value)
                or (value < self.c[key] if key == "min_voltage" else value > self.c[key])
            ):
                return key
        if o.tool is None or len(o.tool) != 3 or not np.isfinite(o.tool).all():
            return "unknown pose"
        if expected[2] - o.tool[2] > self.c["sag"]:
            return "sag"
        if np.linalg.norm(np.subtract(expected, o.tool)) > self.c["pose_error"]:
            return "pose mismatch"
        if joints is not None and (
            o.joints is None
            or len(joints) != len(o.joints)
            or not np.all(np.abs(np.subtract(joints, o.joints)) <= self.c["joint_error"])
        ):
            return "joint mismatch"
        if o.payload is None:
            return "unknown payload"
        if o.payload != loaded:
            return PAYLOAD_MISSING if loaded else "unexpected payload"
        return None


class RecoveryController:
    """Separate budgets, so camera dropouts never use up the retries of a toy."""

    def __init__(self, per_toy: int, camera: int):
        self.per_toy, self.camera = per_toy, camera
        self.grasps: dict[str, int] = {}

    def resume(
        self,
        cause: Cause,
        toy: str,
        actual: ArmObservation,
        now: float,
        guard: ArmFaultDetector,
        reference: Point,
        verify: Callable[[], bool],
    ) -> bool:
        # Only re-establish an already observed empty reference. No blind release or homing.
        if cause == Cause.MISSED_GRASP:
            if self.grasps.get(toy, 0) >= self.per_toy:
                return False
            self.grasps[toy] = self.grasps.get(toy, 0) + 1
        elif cause == Cause.CAMERA:
            if self.camera <= 0:
                return False
            self.camera -= 1
        else:
            return False
        return guard.stalls == 0 and guard.check(actual, now, reference, False) is None and verify()
