"""Convert a checked plan into bounded TS2 servo frames. Locked until the joint map is measured."""

from collections.abc import Callable, Iterator
from math import degrees

import numpy as np

from integration.contracts import Fault, PathPlan, RobotTransport

FRAME_MS = 80
MAX_RATE = 2  # Tenths of a degree per millisecond, the same limit as in controller.h.


class ServoMap:
    """Per servo: sign, offset, low and high in degrees. Order: base, shoulder, elbow, wrist, claw.

    The claw uses `open` and `closed` angles instead of a joint angle.
    """

    def __init__(self, c: dict):
        joints = c.get("joints")
        claw = c.get("claw")
        if joints is None or claw is None or len(joints) != 4:
            raise ValueError("servo map is not measured")
        values = [j.get(k) for j in joints for k in ("sign", "offset", "low", "high")]
        values += [claw.get(k) for k in ("open", "closed", "low", "high")]
        if any(v is None or not np.isfinite(v) for v in values):
            raise ValueError("servo map is not measured")
        if any(abs(j["sign"]) != 1 for j in joints) or any(
            not 0 <= limit["low"] < limit["high"] <= 180 for limit in (*joints, claw)
        ):
            raise ValueError("servo limits")
        self.joints, self.claw = joints, claw

    def angles(self, q: np.ndarray, wrist: float, opening: float) -> tuple[int, ...]:
        """Tenths of a degree. `opening` is 1 for open and 0 for closed."""
        claw = self.claw
        wanted = [
            (j["sign"] * degrees(a) + j["offset"], j)
            for a, j in zip((*q, wrist), self.joints, strict=True)
        ]
        wanted.append((claw["closed"] + opening * (claw["open"] - claw["closed"]), claw))
        for value, limit in wanted:
            if not limit["low"] <= value <= limit["high"]:
                raise ValueError("servo limit")
        return tuple(round(value * 10) for value, _ in wanted)


def frames(plan: PathPlan, servos: ServoMap, place: bool) -> Iterator[tuple[float, tuple, int]]:
    """Yield plan time, servo angles and duration. The arm rests while the claw moves."""
    opening = 0.0  # Both paths start closed: empty before a pick, holding before a place.
    time = 0.0
    dwells = [(float(plan.times[e.index]), e) for e in plan.events]
    last = None
    while time < plan.seconds - 1e-9:
        time = min(plan.seconds, time + FRAME_MS / 1000)
        q = np.array([np.interp(time, plan.times, joint) for joint in plan.samples.T])
        for start, event in dwells:
            share = float(np.clip((time - start) / event.dwell, 0, 1))
            if time > start:
                opening = 1 - share if event.close else share
        angles = servos.angles(q, plan.wrist, opening)
        if last and max(abs(a - b) for a, b in zip(angles, last)) > FRAME_MS * MAX_RATE:
            raise ValueError("servo rate")
        last = angles
        yield time, angles, FRAME_MS


class ArmDriver:
    """Stream frames and require an independent check after each one."""

    def __init__(self, link: RobotTransport, servos: ServoMap):
        self.link, self.servos = link, servos

    def execute(self, plan: PathPlan, place: bool, check: Callable[[float], None]) -> None:
        # Convert the whole path first, so that a limit violation moves nothing.
        path = list(frames(plan, self.servos, place))
        for time, angles, ms in path:
            for i, angle in enumerate(angles):
                self._send(f"S{i}", angle)
            self._send("MOVE", ms)
            check(time)

    def _send(self, op: str, value: int) -> None:
        if self.link.command(op, value) != "DONE":
            raise Fault("arm frame incomplete")
