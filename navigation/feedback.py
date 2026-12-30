from math import atan2, hypot, isfinite

from integration.contracts import Detection, Fault, Point

GAIN = 0.8  # Undershoot, so an underestimated drive rate does not cause oscillation.
DEADBAND = 0.75  # Share of the shortest rotation step that is not worth correcting.


def destination(d: Detection, c: dict) -> str | None:
    p = c["policy"]
    if not 0 <= d.confidence <= 1 or d.confidence < p["minimum"]:
        return None
    if d.confidence >= p["sort"] and d.label in c["classes"]:
        return c["classes"][d.label]
    return c.get("unsorted")


class Feedback:
    """One pulse per observation. The caller must confirm clearance for its swept volume."""

    def __init__(self, settings: dict):
        self.n = settings

    def _ms(self, error: float, rate: float) -> int:
        n = self.n
        return int(min(n["pulse_ms"], max(n["fine_ms"], round(GAIN * error / rate))))

    def pulse(self, target: Point) -> tuple[str, int] | None:
        x, y, z = target
        if not all(map(isfinite, target)) or x <= 0:
            raise Fault("target behind or invalid")
        n = self.n
        angle, reach = atan2(y, x), hypot(x, y)
        # A fixed lateral limit is finer than the shortest rotation at long range. Use the larger
        # one there and tighten it as the base approaches.
        step = DEADBAND * n["yaw_rad_per_ms"] * n["fine_ms"]
        if abs(y) > n["lateral"] and abs(angle) > step:
            return "LEFT" if y > 0 else "RIGHT", self._ms(abs(angle), n["yaw_rad_per_ms"])
        middle = (n["near"] + n["far"]) / 2
        if reach > n["far"]:
            return "FWD", self._ms(reach - middle, n["m_per_ms"])
        if reach < n["near"]:
            return "BACK", self._ms(middle - reach, n["m_per_ms"])
        return None
