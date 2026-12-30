"""Evidence that one scan looked in every direction."""

from math import pi


class SectorCoverage:
    """Union of the headings seen since the scan began. Headings must be measured, not commanded."""

    def __init__(self, view_angle: float):
        if not 0 < view_angle < 2 * pi:
            raise ValueError("view angle")
        self.view = view_angle
        self.headings: list[float] = []

    def begin(self) -> None:
        self.headings.clear()

    def add(self, heading: float) -> None:
        self.headings.append(heading % (2 * pi))

    def complete(self) -> bool:
        if not self.headings:
            return False
        angles = sorted(self.headings)
        gaps = [b - a for a, b in zip(angles, angles[1:] + [angles[0] + 2 * pi])]
        return max(gaps) <= self.view
