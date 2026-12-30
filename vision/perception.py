"""Turn raw detector rows into tracked detections with a measured visible fraction."""

from collections.abc import Callable

from integration.contracts import Box, Detection, Frame, Point, Zone
from vision.geometry import Geometry
from vision.tracking import GroundTracker, merge


class Perception:
    """Detector adapter for the mission. `rows` returns (label, confidence, box) for one frame."""

    def __init__(
        self,
        rows: Callable[[Frame], list[tuple]],
        geometry: Geometry,
        tracker: GroundTracker,
        footprints: dict[str, float],
        minimum: float,
    ):
        if any(not area > 0 for area in footprints.values()):
            raise ValueError("footprint areas")
        self.rows, self.g, self.tracker = rows, geometry, tracker
        self.footprints, self.minimum = footprints, minimum

    def visible(self, f: Frame, box: Box, label: str, others: list[Box]) -> float | None:
        """Compare the measured top footprint with the smallest full footprint of the class.

        A class without a measured footprint, a box cut by the image edge or missing depth stays
        unknown. Pixels shared with another box are not counted, so overlap lowers the result.
        """
        nominal = self.footprints.get(label, self.footprints.get("default"))
        x, y, r, b = box
        if nominal is None or x <= 0 or y <= 0 or r >= f.lens.width or b >= f.lens.height:
            return None
        area = self.g.footprint_area(f, box, others)
        return None if area is None else min(1.0, area / nominal)

    def detect(self, f: Frame) -> list[Detection]:
        located: list[tuple[tuple, Point]] = []
        for row in merge(self.rows(f), self.minimum):
            x, y, r, b = row[2]
            # An object without depth still needs an identity. Its height is not known, so this
            # floor position is used for matching only.
            p = self.g.point(f, row[2]) or self.g.plane((x + r - 1) / 2, (y + b - 1) / 2)
            if p is not None:  # Above the horizon there is no toy on the floor.
                located.append((row, p))
        tracks = self.tracker.update([p for _, p in located])
        boxes = [row[2] for row, _ in located]
        return [
            Detection(
                track,
                label,
                confidence,
                box,
                self.visible(f, box, label, boxes[:i] + boxes[i + 1 :]),
                f.id,
                f.time,
            )
            for i, (track, ((label, confidence, box), _)) in enumerate(zip(tracks, located))
        ]

    def anchor(self, zones: list[Zone]) -> None:
        # Two outlines of one color cannot serve as a landmark.
        colors = [z.color for z in zones]
        self.tracker.anchor({z.color: z.center for z in zones if colors.count(z.color) == 1})

    def moved(self, op: str, ms: int) -> None:
        self.tracker.moved(op, ms)

    def relocated(self, track: str, base: Point) -> None:
        self.tracker.relocated(track, base)
