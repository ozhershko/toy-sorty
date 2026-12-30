"""Conservative RGB-D tool and payload evidence, independent of arm commands."""

from math import dist

from integration.contracts import ArmObservation, Detection, Frame, Point, Zone
from vision.geometry import Geometry, tool_reference


class VisualEvidence:
    def __init__(self, g: Geometry, grip_radius: float, clearance: float):
        self.g, self.radius, self.clearance = g, grip_radius, clearance

    def _target(self, f: Frame, detections: list[Detection], track: str) -> Point | None:
        hits = [d for d in detections if d.track == track]
        if len(hits) != 1:
            return None
        d = hits[0]
        if d.frame_id != f.id or d.time != f.time or d.visible is None or d.visible < 0.6:
            return None
        return self.g.point(f, d.box)

    def observe(
        self,
        f: Frame,
        detections: list[Detection],
        track: str,
        *,
        click=None,
        hsv=None,
        empty_confirmed: bool = False,
    ) -> ArmObservation:
        """Use a calibrated TCP reference. Missing detection alone cannot prove an empty grip."""
        tool = tool_reference(self.g, f, click, hsv)
        target = self._target(f, detections, track)
        payload = None
        if tool is not None:
            if (
                target is not None
                and dist(tool, target) <= self.radius
                and target[2] > self.clearance
            ):
                if not empty_confirmed:
                    payload = True
            elif empty_confirmed:
                payload = False
        return ArmObservation(f.time, None if tool is None else self.g.arm_point(tool), payload)

    def placed(
        self,
        f: Frame,
        detections: list[Detection],
        track: str,
        zone: Zone,
        empty: bool,
        surface_z: tuple[float, float],
    ) -> bool | None:
        p = self._target(f, detections, track)
        if p is None or not empty:
            return None
        return bool(
            surface_z[0] <= p[2] <= surface_z[1]
            and dist(p[:2], zone.center[:2]) + self.clearance < zone.radius
        )
