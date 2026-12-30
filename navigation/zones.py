import cv2
import numpy as np

from integration.contracts import Fault, Frame, Zone
from vision.geometry import Geometry, rigid, transform


class TapeZones:
    """Find square tape outlines. Shape and size are judged on the floor, not in the image.

    A tilted camera shows a square as a trapezoid with a different depth in every row.
    """

    def __init__(self, g: Geometry, colors: dict, settings: dict):
        self.g, self.colors, self.c = g, colors, settings

    def detect(self, f: Frame) -> list[Zone]:
        self.g.check(f)
        hsv = cv2.cvtColor(f.bgr, cv2.COLOR_BGR2HSV)
        zones = []
        for name, (low, high) in self.colors.items():
            mask = cv2.inRange(hsv, np.array(low), np.array(high))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            zones += [z for c in contours if (z := self._zone(name, f, mask, c)) is not None]
        return zones

    def _zone(self, name: str, f: Frame, mask: np.ndarray, contour: np.ndarray) -> Zone | None:
        hull = cv2.convexHull(contour).reshape(-1, 2)
        size = np.array([f.lens.width, f.lens.height])
        if (
            cv2.contourArea(hull) < self.c["min_pixels"]
            or np.any(hull < 1)
            or np.any(hull >= size - 1)
        ):
            return None
        floor, _ = self.g.plane_points(hull, self.c["floor"])
        if not np.isfinite(floor).all():
            return None
        rect = cv2.minAreaRect(floor[:, :2].astype(np.float32))
        middle, (w, h), _ = rect
        radius = min(w, h) / 2
        half = self.c["half_side"]
        if max(w, h) > min(w, h) * self.c["aspect"] or not 0.7 * half <= radius <= 1.3 * half:
            return None
        center = np.array([*middle, self.c["floor"]])
        corners = np.c_[cv2.boxPoints(rect), np.full(4, self.c["floor"])]
        outline = self.g.project(corners)
        inner = self.g.project((corners + center) / 2)
        if outline is None or inner is None:
            return None
        # Require evidence of the perimeter and an open interior even with tape gaps.
        border = np.zeros_like(mask)
        cv2.polylines(border, [outline.round().astype(np.int32)], True, 255, 3)
        grown = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        support = float(np.mean(grown[border > 0] > 0))
        if support < self.c["boundary"]:
            return None
        interior = np.zeros_like(mask)
        cv2.fillConvexPoly(interior, inner.round().astype(np.int32), 255)
        if not interior.any() or np.mean(mask[interior > 0] > 0) > 0.15:
            return None
        if not self._on_floor(f, interior):
            return None
        return Zone(
            name,
            (float(middle[0]), float(middle[1]), self.c["floor"] + self.c["release_height"]),
            radius,
            support,
        )

    def _on_floor(self, f: Frame, interior: np.ndarray) -> bool:
        """Compare every sampled pixel with the floor depth on its own ray.

        A minority may differ, so an object inside does not erase the zone under it. Below the
        minimum range the sensor reports zero. Accept that there, because the floor is surveyed.
        """
        v, u = np.nonzero(interior)
        step = max(1, len(u) // 400)
        v, u = v[::step], u[::step]
        _, expected = self.g.plane_points(np.c_[u, v], self.c["floor"])
        z = f.depth[v, u]
        good = np.abs(z - expected) <= self.g.spread
        too_near = expected < self.g.low + self.g.spread
        good |= too_near & (z == 0)
        return bool(np.mean(good & (expected <= self.g.high)) >= 0.45)


class VirtualZones:
    def __init__(self, zones: list[Zone]):
        self.zones = zones

    def project(self, base_world: np.ndarray, localized: bool) -> list[Zone]:
        if not localized:
            raise Fault("world pose unknown")
        return [
            Zone(z.color, tuple(transform(rigid(base_world), z.center)), z.radius, z.quality)
            for z in self.zones
        ]
