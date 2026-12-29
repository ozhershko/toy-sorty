"""Fixed-mount calibration. Column vectors and metres throughout."""

import json
from dataclasses import asdict, dataclass, replace
from math import cos, sin
from pathlib import Path

import cv2
import numpy as np

from integration.contracts import Box, Fault, Frame, Grasp, Intrinsics, Point

MIN_SPREAD = 0.03  # Standard deviation of the points along their second axis, metres.
MAX_REACH = 3.0  # Farthest workspace corner, in multiples of that spread.
MIN_HEIGHT = 0.005  # Points lower than this above the floor belong to the floor.


def rigid(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, float)
    if (
        T.shape != (4, 4)
        or not np.isfinite(T).all()
        or not np.allclose(T[3], [0, 0, 0, 1])
        or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(T[:3, :3]), 1)
    ):
        raise ValueError("expected proper rigid transform")
    return T


def measured(xyz: Point, rpy: Point) -> np.ndarray:
    a, b, c = rpy
    rx = [[1, 0, 0], [0, cos(a), -sin(a)], [0, sin(a), cos(a)]]
    ry = [[cos(b), 0, sin(b)], [0, 1, 0], [-sin(b), 0, cos(b)]]
    rz = [[cos(c), -sin(c), 0], [sin(c), cos(c), 0], [0, 0, 1]]
    T = np.eye(4)
    T[:3, :3] = np.array(rz) @ ry @ rx
    T[:3, 3] = xyz
    return rigid(T)


def transform(T: np.ndarray, p) -> np.ndarray:
    return np.asarray(p) @ T[:3, :3].T + T[:3, 3]


def spread(p: np.ndarray) -> float:
    """Second principal standard deviation. Near zero for points on one line."""
    return float(np.linalg.svd(p - p.mean(0), compute_uv=False)[1] / np.sqrt(len(p)))


def covers(points, corners) -> bool:
    """Reject correspondences that would extrapolate a small rotation error over the workspace."""
    p, c = np.asarray(points, float), np.asarray(corners, float)
    if c.shape != (2, 3) or not np.isfinite(c).all() or not np.all(c[0] < c[1]):
        raise ValueError("workspace corners")
    grid = np.array(np.meshgrid(*c.T)).reshape(3, -1).T
    farthest = np.linalg.norm(grid - p.mean(0), axis=1).max()
    return bool(farthest <= MAX_REACH * spread(p))


def pairs(a, b, n: int) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(a, float), np.asarray(b, float)
    if (
        x.shape != y.shape
        or x.ndim != 2
        or x.shape[1] != 3
        or len(x) < n
        or not np.isfinite([x, y]).all()
        or any(spread(p) < MIN_SPREAD for p in (x, y))
    ):
        raise ValueError("insufficient spatial spread")
    return x, y


def fit(a, b) -> np.ndarray:
    x, y = pairs(a, b, 4)
    u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    T = np.eye(4)
    T[:3, :3] = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    T[:3, 3] = y.mean(0) - T[:3, :3] @ x.mean(0)
    return rigid(T)


def errors(T: np.ndarray, a, b) -> np.ndarray:
    x, y = pairs(a, b, 3)
    return np.linalg.norm(transform(rigid(T), x) - y, axis=1)


@dataclass(frozen=True)
class CalibrationRecord:
    version: int
    profile: str
    mount: str
    created: float
    base_cam: list
    arm_base: list
    rms: float
    held_max: float
    lens: dict
    camera_serial: str
    workspace: list

    @classmethod
    def solve(
        cls,
        lens: Intrinsics,
        camera_serial: str,
        mount: str,
        created: float,
        arm_base,
        train,
        held,
        workspace,
    ) -> "CalibrationRecord":
        """Fit base from camera. `workspace` holds the low and high base corners to be used."""
        if not camera_serial:
            raise ValueError("camera serial number")
        T = fit(*train)
        if not covers(train[1], workspace) or not covers(held[1], workspace):
            raise ValueError("points do not cover the workspace")
        if any(
            np.any(np.linalg.norm(np.asarray(train[1]) - p, axis=1) < 1e-6)
            for p in np.asarray(held[1])
        ):
            raise ValueError("held points reused")
        return cls(
            2,
            lens.profile,
            mount,
            created,
            T.tolist(),
            rigid(arm_base).tolist(),
            float(np.sqrt(np.mean(errors(T, *train) ** 2))),
            float(max(errors(T, *held))),
            asdict(lens),
            camera_serial,
            np.asarray(workspace, float).tolist(),
        )

    def save(self, path: Path) -> None:
        with path.open("x", encoding="utf8") as out:
            json.dump(asdict(self), out, allow_nan=False, indent=2)

    @classmethod
    def load(cls, path: Path) -> "CalibrationRecord":
        data = json.loads(path.read_text(encoding="utf8"))
        if data.get("version") != 2:
            raise ValueError("calibration record version, repeat the fit")
        return cls(**data)

    def valid(
        self,
        lens: Intrinsics,
        camera_serial: str,
        mount: str,
        now: float,
        max_age: float,
        tolerance: float,
        check,
    ) -> bool:
        rigid(self.arm_base)
        return (
            self.version == 2
            and bool(lens.profile and mount and camera_serial)
            and (self.profile, self.mount) == (lens.profile, mount)
            and self.camera_serial == camera_serial
            and Intrinsics.parse(self.lens).matches(lens)
            and covers(check[1], self.workspace)
            and 0 <= now - self.created <= max_age
            and 0 <= self.rms <= tolerance
            and 0 <= self.held_max <= tolerance
            and max(errors(np.array(self.base_cam), *check)) <= tolerance
        )


def matrix(lens: Intrinsics) -> np.ndarray:
    return np.array([[lens.fx, 0, lens.cx], [0, lens.fy, lens.cy], [0, 0, 1]], float)


def rays(lens: Intrinsics, uv) -> np.ndarray:
    """Optical directions with unit Z for N pixels."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    inside = (uv >= 0) & (uv < [lens.width, lens.height])
    if not (inside.all() and lens.fx > 0 and lens.fy > 0):
        raise ValueError("invalid pixel or lens")
    if not len(uv):
        return np.zeros((0, 3))
    xy = cv2.undistortPoints(uv[:, None], matrix(lens), np.array(lens.distortion, float))
    return np.c_[xy.reshape(-1, 2), np.ones(len(uv))]


def ray(lens: Intrinsics, u: float, v: float) -> np.ndarray:
    return rays(lens, [[u, v]])[0]


class Geometry:
    def __init__(self, c: dict):
        self.lens = Intrinsics.parse(c)
        self.T = rigid(c["T_base_cam"])
        self.A = rigid(c["T_arm_base"])
        self.low, self.high, self.spread = c["min_z"], c["max_z"], c["spread"]
        self.floor = c.get("floor", 0.0)
        if not (0 < self.low < self.high and self.spread > 0):
            raise ValueError("depth limits")

    def arm_point(self, base: Point) -> Point:
        return tuple(transform(self.A, base).tolist())

    def arm_grasp(self, base: Grasp) -> Grasp:
        """Move position and orientation into the arm frame."""
        yaw = base.yaw
        if yaw is not None:
            x, y, _ = self.A[:3, :3] @ [cos(yaw), sin(yaw), 0]
            yaw = float(np.arctan2(y, x))
        return replace(base, point=self.arm_point(base.point), yaw=yaw)

    def check(self, f: Frame) -> None:
        size = (self.lens.height, self.lens.width)
        if (
            not self.lens.matches(f.lens)
            or f.bgr.shape != (*size, 3)
            or f.depth is None
            or not f.aligned
            or f.depth.shape != size
            or f.depth_time is None
            or not abs(f.time - f.depth_time) <= 0.03
        ):
            raise Fault("missing or unaligned depth")

    def optical(self, f: Frame, box: Box) -> Point | None:
        self.check(f)
        x, y, r, b = box
        if not (0 <= x < r <= f.lens.width and 0 <= y < b <= f.lens.height):
            return None
        dx, dy = (r - x) // 4, (b - y) // 4
        patch = f.depth[y + dy : b - dy, x + dx : r - dx]
        valid = patch[np.isfinite(patch) & (patch >= self.low) & (patch <= self.high)]
        if len(valid) < max(5, patch.size * 0.65):
            return None
        z = float(np.median(valid))
        if np.mean(abs(valid - z) <= self.spread) < 0.8:
            return None
        return tuple((ray(f.lens, (x + r - 1) / 2, (y + b - 1) / 2) * z).tolist())

    def point(self, f: Frame, box: Box) -> Point | None:
        p = self.optical(f, box)
        return tuple(transform(self.T, p).tolist()) if p is not None else None

    def project(self, base) -> np.ndarray | None:
        """Pixels of N base points, or None if one of them is not in front of the camera."""
        optical = transform(np.linalg.inv(self.T), np.asarray(base, float).reshape(-1, 3))
        if np.any(optical[:, 2] <= 1e-3):
            return None
        uv, _ = cv2.projectPoints(
            optical[:, None],
            np.zeros(3),
            np.zeros(3),
            matrix(self.lens),
            np.array(self.lens.distortion, float),
        )
        return uv.reshape(-1, 2)

    def plane_points(self, uv, z: float = 0) -> tuple[np.ndarray, np.ndarray]:
        """Base points of pixel rays on a horizontal plane, with their optical depth.

        Rays that miss the plane become NaN.
        """
        directions = rays(self.lens, uv) @ self.T[:3, :3].T
        down = np.where(np.abs(directions[:, 2]) < 1e-6, np.nan, directions[:, 2])
        depth = (z - self.T[2, 3]) / down
        depth = np.where(depth > 0, depth, np.nan)
        return self.T[:3, 3] + depth[:, None] * directions, depth

    def _surface(self, f: Frame, box: Box, others: list[Box]) -> np.ndarray | None:
        """Base points of the largest raised region in the box, without pixels of other boxes."""
        self.check(f)
        x, y, r, b = box
        if not (0 <= x < r <= f.lens.width and 0 <= y < b <= f.lens.height):
            return None
        patch = f.depth[y:b, x:r]
        keep = np.isfinite(patch) & (patch >= self.low) & (patch <= self.high)
        for ox, oy, o_r, ob in others:
            keep[max(0, oy - y) : max(0, ob - y), max(0, ox - x) : max(0, o_r - x)] = False
        v, u = np.nonzero(keep)
        if len(u) < 9:
            return None
        points = transform(
            self.T, rays(f.lens, np.c_[u + x, v + y]) * np.asarray(patch[v, u], float)[:, None]
        )
        raised = np.zeros(patch.shape, np.uint8)
        high = points[:, 2] > self.floor + MIN_HEIGHT
        raised[v[high], u[high]] = 1
        _, labels, stats, _ = cv2.connectedComponentsWithStats(raised, connectivity=4)
        if len(stats) < 2:
            return None
        part = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        points = points[labels[v, u] == part]
        return points if len(points) >= 9 else None

    def _footprint(self, points: np.ndarray) -> tuple[tuple, float]:
        """Metric rectangle around the points and the size of one pixel on the object."""
        (cx, cy), (w, h), angle = cv2.minAreaRect(points[:, :2].astype(np.float32))
        distance = float(np.median(transform(np.linalg.inv(self.T), points)[:, 2]))
        pixel = distance / min(self.lens.fx, self.lens.fy)
        return ((cx, cy), (w + pixel, h + pixel), angle), pixel

    def footprint_area(self, f: Frame, box: Box, others: list[Box]) -> float | None:
        """Visible top area of one object in square metres."""
        points = self._surface(f, box, others)
        if points is None:
            return None
        top = points[points[:, 2] >= np.percentile(points[:, 2], 80) - 2 * self.spread]
        # Horizontal area seen by one pixel: depth squared over the focal lengths, divided by the
        # downward component of its ray.
        optical = transform(np.linalg.inv(self.T), top)
        down = np.abs((top - self.T[:3, 3])[:, 2]) / optical[:, 2]
        return float((optical[:, 2] ** 2 / (self.lens.fx * self.lens.fy * down)).sum())

    def grasp(self, f: Frame, box: Box) -> Grasp | None:
        """Object centre at half height with footprint and orientation.

        This assumes that the object rests on the floor and has no overhang.
        """
        points = self._surface(f, box, [])
        if points is None:
            return None
        ((cx, cy), (w, h), angle), _ = self._footprint(points)
        top = float(np.percentile(points[:, 2], 80))
        yaw = np.radians(angle if w >= h else angle + 90)
        return Grasp(
            (float(cx), float(cy), (self.floor + top) / 2),
            float(min(w, h)),
            float(max(w, h)),
            float((yaw + np.pi / 2) % np.pi - np.pi / 2),
        )

    def blind_point(self, f: Frame, box: Box, height: float) -> Point | None:
        """Position from RGB and a height measured earlier, only below the minimum depth range.

        Missing depth has other causes too. Accept it only where the sensor cannot measure.
        """
        self.check(f)
        x, y, r, b = box
        if not (0 <= x < r <= f.lens.width and 0 <= y < b <= f.lens.height):
            return None
        points, depth = self.plane_points([[(x + r - 1) / 2, (y + b - 1) / 2]], height)
        if not depth[0] < self.low + 2 * self.spread:
            return None
        return tuple(points[0].tolist())

    def plane(self, u: float, v: float, z: float = 0) -> Point | None:
        """RGB-only ray on a known horizontal plane. Never infer unknown object height."""
        points, depth = self.plane_points([[u, v]], z)
        return tuple(points[0].tolist()) if np.isfinite(depth[0]) else None


def tool_reference(
    g: Geometry, f: Frame, click: tuple[int, int] | None = None, hsv: tuple | None = None
) -> Point | None:
    if click is None:
        if hsv is None:
            return None
        mask = cv2.inRange(cv2.cvtColor(f.bgr, cv2.COLOR_BGR2HSV), *map(np.array, hsv))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) > 16]
        if len(valid) != 1:
            return None
        click = tuple(map(round, cv2.minAreaRect(valid[0])[0]))
    x, y = click
    return g.point(f, (x - 3, y - 3, x + 4, y + 4))
