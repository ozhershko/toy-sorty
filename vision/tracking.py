"""Object identity in the floor plane. Image overlap cannot survive a rotation of the base."""

from math import cos, hypot, sin

import numpy as np

from vision.common import compute_iou

MOTION_ERROR = 0.2  # Standard deviation of a pulse, as a share of its commanded size.
GATE = 13.8  # Chi-square limit for two dimensions, 0.1 percent of true matches lie outside.


def merge(rows: list[tuple], minimum: float, iou: float = 0.65) -> list[tuple]:
    """Keep one row per object when the detector returns several class hypotheses for it.

    A competing class lowers the confidence, so an ambiguous toy goes to the reject zone and never
    into a class zone. YOLO suppresses duplicates per class only.
    """
    kept: list[tuple] = []
    for label, confidence, box in sorted(rows, key=lambda row: -row[1]):
        for i, (name, best, other) in enumerate(kept):
            if compute_iou(box, other) > iou:
                if name != label:
                    kept[i] = (name, max(minimum, best - confidence), other)
                break
        else:
            kept.append((label, confidence, box))
    return kept


class GroundTracker:
    """Extended Kalman filter over the base pose, the toys and the tape zones.

    Pulses predict the motion and re-observed objects correct it, so an identity survives turns in
    which nothing is visible. The map exists for identity only. Never use it for navigation.
    """

    def __init__(self, yaw_rad_per_ms: float, m_per_ms: float):
        if min(yaw_rad_per_ms, m_per_ms) <= 0:
            raise ValueError("motion model")
        self.yaw_rate, self.speed = yaw_rad_per_ms, m_per_ms
        self.mean = np.zeros(3)  # x, y, yaw, then x, y of every object.
        self.cov = np.zeros((3, 3))
        self.names: list[str] = []
        self.counter = 0

    def moved(self, op: str, ms: int) -> None:
        c, s = cos(self.mean[2]), sin(self.mean[2])
        if op in ("LEFT", "RIGHT"):
            step = self.yaw_rate * ms * (1 if op == "LEFT" else -1)
            self.mean[2] += step
            self.cov[2, 2] += (MOTION_ERROR * step) ** 2
            # The base also slides a little while it turns.
            self.cov[[0, 1], [0, 1]] += (0.005 * step) ** 2
            return
        step = self.speed * ms * (1 if op == "FWD" else -1)
        self.mean[:2] += np.array([c, s]) * step
        F = np.eye(len(self.mean))
        F[0, 2], F[1, 2] = -s * step, c * step
        self.cov = F @ self.cov @ F.T
        along, across = MOTION_ERROR * step, 0.05 * step
        R = np.array([[c, -s], [s, c]])
        self.cov[:2, :2] += R @ np.diag([along**2, across**2]) @ R.T
        self.cov[2, 2] += (0.1 * step) ** 2

    @staticmethod
    def _noise(xy: np.ndarray) -> np.ndarray:
        return np.eye(2) * (0.006 + 0.01 * hypot(*xy)) ** 2

    def _innovation(self, name: str, xy: np.ndarray) -> tuple:
        """Residual, Jacobian and covariance of one object seen at a base-frame position."""
        j = 3 + 2 * self.names.index(name)
        c, s = cos(self.mean[2]), sin(self.mean[2])
        back = np.array([[c, s], [-s, c]])
        delta = self.mean[j : j + 2] - self.mean[:2]
        H = np.zeros((2, len(self.mean)))
        H[:, :2], H[:, j : j + 2] = -back, back
        H[:, 2] = np.array([[-s, c], [-c, -s]]) @ delta
        return xy - back @ delta, H, H @ self.cov @ H.T + self._noise(xy)

    def _correct(self, name: str, xy: np.ndarray) -> None:
        residual, H, S = self._innovation(name, xy)
        gain = np.linalg.solve(S, H @ self.cov).T
        self.mean = self.mean + gain @ residual
        rest = np.eye(len(self.mean)) - gain @ H
        self.cov = rest @ self.cov @ rest.T + gain @ self._noise(xy) @ gain.T

    def _add(self, name: str, xy: np.ndarray) -> None:
        c, s = cos(self.mean[2]), sin(self.mean[2])
        R = np.array([[c, -s], [s, c]])
        G = np.zeros((2, len(self.mean)))
        G[:, :2] = np.eye(2)
        G[:, 2] = np.array([[-s, -c], [c, -s]]) @ xy
        cross = G @ self.cov
        corner = cross @ G.T + R @ self._noise(xy) @ R.T
        self.cov = np.block([[self.cov, cross.T], [cross, corner]])
        self.mean = np.r_[self.mean, self.mean[:2] + R @ xy]
        self.names.append(name)

    def _remove(self, name: str) -> None:
        j = 3 + 2 * self.names.index(name)
        self.mean = np.delete(self.mean, [j, j + 1])
        self.cov = np.delete(np.delete(self.cov, [j, j + 1], 0), [j, j + 1], 1)
        self.names.remove(name)

    def relocated(self, track: str, base_xy) -> None:
        """Move a track to where the arm released it."""
        if track in self.names:
            self._remove(track)
        self._add(track, np.array(base_xy[:2], float))

    def anchor(self, zones: dict[str, tuple]) -> None:
        """Correct the pose with tape zones. Their colors identify them without any guess."""
        for color, base in zones.items():
            name, xy = f"zone:{color}", np.array(base[:2], float)
            if name in self.names:
                self._correct(name, xy)
            else:
                self._add(name, xy)

    def update(self, points: list) -> list[str]:
        """Return one identity per base-frame position. Take the most certain match first."""
        waiting = {i: np.array(p[:2], float) for i, p in enumerate(points)}
        free = [n for n in self.names if not n.startswith("zone:")]
        result: dict[int, str] = {}
        while waiting and free:
            best = None
            for i, xy in waiting.items():
                for name in free:
                    residual, _, S = self._innovation(name, xy)
                    distance = float(residual @ np.linalg.solve(S, residual))
                    if best is None or distance < best[0]:
                        best = distance, i, name
            distance, i, name = best
            if distance > GATE:
                break
            self._correct(name, waiting.pop(i))
            free.remove(name)
            result[i] = name
        for i, xy in waiting.items():
            self.counter += 1
            result[i] = f"track-{self.counter}"
            self._add(result[i], xy)
        return [result[i] for i in range(len(points))]
