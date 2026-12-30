"""SI serial-chain statics with a replaceable IK front end. The included IK is synthetic."""

from collections.abc import Callable
from dataclasses import replace
from math import acos, atan2, ceil, cos, hypot, sin, sqrt

import numpy as np

from integration.contracts import Grasp, GripEvent, PathPlan, Point


def rotation(axis: np.ndarray, q: float) -> np.ndarray:
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + sin(q) * skew + (1 - cos(q)) * (skew @ skew)


def moments(c: dict, q: np.ndarray, payload: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Return joint gravity torques, link endpoints including TCP, and overturning moment."""
    R = np.eye(3)
    tip = np.zeros(3)
    axes, origins, centers, ends = [], [], [], []
    for axis, link, com, angle in zip(c["axes"], c["links"], c["com"], q, strict=True):
        origins.append(tip)
        axes.append(R @ axis)
        R = R @ rotation(axis, angle)
        centers.append(tip + R @ com)
        tip = tip + R @ link
        ends.append(tip)
    tcp = tip + R @ c["tool"]
    loads = np.array([*c["mass"], payload]) * 9.81
    # Summed downstream first moments about each pivot, projected onto its actual axis.
    first = np.array([*centers, tcp]) * loads[:, None]
    total = first[::-1].cumsum(axis=0)[::-1]
    rel = total[:-1] - np.array(origins) * loads[::-1].cumsum()[::-1][:-1, None]
    torque = rel[:, 0] * np.array(axes)[:, 1] - rel[:, 1] * np.array(axes)[:, 0]
    return torque, np.array([*ends, tcp]), float(np.linalg.norm(total[0, :2]))


def yaw_inertia(c: dict, q: np.ndarray, payload: float) -> float:
    """Point-mass inertia about the vertical base axis. Gravity never loads that joint."""
    # Take each mass at the outer end of its link, which overestimates the inertia.
    ends = moments(c, q, payload)[1]
    return float(np.array([*c["mass"], payload]) @ (ends[:, :2] ** 2).sum(axis=1))


def forearm(c: dict, q: np.ndarray) -> np.ndarray:
    """Rotation of the last link. Its X axis points along the tool."""
    R = np.eye(3)
    for axis, angle in zip(c["axes"], q, strict=True):
        R = R @ rotation(np.array(axis, float), angle)
    return R


def wrist_for(c: dict, q: np.ndarray, grasp: Grasp) -> tuple[float, float]:
    """Return the wrist roll and the jaw opening that the object needs in that pose.

    The jaws move along the tool Y axis at zero roll. An unknown object yaw needs room for the
    footprint diagonal.
    """
    R = forearm(c, q)
    low, high = c["wrist"]
    best = None
    for roll in np.linspace(low, high, 91):
        jaw = R @ np.array([0, cos(roll), sin(roll)])
        level = hypot(jaw[0], jaw[1])
        if level < 0.9:  # Closing up or down would press a finger into the floor.
            continue
        if grasp.yaw is None:
            span = hypot(grasp.width, grasp.length)
        else:
            off = atan2(jaw[1], jaw[0]) - grasp.yaw
            span = grasp.length * abs(cos(off)) + grasp.width * abs(sin(off))
        key = span / level, abs(roll)
        if best is None or key < best[0]:
            best = key, float(roll)
    if best is None:
        raise ValueError("no level jaw orientation")
    return best[1], best[0][0]


def synthetic_ik(c: dict, p: Point, branch: int) -> np.ndarray:
    """Two solutions for the simulation's yaw and two pitch joints only."""
    a = c["links"][1][0]
    b = c["links"][2][0] + c["tool"][0]
    x, y, z = p
    z -= c["links"][0][2]
    r = hypot(x, y)
    elbow = branch * acos((r * r + z * z - a * a - b * b) / (2 * a * b))
    return np.array([atan2(y, x), atan2(z, r) - atan2(b * sin(elbow), a + b * cos(elbow)), elbow])


class LoadAwareMotionPlanner:
    def __init__(self, c: dict, ik: Callable = synthetic_ik):
        self.c, self.ik = c, ik
        for key in (
            "axes",
            "links",
            "com",
            "mass",
            "torque",
            "bounds",
            "payload",
            "uncertainty",
            "tool",
            "max_moment",
            "speed",
            "acceleration",
            "margin",
            "clearance",
            "max_step",
            "workspace",
            "carry",
            "min_link_z",
            "wrist",
            "jaw",
            "grip_s",
        ):
            if c.get(key) is None or not np.isfinite(np.array(c[key], float)).all():
                raise ValueError(f"unknown {key}")
        if (
            min(
                *c["mass"],
                *c["torque"],
                c["speed"],
                c["acceleration"],
                c["max_moment"],
                c["max_step"],
                c["clearance"],
            )
            <= 0
            or c["margin"] <= 1
            or c["uncertainty"] < 0
            or c["grip_s"] <= 0
            or not c["wrist"][0] <= c["wrist"][1]
            or not 0 <= c["jaw"][0] < c["jaw"][1]
            or not 0 < c["payload"][0] <= c["payload"][1]
            or not np.allclose(np.linalg.norm(c["axes"], axis=1), 1)
        ):
            raise ValueError("unverified load model")

    def score(
        self, waypoints: list[np.ndarray], contact: int, place: bool, hold_s: float = 0
    ) -> PathPlan:
        c = self.c
        if not 0 <= hold_s < np.inf:
            raise ValueError("hold")
        load = c["payload"][1] + c["uncertainty"]
        limit = np.array(c["torque"])
        low, high = np.array(c["bounds"]).T
        lo, hi = np.array(c["workspace"])
        peak = np.zeros_like(limit, dtype=float)
        samples = []
        times = []
        # Open before a pick and close at contact. Open at contact to release.
        dwells = {contact: False} if place else {0: False, contact: True}
        events = []
        seconds = exposure = reach = 0.0
        index = -1
        # Cubic smoothstep starts and ends at rest. Bound its analytic speed and acceleration.
        for i, (a, b) in enumerate(zip(waypoints, waypoints[1:])):
            if i in dwells:
                # The claw needs time. Hold the arm at this waypoint until it has moved.
                if not samples:
                    samples.append(a)
                    times.append(0.0)
                events.append(GripEvent(len(samples) - 1, dwells[i], c["grip_s"]))
                seconds += c["grip_s"]
                exposure += float(max(peak)) ** 2 * c["grip_s"]
            span = float(np.max(abs(b - a)))
            duration = max(0.04, 1.5 * span / c["speed"], sqrt(6 * span / c["acceleration"]))
            count = max(2, ceil(1.5 * span / c["max_step"]))
            loaded = (i < contact) if place else (i >= contact)
            dynamic = c["margin"] * (
                1 + 0.04 * 1.5 * span / duration + 0.01 * 6 * span / duration**2
            )
            for u in np.linspace(0, 1, count + 1):
                q = a + (b - a) * u * u * (3 - 2 * u)
                if not np.all((q >= low) & (q <= high)):
                    raise ValueError("joint limit")
                torque, points, moment = moments(c, q, load if loaded else 0.0)
                tcp = points[-1]
                if np.any(points[:, 2] < c["min_link_z"]) or not np.all((tcp >= lo) & (tcp <= hi)):
                    raise ValueError("workspace or floor")
                demand = abs(torque) * dynamic
                # Smoothstep peaks at 6 * span / duration**2.
                turning = 6 * abs(b[0] - a[0]) / duration**2
                demand[0] += c["margin"] * turning * yaw_inertia(c, q, load if loaded else 0.0)
                ratio = demand / limit
                if moment * dynamic > c["max_moment"] or np.any(ratio >= 1):
                    raise ValueError("load or tipping")
                peak = np.maximum(peak, ratio)
                reach = max(reach, hypot(*tcp[:2]))
                exposure += float(max(ratio)) ** 2 * duration / (count + 1)
                samples.append(q)
                times.append(seconds + duration * u)
            seconds += duration
            if i + 1 == contact:
                index = len(samples) - 1
        if index < 0:
            raise ValueError("no contact")
        score = (
            float(max(peak))
            + 0.03 * exposure
            + 0.1 * reach
            + 0.01 * seconds
            + hold_s * float(max(peak)) ** 2 * 0.02
        )
        return PathPlan(
            np.array(samples),
            np.array(times),
            seconds,
            tuple(map(float, peak)),
            score,
            index,
            tuple(tcp.tolist()),
            tuple(events),
        )

    def plan(
        self, target: Point, place: bool = False, hold_s: float = 0, grasp: Grasp | None = None
    ) -> PathPlan:
        c = self.c
        if grasp is not None and grasp.width < c["jaw"][0]:
            raise ValueError("object too narrow for the jaws")
        candidates = []
        reason = "no safe reachable path"
        for branch in (-1, 1):
            for factor in (1.0, 1.4):
                above = (target[0], target[1], target[2] + factor * c["clearance"])
                # Put a clearance waypoint directly above contact before retraction.
                path = [c["carry"], above, target, above, c["carry"]]
                try:
                    qs = [self.ik(c, p, branch) for p in path]
                    for p, q in zip(path, qs):
                        if not np.allclose(moments(c, q, 0)[1][-1], p, atol=1e-5):
                            raise ValueError("IK residual")
                    wrist = 0.0
                    if grasp is not None:
                        wrist, span = wrist_for(c, qs[2], grasp)
                        if span > c["jaw"][1]:
                            reason = "object wider than the jaws"
                            continue
                    candidates.append(replace(self.score(qs, 2, place, hold_s), wrist=wrist))
                except ValueError:
                    continue
        if not candidates:
            raise ValueError(reason)
        return min(candidates, key=lambda plan: plan.score)
