"""All motion coordinates use SI units. Frame and observation times share a monotonic clock."""

from dataclasses import dataclass
from enum import StrEnum, auto
from typing import Protocol

import numpy as np

type Point = tuple[float, float, float]
type Box = tuple[int, int, int, int]


class Cause(StrEnum):
    """Fault classes that recovery may act on. Everything else needs the operator."""

    OTHER = auto()
    CAMERA = auto()
    MISSED_GRASP = auto()


class Fault(RuntimeError):
    """An unsafe or unverifiable state. Stop before considering recovery."""

    def __init__(self, message: str, cause: Cause = Cause.OTHER):
        super().__init__(message)
        self.cause = cause


@dataclass(frozen=True)
class Intrinsics:
    profile: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple[float, ...]

    @classmethod
    def parse(cls, c: dict) -> "Intrinsics":
        values = {k: c[k] for k in cls.__annotations__}
        values["distortion"] = tuple(values["distortion"])
        return cls(**values)

    def matches(self, other: "Intrinsics", tolerance: float = 0.01) -> bool:
        """Accept rounding in a stored file, not a different stream or lens."""
        return (
            (self.profile, self.width, self.height) == (other.profile, other.width, other.height)
            and len(self.distortion) == len(other.distortion)
            and bool(
                np.allclose(
                    [self.fx, self.fy, self.cx, self.cy],
                    [other.fx, other.fy, other.cx, other.cy],
                    rtol=0,
                    atol=tolerance,
                )
                and np.allclose(self.distortion, other.distortion, rtol=0, atol=1e-4)
            )
        )


@dataclass(frozen=True)
class Frame:
    """`time` is the exposure time, not the arrival time."""

    id: int
    time: float
    lens: Intrinsics
    bgr: np.ndarray
    depth: np.ndarray | None = None  # aligned optical Z, metres
    aligned: bool = False
    depth_time: float | None = None


@dataclass(frozen=True)
class Detection:
    track: str
    label: str
    confidence: float
    box: Box
    visible: float | None
    frame_id: int
    time: float
    sorted: bool = False
    world: Point | None = None


@dataclass(frozen=True)
class Zone:
    color: str
    center: Point
    radius: float
    quality: float


@dataclass(frozen=True)
class Grasp:
    """Object centre at grasp height with its footprint. Unknown yaw means any orientation."""

    point: Point
    width: float  # short side, metres
    length: float
    yaw: float | None  # direction of the long side about the vertical axis


@dataclass(frozen=True)
class ArmObservation:
    time: float
    tool: Point | None
    payload: bool | None
    joints: tuple[float, ...] | None = None
    current: float | None = None
    voltage: float | None = None
    temperature: float | None = None
    stalled: bool = False
    connected: bool = True
    timed_out: bool = False


@dataclass(frozen=True)
class GripEvent:
    """Open or close the claw at a sample, then hold the arm still for the dwell."""

    index: int
    close: bool
    dwell: float


@dataclass(frozen=True)
class PathPlan:
    samples: np.ndarray
    times: np.ndarray
    seconds: float
    peak: tuple[float, ...]
    score: float
    contact: int
    tool: Point
    events: tuple[GripEvent, ...] = ()
    wrist: float = 0.0


class Camera(Protocol):
    def capture(self) -> Frame: ...


class Detector(Protocol):
    def detect(self, f: Frame) -> list[Detection]: ...
    def anchor(self, zones: list[Zone]) -> None: ...
    def moved(self, op: str, ms: int) -> None: ...
    def relocated(self, track: str, base: Point) -> None: ...


class Localizer(Protocol):
    def point(self, f: Frame, box: Box) -> Point | None: ...
    def grasp(self, f: Frame, box: Box) -> Grasp | None: ...
    def blind_point(self, f: Frame, box: Box, height: float) -> Point | None: ...


class Calibration(Protocol):
    def verify(self) -> bool: ...
    def arm_point(self, base: Point) -> Point: ...
    def arm_grasp(self, base: Grasp) -> Grasp: ...


class Navigation(Protocol):
    def pulse(self, target: Point) -> tuple[str, int] | None: ...


class ZoneDetector(Protocol):
    def detect(self, f: Frame) -> list[Zone]: ...


class Manipulation(Protocol):
    def plan(self, target: Point, place: bool = False, grasp: Grasp | None = None) -> PathPlan: ...
    def execute(self, plan: PathPlan, track: str, place: bool) -> None: ...
    def observe(self) -> ArmObservation: ...
    def placed(self, track: str, color: str) -> bool | None: ...


class RobotTransport(Protocol):
    def command(self, op: str, value: int = 0) -> str: ...
    def stop(self) -> None: ...
    def keepalive(self, seconds: float) -> None: ...


class Safety(Protocol):
    def clear(self, frame: Frame, direction: str) -> bool: ...
    def begin_scan(self) -> None: ...
    def coverage(self) -> bool: ...
