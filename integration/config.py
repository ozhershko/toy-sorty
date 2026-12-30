from pathlib import Path

import yaml

from integration.contracts import Fault
from navigation.feedback import DEADBAND
from vision.common import PROJECT_ROOT, SORT_THRESHOLD, UNSORTED_MIN_THRESHOLD

WATCHDOG_MS = 300  # Fixed in firmware/toy_sorty/controller.h.
BAUD = 115200


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check(c: dict) -> None:
    """Reject missing, unordered or mutually inconsistent settings before anything moves."""
    p, n, m = c["policy"], c["navigation"], c["limits"]
    tape, serial = c["tape"], c["serial"]
    require(
        0 <= p["minimum"] < p["sort"] <= 1 and 0.6 <= p["visible"] <= 1,
        "confidence or visibility policy",
    )
    colors = list(c["classes"].values())
    if c.get("unsorted") is not None:
        colors.append(c["unsorted"])
    require(
        bool(c["classes"]) and len(set(colors)) == len(colors) and set(colors) <= c["zones"].keys(),
        "Use one distinct configured color per destination",
    )
    require(
        0 < n["near"] < n["far"]
        and n["scan_views"] >= 2
        and n["empty_sweeps"] >= 1
        and all(0 < n[k] <= 120 for k in ("pulse_ms", "fine_ms", "scan_ms"))
        and n["fine_ms"] <= n["pulse_ms"]
        and min(n["yaw_rad_per_ms"], n["m_per_ms"], n["lateral"], n["min_clearance"]) > 0
        and min(n["align_steps"], n["blind_steps"], n["reacquire"]) >= 0
        and 0 <= n["blind_shift"] <= 0.1,
        "unsafe scan or pulse",
    )
    # A step larger than the tolerance would alternate around the target until the step limit.
    require(
        DEADBAND * n["yaw_rad_per_ms"] * n["fine_ms"] * n["far"] <= n["lateral"]
        and n["m_per_ms"] * n["fine_ms"] < n["far"] - n["near"],
        "shortest pulse exceeds the alignment tolerance",
    )
    require(
        0 < m["arm_age"] <= m["age"] < m["step_s"] <= m["state_s"] < m["mission_s"]
        and m["settle_s"] >= 0
        and 0 < m["hold_s"] < m["mission_s"]
        and m["steps"] > 0
        and min(m["retries_per_toy"], m["camera_retries"], m["camera_recoveries"]) >= 0,
        "limits",
    )
    require(
        0 < tape["clearance"] < tape["half_side"]
        and 0 < tape["boundary"] <= 1
        and tape["aspect"] >= 1
        and tape["min_pixels"] > 0
        and tape["release_height"] >= 0
        and tape["floor"] == c["camera"].get("floor", 0),
        "tape",
    )
    # A pulse of 120 ms begins at most half a heartbeat after a ping and must end within the lease.
    require(
        serial["baud"] == BAUD
        and serial["watchdog_ms"] == WATCHDOG_MS
        and 0 < serial["heartbeat_s"] * 1000 <= WATCHDOG_MS / 3
        and 0.12 < serial["timeout_s"]
        and serial["timeout_s"] * 1000 < WATCHDOG_MS,
        "serial timing",
    )
    require(all(v > 0 for v in c["footprints"].values()), "footprints")


def load(path: Path = PROJECT_ROOT / "configs/simulation.yaml") -> dict:
    c = yaml.safe_load(path.read_text(encoding="utf8"))
    if c.get("mode") != "simulation":
        raise Fault("Physical commissioning incomplete. Autonomous hardware is disabled.")
    c["policy"].setdefault("sort", SORT_THRESHOLD)
    c["policy"].setdefault("minimum", UNSORTED_MIN_THRESHOLD)
    check(c)
    return c
