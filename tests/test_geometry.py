"""Geometry away from the easy case: tilted cameras, real lenses and a rotated arm base."""

from dataclasses import replace
from math import cos, pi, radians, sin

import cv2
import numpy as np
import pytest

from integration.config import load
from integration.contracts import Frame, Grasp
from navigation.coverage import SectorCoverage
from navigation.zones import TapeZones
from vision.geometry import Geometry, measured, ray
from vision.tracking import GroundTracker, merge


def tilted(c: dict, pitch: float, height: float, forward: float = 0.0, **camera) -> dict:
    """Point the camera down from the horizon by `pitch` degrees."""
    a = radians(pitch)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([[0, -1, 0], [-sin(a), 0, -cos(a)], [cos(a), 0, -sin(a)]])
    T[:3, 3] = [forward, 0, height]
    c["camera"].update(T_base_cam=T.tolist(), **camera)
    return c


def floor_frame(g: Geometry, outline=None) -> Frame:
    lens = g.lens
    grid = np.stack(np.meshgrid(np.arange(lens.width), np.arange(lens.height)), -1)
    depth = np.nan_to_num(g.plane_points(grid.reshape(-1, 2), 0)[1])
    bgr = np.full((lens.height, lens.width, 3), 75, np.uint8)
    if outline is not None:
        corners = g.project(np.c_[outline, np.zeros(4)]).round().astype(int)
        cv2.polylines(bgr, [corners], True, (230, 30, 30), 3)
    return Frame(1, 0, lens, bgr, depth.reshape(lens.height, lens.width), True, 0)


@pytest.mark.parametrize("pitch,height", [(90, 0.55), (60, 0.45), (50, 0.4), (40, 0.35), (30, 0.3)])
def test_zone_seen_by_a_tilted_camera(pitch, height):
    c = tilted(load(), pitch, height, max_z=3.0)
    g = Geometry(c["camera"])
    tape = TapeZones(g, c["zones"], c["tape"])
    s = c["tape"]["half_side"]
    for x in (0.25, 0.30):
        square = np.array([[x + s, s], [x + s, -s], [x - s, -s], [x - s, s]])
        f = floor_frame(g, square)
        zones = tape.detect(f)
        assert [z.color for z in zones] == ["blue"]
        assert zones[0].center[:2] == pytest.approx((x, 0), abs=0.006)
        assert zones[0].radius == pytest.approx(s, abs=0.008)
        # The same picture on a surface 5 cm above the floor is not a zone.
        assert not tape.detect(replace(f, depth=f.depth * (height - 0.05) / height))
        assert not tape.detect(replace(f, depth=np.zeros_like(f.depth)))


def test_zone_below_minimum_range():
    c = tilted(load(), 60, 0.45, min_z=0.6)
    g = Geometry(c["camera"])
    s = c["tape"]["half_side"]
    square = np.array([[0.25 + s, s], [0.25 + s, -s], [0.25 - s, -s], [0.25 - s, s]])
    f = floor_frame(g, square)
    tape = TapeZones(g, c["zones"], c["tape"])
    assert len(tape.detect(replace(f, depth=np.zeros_like(f.depth)))) == 1


def test_distorted_lens_round_trip():
    c = load()
    c["camera"]["distortion"] = [0.12, -0.2, 0.001, 0.002, 0.05]
    g = Geometry(c["camera"])
    base = np.array([[0.45, 0.2, 0.0], [0.2, -0.15, 0.0]])
    pixels = g.project(base)
    points, depth = g.plane_points(pixels, 0)
    assert np.allclose(points, base, atol=1e-4) and np.allclose(depth, 0.55)
    plain = Geometry(load()["camera"]).project(base)
    assert np.abs(plain - pixels).max() > 0.5
    assert ray(g.lens, *pixels[0])[2] == 1


def test_arm_frame_is_not_the_base_frame():
    c = load()
    c["camera"]["T_arm_base"] = measured((-0.05, 0.02, -0.03), (0, 0, pi / 2)).tolist()
    g = Geometry(c["camera"])
    assert g.arm_point((0.2, 0.1, 0.0)) == pytest.approx((-0.15, 0.22, -0.03))
    grasp = g.arm_grasp(Grasp((0.2, 0.1, 0.0), 0.02, 0.04, 0.1))
    assert grasp.yaw == pytest.approx(0.1 + pi / 2) and grasp.point == g.arm_point((0.2, 0.1, 0.0))
    assert g.arm_grasp(replace(grasp, yaw=None)).yaw is None


@pytest.mark.parametrize("pitch", [90, 60])
@pytest.mark.parametrize("yaw", [0.0, 0.5, -1.2])
def test_grasp_measures_a_block(pitch, yaw):
    """The grasp point is the middle of the block, not the surface that the camera sees."""
    c = tilted(load(), pitch, 0.45, 0.0 if pitch < 90 else 0.25)
    g = Geometry(c["camera"])
    f = floor_frame(g)
    half = np.array([0.03, 0.012])
    R = np.array([[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]])
    corners = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * half @ R.T + [0.25, 0.03]
    pixels = g.project(np.c_[corners, np.full(4, 0.02)])
    mask = np.zeros(f.depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, pixels.round().astype(int), 1)
    v, u = np.nonzero(mask)
    f.depth[v, u] = g.plane_points(np.c_[u, v], 0.02)[1]
    box = (int(u.min()) - 2, int(v.min()) - 2, int(u.max()) + 3, int(v.max()) + 3)
    grasp = g.grasp(f, box)
    assert grasp.point == pytest.approx((0.25, 0.03, 0.01), abs=0.004)
    assert (grasp.width, grasp.length) == pytest.approx((0.024, 0.06), abs=0.006)
    assert abs((grasp.yaw - yaw + pi / 2) % pi - pi / 2) < 0.1
    # Half of the block hidden behind another box means about half of the area.
    full = g.footprint_area(f, box, [])
    assert full == pytest.approx(0.024 * 0.06, rel=0.25)
    cover = (box[0], box[1], box[2], (box[1] + box[3]) // 2)
    assert g.footprint_area(f, box, [cover]) == pytest.approx(full / 2, rel=0.2)


def test_blind_point_only_below_minimum_range():
    c = load()
    c["camera"].update(min_z=0.6)
    g = Geometry(c["camera"])
    f = floor_frame(g)
    assert g.blind_point(f, (195, 155, 206, 166), 0.016) == pytest.approx(
        (0.32, 0, 0.016), abs=0.003
    )
    assert Geometry(load()["camera"]).blind_point(f, (195, 155, 206, 166), 0.016) is None


def test_merge_class_hypotheses():
    box, near, far = (10, 10, 40, 40), (11, 10, 40, 41), (100, 100, 130, 130)
    assert merge([("a", 0.9, box), ("a", 0.8, near)], 0.25) == [("a", 0.9, box)]
    rows = merge([("b", 0.3, near), ("a", 0.9, box), ("b", 0.7, far)], 0.25)
    assert rows[0] == ("a", pytest.approx(0.6), box) and rows[1] == ("b", 0.7, far)
    # Two equally likely classes are uncertain, but the toy still exists.
    assert merge([("a", 0.5, box), ("b", 0.49, near)], 0.25)[0][1] == 0.25


def turned(points, angle, shift=0.0):
    R = np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]])
    return [tuple(p) for p in (np.array(points) - [shift, 0]) @ R]


def test_tracker_survives_motion():
    toys = [(0.34, 0.045), (0.36, -0.14), (0.5, 0.1)]
    t = GroundTracker(radians(0.3), 0.0004)
    first = t.update(toys)
    assert len(set(first)) == 3
    t.moved("LEFT", 100)
    # The base turned 36 degrees although 30 were commanded. The list order changed too.
    seen = turned(toys, radians(36))
    assert t.update(seen[::-1]) == first[::-1]
    t.moved("RIGHT", 100)
    t.moved("FWD", 100)
    assert t.update(turned(toys, 0, 0.05)) == first
    assert t.update([(0.6, -0.3)])[0] not in first


def test_tracker_uses_zones_and_release_points():
    t = GroundTracker(radians(0.3), 0.0004)
    toy = t.update([(0.3, 0.0)])[0]
    t.anchor({"blue": (0.5, 0.2)})
    for _ in range(3):
        t.moved("LEFT", 100)
    # The true turn is 100 degrees. The zone corrects the pose before the toy is matched.
    t.anchor({"blue": turned([(0.5, 0.2)], radians(100))[0]})
    assert t.update(turned([(0.3, 0.0)], radians(100))) == [toy]
    t.relocated(toy, (0.2, 0.0, 0.016))
    assert t.update([(0.2, 0.0)]) == [toy]


def test_coverage_needs_the_whole_circle():
    s = SectorCoverage(radians(60))
    assert not s.complete()
    for a in range(0, 360, 50):
        s.add(radians(a))
    assert s.complete()
    s.begin()
    for _ in range(40):  # Many views of one direction prove nothing.
        s.add(0.1)
    assert not s.complete()
