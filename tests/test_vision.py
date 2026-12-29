from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from integration.config import load
from integration.contracts import Fault, Frame, Zone
from integration.simulate import World
from navigation.zones import TapeZones, VirtualZones
from vision.geometry import (
    CalibrationRecord,
    Geometry,
    fit,
    measured,
    rigid,
    tool_reference,
    transform,
)
from vision.lifecycle import confusion, validate
from vision.local import LocalYOLO
from vision.sources import Replay, save_frame


def test_fit_relocation(tmp_path):
    f = World(load()).g.lens
    x = np.array(
        [[0.0, 0.0, 0.5], [0.12, 0, 0.5], [0, 0.12, 0.5], [0.12, 0.12, 0.62], [-0.2, 0, 0.46]]
    )
    T = measured((0.03, 0.09, 0.36), (0.31, -0.6, 1.3))
    y = transform(T, x)
    check = x + 0.03, transform(T, x + 0.03)
    area = [(y.mean(0) - 0.06).tolist(), (y.mean(0) + 0.06).tolist()]
    args = f, "cam1", "m", 1, np.eye(4)
    record = CalibrationRecord.solve(*args, (x, y), check, area)
    assert np.allclose(record.base_cam, T)
    path = tmp_path / "new.json"
    record.save(path)
    restored = CalibrationRecord.load(path)
    assert restored.valid(f, "cam1", "m", 10, 10, 0.002, check)
    assert restored.valid(replace(f, fx=f.fx + 0.001), "cam1", "m", 10, 10, 0.002, check)
    assert not restored.valid(replace(f, fx=f.fx + 1), "cam1", "m", 10, 10, 0.002, check)
    assert not restored.valid(f, "cam2", "m", 10, 10, 0.002, check)
    assert not restored.valid(f, "cam1", "m", 12, 10, 0.002, check)
    assert not restored.valid(f, "cam1", "other", 10, 10, 0.002, check)
    shift = np.array([0.06, 0.02, 0])
    assert not restored.valid(f, "cam1", "m", 10, 10, 0.002, (check[0], check[1] + shift))
    assert np.allclose(transform(fit(x, y + shift), x), y + shift)
    with pytest.raises(FileExistsError):
        record.save(path)
    with pytest.raises(ValueError):
        fit(np.zeros((4, 3)), np.zeros((4, 3)))
    with pytest.raises(ValueError):
        rigid(np.diag([-1, 1, 1, 1]))
    with pytest.raises(ValueError):
        CalibrationRecord.solve(*args, (x, y), (x, y), area)
    with pytest.raises(ValueError, match="cover"):
        CalibrationRecord.solve(*args, (x, y), check, [[-2, -2, 0], [2, 2, 1]])
    path.write_text(path.read_text().replace('"version": 2', '"version": 1'))
    with pytest.raises(ValueError, match="version"):
        CalibrationRecord.load(path)


def test_narrow_point_cloud_is_rejected():
    """Points within 3 cm fit well at their centre and are centimetres off across the workspace."""
    rng = np.random.default_rng(1)
    T = measured((0.1, 0, 0.3), (-2.2, 0, -1.57))
    for _ in range(50):
        x = [0, 0, 0.4] + rng.uniform(-0.015, 0.015, (6, 3))
        with pytest.raises(ValueError, match="spread"):
            fit(x, transform(T, x))


def scene(**changes):
    """World, frame and detection of toy a without sensor noise."""
    c = load()
    c["world"].update(depth_noise_m=0, **changes)
    w = World(c)
    f = w.capture()
    return w, f, w.detect(f)[0]


def test_depth_and_tool():
    w, f, d = scene()
    x, y, r, b = d.box
    u, v = (x + r) // 2, (y + b) // 2
    f.depth[v, u] = 0
    assert np.allclose(w.g.point(f, d.box), (0.34, 0.045, 0.016), atol=0.003)
    assert np.allclose(tool_reference(w.g, f, (u, v)), w.g.point(f, d.box), atol=0.003)
    assert w.g.plane(u, v)[2] == pytest.approx(0)
    f.depth[y:b, x:u] = 0.68
    assert w.g.point(f, d.box) is None
    for z in [0, 0.2, np.nan, np.inf, 1.5]:
        f.depth[:] = z
        assert w.g.point(f, d.box) is None
    for bad in [
        replace(f, aligned=False),
        replace(f, depth=None),
        replace(f, depth_time=-2),
        replace(f, lens=replace(f.lens, profile="moved")),
    ]:
        with pytest.raises(Fault):
            w.g.point(bad, d.box)


def test_rgbd_replay(tmp_path):
    f = World(load()).capture()
    save_frame(f, tmp_path / "01.npz")
    save_frame(
        replace(f, id=2, time=2, depth=None, aligned=False, depth_time=None), tmp_path / "02.npz"
    )
    cam = Replay(tmp_path)
    assert np.array_equal(cam.capture().depth, f.depth)
    assert cam.capture().depth is None
    with pytest.raises(EOFError):
        cam.capture()
    with pytest.raises(FileExistsError):
        save_frame(f, tmp_path / "01.npz")


def test_partial_outline_and_virtual():
    c = load()
    g = Geometry(c["camera"])
    bgr = np.zeros((320, 400, 3), np.uint8)
    f = Frame(1, 0, g.lens, bgr, np.full((320, 400), 0.55), True, 0)
    cv2.rectangle(bgr, (175, 135), (225, 185), (255, 0, 0), 4)
    bgr[130:140, 185:207] = 0
    tape = TapeZones(g, c["zones"], c["tape"])
    zones = tape.detect(f)
    assert len(zones) == 1 and zones[0].color == "blue"
    assert np.allclose(zones[0].center, (0.32, 0, 0.016), atol=0.004)
    raised = replace(f, depth=np.full((320, 400), 0.50))
    assert not tape.detect(raised)
    small = TapeZones(g, c["zones"], {**c["tape"], "half_side": 0.12})
    assert not small.detect(f)
    cv2.rectangle(bgr, (175, 135), (225, 185), (255, 0, 0), -1)
    assert not tape.detect(f)
    v = VirtualZones([Zone("blue", (0.0, 0.0, 0.0), 0.1, 1)])
    with pytest.raises(Fault):
        v.project(np.eye(4), False)
    assert v.project(measured((1.0, 2.0, 3.0), (0, 0, 0)), True)[0].center == (1.0, 2.0, 3.0)


def test_absent_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalYOLO({"path": tmp_path / "absent.pt"}, ["toy"], 0.25)


def test_grouped_validation(tmp_path):
    (tmp_path / "data.yaml").write_text("names: [a, b]")
    for name, vid in [("train", 0), ("valid", 17), ("test", 21)]:
        d = tmp_path / name
        for sub in ["images", "labels"]:
            (d / sub).mkdir(parents=True)
        key = f"vid{vid:02}_frame0001"
        img = d / "images" / (key + ".png")
        cv2.imwrite(str(img), np.zeros((3, 3, 3), np.uint8))
        lab = d / "labels" / (key + ".txt")
        lab.write_text("0 0.5 0.5 0.5 0.5\n1 0 0 1 0 1 1 0 1")
    assert validate(tmp_path) == ["a", "b"]
    img.rename(img.with_name("vid01_frame0021.png"))
    lab.rename(lab.with_name("vid01_frame0021.txt"))
    with pytest.raises(ValueError, match="wrong video"):
        validate(tmp_path)


def test_class_confusion():
    r = confusion(
        ["a", "b"],
        [
            (
                [(0, 1, 1, 4, 4), (1, 5, 5, 8, 8)],
                [("b", 0.95, (1, 1, 4, 4)), ("b", 0.54, (5, 5, 8, 8))],
            )
        ],
        0.85,
    )
    assert r["confusion"] == [[0, 1, 0], [0, 0, 1], [0, 0, 0]]
    assert r["metrics"]["b"]["precision"] == 0


def test_visual_evidence():
    from vision.observe import VisualEvidence

    w, f, d = scene()
    x, y, r, b = d.box
    click = ((x + r) // 2, (y + b) // 2)
    evidence = VisualEvidence(w.g, 0.035, 0.025)
    z = Zone("blue", (0.34, 0.045, 0), 0.07, 1)
    assert evidence.placed(f, [d], d.track, z, True, (0.01, 0.03))
    assert evidence.observe(f, [], d.track, click=click).payload is None
    assert evidence.observe(f, [], d.track, click=click, empty_confirmed=True).payload is False
    f.depth[y:b, x:r] = 0.46
    assert evidence.observe(f, [d], d.track, click=click).payload is True
    assert not evidence.placed(f, [d], d.track, z, True, (0.01, 0.03))


def test_skill_links():
    skills = list(Path(".agents/skills").glob("toy-sorty-*/SKILL.md"))
    assert len(skills) == 6
    for p in skills:
        _, meta, body = p.read_text().split("---", 2)
        data = yaml.safe_load(meta)
        assert data["name"] == p.parent.name and data["description"]
        assert (p.parent / body.split("](")[1].split(")")[0]).is_file()


def test_checked_replay(tmp_path):
    from vision.replay import checked_geometry, preview

    c = load()
    c["world"]["depth_noise_m"] = 0
    w = World(c)
    frame = w.capture()
    save_frame(frame, tmp_path / "01.npz")
    x = np.array([[0.05, 0, 0.4], [0, 0.12, 0.4], [0.10, 0.14, 0.52], [0.18, 0.02, 0.46]])
    y = transform(w.g.T, x)
    survey = dict(
        mount="bracket",
        camera_serial="cam1",
        max_age_seconds=10,
        tolerance_m=0.002,
        check=[x + 0.02, transform(w.g.T, x + 0.02)],
    )
    fit_record = CalibrationRecord.solve(
        frame.lens,
        "cam1",
        "bracket",
        1,
        w.g.A,
        (x, y),
        [x + 0.03, transform(w.g.T, x + 0.03)],
        [y.min(0), y.max(0)],
    )
    g = checked_geometry(c["camera"], fit_record, survey, 2)
    rows = list(preview(Replay(tmp_path), w, g, c))
    assert len(rows) == 1 and rows[0]["preview_only"]
    assert np.allclose(rows[0]["detections"][0]["arm_m"], (0.34, 0.045, 0.016), atol=0.003)
    assert not w.link.armed
    with pytest.raises(Fault):
        checked_geometry(c["camera"], fit_record, survey, 50)
