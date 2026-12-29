import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from integration.config import load
from integration.contracts import Fault, Zone
from integration.simulate import World
from vision.local import LocalYOLO
from vision.perception import Perception
from vision.tracking import GroundTracker


def test_visible_fraction():
    c = load()
    c["world"]["depth_noise_m"] = 0
    w = World(c)
    f = w.capture()
    seen = {w.identity[d.track]: d for d in w.detect(f)}
    assert seen["a"].visible == pytest.approx(1, abs=0.15)
    assert seen["c"].visible == pytest.approx(0.4, abs=0.12)
    x, y, r, b = seen["a"].box
    assert w.perception.visible(f, (0, y, r, b), "block", []) is None
    unknown = Perception(
        lambda f: w.rows, w.g, GroundTracker(0.005, 0.0004), {"kapla": 0.001}, 0.25
    )
    for d in unknown.detect(f):
        assert (d.visible is not None) == (d.label == "kapla")
    f.depth[:] = 0
    assert all(d.visible is None for d in w.perception.detect(f))
    # Two outlines of one color are no landmark.
    w.perception.anchor([Zone("blue", (0.3, 0, 0), 0.06, 1), Zone("blue", (0.5, 0, 0), 0.06, 1)])
    assert "zone:blue" not in w.perception.tracker.names


@pytest.mark.parametrize(
    "resize,shape", [("stretch", (640, 640, 3)), ("letterbox", (720, 1280, 3))]
)
def test_model_sees_training_geometry(monkeypatch, tmp_path, resize, shape):
    """The model was trained on stretched squares. Boxes come back in frame pixels."""
    given = []

    def tensor(values):
        return NS(cpu=lambda: NS(tolist=lambda: values))

    class Fake:
        def __init__(self, path, task):
            pass

        def predict(self, source, **kwargs):
            given.append(source.shape)
            boxes = NS(
                cls=tensor([0.0]), conf=tensor([0.9]), xyxy=tensor([[64.0, 64.0, 128.0, 320.0]])
            )
            return [NS(names={0: "toy"}, boxes=boxes)]

    monkeypatch.setitem(sys.modules, "ultralytics", NS(YOLO=Fake))
    path = tmp_path / "m.pt"
    path.write_bytes(b"")
    model = dict(path=path, format="pt", size=640, backend="cpu", resize=resize)
    rows = LocalYOLO(model, ["toy"], 0.25).predict(np.zeros((720, 1280, 3), np.uint8))
    assert given == [shape]
    scaled = (128, 72, 256, 360) if resize == "stretch" else (64, 64, 128, 320)
    assert rows == [("toy", 0.9, scaled)]
    with pytest.raises(Fault, match="class order"):
        LocalYOLO(model, ["other"], 0.25).predict(np.zeros((720, 1280, 3), np.uint8))
    with pytest.raises(ValueError, match="resize"):
        LocalYOLO({**model, "resize": "crop"}, ["toy"], 0.25)
