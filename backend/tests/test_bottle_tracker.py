"""Unit tests for the YOLOv8n + ByteTrack wrapper (no real YOLO model loaded)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from app.config import Settings
from app.services.bottle_tracker import (
    BOTTLE_CLASS_ID,
    BottleTrackerError,
    YoloBottleTracker,
)


def make_settings(**overrides: Any) -> Settings:
    base = {
        "_env_file": None,
        "gemini_mock_mode": True,
        "gemini_api_key": None,
        "yolo_model_path": "yolov8n.pt",
        "yolo_confidence": 0.35,
        "yolo_tracker": "bytetrack.yaml",
    }
    base.update(overrides)
    return Settings(**base)


class FakeArray:
    """Mimics the small part of a torch tensor used by YoloBottleTracker."""

    def __init__(self, data: Any) -> None:
        self._data = data

    def detach(self) -> "FakeArray":
        return self

    def cpu(self) -> "FakeArray":
        return self

    def numpy(self) -> np.ndarray:
        return np.asarray(self._data, dtype=float)


class FakeBoxes:
    def __init__(
        self,
        xyxy: Any,
        conf: Any,
        ids: Any = None,
        cls: Any = None,
    ) -> None:
        self.xyxy = FakeArray(xyxy) if xyxy is not None else None
        self.conf = FakeArray(conf) if conf is not None else None
        self.id = FakeArray(ids) if ids is not None else None
        self.cls = FakeArray(cls) if cls is not None else None

    def __len__(self) -> int:
        if self.xyxy is None:
            return 0
        return len(self.xyxy._data)


class FakeTrackerState:
    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1


class FakeModel:
    def __init__(self, results: list[Any]) -> None:
        self._results = list(results)
        self.calls: list[dict[str, Any]] = []
        self.frames: list[np.ndarray] = []
        self.predictor = SimpleNamespace(trackers=[FakeTrackerState(), FakeTrackerState()])

    def track(self, frame: np.ndarray, **kwargs: Any) -> Any:
        self.frames.append(frame)
        self.calls.append(kwargs)
        result = self._results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def frame_bgr(height: int = 120, width: int = 160) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_only_coco_bottle_class_39_is_requested_with_configured_options():
    model = FakeModel([ [SimpleNamespace(boxes=None)] ])
    tracker = YoloBottleTracker(make_settings(yolo_confidence=0.42, yolo_tracker="bytetrack.yaml"), model=model)
    frame = frame_bgr()
    tracker.track_frame(frame)

    assert BOTTLE_CLASS_ID == 39
    assert len(model.calls) == 1
    call = model.calls[0]
    assert set(call) == {"persist", "classes", "conf", "tracker", "verbose"}
    assert call["persist"] is True
    assert call["classes"] == [39]
    assert call["conf"] == pytest.approx(0.42)
    assert call["tracker"] == "bytetrack.yaml"
    assert call["verbose"] is False
    assert model.frames[0] is frame


def test_converts_tensors_to_sorted_detections_and_filters_non_bottle_classes():
    boxes = FakeBoxes(
        xyxy=[[10, 20, 50, 90], [60, 30, 100, 95], [110, 10, 150, 80]],
        conf=[0.8, 0.6, 0.9],
        ids=[3.0, 1.0, 2.0],
        cls=[39.0, 39.0, 0.0],
    )
    model = FakeModel([[SimpleNamespace(boxes=boxes)]])
    tracker = YoloBottleTracker(make_settings(), model=model)
    detections = tracker.track_frame(frame_bgr())

    assert [d.track_id for d in detections] == [1, 3]
    assert detections[0].bbox == pytest.approx((60.0, 30.0, 100.0, 95.0))
    assert detections[0].confidence == pytest.approx(0.6)
    assert detections[1].bbox == pytest.approx((10.0, 20.0, 50.0, 90.0))
    assert detections[1].confidence == pytest.approx(0.8)
    assert all(isinstance(d.track_id, int) for d in detections)


def test_empty_boxes_missing_boxes_or_missing_ids_return_empty_list():
    empty_boxes = FakeBoxes(xyxy=[], conf=[], ids=[], cls=[])
    no_ids_boxes = FakeBoxes(xyxy=[[1, 2, 3, 4]], conf=[0.9], ids=None, cls=[39.0])
    model = FakeModel(
        [
            [SimpleNamespace(boxes=None)],
            [SimpleNamespace(boxes=empty_boxes)],
            [SimpleNamespace(boxes=no_ids_boxes)],
            [],
        ]
    )
    tracker = YoloBottleTracker(make_settings(), model=model)
    for _ in range(4):
        assert tracker.track_frame(frame_bgr()) == []


def test_confidences_are_clamped_to_zero_one():
    boxes = FakeBoxes(
        xyxy=[[10, 20, 50, 90], [60, 30, 100, 95]],
        conf=[1.2, -0.3],
        ids=[1.0, 2.0],
        cls=[39.0, 39.0],
    )
    model = FakeModel([[SimpleNamespace(boxes=boxes)]])
    detections = YoloBottleTracker(make_settings(), model=model).track_frame(frame_bgr())
    assert [d.confidence for d in detections] == [1.0, 0.0]


def test_mismatched_box_and_id_counts_do_not_crash():
    boxes = FakeBoxes(xyxy=[[10, 20, 50, 90]], conf=[0.8], ids=[1.0, 2.0], cls=[39.0, 39.0])
    model = FakeModel([[SimpleNamespace(boxes=boxes)]])
    detections = YoloBottleTracker(make_settings(), model=model).track_frame(frame_bgr())
    assert [d.track_id for d in detections] == [1]


def test_reset_calls_reset_on_every_bytetrack_tracker():
    model = FakeModel([])
    tracker = YoloBottleTracker(make_settings(), model=model)
    tracker.reset()
    tracker.reset()
    assert [t.resets for t in model.predictor.trackers] == [2, 2]


def test_reset_tolerates_model_without_predictor_or_trackers():
    tracker = YoloBottleTracker(make_settings(), model=SimpleNamespace())
    tracker.reset()  # must not raise
    tracker_no_trackers = YoloBottleTracker(
        make_settings(), model=SimpleNamespace(predictor=SimpleNamespace(trackers=None))
    )
    tracker_no_trackers.reset()  # must not raise


def test_tracking_failure_is_wrapped_in_typed_error():
    model = FakeModel([RuntimeError("boom")])
    tracker = YoloBottleTracker(make_settings(), model=model)
    with pytest.raises(BottleTrackerError) as excinfo:
        tracker.track_frame(frame_bgr())
    assert "YOLO tracking failed" in str(excinfo.value)


@pytest.mark.parametrize(
    "bad_frame",
    [None, np.zeros((0, 0, 3), dtype=np.uint8), np.zeros((10, 10), dtype=np.uint8)],
)
def test_invalid_frame_is_rejected_before_calling_model(bad_frame):
    model = FakeModel([])
    tracker = YoloBottleTracker(make_settings(), model=model)
    with pytest.raises(BottleTrackerError):
        tracker.track_frame(bad_frame)
    assert model.calls == []


def test_missing_weights_file_raises_clear_error(tmp_path):
    missing = tmp_path / "does_not_exist.pt"
    tracker = YoloBottleTracker(make_settings(yolo_model_path=str(missing)))
    with pytest.raises(BottleTrackerError) as excinfo:
        _ = tracker.model
    assert "YOLO weights not found" in str(excinfo.value)
    assert "does_not_exist.pt" in str(excinfo.value)


def test_injected_model_does_not_require_weights_file(tmp_path):
    model = FakeModel([])
    settings = make_settings(yolo_model_path=str(tmp_path / "missing.pt"))
    tracker = YoloBottleTracker(settings, model=model)
    assert tracker.model is model
    assert model.calls == []


def test_default_weights_path_resolves_inside_backend(tmp_path):
    settings = make_settings()
    assert settings.yolo_model_file.name == "yolov8n.pt"
    assert settings.yolo_model_file.parent.name == "backend"
