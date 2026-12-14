import numpy as np

from tracking_app.sort import Sort, iou_batch
from tracking_app.visualizer import Visualizer, color_for_id


def det(x, y, w=50, h=100, score=0.9, cls=0):
    return [x, y, x + w, y + h, score, cls]


def test_iou_identical_and_disjoint():
    a = np.array([[0, 0, 10, 10]])
    assert np.isclose(iou_batch(a, a)[0, 0], 1.0)
    assert iou_batch(a, np.array([[20, 20, 30, 30]]))[0, 0] == 0.0


def test_iou_partial_overlap():
    a, b = np.array([[0, 0, 10, 10]]), np.array([[5, 0, 15, 10]])
    assert np.isclose(iou_batch(a, b)[0, 0], 50 / 150)


def test_id_is_stable_for_moving_object():
    tracker, ids = Sort(min_hits=1), set()
    for i in range(30):
        out = tracker.update(np.array([det(10 + 4 * i, 50 + 2 * i)]))
        ids.update(out[:, 4].astype(int))
    assert ids == {1}


def test_two_objects_get_distinct_ids():
    tracker = Sort(min_hits=1)
    out = None
    for i in range(10):
        out = tracker.update(np.array([det(10 + 3 * i, 50), det(400 - 3 * i, 300)]))
    assert sorted(out[:, 4].astype(int)) == [1, 2]


def test_track_survives_short_occlusion():
    tracker = Sort(max_age=5, min_hits=1)
    for i in range(10):
        tracker.update(np.array([det(10 + 4 * i, 50)]))
    for _ in range(3):                      # object disappears for 3 frames
        tracker.update(np.empty((0, 6)))
    out = tracker.update(np.array([det(10 + 4 * 14, 50)]))
    assert out.shape[0] == 1 and int(out[0, 4]) == 1


def test_track_is_deleted_after_max_age():
    tracker = Sort(max_age=3, min_hits=1)
    for i in range(5):
        tracker.update(np.array([det(10, 10)]))
    for _ in range(6):
        tracker.update(None)
    assert len(tracker.trackers) == 0
    out = tracker.update(np.array([det(10, 10)]))
    assert int(out[0, 4]) == 2              # a brand-new ID is issued


def test_class_aware_matching_keeps_classes_separate():
    tracker = Sort(min_hits=1, class_aware=True)
    for _ in range(5):
        tracker.update(np.array([det(100, 100, cls=0)]))
    out = tracker.update(np.array([det(100, 100, cls=2)]))   # same place, different class
    assert int(out[0, 4]) == 2 and int(out[0, 5]) == 2


def test_empty_input_returns_empty_array():
    assert Sort().update(None).shape == (0, 7)


def test_min_hits_delays_confirmation():
    tracker = Sort(min_hits=3)
    results = [tracker.update(np.array([det(100 + i, 100)])).shape[0] for i in range(6)]
    assert results[-1] == 1


def test_visualizer_draws_and_counts():
    viz = Visualizer({0: "person"})
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tracks = np.array([[100, 100, 200, 300, 1, 0, 0.9], [300, 120, 380, 320, 2, 0, 0.8]])
    out = viz.annotate(frame, tracks, fps=25.0)
    assert out.any()
    assert len(viz.unique_ids["person"]) == 2


def test_colors_are_deterministic_and_distinct():
    assert color_for_id(5) == color_for_id(5)
    assert color_for_id(1) != color_for_id(2)


def test_new_track_needs_min_hits_consecutive_detections():
    tracker = Sort(min_hits=3)
    for _ in range(10):                       # get past the warm-up period
        tracker.update(None)
    counts = [tracker.update(np.array([det(100 + i, 100)])).shape[0] for i in range(4)]
    assert counts == [0, 0, 1, 1]
