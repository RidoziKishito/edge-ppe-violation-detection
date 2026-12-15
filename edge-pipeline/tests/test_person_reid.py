import importlib.util
import os
import sys
import unittest

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from person_reid import HistogramEmbedder, IdentityManager
from person_tracker import PersonTracker


def _frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def _paint(frame, box, bgr):
    x1, y1, x2, y2 = box
    frame[y1:y2, x1:x2] = bgr
    return frame


def _person(box):
    return {"box": box, "conf": 0.9, "class_name": "Person"}


@unittest.skipUnless(importlib.util.find_spec("lap"), "ByteTrack dependency is not installed")
class TestPersonReID(unittest.TestCase):
    def setUp(self):
        self.tracker = PersonTracker(
            track_buffer=2,
            identity_manager=IdentityManager(HistogramEmbedder(), memory_updates=50),
        )

    def _step(self, painted):
        frame = _frame()
        persons = []
        for box, colour in painted:
            _paint(frame, box, colour)
            persons.append(_person(box))
        return self.tracker.update(persons, frame)

    def test_returning_worker_keeps_id_after_bytetrack_removed_track(self):
        red, blue = (0, 0, 200), (200, 0, 0)
        left, right = (60, 100, 160, 380), (450, 100, 550, 380)

        for _ in range(3):
            first = self._step([(left, red)])
        worker_id = first.active[0]["track_id"]

        for _ in range(6):  # far longer than track_buffer=2
            gone = self._step([])
        self.assertEqual(gone.active, [])
        self.assertIn(worker_id, gone.lost_track_ids)
        self.assertEqual(gone.removed_track_ids, set())

        self._step([(right, red)])  # ByteTrack confirms a new track on its 2nd hit
        back = self._step([(right, red)])
        self.assertEqual(len(back.active), 1)
        self.assertEqual(back.active[0]["track_id"], worker_id)

        self._step([(right, red), (left, blue)])
        stranger = self._step([(right, red), (left, blue)])
        ids = {track["track_id"] for track in stranger.active}
        self.assertIn(worker_id, ids)
        self.assertEqual(len(ids), 2)

    def test_worker_is_forgotten_after_memory_window(self):
        tracker = PersonTracker(
            track_buffer=1,
            identity_manager=IdentityManager(HistogramEmbedder(), memory_updates=3),
        )
        frame = _paint(_frame(), (60, 100, 160, 380), (0, 0, 200))
        worker_id = tracker.update([_person((60, 100, 160, 380))], frame).active[0]["track_id"]
        removed = set()
        for _ in range(6):
            removed |= tracker.update([], _frame()).removed_track_ids
        self.assertEqual(removed, {worker_id})



class _FixedEmbedder:
    """Returns a preset vector per box so similarity is controlled exactly."""

    name = "fixed"
    default_threshold = 0.75

    def __init__(self):
        self.vectors = {}

    def __call__(self, frame, boxes):
        return [self.vectors[tuple(box)] for box in boxes]


def _unit(angle):
    return np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)


class TestSpatioTemporalPrior(unittest.TestCase):
    """Drive IdentityManager directly with hand-made local tracks."""

    def setUp(self):
        self.embedder = _FixedEmbedder()
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def _manager(self, spatial):
        return IdentityManager(
            self.embedder, spatial_prior=spatial, updates_per_second=10, memory_updates=1000
        )

    def _seen_then_hidden(self, manager, box, hidden_updates):
        self.embedder.vectors[box] = _unit(0.0)
        first = manager.update([{"box": box, "track_id": 1}], set(), self.frame)[0]
        for _ in range(hidden_updates):
            manager.update([], set(), self.frame)
        return first[0]["track_id"]

    def _appear(self, manager, box, similarity):
        self.embedder.vectors[box] = _unit(np.arccos(similarity))
        return manager.update([{"box": box, "track_id": 2}], set(), self.frame)[0][0]["track_id"]

    def test_reappearing_nearby_accepts_weaker_appearance(self):
        # cos 0.70 < base 0.75, but the track re-appears where the worker vanished.
        for spatial, same in ((False, False), (True, True)):
            manager = self._manager(spatial)
            worker = self._seen_then_hidden(manager, (200, 100, 260, 300), hidden_updates=20)
            new_id = self._appear(manager, (210, 100, 270, 300), 0.70)
            self.assertEqual(new_id == worker, same)

    def test_appearing_too_far_too_soon_is_rejected(self):
        # Hidden 0.2 s, re-appears ~2 body heights away: faster than walking.
        for spatial, same in ((False, True), (True, False)):
            manager = self._manager(spatial)
            worker = self._seen_then_hidden(manager, (60, 200, 110, 400), hidden_updates=1)
            new_id = self._appear(manager, (480, 200, 530, 400), 0.95)
            self.assertEqual(new_id == worker, same)

    def test_far_recent_appearance_needs_stronger_appearance(self):
        # Hidden 5 s, re-appears 5 body heights away (beyond 1.5 + 0.5/s * 5 s):
        # cos 0.78 passes 0.75 but not the tightened 0.80.
        for spatial, same in ((False, True), (True, False)):
            manager = self._manager(spatial)
            worker = self._seen_then_hidden(manager, (60, 200, 90, 300), hidden_updates=50)
            new_id = self._appear(manager, (560, 200, 590, 300), 0.78)
            self.assertEqual(new_id == worker, same)


if __name__ == "__main__":
    unittest.main()
