"""Lightweight adapter around Ultralytics ByteTrack for Person detections only."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np


DEFAULT_TRACK_HIGH_THRESH = 0.25
DEFAULT_TRACK_LOW_THRESH = 0.1
DEFAULT_NEW_TRACK_THRESH = 0.25
DEFAULT_TRACK_BUFFER = 60


@dataclass
class TrackingResult:
    active: list[dict]
    lost_track_ids: set[int]
    removed_track_ids: set[int]


class PersonTracker:
    """Track Person boxes with ByteTrack, optionally re-identifying returning workers.

    Without ``identity_manager`` IDs are ByteTrack's local IDs and a worker who
    leaves longer than ``track_buffer`` gets a new ID when coming back. With an
    ``IdentityManager`` (see person_reid.py) new local tracks are matched by
    appearance against workers seen earlier in the run and reuse their ID.
    """

    def __init__(
        self,
        track_high_thresh=DEFAULT_TRACK_HIGH_THRESH,
        track_low_thresh=DEFAULT_TRACK_LOW_THRESH,
        new_track_thresh=DEFAULT_NEW_TRACK_THRESH,
        track_buffer=DEFAULT_TRACK_BUFFER,
        match_thresh=0.8,
        identity_manager=None,
    ):
        try:
            from ultralytics.engine.results import Boxes
            from ultralytics.trackers.byte_tracker import BYTETracker
        except ModuleNotFoundError as exc:
            if exc.name == "lap":
                raise RuntimeError(
                    "ByteTrack requires the 'lap' package. Install edge-pipeline/requirements.txt."
                ) from exc
            raise

        self.track_low_thresh = float(track_low_thresh)
        self.track_buffer = max(1, int(track_buffer))
        args = SimpleNamespace(
            track_high_thresh=float(track_high_thresh),
            track_low_thresh=self.track_low_thresh,
            new_track_thresh=float(new_track_thresh),
            track_buffer=self.track_buffer,
            match_thresh=float(match_thresh),
            # The second ByteTrack association is meant to recover an existing
            # track with low-confidence detections. Fusing the low score into
            # the IoU cost can reject even a nearly identical weak box.
            fuse_score=False,
        )
        self._boxes_type = Boxes
        self._tracker = BYTETracker(args=args)
        self._reported_removed_ids: set[int] = set()
        self.identity_manager = identity_manager

    def update(self, persons, frame) -> TrackingResult:
        """Update ByteTrack once per inference frame and return confirmed tracks."""
        rows = []
        for person in persons:
            x1, y1, x2, y2 = person["box"]
            rows.append(
                [
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2),
                    float(person["conf"]),
                    0.0,
                ]
            )
        data = np.asarray(rows, dtype=np.float32)
        if not len(rows):
            data = np.empty((0, 6), dtype=np.float32)

        boxes = self._boxes_type(data, frame.shape[:2])
        tracks = self._tracker.update(boxes, frame)
        active = []
        for track in tracks:
            x1, y1, x2, y2, track_id, score, _class_id, _source_index = track
            active.append(
                {
                    "box": tuple(map(int, (x1, y1, x2, y2))),
                    "conf": round(float(score), 4),
                    "class_name": "Person",
                    "track_id": int(track_id),
                    "track_status": "CONFIRMED",
                }
            )

        lost_ids = {int(track.track_id) for track in self._tracker.lost_stracks}
        if self.identity_manager is not None:
            # Lifecycle now follows the stable worker ID: a worker out of view
            # is "lost" until the appearance memory forgets them ("removed").
            active, hidden_ids, expired_ids = self.identity_manager.update(
                active, lost_ids, frame
            )
            return TrackingResult(active, hidden_ids, expired_ids)

        all_removed_ids = {
            int(track.track_id) for track in self._tracker.removed_stracks
        }
        removed_ids = all_removed_ids - self._reported_removed_ids
        self._reported_removed_ids.update(removed_ids)
        return TrackingResult(active, lost_ids, removed_ids)

    def reset(self):
        self._tracker.reset()
        self._reported_removed_ids.clear()
        if self.identity_manager is not None:
            self.identity_manager.reset()
