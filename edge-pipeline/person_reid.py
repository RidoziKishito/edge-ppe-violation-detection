"""Appearance re-identification layer on top of ByteTrack.

ByteTrack links boxes frame-to-frame by motion/IoU only. Once a worker leaves
the frame longer than ``track_buffer`` the local track is removed, and when the
worker walks back in ByteTrack creates a brand-new ID.

This module keeps a short-lived, in-memory appearance gallery for every worker
seen in the current run. When ByteTrack starts a new local track, its crop
embedding is compared against workers that are not currently visible; on a
match the old worker ID is reused instead of creating a new one.

Privacy: embeddings are anonymous feature vectors, kept only in memory for the
current run and dropped after ``memory_updates`` tracker updates. No identity,
face or image crop is stored.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


DEFAULT_REID_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "reid" / "osnet_x0_25_msmt17.onnx"
)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _crop(frame, box):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return frame[y1:y2, x1:x2]


class HistogramEmbedder:
    """Model-free fallback: HSV colour histograms of 3 horizontal body stripes.

    Works without extra weights but is weaker than a learned ReID model,
    especially when every worker wears the same vest colour.
    """

    name = "hsv-histogram"
    default_threshold = 0.80

    def __init__(self, h_bins=16, s_bins=4, stripes=3):
        self.h_bins = int(h_bins)
        self.s_bins = int(s_bins)
        self.stripes = int(stripes)

    def __call__(self, frame, boxes) -> list[np.ndarray | None]:
        features = []
        for box in boxes:
            crop = _crop(frame, box)
            if crop is None:
                features.append(None)
                continue
            crop = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_LINEAR)
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            # Ignore near-black/near-white pixels whose hue is meaningless.
            mask = cv2.inRange(hsv, (0, 30, 30), (180, 255, 245))
            parts = []
            stripe_h = hsv.shape[0] // self.stripes
            for index in range(self.stripes):
                rows = slice(index * stripe_h, (index + 1) * stripe_h)
                hist = cv2.calcHist(
                    [hsv[rows]],
                    [0, 1],
                    mask[rows],
                    [self.h_bins, self.s_bins],
                    [0, 180, 0, 256],
                ).flatten()
                parts.append(_l2_normalize(np.sqrt(hist.astype(np.float32))))
            features.append(_l2_normalize(np.concatenate(parts)))
        return features


class OnnxReIDEmbedder:
    """Person ReID model exported to ONNX (e.g. OSNet x0.25 trained on MSMT17).

    Expected input: NCHW float32 RGB crop, ImageNet normalisation, 256x128.
    The input size is read from the model when it is static.

    Runs on CPU by default: OSNet x0.25 is ~0.2 M params / ~80 MFLOPs per crop,
    and on a laptop GPU the per-call launch/copy overhead (~13 ms) and the
    cuDNN re-tuning for every new batch size (~160 ms) outweigh the compute.
    Keeping it on a couple of CPU threads also leaves the GPU to the detectors.
    """

    name = "onnx"
    # Tuned on CMOT construction videos: 0.60 merged ~70% of newcomers into an
    # existing worker (uniform PPE looks alike); 0.75 keeps re-entry recall.
    default_threshold = 0.75
    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_path, device="cpu", cpu_threads=2):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(cpu_threads))
        options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(
                0, ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})
            )
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=providers
        )
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        shape = model_input.shape
        self.input_h = shape[2] if isinstance(shape[2], int) else 256
        self.input_w = shape[3] if isinstance(shape[3], int) else 128
        self.fixed_batch = shape[0] if isinstance(shape[0], int) else None
        self.name = f"onnx:{Path(model_path).name}"

    def _preprocess(self, crop):
        crop = cv2.resize(crop, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        crop = (crop - self._MEAN) / self._STD
        return crop.transpose(2, 0, 1)

    def __call__(self, frame, boxes) -> list[np.ndarray | None]:
        features: list[np.ndarray | None] = [None] * len(boxes)
        batch, indices = [], []
        for index, box in enumerate(boxes):
            crop = _crop(frame, box)
            if crop is not None:
                batch.append(self._preprocess(crop))
                indices.append(index)
        if not batch:
            return features
        inputs = np.stack(batch).astype(np.float32)
        if self.fixed_batch == 1:
            outputs = np.concatenate(
                [self.session.run(None, {self.input_name: row[None]})[0] for row in inputs]
            )
        else:
            outputs = self.session.run(None, {self.input_name: inputs})[0]
        outputs = _l2_normalize(outputs.reshape(len(batch), -1).astype(np.float32))
        for index, vector in zip(indices, outputs):
            features[index] = vector
        return features


def build_embedder(model_path=None, device="cpu"):
    """Return an ONNX embedder when weights exist, else the histogram fallback."""
    candidate = Path(model_path) if model_path else DEFAULT_REID_MODEL_PATH
    if candidate.is_file():
        return OnnxReIDEmbedder(candidate, device=device)
    if model_path:
        raise FileNotFoundError(f"ReID model not found: {model_path}")
    return HistogramEmbedder()


@dataclass
class _Identity:
    global_id: int
    bank: deque
    last_seen: int
    local_id: int | None = None
    last_box: tuple | None = None
    last_edges: frozenset = frozenset()

    def similarity(self, feature: np.ndarray) -> float:
        if not self.bank:
            return -1.0
        return float(np.max(np.stack(self.bank) @ feature))


@dataclass
class _Pending:
    age: int = 0
    features: list = field(default_factory=list)
    first_box: tuple | None = None
    first_edges: frozenset = frozenset()


def _touched_edges(box, frame_shape, margin=0.05):
    """Frame borders a box touches: where a worker left or entered the view."""
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = box
    edges = set()
    if x1 <= width * margin:
        edges.add("left")
    if x2 >= width * (1 - margin):
        edges.add("right")
    if y1 <= height * margin:
        edges.add("top")
    if y2 >= height * (1 - margin):
        edges.add("bottom")
    return frozenset(edges)


def _iou_matrix(boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    x1 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
    y1 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    x2 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
    y2 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area[:, None] + area[None, :] - inter
    iou = inter / np.maximum(union, 1e-6)
    np.fill_diagonal(iou, 0.0)
    return iou


class IdentityManager:
    """Map ByteTrack local track IDs to stable worker IDs using appearance."""

    def __init__(
        self,
        embedder,
        match_thresh=None,
        memory_updates=1800,
        bank_size=12,
        feature_interval=5,
        max_pending_updates=4,
        min_box_height=48,
        border_margin=0.02,
        max_overlap_iou=0.3,
        max_features_per_update=4,
        spatial_prior=True,
        updates_per_second=25.0,
        max_speed=2.0,
        speed_slack=1.5,
        near_radius=1.5,
        walk_speed=0.5,
        recent_seconds=10.0,
        near_bonus=0.10,
        far_penalty=0.05,
        size_ratio_range=(0.5, 2.0),
    ):
        self.embedder = embedder
        self.match_thresh = float(
            embedder.default_threshold if match_thresh is None else match_thresh
        )
        self.memory_updates = max(1, int(memory_updates))
        self.bank_size = max(1, int(bank_size))
        self.feature_interval = max(1, int(feature_interval))
        self.max_pending_updates = max(0, int(max_pending_updates))
        self.min_box_height = int(min_box_height)
        self.border_margin = float(border_margin)
        self.max_overlap_iou = float(max_overlap_iou)
        # Bounds the ReID cost of one update in crowded scenes: new tracks are
        # embedded first, bank refreshes of known workers fill the remainder.
        self.max_features_per_update = max(1, int(max_features_per_update))
        # Spatio-temporal prior: where/when a worker vanished versus where/when
        # a new track appears. Distances are in body heights so the rules do
        # not depend on resolution or distance to the camera.
        self.spatial_prior = bool(spatial_prior)
        self.updates_per_second = max(1e-6, float(updates_per_second))
        self.max_speed = float(max_speed)          # body heights per second
        self.speed_slack = float(speed_slack)      # body heights, absorbs box jitter
        self.near_radius = float(near_radius)      # body heights
        self.walk_speed = float(walk_speed)        # body heights per second (slow walk)
        self.recent_seconds = float(recent_seconds)
        self.near_bonus = float(near_bonus)
        self.far_penalty = float(far_penalty)
        self.size_ratio_range = tuple(size_ratio_range)
        self.reset()

    def reset(self):
        self._step = 0
        self._next_id = 1
        self._identities: dict[int, _Identity] = {}
        self._local_to_global: dict[int, int] = {}
        self._pending: dict[int, _Pending] = {}
        self._reported_expired: set[int] = set()

    # ------------------------------------------------------------------ helpers
    def _good_crop(self, box, frame_shape, overlap):
        height, width = frame_shape[:2]
        x1, y1, x2, y2 = box
        margin_x, margin_y = width * self.border_margin, height * self.border_margin
        touches_border = (
            x1 <= margin_x or y1 <= margin_y or x2 >= width - margin_x or y2 >= height - margin_y
        )
        return (
            (y2 - y1) >= self.min_box_height
            and not touches_border
            and overlap <= self.max_overlap_iou
        )

    def _new_identity(self, local_id, features):
        identity = _Identity(
            global_id=self._next_id,
            bank=deque(maxlen=self.bank_size),
            last_seen=self._step,
        )
        self._next_id += 1
        self._identities[identity.global_id] = identity
        self._bind(identity, local_id, features)
        return identity

    def _bind(self, identity, local_id, features):
        if identity.local_id is not None and identity.local_id != local_id:
            # The previous local track (possibly still in ByteTrack's lost
            # buffer) no longer represents this worker.
            self._local_to_global.pop(identity.local_id, None)
        identity.local_id = local_id
        identity.last_seen = self._step
        self._local_to_global[local_id] = identity.global_id
        identity.bank.extend(features)

    def _threshold_for(self, identity, pending, allow_bonus=True):
        """Appearance threshold for one (hidden worker, new track) pair.

        Returns None when the pair is physically implausible. Otherwise the
        base threshold is relaxed when the track appears near where (or at the
        frame edge through which) the worker recently vanished, and tightened
        when it appears elsewhere shortly after.
        """
        thresh = self.match_thresh
        if (
            not self.spatial_prior
            or identity.last_box is None
            or pending is None
            or pending.first_box is None
        ):
            return thresh
        gap_seconds = (self._step - identity.last_seen) / self.updates_per_second
        lx1, ly1, lx2, ly2 = identity.last_box
        nx1, ny1, nx2, ny2 = pending.first_box
        last_h, new_h = max(ly2 - ly1, 1.0), max(ny2 - ny1, 1.0)
        body = max(last_h, new_h)
        distance = float(
            np.hypot((lx1 + lx2 - nx1 - nx2) / 2.0, (ly1 + ly2 - ny1 - ny2) / 2.0)
        ) / body
        # 1. Speed: nobody crosses the scene faster than walking pace.
        if distance > self.speed_slack + self.max_speed * gap_seconds:
            return None
        # A worker hidden behind an object keeps walking, so "near where they
        # vanished" grows with the time they were out of sight.
        near = distance <= self.near_radius + self.walk_speed * gap_seconds
        # 2. Size: at the same spot, perspective keeps the box height similar.
        #    Skipped for boxes cut by the frame border (partial bodies).
        if distance <= self.near_radius and not identity.last_edges and not pending.first_edges:
            low, high = self.size_ratio_range
            if not low <= new_h / last_h <= high:
                return None
        # 3. Exit/entry consistency, only trusted for recent disappearances.
        if gap_seconds <= self.recent_seconds:
            if near or (identity.last_edges & pending.first_edges):
                return thresh - self.near_bonus if allow_bonus else thresh
            return thresh + self.far_penalty
        return thresh

    def _match_pending(self, ready, frame_step_active_globals):
        """Greedy one-to-one assignment of ready local tracks to hidden workers."""
        candidates = [
            identity
            for identity in self._identities.values()
            if identity.global_id not in frame_step_active_globals and identity.bank
        ]
        pairs = []
        for local_id, feature in ready.items():
            if feature is None:
                continue
            pending = self._pending.get(local_id)
            thresholds = {
                identity.global_id: self._threshold_for(identity, pending)
                for identity in candidates
            }
            relaxed = [
                gid for gid, thresh in thresholds.items()
                if thresh is not None and thresh < self.match_thresh
            ]
            if len(relaxed) > 1:
                # Several hidden workers vanished near this track (crowded
                # scene, detector flicker): position no longer tells them apart,
                # so none of them gets the proximity bonus.
                for identity in candidates:
                    if identity.global_id in relaxed:
                        thresholds[identity.global_id] = self._threshold_for(
                            identity, pending, allow_bonus=False
                        )
            for identity in candidates:
                thresh = thresholds[identity.global_id]
                if thresh is None:
                    continue
                score = identity.similarity(feature)
                if score >= thresh:
                    pairs.append((score - thresh, local_id, identity.global_id))
        pairs.sort(reverse=True)  # by margin above each pair's own threshold
        assigned_local, assigned_global, matches = set(), set(), {}
        for score, local_id, global_id in pairs:
            if local_id in assigned_local or global_id in assigned_global:
                continue
            matches[local_id] = global_id
            assigned_local.add(local_id)
            assigned_global.add(global_id)
        return matches

    # ------------------------------------------------------------------- update
    def update(self, active_tracks, lost_local_ids, frame):
        """Rewrite ``track_id`` of active tracks to stable worker IDs.

        Returns ``(active, hidden_ids, expired_ids)`` where hidden IDs are
        workers currently out of view but still remembered and expired IDs are
        workers forgotten in this update (reported once).
        """
        self._step += 1
        boxes = np.array([track["box"] for track in active_tracks], dtype=np.float32).reshape(-1, 4)
        overlaps = _iou_matrix(boxes).max(axis=1) if len(boxes) > 1 else np.zeros(len(boxes))
        good = [
            self._good_crop(track["box"], frame.shape, overlap)
            for track, overlap in zip(active_tracks, overlaps)
        ]

        active_locals = {track["track_id"] for track in active_tracks}

        # Decide which tracks need an embedding this update.
        need_new, need_refresh = [], []
        for index, track in enumerate(active_tracks):
            local_id = track["track_id"]
            if local_id in self._local_to_global:
                identity = self._identities[self._local_to_global[local_id]]
                if good[index] and (
                    len(identity.bank) < self.bank_size // 2
                    # Stagger refreshes by ID so workers are not all
                    # embedded on the same frame (avoids latency spikes).
                    or (self._step + identity.global_id) % self.feature_interval == 0
                ):
                    need_refresh.append((len(identity.bank), index))
            elif good[index]:
                need_new.append(index)
        need_refresh.sort()  # workers with the thinnest gallery first
        need_feature = (need_new + [index for _, index in need_refresh])[
            : self.max_features_per_update
        ]
        features = dict(
            zip(
                need_feature,
                self.embedder(frame, [active_tracks[i]["box"] for i in need_feature])
                if need_feature
                else [],
            )
        )

        bound_globals = set()
        ready: dict[int, np.ndarray | None] = {}
        ready_features: dict[int, list] = {}
        for index, track in enumerate(active_tracks):
            local_id = track["track_id"]
            feature = features.get(index)
            if local_id in self._local_to_global:
                identity = self._identities[self._local_to_global[local_id]]
                identity.last_seen = self._step
                identity.last_box = tuple(map(float, track["box"]))
                identity.last_edges = _touched_edges(track["box"], frame.shape)
                bound_globals.add(identity.global_id)
                if feature is not None:
                    identity.bank.append(feature)
                continue
            pending = self._pending.get(local_id)
            if pending is None:
                pending = self._pending[local_id] = _Pending(
                    first_box=tuple(map(float, track["box"])),
                    first_edges=_touched_edges(track["box"], frame.shape),
                )
            pending.age += 1
            if feature is not None:
                pending.features.append(feature)
            if pending.features or pending.age > self.max_pending_updates:
                if pending.features:
                    mean = _l2_normalize(np.mean(pending.features, axis=0))
                else:
                    mean = None
                ready[local_id] = mean
                ready_features[local_id] = pending.features

        matches = self._match_pending(ready, bound_globals)
        boxes_by_local = {track["track_id"]: track["box"] for track in active_tracks}
        for local_id in ready:
            if local_id in matches:
                identity = self._identities[matches[local_id]]
                self._bind(identity, local_id, ready_features[local_id])
            else:
                identity = self._new_identity(local_id, ready_features[local_id])
            identity.last_box = tuple(map(float, boxes_by_local[local_id]))
            identity.last_edges = _touched_edges(boxes_by_local[local_id], frame.shape)
            bound_globals.add(identity.global_id)
            self._pending.pop(local_id, None)

        # Forget pending entries whose local track disappeared.
        for local_id in list(self._pending):
            if local_id not in active_locals and local_id not in lost_local_ids:
                self._pending.pop(local_id)

        output = []
        for track in active_tracks:
            global_id = self._local_to_global.get(track["track_id"])
            if global_id is None:
                continue  # still collecting appearance before assigning an ID
            remapped = dict(track)
            remapped["local_track_id"] = track["track_id"]
            remapped["track_id"] = global_id
            output.append(remapped)

        expired = set()
        for global_id, identity in list(self._identities.items()):
            if global_id in bound_globals:
                continue
            if self._step - identity.last_seen > self.memory_updates:
                expired.add(global_id)
                if identity.local_id is not None:
                    self._local_to_global.pop(identity.local_id, None)
                del self._identities[global_id]
        expired -= self._reported_expired
        self._reported_expired.update(expired)
        hidden = set(self._identities) - bound_globals
        return output, hidden, expired
