"""Pure NumPy/SciPy ByteTrack implementation for persistent player tracking (Task 2).

Implements ByteTrack's two-stage IoU association (Zhang et al., ECCV 2022):
    - Stage 1: Match high-confidence person detections (`conf >= high_thresh`) against
      active and recently lost Kalman-predicted player tracks.
    - Stage 2: Match remaining active tracks against low-confidence detections
      (`low_thresh <= conf < high_thresh`) to preserve player IDs during crowds/occlusions.

Uses `scipy.optimize.linear_sum_assignment` (no `lap` C-extension compilation needed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.evaluation.metrics import compute_iou_matrix
from src.tracking.types import TrackBox


@dataclass
class ByteTrackConfig:
    """Configuration for ByteTrack person tracking."""

    high_thresh: float = 0.40
    low_thresh: float = 0.12
    new_track_thresh: float = 0.45
    match_iou_high: float = 0.22
    match_iou_low: float = 0.15
    track_buffer: int = 30
    min_confirm_hits: int = 2


class _PersonKalmanTrack:
    """Single player track with 8-state Kalman filter [cx, cy, a, h, vx, vy, va, vh]."""

    def __init__(self, track_id: int, det: TrackBox, confirmed: bool = False) -> None:
        self.track_id = track_id
        self.conf = float(det.conf)
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.confirmed = confirmed

        w = max(2.0, det.width)
        h = max(2.0, det.height)
        a = w / h
        self.x = np.array([det.cx, det.cy, a, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 0.04, 25.0, 100.0, 100.0, 0.01, 64.0]).astype(np.float64)
        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = self.H[3, 3] = 1.0
        self.last_xyxy = np.array([det.x1, det.y1, det.x2, det.y2], dtype=np.float32)

    def predict(self) -> np.ndarray:
        F = np.eye(8, dtype=np.float64)
        F[0, 4] = F[1, 5] = F[2, 6] = F[3, 7] = 1.0
        if self.time_since_update > 0:
            F[4, 4] = F[5, 5] = 0.90
            F[6, 6] = F[7, 7] = 0.85
        Q = np.diag([4.0, 4.0, 0.002, 4.0, 12.0, 12.0, 0.001, 9.0]).astype(np.float64)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.x[2] = float(np.clip(self.x[2], 0.1, 4.0))
        self.x[3] = max(4.0, float(self.x[3]))
        self.age += 1
        self.time_since_update += 1
        return self.to_xyxy()

    def update(self, det: TrackBox, min_confirm_hits: int) -> None:
        w = max(2.0, det.width)
        h = max(2.0, det.height)
        z = np.array([det.cx, det.cy, w / h, h], dtype=np.float64)
        R = np.diag([9.0, 9.0, 0.02, 9.0]).astype(np.float64)

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(8, dtype=np.float64) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.x[2] = float(np.clip(self.x[2], 0.1, 4.0))
        self.x[3] = max(4.0, float(self.x[3]))

        self.conf = float(det.conf)
        self.hits += 1
        self.time_since_update = 0
        self.last_xyxy = np.array([det.x1, det.y1, det.x2, det.y2], dtype=np.float32)
        if self.hits >= min_confirm_hits:
            self.confirmed = True

    def to_xyxy(self) -> np.ndarray:
        cx, cy, a, h = float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])
        w = max(2.0, a * h)
        return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)

    def to_track_box(self) -> TrackBox:
        x1, y1, x2, y2 = [float(v) for v in self.last_xyxy]
        return TrackBox(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            cls_id=1,
            cls_name="person",
            conf=self.conf,
            track_id=self.track_id,
            state="detected",
            vx=float(self.x[4]),
            vy=float(self.x[5]),
        )


def _associate_iou(
    tracks: list[_PersonKalmanTrack],
    detections: list[TrackBox],
    min_iou: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))

    t_boxes = np.stack([t.to_xyxy() for t in tracks], axis=0)
    d_boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in detections], dtype=np.float32)
    iou_mat = compute_iou_matrix(t_boxes, d_boxes)
    cost_mat = 1.0 - iou_mat

    row_ind, col_ind = linear_sum_assignment(cost_mat)
    matches: list[tuple[int, int]] = []
    matched_t: set[int] = set()
    matched_d: set[int] = set()

    for r, c in zip(row_ind, col_ind):
        if float(iou_mat[r, c]) >= min_iou:
            matches.append((int(r), int(c)))
            matched_t.add(int(r))
            matched_d.add(int(c))

    unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
    unmatched_d = [j for j in range(len(detections)) if j not in matched_d]
    return matches, unmatched_t, unmatched_d


class ByteTrackPersonTracker:
    """Two-stage ByteTrack tracker assigning persistent player IDs across frames."""

    def __init__(self, cfg: ByteTrackConfig | None = None) -> None:
        self.cfg = cfg or ByteTrackConfig()
        self.reset()

    def reset(self) -> None:
        self._tracks: list[_PersonKalmanTrack] = []
        self._next_id: int = 1
        self._frame_count: int = 0
        self.seen_track_ids: set[int] = set()

    def update(self, person_detections: Sequence[TrackBox]) -> list[TrackBox]:
        """Advance person tracker by 1 frame and return confirmed active tracks."""
        self._frame_count += 1

        # 1. Predict all existing tracks
        for tr in self._tracks:
            tr.predict()

        high_dets = [d for d in person_detections if d.conf >= self.cfg.high_thresh]
        low_dets = [d for d in person_detections if self.cfg.low_thresh <= d.conf < self.cfg.high_thresh]

        confirmed_pool = [t for t in self._tracks if t.confirmed]
        unconfirmed_pool = [t for t in self._tracks if not t.confirmed]

        # 2. Stage 1: Associate confirmed tracks (active + recently lost) with high-conf detections
        m1, u_conf_t, u_high_d = _associate_iou(confirmed_pool, high_dets, min_iou=self.cfg.match_iou_high)
        for ti, di in m1:
            confirmed_pool[ti].update(high_dets[di], self.cfg.min_confirm_hits)

        # 3. Stage 2 (ByteTrack): Match remaining ACTIVE confirmed tracks with low-conf detections
        active_rem = [confirmed_pool[i] for i in u_conf_t if confirmed_pool[i].time_since_update == 1]
        m2, _u_active_t, _u_low_d = _associate_iou(active_rem, low_dets, min_iou=self.cfg.match_iou_low)
        for ti, di in m2:
            active_rem[ti].update(low_dets[di], self.cfg.min_confirm_hits)

        # 4. Match remaining high-conf detections against tentative unconfirmed tracks
        rem_high_dets = [high_dets[j] for j in u_high_d]
        m3, _u_unconf_t, u_rem_high_d = _associate_iou(
            unconfirmed_pool, rem_high_dets, min_iou=self.cfg.match_iou_high
        )
        for ti, di in m3:
            unconfirmed_pool[ti].update(rem_high_dets[di], self.cfg.min_confirm_hits)

        # 5. Spawn new tracks for remaining high-confidence detections
        for j in u_rem_high_d:
            det = rem_high_dets[j]
            if det.conf >= self.cfg.new_track_thresh:
                # Frame 1 spawns confirmed immediately so initial frame isn't empty
                instant = self._frame_count == 1 or self.cfg.min_confirm_hits <= 1
                tr = _PersonKalmanTrack(self._next_id, det, confirmed=instant)
                self._next_id += 1
                self._tracks.append(tr)

        # 6. Prune stale tracks
        kept: list[_PersonKalmanTrack] = []
        for tr in self._tracks:
            if not tr.confirmed and tr.time_since_update > 1:
                continue
            if tr.time_since_update > self.cfg.track_buffer:
                continue
            kept.append(tr)
        self._tracks = kept

        # 7. Output currently updated confirmed tracks
        outputs: list[TrackBox] = []
        for tr in self._tracks:
            if tr.confirmed and tr.time_since_update == 0:
                self.seen_track_ids.add(tr.track_id)
                outputs.append(tr.to_track_box())
        outputs.sort(key=lambda b: b.track_id or 0)
        return outputs
