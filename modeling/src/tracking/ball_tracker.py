"""Ball Kalman Filter tracker with single-frame FP rejection & 1-5 frame occlusion interpolation.

Targets the two dominant single-frame failure modes confirmed by Validation error analysis:
    1. False Negatives from heavy/partial player occlusion (`heavy_or_inside_person` = 49.6% of FN):
       bridged via Kalman coasting and 1-5 frame Hermite/linear gap interpolation.
    2. Single-frame False Positives (goalkeeper gloves, hands, penalty spots):
       filtered via spatial gating, 2-frame track confirmation for medium-confidence
       detections, and isolated single-frame spike suppression.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.tracking.types import TrackBox, TrackedFrame


@dataclass
class BallTrackerConfig:
    """Tunable parameters for single-ball Kalman tracking & occlusion interpolation."""

    frame_width: int = 1280
    frame_height: int = 720
    # Spatial association gate as fraction of frame width
    base_gate_frac: float = 0.085
    missed_gate_growth_frac: float = 0.045
    max_gate_frac: float = 0.28
    # Single-frame FP suppression & track confirmation
    high_conf_instant_init: float = 0.55
    confirm_hits: int = 2
    reacquire_hits: int = 2
    single_frame_spike_conf: float = 0.50
    # Occlusion coasting / interpolation (PROMPT_V2: 1-5 frames)
    max_coast_frames: int = 5
    max_interp_gap: int = 5
    max_interp_speed_frac: float = 0.085  # max px displacement per frame / width
    # Kalman dynamics
    velocity_damping: float = 0.92
    process_noise_pos: float = 4.0
    process_noise_vel: float = 18.0
    process_noise_size: float = 1.5
    meas_noise_base: float = 9.0
    enable_online_prediction: bool = True


class _BallKalmanFilter:
    """6-state 2D constant-velocity Kalman filter: x = [cx, cy, vx, vy, w, h]."""

    def __init__(self, cx: float, cy: float, w: float, h: float, cfg: BallTrackerConfig) -> None:
        self.cfg = cfg
        self.x = np.array([cx, cy, 0.0, 0.0, max(4.0, w), max(4.0, h)], dtype=np.float64)
        self.P = np.diag([25.0, 25.0, 250.0, 250.0, 16.0, 16.0]).astype(np.float64)
        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def _transition_matrix(self, dt: float = 1.0, damp: float = 1.0) -> np.ndarray:
        F = np.eye(6, dtype=np.float64)
        F[0, 2] = dt
        F[1, 3] = dt
        F[2, 2] = damp
        F[3, 3] = damp
        return F

    def predict(self, dt: float = 1.0, damp: float | None = None) -> np.ndarray:
        gamma = self.cfg.velocity_damping if damp is None else damp
        F = self._transition_matrix(dt=dt, damp=gamma)
        Q = np.diag(
            [
                self.cfg.process_noise_pos * dt,
                self.cfg.process_noise_pos * dt,
                self.cfg.process_noise_vel * dt,
                self.cfg.process_noise_vel * dt,
                self.cfg.process_noise_size * dt,
                self.cfg.process_noise_size * dt,
            ]
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.x[4] = max(4.0, self.x[4])
        self.x[5] = max(4.0, self.x[5])
        return self.x.copy()

    def update(self, cx: float, cy: float, w: float, h: float, conf: float = 0.5) -> np.ndarray:
        # Adaptive measurement noise: higher confidence -> trust measurement more
        conf_scale = 1.0 / max(0.20, min(1.0, float(conf)))
        r_pos = self.cfg.meas_noise_base * conf_scale
        r_sz = self.cfg.meas_noise_base * 1.5 * conf_scale
        R = np.diag([r_pos, r_pos, r_sz, r_sz]).astype(np.float64)

        z = np.array([cx, cy, max(4.0, w), max(4.0, h)], dtype=np.float64)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(6, dtype=np.float64) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.x[4] = max(4.0, self.x[4])
        self.x[5] = max(4.0, self.x[5])
        return self.x.copy()


class BallKalmanTracker:
    """Single-ball Kalman tracker with spatial gating, FP filtering, and coasting."""

    def __init__(self, cfg: BallTrackerConfig | None = None) -> None:
        self.cfg = cfg or BallTrackerConfig()
        self.reset()

    def reset(self) -> None:
        self._kf: _BallKalmanFilter | None = None
        self._confirmed: bool = False
        self._hits: int = 0
        self._missed: int = 0
        self._last_conf: float = 0.0
        self._track_id: int = 0
        # Pending candidate buffer used to verify sudden jumps (prevents 1-frame glove hijacks)
        self._pending_box: tuple[float, float, float, float, float] | None = None  # cx, cy, w, h, conf
        self._pending_hits: int = 0

    def _gate_radius(self, missed_steps: int) -> float:
        w = float(self.cfg.frame_width)
        gate = w * (self.cfg.base_gate_frac + self.cfg.missed_gate_growth_frac * max(0, missed_steps))
        return float(min(w * self.cfg.max_gate_frac, max(50.0, gate)))

    def _make_box_from_state(
        self,
        state_vec: np.ndarray,
        conf: float,
        state_label: str,
    ) -> TrackBox:
        cx, cy, vx, vy, bw, bh = [float(v) for v in state_vec]
        w_lim = float(self.cfg.frame_width)
        h_lim = float(self.cfg.frame_height)
        cx = float(np.clip(cx, 0.0, w_lim))
        cy = float(np.clip(cy, 0.0, h_lim))
        bw = max(4.0, bw)
        bh = max(4.0, bh)
        x1 = float(np.clip(cx - 0.5 * bw, 0.0, w_lim))
        y1 = float(np.clip(cy - 0.5 * bh, 0.0, h_lim))
        x2 = float(np.clip(cx + 0.5 * bw, 0.0, w_lim))
        y2 = float(np.clip(cy + 0.5 * bh, 0.0, h_lim))
        return TrackBox(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            cls_id=0,
            cls_name="ball",
            conf=float(conf),
            track_id=self._track_id,
            state=state_label,
            vx=vx,
            vy=vy,
        )

    def _start_new_track(self, det: TrackBox) -> None:
        self._track_id += 1
        self._kf = _BallKalmanFilter(det.cx, det.cy, det.width, det.height, self.cfg)
        self._hits = 1
        self._missed = 0
        self._last_conf = float(det.conf)
        self._confirmed = det.conf >= self.cfg.high_conf_instant_init or self.cfg.confirm_hits <= 1
        self._pending_box = None
        self._pending_hits = 0

    def update(self, ball_detections: Sequence[TrackBox]) -> tuple[TrackBox | None, int]:
        """Step tracker by 1 frame.

        Returns:
            (ball_track_or_none, rejected_fp_count)
        """
        dets = sorted(ball_detections, key=lambda d: d.conf, reverse=True)
        n_raw = len(dets)
        rejected = 0

        # Case A: No active filter yet
        if self._kf is None:
            if not dets:
                return None, 0
            best = dets[0]
            rejected = max(0, n_raw - 1)
            self._start_new_track(best)
            if self._confirmed:
                return (
                    self._make_box_from_state(self._kf.x, best.conf, "detected"),
                    rejected,
                )
            # Tentative track (medium conf on first frame): suppress until confirmed on next frame
            return None, n_raw

        # Case B: Active Kalman filter exists -> predict next ball position
        pred_state = self._kf.predict(dt=1.0, damp=self.cfg.velocity_damping if self._missed > 0 else 1.0)
        pred_cx, pred_cy = float(pred_state[0]), float(pred_state[1])
        gate = self._gate_radius(self._missed)

        # Find best detection inside spatial gate (combine distance + confidence)
        best_match: TrackBox | None = None
        best_cost = float("inf")
        for det in dets:
            dist = float(np.hypot(det.cx - pred_cx, det.cy - pred_cy))
            if dist <= gate:
                # Favor closer & higher confidence candidate
                cost = dist - 25.0 * det.conf
                if cost < best_cost:
                    best_cost = cost
                    best_match = det

        if best_match is not None:
            self._kf.update(best_match.cx, best_match.cy, best_match.width, best_match.height, conf=best_match.conf)
            self._hits += 1
            self._missed = 0
            self._last_conf = float(best_match.conf)
            self._pending_box = None
            self._pending_hits = 0
            if not self._confirmed and (
                self._hits >= self.cfg.confirm_hits or best_match.conf >= self.cfg.high_conf_instant_init
            ):
                self._confirmed = True
            rejected = max(0, n_raw - 1)
            if self._confirmed:
                # Report tight detected box smoothed mildly by Kalman velocity metadata
                out = TrackBox(
                    x1=best_match.x1,
                    y1=best_match.y1,
                    x2=best_match.x2,
                    y2=best_match.y2,
                    cls_id=0,
                    cls_name="ball",
                    conf=best_match.conf,
                    track_id=self._track_id,
                    state="detected",
                    vx=float(self._kf.x[2]),
                    vy=float(self._kf.x[3]),
                )
                return out, rejected
            return None, n_raw

        # No detection matched inside the spatial gate
        self._missed += 1

        # Check if an out-of-gate detection persists consistently across >= reacquire_hits frames
        # (handles genuine camera cuts / missed long fast kick, while rejecting 1-frame white glove FPs)
        if dets:
            cand = dets[0]
            reacq_gate = self._gate_radius(0)
            if self._pending_box is not None:
                p_cx, p_cy, _, _, _ = self._pending_box
                if float(np.hypot(cand.cx - p_cx, cand.cy - p_cy)) <= reacq_gate:
                    self._pending_hits += 1
                else:
                    self._pending_hits = 1
            else:
                self._pending_hits = 1
            self._pending_box = (cand.cx, cand.cy, cand.width, cand.height, cand.conf)

            if self._pending_hits >= self.cfg.reacquire_hits:
                # Confirmed ball at new location -> switch track cleanly
                self._start_new_track(cand)
                self._confirmed = True
                return (
                    self._make_box_from_state(self._kf.x, cand.conf, "detected"),
                    max(0, n_raw - 1),
                )
            rejected = n_raw
        else:
            self._pending_box = None
            self._pending_hits = 0

        # Tentative unconfirmed track missed immediately -> it was a 1-frame FP! Drop it.
        if not self._confirmed:
            self._kf = None
            self._hits = 0
            self._missed = 0
            return None, rejected

        # Confirmed track missed for 1..max_coast_frames -> coast with Kalman prediction
        if self._missed <= self.cfg.max_coast_frames:
            if self.cfg.enable_online_prediction:
                decayed_conf = max(0.05, self._last_conf * (0.86 ** self._missed))
                return (
                    self._make_box_from_state(self._kf.x, decayed_conf, "predicted"),
                    rejected,
                )
            return None, rejected

        # Track lost beyond max_coast_frames -> reset
        self._kf = None
        self._confirmed = False
        self._hits = 0
        self._missed = 0
        return None, rejected


def suppress_isolated_ball_spikes(
    frames: list[TrackedFrame],
    *,
    frame_width: int = 1280,
    max_spike_conf: float = 0.50,
    neighbor_window: int = 2,
    max_neighbor_jump_frac: float = 0.16,
) -> int:
    """Remove isolated single-frame medium-confidence FP detections with no temporal support.

    Returns the number of isolated FP spikes removed.
    """
    n = len(frames)
    max_dist = max(80.0, float(frame_width) * max_neighbor_jump_frac)
    det_indices = [
        i for i, fr in enumerate(frames)
        if fr.ball is not None and fr.ball.state == "detected"
    ]
    det_set = set(det_indices)
    removed = 0

    for idx in det_indices:
        b = frames[idx].ball
        assert b is not None
        if b.conf >= max_spike_conf:
            continue
        has_support = False
        for offset in range(-neighbor_window, neighbor_window + 1):
            if offset == 0:
                continue
            j = idx + offset
            if j in det_set:
                nb = frames[j].ball
                assert nb is not None
                if float(np.hypot(b.cx - nb.cx, b.cy - nb.cy)) <= max_dist * abs(offset):
                    has_support = True
                    break
        if not has_support:
            frames[idx].ball = None
            frames[idx].rejected_fp_balls += 1
            removed += 1
    return removed


def interpolate_ball_gaps(
    frames: list[TrackedFrame],
    *,
    frame_width: int = 1280,
    frame_height: int = 720,
    max_gap: int = 5,
    max_speed_frac: float = 0.085,
) -> int:
    """Fill short 1-`max_gap` frame ball occlusions via smooth Hermite-blended interpolation.

    Replaces both missing (`None`) and forward-coasted (`state == "predicted"`) frames
    inside verified 1..`max_gap` gaps between two real `"detected"` anchors.
    Gaps longer than `max_gap` or with physically implausible displacement (camera cut)
    are left untouched (any stale forward-coasted predictions beyond `max_gap` are kept
    only if valid, or cleared if gap exceeds `max_gap`).

    Returns total number of frames filled with `state == "interpolated"`.
    """
    n = len(frames)
    if n < 3 or max_gap <= 0:
        return 0

    # Clear online forward predictions first inside any gap that will be cleanly interpolated
    # (and drop trailing/unanchored coasted frames if desired? Keep short <=max_gap online coasting
    #  only if gap is unclosed at end of clip; replace closed 1..max_gap gaps with exact Hermite!).
    anchor_indices = [
        i for i, fr in enumerate(frames)
        if fr.ball is not None and fr.ball.state == "detected"
    ]
    if len(anchor_indices) < 2:
        return 0

    max_step_px = max(75.0, float(frame_width) * max_speed_frac)
    interpolated_count = 0

    for k in range(len(anchor_indices) - 1):
        i0 = anchor_indices[k]
        i1 = anchor_indices[k + 1]
        gap = i1 - i0 - 1
        if gap <= 0:
            continue
        if gap > max_gap:
            # Do NOT falsely bridge > max_gap occlusions; clear stale predicted boxes past gap
            for m in range(i0 + 1, i1):
                if frames[m].ball is not None and frames[m].ball.state == "predicted":
                    frames[m].ball = None
            continue

        b0 = frames[i0].ball
        b1 = frames[i1].ball
        assert b0 is not None and b1 is not None

        span = float(i1 - i0)
        dist = float(np.hypot(b1.cx - b0.cx, b1.cy - b0.cy))
        if dist > max_step_px * span:
            # Physically implausible teleport / camera cut -> do not interpolate
            for m in range(i0 + 1, i1):
                if frames[m].ball is not None and frames[m].ball.state == "predicted":
                    frames[m].ball = None
            continue

        # Blend cubic Hermite tangents gently with linear chord to avoid overshoot
        chord_vx = (b1.cx - b0.cx) / span
        chord_vy = (b1.cy - b0.cy) / span
        m0x = (0.35 * b0.vx + 0.65 * chord_vx) * span
        m0y = (0.35 * b0.vy + 0.65 * chord_vy) * span
        m1x = (0.35 * b1.vx + 0.65 * chord_vx) * span
        m1y = (0.35 * b1.vy + 0.65 * chord_vy) * span

        base_conf = min(b0.conf, b1.conf) * 0.85
        for step in range(1, gap + 1):
            t = step / span
            t2 = t * t
            t3 = t2 * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2

            cx = float(np.clip(h00 * b0.cx + h10 * m0x + h01 * b1.cx + h11 * m1x, 0.0, float(frame_width)))
            cy = float(np.clip(h00 * b0.cy + h10 * m0y + h01 * b1.cy + h11 * m1y, 0.0, float(frame_height)))

            # Derivative of Hermite for smooth velocity estimate
            dh00 = 6.0 * t2 - 6.0 * t
            dh10 = 3.0 * t2 - 4.0 * t + 1.0
            dh01 = -6.0 * t2 + 6.0 * t
            dh11 = 3.0 * t2 - 2.0 * t
            vx = (dh00 * b0.cx + dh10 * m0x + dh01 * b1.cx + dh11 * m1x) / span
            vy = (dh00 * b0.cy + dh10 * m0y + dh01 * b1.cy + dh11 * m1y) / span

            bw = (1.0 - t) * b0.width + t * b1.width
            bh = (1.0 - t) * b0.height + t * b1.height
            x1 = float(np.clip(cx - 0.5 * bw, 0.0, float(frame_width)))
            y1 = float(np.clip(cy - 0.5 * bh, 0.0, float(frame_height)))
            x2 = float(np.clip(cx + 0.5 * bw, 0.0, float(frame_width)))
            y2 = float(np.clip(cy + 0.5 * bh, 0.0, float(frame_height)))

            frames[i0 + step].ball = TrackBox(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                cls_id=0,
                cls_name="ball",
                conf=round(float(base_conf), 4),
                track_id=b0.track_id,
                state="interpolated",
                vx=float(vx),
                vy=float(vy),
            )
            interpolated_count += 1

    return interpolated_count
