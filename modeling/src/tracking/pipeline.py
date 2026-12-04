"""Unified Football Video Tracker combining ByteTrack (persons) + Ball Kalman & 1-5 frame interpolation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from src.tracking.ball_tracker import (
    BallKalmanTracker,
    BallTrackerConfig,
    interpolate_ball_gaps,
    suppress_isolated_ball_spikes,
)
from src.tracking.person_tracker import ByteTrackConfig, ByteTrackPersonTracker
from src.tracking.types import TrackBox, TrackedFrame


@dataclass
class FootballTrackerConfig:
    """Combined configuration for full football video tracking (Task 2)."""

    frame_width: int = 1280
    frame_height: int = 720
    ball: BallTrackerConfig = field(default_factory=BallTrackerConfig)
    person: ByteTrackConfig = field(default_factory=ByteTrackConfig)
    enable_post_interpolation: bool = True
    enable_spike_suppression: bool = True

    def __post_init__(self) -> None:
        self.ball.frame_width = int(self.frame_width)
        self.ball.frame_height = int(self.frame_height)


class FootballVideoTracker:
    """High-level football tracking pipeline for streaming or offline video analysis."""

    def __init__(self, cfg: FootballTrackerConfig | None = None) -> None:
        self.cfg = cfg or FootballTrackerConfig()
        self.ball_tracker = BallKalmanTracker(self.cfg.ball)
        self.person_tracker = ByteTrackPersonTracker(self.cfg.person)
        self._history: list[TrackedFrame] = []

    def reset(self) -> None:
        self.ball_tracker.reset()
        self.person_tracker.reset()
        self._history.clear()

    def update_frame(
        self,
        frame_idx: int,
        detections: Sequence[TrackBox],
        *,
        infer_ms: float = 0.0,
        total_ms: float = 0.0,
    ) -> TrackedFrame:
        """Process one frame of raw detector boxes (cls 0=ball, cls 1=person)."""
        raw_balls = [d for d in detections if d.cls_id == 0]
        raw_persons = [d for d in detections if d.cls_id == 1]

        tracked_persons = self.person_tracker.update(raw_persons)
        tracked_ball, rejected_fp = self.ball_tracker.update(raw_balls)

        frame_out = TrackedFrame(
            frame_idx=int(frame_idx),
            persons=tracked_persons,
            ball=tracked_ball,
            raw_ball_count=len(raw_balls),
            rejected_fp_balls=rejected_fp,
            infer_ms=float(infer_ms),
            total_ms=float(total_ms),
        )
        self._history.append(frame_out)
        return frame_out

    def finalize_sequence(self) -> tuple[list[TrackedFrame], dict[str, Any]]:
        """Run offline temporal refinement (spike removal + 1-5 frame occlusion interpolation).

        Returns:
            (refined_frames, summary_stats)
        """
        spikes_removed = 0
        if self.cfg.enable_spike_suppression:
            spikes_removed = suppress_isolated_ball_spikes(
                self._history,
                frame_width=self.cfg.frame_width,
                max_spike_conf=self.cfg.ball.single_frame_spike_conf,
            )

        interpolated_frames = 0
        if self.cfg.enable_post_interpolation:
            interpolated_frames = interpolate_ball_gaps(
                self._history,
                frame_width=self.cfg.frame_width,
                frame_height=self.cfg.frame_height,
                max_gap=self.cfg.ball.max_interp_gap,
                max_speed_frac=self.cfg.ball.max_interp_speed_frac,
            )

        n_frames = len(self._history)
        raw_ball_frames = sum(1 for fr in self._history if fr.raw_ball_count > 0)
        detected_ball_frames = sum(
            1 for fr in self._history if fr.ball is not None and fr.ball.state == "detected"
        )
        interp_ball_frames = sum(
            1 for fr in self._history if fr.ball is not None and fr.ball.state == "interpolated"
        )
        pred_ball_frames = sum(
            1 for fr in self._history if fr.ball is not None and fr.ball.state == "predicted"
        )
        total_tracked_ball_frames = detected_ball_frames + interp_ball_frames + pred_ball_frames
        total_rejected_fp = sum(fr.rejected_fp_balls for fr in self._history)

        stats = {
            "total_frames": n_frames,
            "raw_ball_frames": raw_ball_frames,
            "detected_ball_frames": detected_ball_frames,
            "interpolated_ball_frames": interp_ball_frames,
            "predicted_ball_frames": pred_ball_frames,
            "total_tracked_ball_frames": total_tracked_ball_frames,
            "raw_ball_presence_pct": round(100.0 * raw_ball_frames / max(1, n_frames), 2),
            "tracked_ball_presence_pct": round(100.0 * total_tracked_ball_frames / max(1, n_frames), 2),
            "rejected_fp_balls": int(total_rejected_fp),
            "isolated_spikes_removed": int(spikes_removed),
            "unique_person_ids": len(self.person_tracker.seen_track_ids),
            "max_interp_gap": int(self.cfg.ball.max_interp_gap),
        }
        return self._history, stats
