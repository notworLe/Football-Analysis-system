"""Task 2 Video Tracking package: ByteTrack (persons) + Kalman & 1-5 frame interpolation (ball)."""

from src.tracking.ball_tracker import (
    BallKalmanTracker,
    BallTrackerConfig,
    interpolate_ball_gaps,
    suppress_isolated_ball_spikes,
)
from src.tracking.person_tracker import ByteTrackConfig, ByteTrackPersonTracker
from src.tracking.pipeline import FootballTrackerConfig, FootballVideoTracker
from src.tracking.types import TrackBox, TrackedFrame

__all__ = [
    "BallKalmanTracker",
    "BallTrackerConfig",
    "ByteTrackConfig",
    "ByteTrackPersonTracker",
    "FootballTrackerConfig",
    "FootballVideoTracker",
    "TrackBox",
    "TrackedFrame",
    "interpolate_ball_gaps",
    "suppress_isolated_ball_spikes",
]
