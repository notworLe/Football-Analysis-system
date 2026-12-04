"""Shared data structures for multi-object football tracking (Task 2)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrackBox:
    """Tracked bounding box in pixel xyxy format with temporal metadata."""

    x1: float
    y1: float
    x2: float
    y2: float
    cls_id: int
    cls_name: str
    conf: float
    track_id: int | None = None
    state: str = "detected"  # "detected" | "interpolated" | "predicted"
    vx: float = 0.0
    vy: float = 0.0

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def speed_px(self) -> float:
        return float((self.vx ** 2 + self.vy ** 2) ** 0.5)


@dataclass
class TrackedFrame:
    """Tracking output for a single video frame."""

    frame_idx: int
    persons: list[TrackBox] = field(default_factory=list)
    ball: TrackBox | None = None
    raw_ball_count: int = 0
    rejected_fp_balls: int = 0
    infer_ms: float = 0.0
    total_ms: float = 0.0
