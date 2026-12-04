"""Unit tests for Task 2 Tracking (ByteTrack persons + Ball Kalman & 1-5 frame interpolation)."""

from __future__ import annotations

import sys
from pathlib import Path

MODELING_DIR = Path(__file__).resolve().parents[1]
if str(MODELING_DIR) not in sys.path:
    sys.path.insert(0, str(MODELING_DIR))

from src.tracking import (
    BallTrackerConfig,
    ByteTrackConfig,
    FootballTrackerConfig,
    FootballVideoTracker,
    TrackBox,
)


def _ball(cx: float, cy: float, conf: float = 0.70, sz: float = 16.0) -> TrackBox:
    h = 0.5 * sz
    return TrackBox(cx - h, cy - h, cx + h, cy + h, cls_id=0, cls_name="ball", conf=conf)


def _person(x1: float, y1: float, w: float = 40.0, h: float = 100.0, conf: float = 0.85) -> TrackBox:
    return TrackBox(x1, y1, x1 + w, y1 + h, cls_id=1, cls_name="person", conf=conf)


def test_ball_rejects_single_frame_glove_fp_and_tracks_smoothly() -> None:
    """A single-frame far-away glove FP must not hijack an active ball track or appear on 0-ball frames."""
    cfg = FootballTrackerConfig(
        frame_width=1280,
        frame_height=720,
        ball=BallTrackerConfig(high_conf_instant_init=0.55, confirm_hits=2, max_interp_gap=5),
    )
    tracker = FootballVideoTracker(cfg)

    # Frames 0..2: empty field, frame 1 has 1-frame medium-conf glove FP (conf=0.32) -> must be rejected
    tracker.update_frame(0, [])
    tracker.update_frame(1, [_ball(100.0, 200.0, conf=0.32)])
    tracker.update_frame(2, [])

    # Frames 3..9: real ball moving smoothly across pitch (x = 400 + 20*t, y = 360)
    # On frame 6: real ball is occluded (missing), while a white glove FP flashes far away at (1100, 120)!
    for t in range(7):
        f_idx = 3 + t
        if t == 3:
            dets = [_ball(1100.0, 120.0, conf=0.38)]  # far single-frame FP during 1-frame occlusion
        else:
            dets = [_ball(400.0 + 20.0 * t, 360.0, conf=0.72)]
        tracker.update_frame(f_idx, dets)

    frames, stats = tracker.finalize_sequence()

    # Frame 1 glove FP must be rejected
    assert frames[1].ball is None, f"Expected frame 1 glove FP rejected, got {frames[1].ball}"

    # Frame 6 (t=3) must NOT jump to glove (1100, 120); must be interpolated near (460, 360)!
    b6 = frames[6].ball
    assert b6 is not None, "Expected frame 6 occluded ball to be recovered via interpolation"
    assert b6.state == "interpolated", f"Expected interpolated state, got {b6.state}"
    assert abs(b6.cx - 460.0) < 12.0 and abs(b6.cy - 360.0) < 12.0, f"Unexpected interp center ({b6.cx}, {b6.cy})"
    assert stats["rejected_fp_balls"] >= 2


def test_ball_interpolates_1_to_5_frame_occlusion_but_not_8_frame_gap() -> None:
    """Short 1..5 frame occlusions are interpolated; long >5 frame gaps are NOT falsely bridged."""
    cfg = FootballTrackerConfig(
        frame_width=1280,
        frame_height=720,
        ball=BallTrackerConfig(max_coast_frames=5, max_interp_gap=5),
    )
    tracker = FootballVideoTracker(cfg)

    # Frames 0..2: detected
    for i in range(3):
        tracker.update_frame(i, [_ball(200.0 + 15.0 * i, 300.0, conf=0.75)])
    # Frames 3..7 (5-frame occlusion gap): missing
    for i in range(3, 8):
        tracker.update_frame(i, [])
    # Frames 8..10: detected again at exact linear continuation
    for i in range(8, 11):
        tracker.update_frame(i, [_ball(200.0 + 15.0 * i, 300.0, conf=0.75)])
    # Frames 11..18 (8-frame gap > 5): missing
    for i in range(11, 19):
        tracker.update_frame(i, [])
    # Frames 19..21: detected again
    for i in range(19, 22):
        tracker.update_frame(i, [_ball(600.0 + 15.0 * (i - 19), 300.0, conf=0.75)])

    frames, stats = tracker.finalize_sequence()

    # All 5 frames in gap [3..7] must be interpolated smoothly
    for i in range(3, 8):
        assert frames[i].ball is not None, f"Frame {i} should be interpolated"
        assert frames[i].ball.state == "interpolated"
        expected_x = 200.0 + 15.0 * i
        assert abs(frames[i].ball.cx - expected_x) < 10.0, f"Frame {i} cx={frames[i].ball.cx} vs {expected_x}"

    # All 8 frames in long gap [11..18] must remain None (no hallucinated bridge > 5 frames)
    for i in range(11, 19):
        assert frames[i].ball is None, f"Frame {i} in 8-frame gap should not be bridged, got {frames[i].ball}"

    assert stats["interpolated_ball_frames"] == 5


def test_bytetrack_preserves_person_ids_through_low_conf_dip() -> None:
    """ByteTrack stage-2 association must keep persistent player IDs when confidence dips."""
    cfg = FootballTrackerConfig(
        frame_width=1280,
        frame_height=720,
        person=ByteTrackConfig(high_thresh=0.40, low_thresh=0.12, min_confirm_hits=2),
    )
    tracker = FootballVideoTracker(cfg)

    p1_ids: list[int] = []
    p2_ids: list[int] = []

    for f in range(10):
        # Player 1 dips to conf=0.20 (below high_thresh=0.40, above low_thresh=0.12) on frames 4 & 5
        conf1 = 0.20 if f in (4, 5) else 0.85
        d1 = _person(100.0 + 8.0 * f, 250.0, conf=conf1)
        d2 = _person(500.0 - 6.0 * f, 260.0, conf=0.88)
        out = tracker.update_frame(f, [d1, d2])
        assert len(out.persons) == 2, f"Frame {f}: expected 2 tracked persons, got {len(out.persons)}"
        by_x = sorted(out.persons, key=lambda b: b.cx)
        p1_ids.append(int(by_x[0].track_id or -1))
        p2_ids.append(int(by_x[1].track_id or -1))

    assert len(set(p1_ids)) == 1, f"Player 1 ID switched across low-conf dip: {p1_ids}"
    assert len(set(p2_ids)) == 1, f"Player 2 ID switched: {p2_ids}"
    assert p1_ids[0] != p2_ids[0]


if __name__ == "__main__":
    test_ball_rejects_single_frame_glove_fp_and_tracks_smoothly()
    test_ball_interpolates_1_to_5_frame_occlusion_but_not_8_frame_gap()
    test_bytetrack_preserves_person_ids_through_low_conf_dip()
    print("ALL TRACKING UNIT TESTS PASSED (3/3)")
