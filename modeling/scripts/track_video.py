"""Standalone CLI for Task 2 Football Video Tracking (ByteTrack + Ball Kalman & 1-5 frame interpolation).

Usage:
    python modeling/scripts/track_video.py \
        --input match_clip.mp4 \
        --output tracked_clip.mp4 \
        --weights modeling/models/final_e2_yolo26n_1280_ep50.pt \
        --imgsz 1280 --conf-ball 0.25 --conf-person 0.25 --max-interp-gap 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELING_DIR = REPO_ROOT / "modeling"
for p in (str(MODELING_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.tracking import (
    BallTrackerConfig,
    ByteTrackConfig,
    FootballTrackerConfig,
    FootballVideoTracker,
    TrackBox,
    TrackedFrame,
)
from src.training.runner import configure_ultralytics_env

try:
    import av
except Exception:
    av = None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO26n + ByteTrack + Ball Kalman tracking on video.")
    parser.add_argument("--input", type=str, required=True, help="Input video file (.mp4/.avi/.mov).")
    parser.add_argument("--output", type=str, required=True, help="Output annotated video (.mp4).")
    parser.add_argument("--weights", type=str, required=True, help="Path to YOLO26n .pt weights.")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference resolution (default: 1280).")
    parser.add_argument("--conf-ball", type=float, default=0.25, help="Ball confidence threshold.")
    parser.add_argument("--conf-person", type=float, default=0.25, help="Person confidence threshold.")
    parser.add_argument("--max-interp-gap", type=int, default=5, help="Max occlusion gap (frames) to interpolate.")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="Limit duration (0 = full video).")
    parser.add_argument("--device", type=str, default="0", help="Inference device (0 or cpu).")
    parser.add_argument("--csv-out", type=str, default=None, help="Optional per-frame tracking CSV output.")
    return parser.parse_args(argv)


def _open_writer(out_path: Path, width: int, height: int, fps: float):
    w = width - (width % 2)
    h = height - (height % 2)
    if av is not None:
        from fractions import Fraction

        container = av.open(str(out_path), mode="w")
        stream = container.add_stream("libx264", rate=Fraction(max(1.0, fps)).limit_denominator(1000))
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "23", "preset": "veryfast"}
        return ("pyav", container, stream, w, h)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return ("opencv", cv2.VideoWriter(str(out_path), fourcc, max(1.0, fps), (w, h)), None, w, h)


def draw_tracked_frame(
    frame_bgr: np.ndarray,
    tracked: TrackedFrame,
    trail: list[tuple[float, float, str]],
    *,
    show_person_ids: bool = True,
    show_ball_zoom: bool = True,
) -> np.ndarray:
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    scale = max(0.45, min(1.0, w / 1280.0))
    thick = max(2, int(round(2.0 * scale)))

    # 1. Ball trail (amber for detected, cyan for interpolated)
    for i in range(1, len(trail)):
        p1 = (int(round(trail[i - 1][0])), int(round(trail[i - 1][1])))
        p2 = (int(round(trail[i][0])), int(round(trail[i][1])))
        if np.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 0.25 * max(w, h):
            continue
        alpha = i / float(len(trail))
        is_interp = trail[i][2] != "detected"
        color = (245, 210, 40) if is_interp else (0, int(140 + 115 * alpha), 255)
        cv2.line(canvas, p1, p2, color, max(1, int(round(1.5 + 3.0 * alpha * scale))), cv2.LINE_AA)

    # 2. Tracked persons with persistent ByteTrack IDs
    for p in tracked.persons:
        p1 = (max(0, int(round(p.x1))), max(0, int(round(p.y1))))
        p2 = (min(w - 1, int(round(p.x2))), min(h - 1, int(round(p.y2))))
        cv2.rectangle(canvas, p1, p2, (85, 200, 40), thick)
        if show_person_ids and p.track_id is not None:
            lbl = f"#{p.track_id}"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, 1)
            ty = max(th + 4, p1[1] - 2)
            cv2.rectangle(canvas, (p1[0], ty - th - 4), (p1[0] + tw + 6, ty + 2), (85, 200, 40), -1)
            cv2.putText(canvas, lbl, (p1[0] + 3, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (10, 20, 10), 1, cv2.LINE_AA)

    # 3. Tracked ball (solid orange-red for detected, cyan for interpolated/predicted)
    if tracked.ball is not None:
        b = tracked.ball
        p1 = (max(0, int(round(b.x1))), max(0, int(round(b.y1))))
        p2 = (min(w - 1, int(round(b.x2))), min(h - 1, int(round(b.y2))))
        is_interp = b.state != "detected"
        outer_c = (255, 240, 80) if is_interp else (0, 235, 255)
        inner_c = (230, 165, 20) if is_interp else (25, 60, 255)
        cv2.rectangle(canvas, (max(0, p1[0] - 1), max(0, p1[1] - 1)), (min(w - 1, p2[0] + 1), min(h - 1, p2[1] + 1)), outer_c, thick + 2)
        cv2.rectangle(canvas, p1, p2, inner_c, thick + 1)
        tag = f"ball ({b.state[:6]}) {b.conf:.2f}" if is_interp else f"ball {b.conf:.2f}"
        font_sc = 0.58 * scale
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_sc, 2)
        ty = max(th + 8, p1[1] - 6)
        tx = min(max(0, p1[0]), max(0, w - tw - 10))
        cv2.rectangle(canvas, (tx, ty - th - 6), (tx + tw + 8, ty + 2), inner_c, -1)
        cv2.putText(canvas, tag, (tx + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, font_sc, (255, 255, 255), max(1, int(round(1.6 * scale))), cv2.LINE_AA)

        if show_ball_zoom:
            inset_sz = max(110, min(190, int(round(min(w, h) * 0.23))))
            half_crop = max(24, int(round(max(b.width, b.height) * 1.4)))
            cx, cy = int(round(b.cx)), int(round(b.cy))
            x1 = max(0, min(w - 2 * half_crop, cx - half_crop))
            y1 = max(0, min(h - 2 * half_crop, cy - half_crop))
            x2 = min(w, x1 + 2 * half_crop)
            y2 = min(h, y1 + 2 * half_crop)
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                zoom = cv2.resize(frame_bgr[y1:y2, x1:x2], (inset_sz, inset_sz), interpolation=cv2.INTER_CUBIC)
                sx, sy = inset_sz / float(x2 - x1), inset_sz / float(y2 - y1)
                cv2.rectangle(
                    zoom,
                    (int(round((b.x1 - x1) * sx)), int(round((b.y1 - y1) * sy))),
                    (int(round((b.x2 - x1) * sx)), int(round((b.y2 - y1) * sy))),
                    inner_c,
                    2,
                )
                ix2 = w - 14
                ix1 = max(0, ix2 - inset_sz)
                iy1 = 44
                iy2 = iy1 + inset_sz
                if iy2 + 22 <= h:
                    canvas[iy1:iy2, ix1:ix2] = zoom
                    cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), outer_c, 2)
                    cv2.rectangle(canvas, (ix1, iy2), (ix2, iy2 + 22), (15, 23, 42), -1)
                    lbl_z = f"KALMAN {b.state.upper()}" if is_interp else f"ZOOM BALL ({b.conf:.2f})"
                    cv2.putText(canvas, lbl_z, (ix1 + 6, iy2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 231, 183), 1, cv2.LINE_AA)

    # 4. Top telemetry bar
    bar_h = max(30, int(round(34 * scale)))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
    ball_txt = (
        f"Ball: {tracked.ball.state} ({tracked.ball.conf:.2f})"
        if tracked.ball is not None
        else "Ball: none"
    )
    banner = f"Frame {tracked.frame_idx + 1} | {ball_txt} | Players: {len(tracked.persons)} (ByteTrack) | {tracked.infer_ms:.1f} ms"
    cv2.putText(canvas, banner, (12, int(round(bar_h * 0.70))), cv2.FONT_HERSHEY_SIMPLEX, 0.56 * scale, (248, 250, 252), max(1, int(round(1.5 * scale))), cv2.LINE_AA)
    return canvas


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_ultralytics_env(MODELING_DIR)

    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG

    model = YOLO(str(Path(args.weights).resolve()))
    use_half = torch.cuda.is_available() and str(args.device) != "cpu"
    fp16_kwargs = {"quantize": 16} if (use_half and hasattr(DEFAULT_CFG, "quantize")) else ({"half": use_half} if not hasattr(DEFAULT_CFG, "quantize") else {})

    cap = cv2.VideoCapture(str(Path(args.input).resolve()))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = int(round(args.max_seconds * fps)) if args.max_seconds > 0 else total_frames

    tracker = FootballVideoTracker(
        FootballTrackerConfig(
            frame_width=width,
            frame_height=height,
            ball=BallTrackerConfig(
                frame_width=width,
                frame_height=height,
                max_coast_frames=args.max_interp_gap,
                max_interp_gap=args.max_interp_gap,
            ),
            person=ByteTrackConfig(
                high_thresh=max(0.35, args.conf_person),
                low_thresh=0.12,
                new_track_thresh=max(0.40, args.conf_person),
            ),
        )
    )

    # Pass 1: Detect & track all frames (store lightweight frame metadata; re-read video in pass 2 to render exact 1-5f interpolations)
    base_conf = max(0.01, min(args.conf_ball, 0.12))
    idx = 0
    t_start = time.perf_counter()
    pbar = tqdm(total=max_frames if max_frames > 0 else None, desc="Track Pass 1 (Detect+Kalman)", unit="f")
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames > 0 and idx >= max_frames):
            break
        t0 = time.perf_counter()
        res = model.predict(
            source=frame,
            imgsz=args.imgsz,
            conf=base_conf,
            device=args.device,
            agnostic_nms=False,
            verbose=False,
            **fp16_kwargs,
        )[0]
        total_ms = (time.perf_counter() - t0) * 1000.0
        infer_ms = float((getattr(res, "speed", None) or {}).get("inference", total_ms))

        dets: list[TrackBox] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.detach().cpu().numpy()
            confs = res.boxes.conf.detach().cpu().numpy()
            clss = res.boxes.cls.detach().cpu().numpy().astype(int)
            for (x1, y1, x2, y2), sc, cid in zip(xyxy, confs, clss):
                sc_f = float(sc)
                if cid == 0 and sc_f >= args.conf_ball:
                    dets.append(TrackBox(float(x1), float(y1), float(x2), float(y2), 0, "ball", sc_f))
                elif cid == 1 and sc_f >= 0.12:
                    dets.append(TrackBox(float(x1), float(y1), float(x2), float(y2), 1, "person", sc_f))

        tracker.update_frame(idx, dets, infer_ms=infer_ms, total_ms=total_ms)
        idx += 1
        pbar.update(1)
    pbar.close()

    tracked_frames, stats = tracker.finalize_sequence()

    # Pass 2: Render annotated video with finalized 1-5 frame ball interpolation
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode, writer_obj, stream_obj, w_even, h_even = _open_writer(out_path, width, height, fps)

    trail: deque[tuple[float, float, str]] = deque(maxlen=18)
    missed_streak = 0
    rows = []

    for tf in tqdm(tracked_frames, desc="Track Pass 2 (Render MP4)", unit="f"):
        ok, frame = cap.read()
        if not ok:
            break
        if tf.ball is not None:
            trail.append((tf.ball.cx, tf.ball.cy, tf.ball.state))
            missed_streak = 0
        else:
            missed_streak += 1
            if missed_streak >= 6:
                trail.clear()

        vis = draw_tracked_frame(frame, tf, list(trail))
        if vis.shape[1] != w_even or vis.shape[0] != h_even:
            vis = cv2.resize(vis, (w_even, h_even), interpolation=cv2.INTER_AREA)
        if mode == "pyav":
            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            for pkt in stream_obj.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                writer_obj.mux(pkt)
        else:
            writer_obj.write(vis)

        rows.append(
            {
                "frame": tf.frame_idx + 1,
                "ball_state": tf.ball.state if tf.ball else "none",
                "ball_conf": round(tf.ball.conf, 4) if tf.ball else 0.0,
                "ball_cx": round(tf.ball.cx, 1) if tf.ball else None,
                "ball_cy": round(tf.ball.cy, 1) if tf.ball else None,
                "person_count": len(tf.persons),
                "rejected_fp_balls": tf.rejected_fp_balls,
                "infer_ms": round(tf.infer_ms, 2),
            }
        )

    cap.release()
    if mode == "pyav":
        for pkt in stream_obj.encode():
            writer_obj.mux(pkt)
        writer_obj.close()
    else:
        writer_obj.release()

    if args.csv_out:
        pd.DataFrame(rows).to_csv(Path(args.csv_out).resolve(), index=False)

    stats["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    stats["output_path"] = str(out_path)
    print("\n================ TASK 2 TRACKING SUMMARY ================")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
