"""Inference, rendering, and H.264 video processing engine for the Football AI Streamlit Demo.

Uses the promoted YOLO26n E2 model (`modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt`)
with dual-threshold post-processing (`conf_ball` and `conf_person` separated, `agnostic_nms=False`),
plus optional E0 COCO Zero-Shot comparison (`modeling/models/pretrained/yolo26n.pt`).
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str((REPO_ROOT / "modeling" / ".ultralytics").resolve()))

import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    import av
except Exception:  # pragma: no cover
    av = None

DEFAULT_E2_WEIGHTS = REPO_ROOT / "modeling" / "models" / "final_e2_yolo26n_1280_ep28_best_ball.pt"
DEFAULT_E0_WEIGHTS = REPO_ROOT / "modeling" / "models" / "pretrained" / "yolo26n.pt"
VALID_IMAGES_DIR = REPO_ROOT / "modeling" / "data" / "processed" / "SoccerNet_v3_H250" / "valid" / "images"

DEMO_PRESET_SAMPLES: list[tuple[str, str]] = [
    (
        "1. Live 1080p — Bóng siêu nhỏ góc rộng (RealMadrid vs Napoli)",
        "europe_uefa-champions-league_2016-2017_2017-02-15-22-45RealMadrid3-1Napoli_1.jpg",
    ),
    (
        "2. Bóng dính chân cầu thủ (Chelsea vs Swansea)",
        "england_epl_2015-2016_2015-08-08-19-30Chelsea2-2Swansea_17.jpg",
    ),
    (
        "3. Bóng Motion-Blur + Thủ môn bay ngang (Villarreal vs RealMadrid)",
        "spain_laliga_2016-2017_2017-02-26-22-45Villarreal2-3RealMadrid_26_3.jpg",
    ),
    (
        "4. Khung hình âm 0-Ball — Chống báo nhầm (Arsenal vs Southampton)",
        "england_epl_2016-2017_2016-09-10-17-00Arsenal2-1Southampton_18.jpg",
    ),
]

CLASS_NAMES = {0: "ball", 1: "person"}
COCO_TO_FOOTBALL = {32: 0, 0: 1}  # sports ball -> 0 (ball), person -> 1 (person)


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    cls_id: int
    cls_name: str
    conf: float

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)


@dataclass
class FrameResult:
    detections: list[Detection]
    infer_ms: float
    total_ms: float

    @property
    def balls(self) -> list[Detection]:
        return [d for d in self.detections if d.cls_id == 0]

    @property
    def persons(self) -> list[Detection]:
        return [d for d in self.detections if d.cls_id == 1]

    @property
    def top_ball_conf(self) -> float:
        return max((b.conf for b in self.balls), default=0.0)


def get_device_info() -> tuple[str, str]:
    """Return (device_arg, human_label)."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return "0", f"{name} ({vram_gb:.1f} GB VRAM · FP16)"
    return "cpu", "CPU (FP32)"


def get_available_demo_samples() -> list[tuple[str, Path]]:
    """Return existing preset validation images for one-click classroom demo."""
    out: list[tuple[str, Path]] = []
    if not VALID_IMAGES_DIR.exists():
        return out
    for label, fname in DEMO_PRESET_SAMPLES:
        p = VALID_IMAGES_DIR / fname
        if p.exists():
            out.append((label, p))
    return out


def load_yolo_model(weights_path: Path) -> YOLO:
    if not weights_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file trọng số: {weights_path}")
    return YOLO(str(weights_path))


def predict_frame(
    model: YOLO,
    frame_bgr: np.ndarray,
    *,
    imgsz: int = 1280,
    conf_ball: float = 0.20,
    conf_person: float = 0.25,
    is_coco_zero_shot: bool = False,
    top1_ball_only: bool = False,
    device: str | None = None,
) -> FrameResult:
    """Run single-frame detection with class-separated thresholds and agnostic_nms=False."""
    if device is None:
        device, _ = get_device_info()
    use_half = device != "cpu"
    base_conf = max(0.01, min(float(conf_ball), float(conf_person)))

    t0 = time.perf_counter()
    results = model.predict(
        source=frame_bgr,
        imgsz=int(imgsz),
        conf=base_conf,
        agnostic_nms=False,
        device=device,
        quantize=16 if use_half else 32,
        verbose=False,
    )
    t1 = time.perf_counter()

    r = results[0]
    speed = getattr(r, "speed", None) or {}
    infer_ms = float(speed.get("inference", (t1 - t0) * 1000.0))
    total_ms = (t1 - t0) * 1000.0

    balls: list[Detection] = []
    persons: list[Detection] = []

    boxes = r.boxes
    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)

        for (x1, y1, x2, y2), conf, raw_cls in zip(xyxy, confs, clss):
            if is_coco_zero_shot:
                if int(raw_cls) not in COCO_TO_FOOTBALL:
                    continue
                cls_id = COCO_TO_FOOTBALL[int(raw_cls)]
            else:
                cls_id = int(raw_cls)
                if cls_id not in CLASS_NAMES:
                    continue

            conf_f = float(conf)
            if cls_id == 0 and conf_f >= conf_ball:
                balls.append(
                    Detection(float(x1), float(y1), float(x2), float(y2), 0, "ball", conf_f)
                )
            elif cls_id == 1 and conf_f >= conf_person:
                persons.append(
                    Detection(float(x1), float(y1), float(x2), float(y2), 1, "person", conf_f)
                )

    balls.sort(key=lambda d: d.conf, reverse=True)
    persons.sort(key=lambda d: d.conf, reverse=True)
    if top1_ball_only and len(balls) > 1:
        balls = balls[:1]

    return FrameResult(detections=persons + balls, infer_ms=infer_ms, total_ms=total_ms)


def draw_detections(
    frame_bgr: np.ndarray,
    result: FrameResult,
    *,
    show_person_labels: bool = False,
    show_ball_zoom: bool = True,
    ball_trail: list[tuple[float, float]] | None = None,
    banner_text: str | None = None,
) -> np.ndarray:
    """Draw clean broadcast-style boxes, optional ball trajectory trail, and 4x ball zoom inset."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    scale = max(0.45, min(1.0, w / 1280.0))
    box_thick = max(2, int(round(2.0 * scale)))

    # 1. Draw ball trail first (under boxes)
    if ball_trail and len(ball_trail) >= 2:
        n_pts = len(ball_trail)
        for i in range(1, n_pts):
            p1 = (int(round(ball_trail[i - 1][0])), int(round(ball_trail[i - 1][1])))
            p2 = (int(round(ball_trail[i][0])), int(round(ball_trail[i][1])))
            # Skip huge teleport jumps (camera cut / false jump)
            if np.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 0.25 * max(w, h):
                continue
            alpha = i / float(n_pts)
            color = (0, int(140 + 115 * alpha), 255)  # amber -> bright yellow-orange
            thick = max(1, int(round(1.5 + 3.5 * alpha * scale)))
            cv2.line(canvas, p1, p2, color, thick, cv2.LINE_AA)

    # 2. Draw persons (emerald green)
    person_color = (85, 200, 40)  # BGR green
    for d in result.persons:
        p1 = (max(0, int(round(d.x1))), max(0, int(round(d.y1))))
        p2 = (min(w - 1, int(round(d.x2))), min(h - 1, int(round(d.y2))))
        cv2.rectangle(canvas, p1, p2, person_color, box_thick)
        if show_person_labels:
            lbl = f"{d.conf:.2f}"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, 1)
            ty = max(th + 4, p1[1] - 2)
            cv2.rectangle(canvas, (p1[0], ty - th - 4), (p1[0] + tw + 6, ty + 2), person_color, -1)
            cv2.putText(
                canvas,
                lbl,
                (p1[0] + 3, ty - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45 * scale,
                (10, 20, 10),
                1,
                cv2.LINE_AA,
            )

    # 3. Draw balls (vibrant orange-red with yellow outer highlight for high visibility)
    for d in result.balls:
        p1 = (max(0, int(round(d.x1))), max(0, int(round(d.y1))))
        p2 = (min(w - 1, int(round(d.x2))), min(h - 1, int(round(d.y2))))
        cv2.rectangle(canvas, (max(0, p1[0] - 1), max(0, p1[1] - 1)), (min(w - 1, p2[0] + 1), min(h - 1, p2[1] + 1)), (0, 235, 255), box_thick + 2)
        cv2.rectangle(canvas, p1, p2, (25, 60, 255), box_thick + 1)

        lbl = f"ball {d.conf:.2f}"
        font_sc = 0.62 * scale
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, font_sc, 2)
        ty = max(th + 8, p1[1] - 6)
        tx = min(max(0, p1[0]), max(0, w - tw - 10))
        cv2.rectangle(canvas, (tx, ty - th - 6), (tx + tw + 8, ty + 2), (20, 45, 220), -1)
        cv2.putText(
            canvas,
            lbl,
            (tx + 4, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_sc,
            (255, 255, 255),
            max(1, int(round(1.8 * scale))),
            cv2.LINE_AA,
        )

    # 4. Optional 4x Ball Zoom Inset in top-right corner
    if show_ball_zoom and result.balls:
        best_ball = result.balls[0]
        inset_sz = max(110, min(200, int(round(min(w, h) * 0.24))))
        half_crop = max(24, int(round(max(best_ball.width, best_ball.height) * 1.4)))
        cx, cy = int(round(best_ball.cx)), int(round(best_ball.cy))
        x1 = max(0, min(w - 2 * half_crop, cx - half_crop))
        y1 = max(0, min(h - 2 * half_crop, cy - half_crop))
        x2 = min(w, x1 + 2 * half_crop)
        y2 = min(h, y1 + 2 * half_crop)
        if x2 - x1 >= 8 and y2 - y1 >= 8:
            crop = frame_bgr[y1:y2, x1:x2]
            zoom = cv2.resize(crop, (inset_sz, inset_sz), interpolation=cv2.INTER_CUBIC)
            # Draw relative ball box inside zoom inset
            sx = inset_sz / float(x2 - x1)
            sy = inset_sz / float(y2 - y1)
            bx1 = int(round((best_ball.x1 - x1) * sx))
            by1 = int(round((best_ball.y1 - y1) * sy))
            bx2 = int(round((best_ball.x2 - x1) * sx))
            by2 = int(round((best_ball.y2 - y1) * sy))
            cv2.rectangle(zoom, (bx1, by1), (bx2, by2), (25, 60, 255), 2)

            margin = 14
            top_offset = 44 if banner_text else margin
            ix2 = w - margin
            ix1 = max(0, ix2 - inset_sz)
            iy1 = min(h - inset_sz - 24, top_offset)
            iy2 = iy1 + inset_sz
            if ix1 >= 0 and iy1 >= 0 and iy2 + 22 <= h:
                canvas[iy1:iy2, ix1:ix2] = zoom
                cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), (0, 235, 255), 2)
                cv2.rectangle(canvas, (ix1, iy2), (ix2, iy2 + 22), (15, 23, 42), -1)
                cv2.putText(
                    canvas,
                    f"ZOOM BALL ({best_ball.conf:.2f})",
                    (ix1 + 6, iy2 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (110, 231, 183),
                    1,
                    cv2.LINE_AA,
                )

    # 5. Optional clean status banner on top
    if banner_text:
        bar_h = max(30, int(round(34 * scale)))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
        cv2.putText(
            canvas,
            banner_text,
            (12, int(round(bar_h * 0.70))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58 * scale,
            (248, 250, 252),
            max(1, int(round(1.6 * scale))),
            cv2.LINE_AA,
        )

    return canvas


class _VideoWriterWrapper:
    """Browser-compatible H.264 MP4 writer via PyAV (with OpenCV fallback)."""

    def __init__(self, out_path: Path, width: int, height: int, fps: float) -> None:
        self.out_path = out_path
        # H.264 yuv420p requires even width & height
        self.w = width - (width % 2)
        self.h = height - (height % 2)
        self.fps = max(1.0, float(fps))
        self.mode = "opencv"
        self._container = None
        self._stream = None
        self._cv_writer = None

        if av is not None:
            try:
                container = av.open(str(out_path), mode="w")
                from fractions import Fraction

                fps_frac = Fraction(self.fps).limit_denominator(1000)
                stream = container.add_stream("libx264", rate=fps_frac)
                stream.width = self.w
                stream.height = self.h
                stream.pix_fmt = "yuv420p"
                stream.options = {"crf": "23", "preset": "veryfast"}
                self._container = container
                self._stream = stream
                self.mode = "pyav_h264"
            except Exception:
                if self._container is not None:
                    try:
                        self._container.close()
                    except Exception:
                        pass
                self._container = None
                self._stream = None

        if self.mode == "opencv":
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(str(out_path), fourcc, self.fps, (self.w, self.h))

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1] != self.w or frame_bgr.shape[0] != self.h:
            frame_bgr = cv2.resize(frame_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        if self.mode == "pyav_h264" and self._container is not None and self._stream is not None:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            av_frame = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
            for packet in self._stream.encode(av_frame):
                self._container.mux(packet)
        elif self._cv_writer is not None:
            self._cv_writer.write(frame_bgr)

    def close(self) -> None:
        if self.mode == "pyav_h264" and self._container is not None and self._stream is not None:
            for packet in self._stream.encode():
                self._container.mux(packet)
            self._container.close()
            self._container = None
        elif self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def process_video(
    model: YOLO,
    input_path: Path,
    output_path: Path,
    *,
    imgsz: int = 1280,
    conf_ball: float = 0.20,
    conf_person: float = 0.25,
    is_coco_zero_shot: bool = False,
    top1_ball_only: bool = True,
    show_person_labels: bool = False,
    show_ball_zoom: bool = True,
    show_ball_trail: bool = True,
    frame_stride: int = 1,
    max_seconds: float = 0.0,
    device: str | None = None,
    progress_cb: Callable[[int, int, np.ndarray | None, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run detection across a video file and export a browser-playable H.264 MP4 + frame stats."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở file video: {input_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if src_fps <= 0 or src_fps > 240:
        src_fps = 25.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    stride = max(1, int(frame_stride))
    max_src_frames = int(round(max_seconds * src_fps)) if max_seconds > 0 else 0
    effective_src_frames = total_src_frames
    if max_src_frames > 0 and (effective_src_frames <= 0 or max_src_frames < effective_src_frames):
        effective_src_frames = max_src_frames
    target_processed = max(1, (effective_src_frames + stride - 1) // stride) if effective_src_frames > 0 else 0

    out_fps = src_fps / float(stride)
    writer = _VideoWriterWrapper(output_path, src_w, src_h, out_fps)

    trail: deque[tuple[float, float]] = deque(maxlen=16)
    records: list[dict[str, Any]] = []
    infer_times: list[float] = []
    total_times: list[float] = []

    src_idx = 0
    proc_idx = 0
    missed_streak = 0
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if max_src_frames > 0 and src_idx >= max_src_frames:
                break

            if src_idx % stride == 0:
                res = predict_frame(
                    model,
                    frame_bgr,
                    imgsz=imgsz,
                    conf_ball=conf_ball,
                    conf_person=conf_person,
                    is_coco_zero_shot=is_coco_zero_shot,
                    top1_ball_only=top1_ball_only,
                    device=device,
                )
                if res.balls:
                    trail.append((res.balls[0].cx, res.balls[0].cy))
                    missed_streak = 0
                else:
                    missed_streak += 1
                    if missed_streak >= 6:
                        trail.clear()

                fps_now = 1000.0 / max(1e-3, res.total_ms)
                banner = (
                    f"Frame {src_idx + 1} | Ball: {len(res.balls)} "
                    f"({res.top_ball_conf:.2f}) | Person: {len(res.persons)} | "
                    f"{res.infer_ms:.1f} ms ({fps_now:.1f} FPS)"
                )
                vis = draw_detections(
                    frame_bgr,
                    res,
                    show_person_labels=show_person_labels,
                    show_ball_zoom=show_ball_zoom,
                    ball_trail=list(trail) if show_ball_trail else None,
                    banner_text=banner,
                )
                writer.write(vis)

                proc_idx += 1
                infer_times.append(res.infer_ms)
                total_times.append(res.total_ms)
                records.append(
                    {
                        "frame": src_idx + 1,
                        "time_sec": round(src_idx / src_fps, 2),
                        "ball_count": len(res.balls),
                        "ball_conf": round(res.top_ball_conf, 3),
                        "person_count": len(res.persons),
                        "infer_ms": round(res.infer_ms, 2),
                    }
                )

                if progress_cb is not None and (proc_idx == 1 or proc_idx % 5 == 0 or (target_processed and proc_idx >= target_processed)):
                    preview_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                    progress_cb(
                        proc_idx,
                        target_processed or proc_idx,
                        preview_rgb,
                        {
                            "avg_fps": 1000.0 / max(1e-3, float(np.mean(total_times))),
                            "ball_frames": sum(1 for r in records if r["ball_count"] > 0),
                            "avg_persons": float(np.mean([r["person_count"] for r in records])),
                        },
                    )
            src_idx += 1
    finally:
        cap.release()
        writer.close()

    elapsed = time.perf_counter() - t_start
    ball_frames = sum(1 for r in records if r["ball_count"] > 0)
    return {
        "output_path": output_path,
        "encoder": writer.mode,
        "source_fps": src_fps,
        "output_fps": out_fps,
        "resolution": f"{writer.w}×{writer.h}",
        "processed_frames": proc_idx,
        "ball_detected_frames": ball_frames,
        "ball_presence_pct": (100.0 * ball_frames / proc_idx) if proc_idx else 0.0,
        "avg_persons": float(np.mean([r["person_count"] for r in records])) if records else 0.0,
        "avg_infer_ms": float(np.mean(infer_times)) if infer_times else 0.0,
        "avg_fps": (1000.0 / float(np.mean(total_times))) if total_times else 0.0,
        "elapsed_sec": elapsed,
        "records": records,
    }
