"""Streamlit Demo Interface — Football Object Detection & Task 2 Tracking (Image & Video).

Run from workspace root:
    streamlit run frontend/app.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

_FRONTEND_DIR = str(Path(__file__).resolve().parent)
if _FRONTEND_DIR not in sys.path:
    sys.path.insert(0, _FRONTEND_DIR)

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from inference import (
    DEFAULT_E0_WEIGHTS,
    DEFAULT_E2_WEIGHTS,
    REPO_ROOT,
    draw_detections,
    get_available_demo_samples,
    get_device_info,
    load_yolo_model,
    predict_frame,
    process_video,
)

METADATA_PATH = REPO_ROOT / "modeling" / "models" / "model_metadata.json"

st.set_page_config(
    page_title="Football AI — Detection & Tracking (YOLO26n + ByteTrack/Kalman)",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .hero-banner {
        background: linear-gradient(125deg, #0B132B 0%, #102542 58%, #0D3B3E 100%);
        color: #F8FAFC;
        padding: 1.15rem 1.5rem;
        border-radius: 14px;
        margin-bottom: 1.0rem;
        border: 1px solid rgba(52, 211, 153, 0.35);
      }
      .hero-banner h1 {
        font-size: 1.55rem;
        font-weight: 800;
        margin: 0 0 0.3rem 0;
        color: #FFFFFF;
      }
      .hero-banner p {
        margin: 0;
        font-size: 0.94rem;
        color: #CBD5E1;
      }
      .hero-pills {
        display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.65rem;
      }
      .hero-pill {
        background: rgba(16, 185, 129, 0.20);
        border: 1px solid rgba(52, 211, 153, 0.45);
        color: #A7F3D0;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
      }
      .hero-pill-blue {
        background: rgba(56, 189, 248, 0.18);
        border: 1px solid rgba(125, 211, 252, 0.4);
        color: #BAE6FD;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Đang nạp trọng số mô hình YOLO26n...")
def get_cached_model(weights_str: str):
    return load_yolo_model(Path(weights_str))


@st.cache_data
def load_metadata() -> dict:
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


def bgr_to_jpeg_bytes(frame_bgr: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Không thể mã hóa ảnh kết quả.")
    return buf.tobytes()


def main() -> None:
    device_arg, device_label = get_device_info()
    meta = load_metadata()
    test_m = meta.get("held_out_test_metrics_2692_imgs_frozen_val_conf_0_20", {})
    ap50_str = f"{test_m.get('ball_ap50', 0.6660):.4f}"
    ap11_str = f"{test_m.get('ball_ap11', 0.6576):.4f}"
    rec5_str = f"{test_m.get('ball_center_r5_recall', 0.7827) * 100:.2f}%"

    # Header
    st.markdown(
        f"""
        <div class="hero-banner">
          <h1>⚽ Football AI — Phát hiện &amp; Theo dõi Cầu thủ · Quả bóng (YOLO26n + ByteTrack/Kalman)</h1>
          <p>Đồ án Học sâu · Nhóm 8 · Suy luận <strong>Ảnh (hỗ trợ 3-View WBF TTA)</strong> và <strong>Video Tracking (ByteTrack + Ball Kalman &amp; nội suy 1–5 frame)</strong></p>
          <div class="hero-pills">
            <span class="hero-pill">Model: E2 YOLO26n Ep 50 ({DEFAULT_E2_WEIGHTS.name})</span>
            <span class="hero-pill hero-pill-blue">Test Ball AP@0.5: {ap50_str} · AP11: {ap11_str} · Recall r=5px: {rec5_str}</span>
            <span class="hero-pill hero-pill-blue">Thiết bị: {device_label}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Cấu hình Suy luận")

        model_choices: dict[str, tuple[Path, bool, int]] = {}
        if DEFAULT_E2_WEIGHTS.exists():
            model_choices["E2 Final (Ep 50) — YOLO26n @ 1280 (Khuyên dùng)"] = (DEFAULT_E2_WEIGHTS, False, 1280)
        if DEFAULT_E0_WEIGHTS.exists():
            model_choices["E0 Baseline — YOLO26n COCO (Zero-Shot)"] = (DEFAULT_E0_WEIGHTS, True, 640)

        if not model_choices:
            st.error("Không tìm thấy file trọng số trong `modeling/models/`.")
            st.stop()

        selected_model_name = st.selectbox("Mô hình chính", list(model_choices.keys()), index=0)
        weights_path, is_coco_zero_shot, default_imgsz = model_choices[selected_model_name]

        imgsz_options = [1536, 1408, 1280, 960, 640]
        imgsz = st.select_slider(
            "Độ phân giải đầu vào (imgsz)",
            options=imgsz_options,
            value=default_imgsz,
            help="1280: cân bằng (~28 FPS). 1408/1536: tăng +1.4%–1.9% Ball AP không cần train lại (~24–30 FPS).",
        )

        st.divider()
        st.subheader("🎯 Ngưỡng tin cậy tách riêng lớp")
        conf_ball = st.slider(
            "Ngưỡng quả bóng (conf_ball)",
            min_value=0.05,
            max_value=0.80,
            value=0.25,
            step=0.05,
            help="0.25: tối ưu cho single-scale (Ep 50). 0.20: tối ưu khi bật 3-View WBF TTA.",
        )
        conf_person = st.slider(
            "Ngưỡng cầu thủ (conf_person)",
            min_value=0.10,
            max_value=0.85,
            value=0.25,
            step=0.05,
        )
        top1_ball_only = st.checkbox(
            "Chỉ giữ 1 quả bóng tự tin nhất / frame",
            value=True,
            help="Hữu ích cho khung hình trận đấu thực tế (chỉ có 1 bóng trong cuộc) để giảm báo nhầm.",
        )

        st.divider()
        st.subheader("🎨 Tùy chọn Hiển thị")
        show_ball_zoom = st.checkbox("Phóng to 4× vùng bóng (Zoom Inset)", value=True)
        show_ball_trail = st.checkbox("Vẽ đuôi quỹ đạo bóng (Video)", value=True)
        show_person_ids = st.checkbox("Hiện mã ID cầu thủ (ByteTrack)", value=True)
        show_person_labels = st.checkbox("Hiện điểm tin cậy trên cầu thủ", value=False)

        if meta:
            with st.expander("📋 Thông số mô hình chốt E2 (Ep 50)", expanded=False):
                st.caption(
                    f"- **Trọng số:** `{meta.get('model_file', 'N/A')}`\n"
                    f"- **Tham số:** `2.39M` fused (nhẹ hơn 20.5% vs YOLOv8n)\n"
                    f"- **Held-Out Test (`2,692` ảnh · `tta_ms_hflip_1280_1536` @ `conf=0.20`):**\n"
                    f"  - Ball AP@0.5: `{test_m.get('ball_ap50', 0.6660):.4f}` · AP11: `{test_m.get('ball_ap11', 0.6576):.4f}`\n"
                    f"  - Ball Recall (r=5px): `{test_m.get('ball_center_r5_recall', 0.7827)*100:.2f}%` · F1: `{test_m.get('ball_center_r5_f1', 0.8150)*100:.2f}%`\n"
                    f"  - Person AP@0.5: `{test_m.get('person_ap50', 0.9728):.4f}` · COCO mAP: `{test_m.get('person_ap50_95', 0.7254):.4f}`\n"
                    f"- **Hậu xử lý:** `agnostic_nms = False` (bảo vệ bóng dính chân)"
                )

    model = get_cached_model(str(weights_path))

    tab_img, tab_vid = st.tabs(["🖼️ Suy luận Ảnh (Image)", "🎬 Tracking Video (ByteTrack + Kalman)"])

    # =========================================================================
    # TAB 1: IMAGE INFERENCE
    # =========================================================================
    with tab_img:
        presets = get_available_demo_samples()
        src_col1, src_col2, src_col3 = st.columns([2, 1, 1])
        with src_col1:
            source_mode = st.radio(
                "Nguồn ảnh đầu vào",
                ["Tải ảnh lên từ máy", "Chọn ảnh mẫu thực tế từ dự án (Demo nhanh)"],
                horizontal=True,
                index=1 if presets else 0,
            )
        with src_col2:
            use_tta_3view = st.checkbox(
                "Bật 3-View WBF TTA (Độ chính xác cao nhất)",
                value=False,
                disabled=is_coco_zero_shot,
                help="Ghép 1280 gốc + 1280 lật ngang + 1536 gốc bằng class-wise WBF (+3.0% Ball AP@0.5 trên Val). Nên dùng conf_ball=0.20.",
            )
        with src_col3:
            can_compare = DEFAULT_E0_WEIGHTS.exists() and DEFAULT_E2_WEIGHTS.exists()
            compare_e0_e2 = st.checkbox(
                "So sánh E0 (Gốc) vs E2 (Chốt)",
                value=False,
                disabled=not can_compare,
                help="Chạy song song mô hình COCO chưa fine-tune (E0) và mô hình chốt (E2 Ep 50) trên cùng ảnh.",
            )

        frame_bgr: np.ndarray | None = None
        img_name = "demo_result"

        if source_mode == "Tải ảnh lên từ máy":
            uploaded_img = st.file_uploader(
                "Chọn file ảnh trận đấu (.jpg, .jpeg, .png, .webp)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded_img is not None:
                pil_img = Image.open(uploaded_img).convert("RGB")
                frame_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                img_name = Path(uploaded_img.name).stem
        else:
            if not presets:
                st.info("Chưa có bộ ảnh mẫu cục bộ — hãy chọn chế độ **Tải ảnh lên từ máy**.")
            else:
                preset_map = {lbl: p for lbl, p in presets}
                chosen_lbl = st.selectbox("Chọn 1 trong 4 tình huống thực tế tiêu biểu", list(preset_map.keys()))
                chosen_path = preset_map[chosen_lbl]
                frame_bgr = cv2.imread(str(chosen_path))
                img_name = chosen_path.stem

        if frame_bgr is None:
            st.info("👆 Hãy tải lên một bức ảnh trận đấu bóng đá (hoặc chọn ảnh mẫu có sẵn) để chạy phát hiện.")
        else:
            eff_conf_ball = 0.20 if (use_tta_3view and conf_ball == 0.25) else conf_ball
            if compare_e0_e2 and can_compare:
                m_e0 = get_cached_model(str(DEFAULT_E0_WEIGHTS))
                m_e2 = get_cached_model(str(DEFAULT_E2_WEIGHTS))
                with st.spinner("Đang chạy so sánh song song E0 (640) vs E2 Ep 50..."):
                    res_e0 = predict_frame(
                        m_e0,
                        frame_bgr,
                        imgsz=640,
                        conf_ball=conf_ball,
                        conf_person=conf_person,
                        is_coco_zero_shot=True,
                        top1_ball_only=top1_ball_only,
                        device=device_arg,
                    )
                    res_e2 = predict_frame(
                        m_e2,
                        frame_bgr,
                        imgsz=imgsz,
                        conf_ball=eff_conf_ball,
                        conf_person=conf_person,
                        is_coco_zero_shot=False,
                        top1_ball_only=top1_ball_only,
                        use_tta_3view=use_tta_3view,
                        device=device_arg,
                    )

                mode_tag = "3-View TTA" if use_tta_3view else f"@{imgsz}"
                vis_e0 = draw_detections(
                    frame_bgr,
                    res_e0,
                    show_person_labels=show_person_labels,
                    show_ball_zoom=show_ball_zoom,
                    banner_text=f"E0 Baseline COCO @ 640 | Ball: {len(res_e0.balls)} | Person: {len(res_e0.persons)} | {res_e0.infer_ms:.1f} ms",
                )
                vis_e2 = draw_detections(
                    frame_bgr,
                    res_e2,
                    show_person_labels=show_person_labels,
                    show_ball_zoom=show_ball_zoom,
                    banner_text=f"E2 Ep 50 ({mode_tag}) | Ball: {len(res_e2.balls)} | Person: {len(res_e2.persons)} | {res_e2.infer_ms:.1f} ms",
                )

                c1, c2 = st.columns(2)
                with c1:
                    st.subheader("Trước Fine-tune — E0 (COCO Zero-Shot)")
                    st.image(cv2.cvtColor(vis_e0, cv2.COLOR_BGR2RGB), width="stretch")
                    st.caption(
                        f"Bóng: **{len(res_e0.balls)}** (max conf `{res_e0.top_ball_conf:.2f}`) · "
                        f"Cầu thủ: **{len(res_e0.persons)}** · Tốc độ: `{res_e0.infer_ms:.1f} ms`"
                    )
                with c2:
                    st.subheader(f"Sau Fine-tune — E2 Ep 50 ({mode_tag})")
                    st.image(cv2.cvtColor(vis_e2, cv2.COLOR_BGR2RGB), width="stretch")
                    st.caption(
                        f"Bóng: **{len(res_e2.balls)}** (max conf `{res_e2.top_ball_conf:.2f}`) · "
                        f"Cầu thủ: **{len(res_e2.persons)}** · Tốc độ: `{res_e2.infer_ms:.1f} ms`"
                    )

                st.download_button(
                    label="⬇️ Tải ảnh kết quả E2 (.jpg)",
                    data=bgr_to_jpeg_bytes(vis_e2),
                    file_name=f"{img_name}_e2_detected.jpg",
                    mime="image/jpeg",
                )
            else:
                with st.spinner("Đang chạy nhận diện cầu thủ và quả bóng..."):
                    res = predict_frame(
                        model,
                        frame_bgr,
                        imgsz=imgsz,
                        conf_ball=eff_conf_ball,
                        conf_person=conf_person,
                        is_coco_zero_shot=is_coco_zero_shot,
                        top1_ball_only=top1_ball_only,
                        use_tta_3view=use_tta_3view,
                        device=device_arg,
                    )
                mode_tag = "3-View TTA" if use_tta_3view else f"@{imgsz}"
                vis = draw_detections(
                    frame_bgr,
                    res,
                    show_person_labels=show_person_labels,
                    show_ball_zoom=show_ball_zoom,
                    banner_text=(
                        f"YOLO26n ({mode_tag}) | Ball: {len(res.balls)} "
                        f"({res.top_ball_conf:.2f}) | Person: {len(res.persons)} | "
                        f"{res.infer_ms:.1f} ms"
                    ),
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("⚽ Quả bóng phát hiện", len(res.balls))
                m2.metric("🏃 Cầu thủ / Người", len(res.persons))
                m3.metric("🎯 Độ tự tin bóng", f"{res.top_ball_conf:.2f}" if res.balls else "—")
                fps_est = 1000.0 / max(1e-3, res.total_ms)
                m4.metric("⚡ Thời gian suy luận", f"{res.infer_ms:.1f} ms", f"~{fps_est:.1f} FPS")

                st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), width="stretch")

                dl_col, tbl_col = st.columns([1, 2])
                with dl_col:
                    st.download_button(
                        label="⬇️ Tải ảnh đã vẽ khung (.jpg)",
                        data=bgr_to_jpeg_bytes(vis),
                        file_name=f"{img_name}_detected.jpg",
                        mime="image/jpeg",
                    )
                with tbl_col:
                    with st.expander(f"📊 Chi tiết {len(res.detections)} khung bao phát hiện được", expanded=False):
                        if res.detections:
                            df = pd.DataFrame(
                                [
                                    {
                                        "Lớp": d.cls_name,
                                        "Độ tin cậy": round(d.conf, 3),
                                        "x1": int(round(d.x1)),
                                        "y1": int(round(d.y1)),
                                        "x2": int(round(d.x2)),
                                        "y2": int(round(d.y2)),
                                        "Kích thước (px)": f"{int(round(d.width))}×{int(round(d.height))}",
                                    }
                                    for d in res.detections
                                ]
                            )
                            st.dataframe(df, width="stretch", hide_index=True)
                        else:
                            st.write("Không phát hiện đối tượng nào vượt ngưỡng đã chọn.")

    # =========================================================================
    # TAB 2: VIDEO INFERENCE + TASK 2 TRACKING
    # =========================================================================
    with tab_vid:
        st.caption(
            "Tải lên clip bóng đá (.mp4, .mov, .avi, .mkv). Khi bật **Task 2 Tracking**, hệ thống kết hợp "
            "**ByteTrack** (giữ ID cầu thủ ổn định) và **Ball Kalman Filter + nội suy 1–5 frame** "
            "(bù bóng bị che khuất sau cầu thủ và tự lọc báo nhầm đơn khung như găng tay thủ môn)."
        )
        uploaded_vid = st.file_uploader(
            "Chọn file video bóng đá",
            type=["mp4", "mov", "avi", "mkv"],
        )

        tcol1, tcol2 = st.columns([2, 1])
        with tcol1:
            enable_tracking = st.checkbox(
                "🛰️ Bật Task 2 Tracking (ByteTrack + Ball Kalman & nội suy mất bóng 1–5 frame)",
                value=True,
                help="Khung bóng phát hiện trực tiếp màu đỏ-cam; khung bóng nội suy khi bị che màu xanh cyan.",
            )
        with tcol2:
            max_interp_gap = st.slider(
                "Nội suy tối đa (frame bị che)",
                min_value=1,
                max_value=5,
                value=5,
                disabled=not enable_tracking,
            )

        vcol1, vcol2 = st.columns(2)
        with vcol1:
            max_seconds = st.number_input(
                "Giới hạn thời lượng xử lý (giây, nhập 0 = toàn bộ video)",
                min_value=0,
                max_value=600,
                value=15,
                step=5,
                help="Khi demo trực tiếp trên lớp, giới hạn 10–20 giây giúp xử lý xong rất nhanh.",
            )
        with vcol2:
            frame_stride = st.selectbox(
                "Bước nhảy khung hình (Frame Stride)",
                options=[1, 2, 3],
                index=0,
                format_func=lambda x: {
                    1: "1 — Xử lý mọi khung hình (khuyên dùng cho Tracking)",
                    2: "2 — Xử lý 1/2 số khung hình (nhanh 2×)",
                    3: "3 — Xử lý 1/3 số khung hình (nhanh 3×)",
                }[x],
            )

        if uploaded_vid is None:
            st.info("👆 Hãy tải lên một đoạn video bóng đá ngắn (ví dụ 5–30 giây) để trải nghiệm Detection + Tracking.")
        else:
            run_btn = st.button("🚀 Chạy phát hiện & Tracking trên Video", type="primary")
            if run_btn:
                vid_stem = Path(uploaded_vid.name).stem
                suffix = Path(uploaded_vid.name).suffix or ".mp4"
                tmp_dir = Path(tempfile.mkdtemp(prefix="football_demo_"))
                in_path = tmp_dir / f"input{suffix}"
                out_path = tmp_dir / f"{vid_stem}_{'tracked' if enable_tracking else 'detected'}.mp4"
                in_path.write_bytes(uploaded_vid.getvalue())

                prog_bar = st.progress(0.0, text="Đang khởi tạo bộ đọc video...")
                status_txt = st.empty()
                live_preview = st.empty()

                def on_progress(done: int, total: int, preview_rgb: np.ndarray | None, stats: dict) -> None:
                    frac = min(1.0, done / float(max(1, total)))
                    prog_bar.progress(frac, text=f"Đang xử lý khung {done} / {total} ({frac * 100:.0f}%)")
                    status_txt.caption(
                        f"⚡ Tốc độ suy luận TB: **{stats['avg_fps']:.1f} FPS** · "
                        f"Số frame bắt thấy bóng: **{stats['ball_frames']}/{done}** · "
                        f"TB cầu thủ/frame: **{stats['avg_persons']:.1f}**"
                    )
                    if preview_rgb is not None:
                        live_preview.image(preview_rgb, caption=f"Xem trước trực tiếp (Frame #{done})", width="stretch")

                summary = process_video(
                    model,
                    in_path,
                    out_path,
                    imgsz=imgsz,
                    conf_ball=conf_ball,
                    conf_person=conf_person,
                    is_coco_zero_shot=is_coco_zero_shot,
                    top1_ball_only=top1_ball_only,
                    enable_tracking=enable_tracking,
                    max_interp_gap=int(max_interp_gap),
                    show_person_ids=show_person_ids,
                    show_person_labels=show_person_labels,
                    show_ball_zoom=show_ball_zoom,
                    show_ball_trail=show_ball_trail,
                    frame_stride=int(frame_stride),
                    max_seconds=float(max_seconds),
                    device=device_arg,
                    progress_cb=on_progress,
                )

                prog_bar.progress(1.0, text=f"Hoàn tất! Xử lý {summary['processed_frames']} khung hình trong {summary['elapsed_sec']:.1f} giây.")
                live_preview.empty()
                status_txt.empty()

                video_bytes = out_path.read_bytes()
                st.session_state["last_video_result"] = {
                    "bytes": video_bytes,
                    "filename": out_path.name,
                    "summary": {k: v for k, v in summary.items() if k != "output_path"},
                }

            if "last_video_result" in st.session_state:
                res_obj = st.session_state["last_video_result"]
                summary = res_obj["summary"]

                if summary.get("tracking_enabled"):
                    k1, k2, k3, k4, k5 = st.columns(5)
                    k1.metric("🎞️ Frame xử lý", summary["processed_frames"], f"{summary['resolution']}")
                    k2.metric(
                        "⚽ Tỷ lệ thấy bóng (Tracked)",
                        f"{summary['ball_presence_pct']:.1f}%",
                        f"+{summary.get('interpolated_ball_frames', 0)} frame nội suy (raw {summary.get('raw_ball_presence_pct', 0):.1f}%)",
                    )
                    k3.metric("🛡️ FP đơn khung đã lọc", summary.get("rejected_fp_balls", 0))
                    k4.metric("🏃 ID cầu thủ (ByteTrack)", summary.get("unique_person_ids", 0), f"TB {summary['avg_persons']:.1f}/frame")
                    k5.metric("⚡ Tốc độ suy luận", f"{summary['avg_fps']:.1f} FPS", f"{summary['avg_infer_ms']:.1f} ms")
                else:
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("🎞️ Frame đã xử lý", summary["processed_frames"], f"{summary['resolution']}")
                    k2.metric(
                        "⚽ Tỷ lệ thấy bóng",
                        f"{summary['ball_presence_pct']:.1f}%",
                        f"{summary['ball_detected_frames']}/{summary['processed_frames']} frame",
                    )
                    k3.metric("🏃 TB Cầu thủ / frame", f"{summary['avg_persons']:.1f}")
                    k4.metric("⚡ Tốc độ trung bình", f"{summary['avg_fps']:.1f} FPS", f"{summary['avg_infer_ms']:.1f} ms infer")

                st.video(res_obj["bytes"])

                records = summary["records"]
                if records:
                    df_vid = pd.DataFrame(records)
                    with st.expander("📈 Biểu đồ phát hiện & tracking theo dòng thời gian video", expanded=True):
                        c_left, c_right = st.columns(2)
                        with c_left:
                            st.caption("Độ tự tin quả bóng theo thời gian (giây)")
                            st.line_chart(df_vid.set_index("time_sec")["ball_conf"], height=210)
                        with c_right:
                            st.caption("Số cầu thủ theo dõi được theo thời gian (giây)")
                            st.line_chart(df_vid.set_index("time_sec")["person_count"], height=210)

                    dl1, dl2 = st.columns(2)
                    with dl1:
                        st.download_button(
                            label="⬇️ Tải Video kết quả (.mp4)",
                            data=res_obj["bytes"],
                            file_name=res_obj["filename"],
                            mime="video/mp4",
                        )
                    with dl2:
                        st.download_button(
                            label="⬇️ Tải thống kê từng frame (.csv)",
                            data=df_vid.to_csv(index=False).encode("utf-8"),
                            file_name=f"{Path(res_obj['filename']).stem}_stats.csv",
                            mime="text/csv",
                        )


if __name__ == "__main__":
    main()
