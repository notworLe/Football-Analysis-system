"""Build 26-slide 16:9 ML Pipeline HTML deck (`modeling/docs/SLIDES.html`)
and export crisp 16:9 PDF (`modeling/docs/SLIDES.pdf`) via headless Chrome/Edge.

Structure follows the pure ML Pipeline lifecycle requested by the user:
  Part A: Business (Slides 01-06)
  Part B: Data & EDA (Slides 07-14)
  Part C: ML Pipeline (Slides 15-18)
  Part D: Results & Error Analysis (Slides 19-22)
  Part E: Conclusion & Demo (Slides 23-26)

100% factual alignment with `modeling/docs/FINAL_WORD.md`, `OUTLINE_REPORT.md`, and `REPORT.docx`.
"""

from __future__ import annotations

import argparse
import base64
import io
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "modeling" / "docs"


def img_to_data_uri(
    rel_path: str,
    max_w: int = 1600,
    jpeg_quality: int = 86,
    crop_box: tuple[int, int, int, int] | None = None,
) -> str:
    p = (REPO_ROOT / rel_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Slide image not found: {p}")

    ext = p.suffix.lower()
    with Image.open(p) as im:
        if crop_box is not None:
            im = im.crop(crop_box)
        if im.width > max_w:
            ratio = max_w / float(im.width)
            im = im.resize((max_w, int(round(im.height * ratio))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        if ext == ".png" and crop_box is None:
            im.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        else:
            im.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            mime = "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def hdr(part_cls: str, tag: str, title: str, num: int, total: int = 26) -> str:
    return (
        f'<div class="hdr">'
        f'<span class="tag {part_cls}">{tag}</span>'
        f'<h2>{title}</h2>'
        f'<span class="pnum">{num:02d} / {total:02d}</span>'
        f'</div>'
    )


def build_html() -> str:
    demo_rel = "modeling/experiments/comparison/plots/04_demo_e0_vs_e2_qualitative.jpg"
    imgs = {
        "bg": img_to_data_uri("modeling/experiments/comparison/demo_samples/case3_blur_e2_demo.jpg", max_w=1280, jpeg_quality=80),
        "samples": img_to_data_uri("modeling/experiments/eda/plots/00_dataset_samples_with_boxes.jpg", max_w=1400),
        "eda1": img_to_data_uri("modeling/experiments/eda/plots/01_split_resolution_league.png", max_w=1200),
        "eda2": img_to_data_uri("modeling/experiments/eda/plots/02_class_balance_counts.png", max_w=1200),
        "eda3": img_to_data_uri("modeling/experiments/eda/plots/03_box_size_by_resolution.png", max_w=1400),
        "eda4": img_to_data_uri("modeling/experiments/eda/plots/04_ball_scale_after_resize.png", max_w=1450),
        "eda5": img_to_data_uri("modeling/experiments/eda/plots/05_spatial_heatmaps.png", max_w=1200),
        "eda6": img_to_data_uri("modeling/experiments/eda/plots/06_occlusion_and_outliers.png", max_w=1200),
        "curves": img_to_data_uri("modeling/experiments/comparison/plots/01_training_curves_e1_vs_e2.png", max_w=1450),
        "ablation": img_to_data_uri("modeling/experiments/comparison/plots/02_ablation_e0_e1_e2_vs_paper.png", max_w=1450),
        "slices": img_to_data_uri("modeling/experiments/comparison/plots/03_slice_improvement_e0_e1_e2.png", max_w=1450),
        "gallery": img_to_data_uri("modeling/docs/figures/ch5_fig_e2_error_gallery_2x2.jpg", max_w=1450),
        "demo1": img_to_data_uri(demo_rel, max_w=1150, jpeg_quality=88, crop_box=(0, 54, 1930, 628)),
        "demo2": img_to_data_uri(demo_rel, max_w=1150, jpeg_quality=88, crop_box=(0, 640, 1930, 1215)),
        "demo3": img_to_data_uri(demo_rel, max_w=1150, jpeg_quality=88, crop_box=(0, 1227, 1930, 1800)),
        "demo4": img_to_data_uri(demo_rel, max_w=1150, jpeg_quality=88, crop_box=(0, 1813, 1930, 2386)),
    }

    slides: list[tuple[str, str, str]] = [
        # =====================================================================
        # PART A: BUSINESS (CHƯƠNG 1 — SLIDES 01–06)
        # =====================================================================
        (
            "slide-cover",
            f"""
            <img class="cover-bg" src="{imgs['bg']}" alt="Football match background" />
            <div class="cover-overlay"></div>
            <div class="cover-content">
              <div class="eyebrow-dark">TRƯỜNG ĐH GIAO THÔNG VẬN TẢI TP.HCM (UTH) · HỌC SÂU — [012012710502]</div>
              <h1 class="cover-title">Xây dựng Hệ thống Phân tích Trận Bóng đá từ Video Truyền hình</h1>
              <p class="cover-sub">Hoàn thành tối thiểu: Mô hình <strong>Object Detection</strong> phát hiện Cầu thủ (<code>person</code>) &amp; Quả bóng (<code>ball</code>)</p>
              <div class="cover-meta-grid">
                <div class="meta-pill"><span>Nhóm thực hiện</span><strong>Nhóm 8</strong></div>
                <div class="meta-pill"><span>Giảng viên hướng dẫn</span><strong>Ph.D. Nguyễn Thị Khánh Tiên</strong></div>
                <div class="meta-pill"><span>Bộ dữ liệu</span><strong>SoccerNet_v3_H250 (19,786 ảnh)</strong></div>
              </div>
            </div>
            """,
            "Nói: Em xin chào cô và các bạn. Em đại diện Nhóm 8 trình bày đề tài Xây dựng hệ thống phân tích trận bóng đá từ video truyền hình, trọng tâm là mô hình Object Detection phát hiện cầu thủ và quả bóng.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-biz", "MỤC LỤC", "Nội dung trình bày theo vòng đời ML Pipeline", 2)}
            <div class="stage center-stage">
              <div class="agenda-grid">
                <div class="ag-card ag-a"><div class="ag-num">01</div><div class="ag-part">CHƯƠNG 1</div><div class="ag-title">Business &amp; Bài toán</div><div class="ag-sub">Nhu cầu · Vấn đề lõi · Phạm vi · Tiêu chí</div></div>
                <div class="ag-card ag-b"><div class="ag-num">02</div><div class="ag-part">CHƯƠNG 3</div><div class="ag-title">Dữ liệu &amp; EDA</div><div class="ag-sub">SoccerNet_v3_H250 · Audit · 4 phát hiện EDA</div></div>
                <div class="ag-card ag-c"><div class="ag-num">03</div><div class="ag-part">CHƯƠNG 2 &amp; 4</div><div class="ag-title">Pipeline Mô hình</div><div class="ag-sub">YOLO26n · Baseline E0 · E1 (640) → E2 (1280)</div></div>
                <div class="ag-card ag-d"><div class="ag-num">04</div><div class="ag-part">CHƯƠNG 5</div><div class="ag-title">Kết quả Thực nghiệm</div><div class="ag-sub">Ablation Validation · Held-Out Test vs Paper</div></div>
                <div class="ag-card ag-d"><div class="ag-num">05</div><div class="ag-part">CHƯƠNG 5</div><div class="ag-title">Phân tích Lỗi</div><div class="ag-sub">7 lát cắt · 4 nguyên nhân lỗi trực quan</div></div>
                <div class="ag-card ag-e"><div class="ag-num">06</div><div class="ag-part">CHƯƠNG 6</div><div class="ag-title">Kết luận &amp; Demo</div><div class="ag-sub">Tổng kết · Hướng mở rộng · Demo Ảnh &amp; Video</div></div>
              </div>
            </div>
            """,
            "Nói: Bài trình bày đi theo đúng vòng đời một dự án Machine Learning gồm 6 phần: từ bài toán nghiệp vụ Business, Dữ liệu và EDA, Pipeline mô hình, Kết quả, Phân tích lỗi và cuối cùng là Kết luận kèm Demo.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-biz", "A · BUSINESS", "Ai đang gặp vấn đề gì?", 3)}
            <div class="stage split-45-55">
              <div class="panel-col">
                <div class="info-card border-navy">
                  <div class="card-kicker">NGƯỜI DÙNG MỤC TIÊU</div>
                  <div class="card-big">Huấn luyện viên &amp; Chuyên viên phân tích video</div>
                  <div class="card-sub">Cùng cầu thủ và ban quản lý câu lạc bộ sau mỗi vòng đấu</div>
                </div>
                <div class="info-card border-blue">
                  <div class="card-kicker">CÁCH LÀM HIỆN TẠI</div>
                  <div class="card-big">Xem lại video → Cắt clip → Gắn thẻ thủ công</div>
                  <div class="card-sub">Lặp lại hàng tuần sau mỗi trận để rút kinh nghiệm chiến thuật</div>
                </div>
              </div>
              <div class="panel-col">
                <div class="pain-header">3 KHÓ KHĂN CHÍNH (PAIN POINTS)</div>
                <div class="pain-card"><span class="pain-num">01</span><div><strong>Tốn nhiều giờ cho mỗi trận</strong><p>Thao tác xem, tua và gắn thẻ tình huống bằng tay không thể mở rộng.</p></div></div>
                <div class="pain-card"><span class="pain-num">02</span><div><strong>Phần mềm thương mại đắt đỏ</strong><p>Các giải pháp như <code>Hudl</code>, <code>Catapult</code>, <code>Veo</code> có chi phí vượt tầm nhiều đội bóng.</p></div></div>
                <div class="pain-card"><span class="pain-num">03</span><div><strong>Thiếu dữ liệu vị trí tự động</strong><p>Công cụ rời rạc, không tự trích xuất được tọa độ cầu thủ và bóng.</p></div></div>
              </div>
            </div>
            """,
            "Nói: Sau mỗi trận, analyst phải ngồi xem lại video và gắn thẻ bằng tay. Việc này tốn thời gian và khó mở rộng. | W/W/W/W/H: What = phân tích video thủ công · Why = chi phí và thời gian · When = mỗi vòng đấu · Which = HLV, analyst · How = hiện tại làm tay.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-biz", "A · BUSINESS", "Vấn đề cốt lõi cần giải quyết", 4)}
            <div class="stage col-center">
              <div class="hero-callout">
                <div class="hc-label">ĐIỀU HLV CẦN NHẤT</div>
                <div class="hc-text">Biết <strong>ai</strong> và <strong>quả bóng</strong> đang ở đâu trong từng khung hình</div>
                <div class="hc-sub">→ Đầu vào sống còn cho mọi phân tích phía sau: Tracking · Đội hình · Chiến thuật</div>
              </div>
              <div class="cards-3">
                <div class="feat-card top-red">
                  <div class="fc-title">1. Bóng cực nhỏ &amp; nhòe</div>
                  <div class="fc-body">Nhỏ cỡ vài pixel trên góc quay rộng, bay tốc độ cao gây <em>motion blur</em>.</div>
                </div>
                <div class="feat-card top-amber">
                  <div class="fc-title">2. Bóng bị cầu thủ che</div>
                  <div class="fc-body">Thường xuyên dính chân khi rê bóng, tranh chấp hoặc khuất sau thân người.</div>
                </div>
                <div class="feat-card top-blue">
                  <div class="fc-title">3. Đa dạng góc máy &amp; độ phân giải</div>
                  <div class="fc-body">Chuyển liên tục giữa góc rộng (<code>live</code>), quay chậm (<code>replay</code>) và <code>720p / 1080p</code>.</div>
                </div>
              </div>
            </div>
            """,
            "Nói: Muốn phân tích gì thì trước hết phải biết cầu thủ và bóng ở đâu. Bước này sai thì mọi bước sau đều sai. | W/W/W/W/H: What = định vị người & bóng · Why = đầu vào mọi phân tích sau · When = từng khung hình video · Which = khó nhất là bóng nhỏ, nhòe, bị che · How = Object Detection 2D.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-biz", "A · BUSINESS", "Phạm vi dự án: Khóa sâu Task 1 làm nền tảng", 5)}
            <div class="stage col-center">
              <table class="scope-tbl">
                <thead>
                  <tr>
                    <th class="th-req">BẮT BUỘC (Thực hiện trọn vẹn trong đồ án)</th>
                    <th class="th-ext">MỞ RỘNG (Hướng phát triển tiếp theo)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr><td><strong>Task 1: Object Detection</strong> (<code>ball</code>, <code>person</code>)</td><td>Task 2: Multi-Object Tracking (gán ID theo chuỗi frame)</td></tr>
                  <tr><td><strong>Audit &amp; EDA dữ liệu</strong> toàn diện</td><td>Task 3: Team Assignment (phân đội / TM / trọng tài)</td></tr>
                  <tr><td><strong>Baseline → Cải tiến → Đánh giá Test</strong> (1 lần)</td><td>Task 4: Pitch Mapping (chiếu tọa độ lên sân 2D)</td></tr>
                  <tr><td><strong>Phân tích lỗi</strong> theo lát cắt &amp; Error Gallery</td><td>Task 5: Analytics (quãng đường, tốc độ, đội hình)</td></tr>
                </tbody>
              </table>
              <div class="reason-banner">
                <strong>Lý do giới hạn phạm vi:</strong> Tập dữ liệu được giao là <strong>ảnh tĩnh rời</strong> (chỉ có nhãn bounding box), không có Track ID theo chuỗi thời gian và không có keypoint sân bóng.
              </div>
            </div>
            """,
            "Nói: Hệ thống đầy đủ gồm 5 bài toán. Dữ liệu được giao chỉ có nhãn bounding box, nên nhóm chốt Task 1 là bắt buộc, các task còn lại là mở rộng. | W/W/W/W/H: What = khóa phạm vi Task 1 · Why = dữ liệu là ảnh rời không có ID/keypoint · When = chốt từ đầu · How = làm sâu từ Audit đến Error Analysis.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-biz", "A · BUSINESS", "Tuyên bố bài toán (Problem Statement)", 6)}
            <div class="stage split-48-52">
              <div class="panel-col">
                <div class="io-card">
                  <div class="io-tag">INPUT</div>
                  <div class="io-val">1 khung hình RGB (<code>1280×720</code> hoặc <code>1920×1080</code>)</div>
                </div>
                <div class="io-arrow-v">↓</div>
                <div class="io-card io-out">
                  <div class="io-tag io-tag-green">OUTPUT</div>
                  <div class="io-val"><code>[x1, y1, x2, y2, class ∈ {{ball, person}}, confidence]</code></div>
                </div>
                <div class="goal-strip">
                  <strong>Mục tiêu:</strong> Phát hiện tốt cả <code>person</code> và <code>ball</code>, trong đó <strong><code>ball</code> là lớp quyết định</strong>.
                </div>
              </div>
              <div class="panel-col">
                <div class="criteria-box">
                  <div class="crit-title">TIÊU CHÍ THÀNH CÔNG ĐỊNH LƯỢNG</div>
                  <div class="crit-item"><span class="chk">✓</span><div><strong>Vượt xa Baseline zero-shot E0</strong><br/><span>Mốc đáy: <code>Ball AP@0.5 = 0.1843</code></span></div></div>
                  <div class="crit-item"><span class="chk">✓</span><div><strong>Cạnh tranh hoặc vượt mốc mạnh nhất Paper gốc</strong><br/><span><code>YOLOv8n @ 1200</code> (Moutselos 2023): <code>Ball AP11 = 0.5361</code></span></div></div>
                  <div class="crit-item"><span class="chk">✓</span><div><strong>Quy trình đánh giá sạch &amp; có phân tích lỗi</strong><br/><span>Chấm tập Held-Out Test <strong>đúng 1 lần</strong>, phân tích lỗi theo lát cắt</span></div></div>
                </div>
              </div>
            </div>
            """,
            "Nói: Đầu vào là 1 ảnh, đầu ra là danh sách hộp bao kèm nhãn. Nhóm đặt mốc thành công bằng baseline E0 và mốc mạnh nhất của paper gốc. | W/W/W/W/H: What = bài toán input/output & tiêu chí · Why = đo thành công khách quan · Which = E0 & Paper Moutselos (2023) · How = chấm Test đúng 1 lần.",
        ),
        # =====================================================================
        # PART B: DATA & EDA (CHƯƠNG 3 — SLIDES 07–14)
        # =====================================================================
        (
            "slide-light",
            f"""
            {hdr("t-data", "B · DỮ LIỆU", "Dataset SoccerNet_v3_H250", 7)}
            <div class="stage col-center">
              <div class="kpi-4-light">
                <div class="lkpi"><div class="lkpi-v c-navy">19,786</div><div class="lkpi-l">Ảnh RGB (.jpg)</div><div class="lkpi-s">Live 60.8% · Replay 39.2%</div></div>
                <div class="lkpi"><div class="lkpi-v c-blue">399 trận</div><div class="lkpi-l">6 giải châu Âu</div><div class="lkpi-s">Mùa 2014–2017 · CC BY 4.0</div></div>
                <div class="lkpi"><div class="lkpi-v c-green">289,690</div><div class="lkpi-l">Bounding boxes</div><div class="lkpi-s"><code>15,502</code> ball · <code>274,188</code> person</div></div>
                <div class="lkpi"><div class="lkpi-v c-amber">290 / 55 / 54</div><div class="lkpi-l">Chia theo trận</div><div class="lkpi-s">Train / Valid / Test độc lập</div></div>
              </div>
              <div class="two-notes">
                <div class="note-card">
                  <strong>Nguồn chuẩn &amp; Bản quyền:</strong> Bản gốc Zenodo (<em>Moutselos &amp; Maglogiannis, 2023</em>, giấy phép <code>CC BY 4.0</code>), không dùng bản re-upload bên thứ ba.
                </div>
                <div class="note-card">
                  <strong>Định nghĩa 2 lớp nhãn (YOLO):</strong> <code>0: ball</code> (bóng đang trong cuộc) và <code>1: person</code> (gộp cầu thủ, thủ môn, trọng tài, ban huấn luyện).
                </div>
              </div>
            </div>
            """,
            "Nói: Đây là ảnh tĩnh từ video truyền hình. Chỉ có 2 lớp: bóng và người. Chia tập theo trận để không bị rò rỉ dữ liệu. | W/W/W/W/H: What = dataset ảnh bóng đá 2 lớp · Why = có nhãn bbox sẵn, có paper đối chiếu · Which = bản gốc Zenodo CC BY 4.0 · How = nhãn định dạng YOLO, chia theo trận.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-data", "B · DỮ LIỆU", "Mẫu dữ liệu thực tế từ SoccerNet_v3_H250", 8)}
            <div class="stage top-vis">
              <div class="vis-box vis-flex">
                <img src="{imgs['samples']}" alt="Dataset samples with boxes" />
              </div>
              <div class="strip-3">
                <div><strong>1. Bóng siêu nhỏ (<code>6×6 px</code>)</strong><br/>Khó tách khỏi biển LED trắng và nền cỏ xa</div>
                <div><strong>2. Bóng nằm trong box người</strong><br/>Chồng lấn gần trọn (<code>IoA ≈ 1.0</code>) dưới chân cầu thủ</div>
                <div><strong>3. Ảnh không có bóng (mẫu âm)</strong><br/>Khung hình hợp lệ dùng kiểm soát lỗi báo nhầm</div>
              </div>
            </div>
            """,
            "Nói: Đây là ảnh thật kèm nhãn. Chú ý quả bóng nhỏ cỡ vài pixel và nhiều khi dính vào chân cầu thủ, đồng thời có ảnh không có bóng làm mẫu âm.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-data", "B · TIỀN XỬ LÝ", "Kiểm toán và làm sạch dữ liệu", 9)}
            <div class="stage col-center">
              <div class="audit-row-3">
                <div class="audit-ok"><div class="a-big">0</div><div>Ảnh hỏng / lỗi đọc</div></div>
                <div class="audit-ok"><div class="a-big">0</div><div>Lỗi định dạng nhãn</div></div>
                <div class="audit-ok"><div class="a-big">0</div><div>Trận rò rỉ chéo split</div></div>
              </div>
              <div class="clean-list">
                <div class="cl-item"><span class="cl-dot"></span>Phát hiện <strong>10 ảnh trùng (MD5)</strong> nội bộ trên tập <code>train</code> → <strong>loại bỏ</strong>.</div>
                <div class="cl-item"><span class="cl-dot"></span><strong>Giữ nguyên</strong> tập <code>valid (2,726)</code> và <code>test (2,692)</code> để so sánh công bằng 1–1 với paper gốc.</div>
                <div class="cl-item"><span class="cl-dot"></span><strong>Giữ lại 4,295 ảnh không có bóng (21.7%)</strong> làm mẫu âm hợp lệ (chống báo ảo).</div>
              </div>
              <div class="split-bar">
                Tập sạch sau tiền xử lý: &nbsp;<strong>Train: 14,358</strong> &nbsp;|&nbsp; <strong>Valid: 2,726</strong> &nbsp;|&nbsp; <strong>Test: 2,692</strong>
              </div>
            </div>
            """,
            "Nói: Dữ liệu sạch, không rò rỉ. Nhóm chỉ loại 10 ảnh trùng trên train và giữ nguyên valid/test để so sánh công bằng với paper. | W/W/W/W/H: What = audit ảnh, nhãn & MD5 · Why = chống data leakage · Which = Python, Pillow, hashlib · How = loại 10 bản sao train, giữ nguyên Valid/Test và mẫu âm.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-data", "B · EDA 1", "Phân bố tổng quan: Mất cân bằng lớp & Cơ cấu giải đấu", 10)}
            <div class="stage top-vis">
              <div class="dual-vis">
                <div class="vis-box"><img src="{imgs['eda1']}" alt="Split resolution league" /></div>
                <div class="vis-box"><img src="{imgs['eda2']}" alt="Class balance counts" /></div>
              </div>
              <div class="strip-3">
                <div><strong>Tỉ lệ <code>person : ball = 17.7 : 1</code></strong><br/>Quả bóng là lớp thiểu số cần theo dõi metric riêng</div>
                <div><strong>Trung vị <code>14 người/ảnh</code></strong><br/><code>78.3%</code> ảnh có bóng · <code>21.7%</code> ảnh không bóng</div>
                <div><strong>Test lệch cơ cấu giải</strong><br/>Ligue 1 chỉ 1 trận (<code>1.7%</code>) → cần kiểm tra domain shift</div>
              </div>
            </div>
            """,
            "Nói: Người nhiều gấp gần 18 lần bóng, bóng là lớp thiểu số. Test hơi lệch giải nên nhóm sẽ kiểm tra domain shift theo từng giải ở phần kết quả.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-data", "B · EDA 2", "Kích thước vật thể: Quả bóng nhỏ hơn cầu thủ ~5 lần", 11)}
            <div class="stage split-64-36">
              <div class="vis-box">
                <img src="{imgs['eda3']}" alt="Box size by resolution" />
              </div>
              <div class="side-cards">
                <div class="scard s-red">
                  <div class="sc-num">16.8 px</div>
                  <div class="sc-lbl">Kích thước trung vị của <code>ball</code><br/>(<code>720p</code>: 14.9 px · <code>1080p</code>: 21.0 px)</div>
                </div>
                <div class="scard s-blue">
                  <div class="sc-num">84.5 px</div>
                  <div class="sc-lbl">Chiều cao trung vị của <code>person</code></div>
                </div>
                <div class="scard s-navy">
                  <div class="sc-num">~5× nhỏ hơn</div>
                  <div class="sc-lbl">Quả bóng nhỏ hơn cầu thủ khoảng 5 lần → điểm khó đầu tiên của bài toán</div>
                </div>
              </div>
            </div>
            """,
            "Nói: Bóng rất nhỏ so với người — trung vị chỉ 16.8 pixel so với cầu thủ cao 84.5 pixel, nhỏ hơn khoảng 5 lần. Đây là điểm khó đầu tiên của bài toán.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-data", "B · EDA 3", "Bóng co lại khi resize: Nút thắt ở 640 → Giả thuyết 1280", 12)}
            <div class="stage split-62-38">
              <div class="vis-box">
                <img src="{imgs['eda4']}" alt="Ball scale after resize" />
              </div>
              <div class="side-cards">
                <table class="mini-tbl">
                  <thead><tr><th><code>imgsz</code></th><th>Tỷ lệ bóng <code>&lt; 8 px</code></th></tr></thead>
                  <tbody>
                    <tr class="tr-bad"><td><strong>640</strong></td><td><strong>59.48%</strong></td></tr>
                    <tr class="tr-good"><td><strong>1280</strong></td><td><strong>2.47%</strong></td></tr>
                  </tbody>
                </table>
                <div class="scard s-red">
                  <div class="sc-title">Ở <code>640</code>: Mất tín hiệu bóng</div>
                  <div class="sc-lbl">Hơn một nửa quả bóng nhỏ hơn <strong>1 ô lưới đặc trưng (stride 8)</strong> nên mô hình gần như không thấy.</div>
                </div>
                <div class="scard s-green">
                  <div class="sc-title">Giả thuyết từ EDA</div>
                  <div class="sc-lbl"><strong>Tăng độ phân giải lên <code>1280</code></strong> để giữ rõ hình khối quả bóng.</div>
                </div>
              </div>
            </div>
            """,
            "Nói: Khi ép ảnh về 640, hơn một nửa quả bóng bị co nhỏ hơn 8 pixel — nhỏ hơn 1 ô lưới stride 8. Từ EDA, nhóm đặt giả thuyết là tăng độ phân giải lên 1280 sẽ cứu được bóng.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-data", "B · EDA 4", "Bóng dính người: Ràng buộc hậu xử lý & Gắn thẻ phân tích lỗi", 13)}
            <div class="stage top-vis">
              <div class="dual-vis">
                <div class="vis-box"><img src="{imgs['eda5']}" alt="Spatial heatmaps" /></div>
                <div class="vis-box"><img src="{imgs['eda6']}" alt="Occlusion and outliers" /></div>
              </div>
              <div class="strip-3">
                <div><strong><code>47.3%</code> bóng chạm người</strong><br/>Trong đó <code>31.3%</code> bị che nặng (<code>IoA ≥ 0.5</code>)</div>
                <div><strong><code>agnostic_nms = False</code></strong><br/>Hậu xử lý tuyệt đối không được xóa box chồng lấn chéo lớp</div>
                <div><strong>Xuất <code>image_tags.csv</code></strong><br/>Phục vụ phân tích lỗi chi tiết theo lát cắt ở Chương 5</div>
              </div>
            </div>
            """,
            "Nói: Gần một nửa quả bóng dính vào người. Nếu xử lý hậu kỳ cho phép box người xóa box bóng thì mất gần một nửa số bóng. Nhóm khóa agnostic_nms = False và xuất image_tags.csv để soi lỗi sau.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-data", "B · CHỐT DỮ LIỆU", "Vấn đề trọng tâm nhất của bài toán là QUẢ BÓNG (ball)", 14)}
            <div class="stage col-center">
              <div class="cards-3">
                <div class="pain-pillar p-red">
                  <div class="pp-kicker">KHÓ KHĂN 1</div>
                  <div class="pp-big">Quá nhỏ</div>
                  <div class="pp-stat">Median <code>16.8 px</code><br/><code>59% &lt; 8 px</code> ở cỡ <code>640</code></div>
                </div>
                <div class="pain-pillar p-amber">
                  <div class="pp-kicker">KHÓ KHĂN 2</div>
                  <div class="pp-big">Bị che khuất</div>
                  <div class="pp-stat"><code>47.3%</code> dính cầu thủ<br/><code>31.3%</code> che nặng (<code>IoA ≥ 0.5</code>)</div>
                </div>
                <div class="pain-pillar p-blue">
                  <div class="pp-kicker">KHÓ KHĂN 3</div>
                  <div class="pp-big">Nhòe &amp; Dễ nhầm</div>
                  <div class="pp-stat"><em>Motion blur</em> tốc độ cao<br/>Vật trắng tròn (găng tay, chấm 11m)</div>
                </div>
              </div>
              <div class="takeaway-dark">
                Lớp <code>person</code> đã đạt <strong>AP &gt; 0.86</strong> ngay từ baseline → <strong>Toàn bộ nỗ lực cải tiến tập trung vào <code>ball</code>!</strong>
              </div>
            </div>
            """,
            "Nói: Người thì model đã làm tốt từ đầu (AP trên 0.86 ngay từ baseline). Toàn bộ nỗ lực còn lại của dự án nhằm giải 3 nút thắt của quả bóng.",
        ),
        # =====================================================================
        # PART C: ML PIPELINE (CHƯƠNG 2 & 4 — SLIDES 15–18)
        # =====================================================================
        (
            "slide-light",
            f"""
            {hdr("t-ml", "C · ML PIPELINE", "Pipeline Machine Learning tổng thể của dự án", 15)}
            <div class="stage col-center">
              <div class="pipe-row">
                <div class="p-step"><div class="p-idx">1</div><div class="p-name">Dữ liệu</div><div class="p-desc">SoccerNet<br/>v3_H250</div></div>
                <div class="p-arr">→</div>
                <div class="p-step"><div class="p-idx">2</div><div class="p-name">Audit / EDA</div><div class="p-desc">0 leakage<br/>Tìm nút thắt</div></div>
                <div class="p-arr">→</div>
                <div class="p-step"><div class="p-idx">3</div><div class="p-name">Tiền xử lý</div><div class="p-desc">Letterbox<br/>Chuẩn hóa</div></div>
                <div class="p-arr">→</div>
                <div class="p-step p-hi"><div class="p-idx">4</div><div class="p-name">Mô hình</div><div class="p-desc">YOLO26n<br/>(COCO → FT)</div></div>
                <div class="p-arr">→</div>
                <div class="p-step"><div class="p-idx">5</div><div class="p-name">Hậu xử lý</div><div class="p-desc">Ngưỡng riêng<br/>ball / person</div></div>
                <div class="p-arr">→</div>
                <div class="p-step"><div class="p-idx">6</div><div class="p-name">Đánh giá</div><div class="p-desc">Val → Test<br/>(1 lần cuối)</div></div>
                <div class="p-arr">→</div>
                <div class="p-step"><div class="p-idx">7</div><div class="p-name">Phân tích lỗi</div><div class="p-desc">7 lát cắt &amp;<br/>Error Gallery</div></div>
              </div>
              <div class="pipe-legend">
                <span><strong>Tiền xử lý:</strong> Co giãn giữ tỉ lệ (letterbox) 640 / 1280, chuẩn hóa <code>[0, 1]</code></span>
                <span><strong>Hậu xử lý:</strong> <code>conf_ball = 0.20</code>, <code>conf_person = 0.25</code>, <code>agnostic_nms = False</code></span>
                <span><strong>Kỷ luật đánh giá:</strong> Chọn mô hình &amp; ngưỡng 100% trên Val; khóa cứng Test chấm 1 lần</span>
              </div>
            </div>
            """,
            "Nói: Đây là toàn bộ ML Pipeline 7 bước của dự án. Phần dữ liệu đã trình bày, giờ nhóm đi vào chọn mô hình, thiết kế thí nghiệm và đánh giá.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-ml", "C · ML PIPELINE", "Chọn mô hình YOLO26n và Mốc đáy Baseline E0", 16)}
            <div class="stage split-55-45">
              <div class="panel-col">
                <div class="info-card border-navy">
                  <div class="card-kicker">KIẾN TRÚC LỰA CHỌN: YOLO26n</div>
                  <div class="card-big"><code>2.39M</code> tham số · One-Stage · Anchor-Free · NMS-Free</div>
                  <div class="card-sub">Gọn nhẹ chạy tốt trên GPU 8 GB, tích hợp sẵn cơ chế hỗ trợ vật nhỏ và chồng lấn.</div>
                </div>
                <div class="info-card border-blue">
                  <div class="card-kicker">KHỞI TẠO TRỌNG SỐ</div>
                  <div class="card-big">COCO Pretrained (Transfer Learning)</div>
                  <div class="card-sub">Backbone pretrained trên COCO nên có sẵn nền tảng nhận diện tốt dáng người &amp; bóng; không dùng weights bóng đá bên thứ ba.</div>
                </div>
              </div>
              <div class="panel-col">
                <div class="base-box">
                  <div class="crit-title">BASELINE E0 — COCO ZERO-SHOT @ 640</div>
                  <table class="clean-tbl">
                    <thead><tr><th>Run</th><th>Thiết lập</th><th>Kết quả trên Validation</th></tr></thead>
                    <tbody>
                      <tr><td><strong>E0</strong></td><td>COCO gốc, <code>imgsz=640</code></td><td><code>Ball AP@0.5 = 0.1843</code><br/><code>Ball Recall (r=5px) = 23.1%</code><br/><code>Person AP@0.5 = 0.861</code></td></tr>
                    </tbody>
                  </table>
                  <p class="base-note">→ Thiết lập mốc đáy khách quan để đo cải thiện thật sự của các vòng sau.</p>
                </div>
              </div>
            </div>
            """,
            "Nói: Chọn model nhỏ để chạy được trên GPU 8 GB. Baseline E0 là model COCO chưa học gì về bóng đá, để đo cải thiện thật sự. | W/W/W/W/H: What = YOLO26n · Why = nhẹ, có sẵn cơ chế cho vật nhỏ · Which = so với YOLOv8n của paper · How = fine-tune từ COCO pretrained.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-ml", "C · ML PIPELINE", "Thiết kế thí nghiệm: Chỉ đổi đúng 1 biến mỗi lần", 17)}
            <div class="stage col-center">
              <table class="exp-tbl">
                <thead>
                  <tr><th>Run</th><th>Thay đổi (1 biến / vòng)</th><th>Mục đích nghiên cứu</th><th>Trạng thái</th></tr>
                </thead>
                <tbody>
                  <tr><td><strong>E0</strong></td><td>COCO zero-shot @ <code>640</code></td><td>Lập mốc đáy trước khi huấn luyện</td><td><span class="st-done">Đã xong</span></td></tr>
                  <tr><td><strong>E1</strong></td><td><code>+</code> Fine-tune trên dữ liệu bóng đá @ <code>640</code></td><td>Đo hiệu quả học miền bóng đá</td><td><span class="st-done">Đã xong (80 ep)</span></td></tr>
                  <tr class="tr-win"><td><strong>E2</strong></td><td><code>+</code> Nâng độ phân giải <code>640 → 1280</code></td><td>Kiểm chứng giả thuyết EDA cứu bóng nhỏ</td><td><span class="st-win">Mô hình chốt (Ep 28)</span></td></tr>
                  <tr class="tr-muted"><td><strong>E3 – E5</strong></td><td>P2 head (stride 4), model lớn hơn, giảm augment mạnh</td><td>Mở rộng tối ưu thêm bóng siêu nhỏ / dính người</td><td><span class="st-ext">Mở rộng sau báo cáo</span></td></tr>
                </tbody>
              </table>
              <div class="reason-banner">
                <strong>Nguyên tắc khoa học:</strong> Cố định cùng tập dữ liệu, cùng bộ tối ưu và cùng bộ mã đánh giá — chỉ thay đổi đúng 1 yếu tố ở mỗi vòng.
              </div>
            </div>
            """,
            "Nói: Mỗi vòng chỉ đổi đúng một yếu tố — từ baseline sang fine-tune rồi mới tăng độ phân giải — để biết chính xác yếu tố nào mang lại cải thiện.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-ml", "C · ML PIPELINE", "Vòng lặp huấn luyện: E0 → E1 → E2", 18)}
            <div class="stage split-63-37">
              <div class="vis-box">
                <img src="{imgs['curves']}" alt="Training curves E1 vs E2" />
              </div>
              <div class="side-cards">
                <div class="scard s-blue">
                  <div class="sc-title">E1 (640 · 80 epoch)</div>
                  <div class="sc-lbl"><code>Ball AP@0.5</code> bật từ <strong>0.18 → 0.48</strong>, nhưng <strong>bão hòa phẳng từ epoch 55</strong> (chạm trần độ phân giải).</div>
                </div>
                <div class="scard s-green">
                  <div class="sc-title">E2 (1280 · Bước nhảy ngay Ep 1)</div>
                  <div class="sc-lbl">Ngay <strong>epoch 1 đã đạt <code>0.4804</code></strong> — bằng cả 80 epoch của E1, khẳng định giả thuyết EDA.</div>
                </div>
                <div class="scard s-amber">
                  <div class="sc-title">Dừng sạch ở Epoch 28 / 80</div>
                  <div class="sc-lbl">Do giới hạn thời gian báo cáo; Loss vẫn đang giảm đều không overfit → kết quả là <strong>cận dưới</strong> của E2.</div>
                </div>
              </div>
            </div>
            """,
            "Nói: Fine-tune giúp nhiều nhưng chạm trần ở 640. Tăng lên 1280 thì epoch đầu đã bằng cả 80 epoch của E1, đúng như giả thuyết từ EDA. E2 dừng ở epoch 28 do thời gian nên kết quả hiện tại vẫn là cận dưới.",
        ),
        # =====================================================================
        # PART D: RESULTS & ERROR ANALYSIS (CHƯƠNG 5 — SLIDES 19–22)
        # =====================================================================
        (
            "slide-light",
            f"""
            {hdr("t-res", "D · KẾT QUẢ", "Kết quả Ablation trên tập Validation (2,726 ảnh)", 19)}
            <div class="stage split-54-46">
              <div class="vis-box">
                <img src="{imgs['ablation']}" alt="Ablation E0 E1 E2 vs Paper" />
              </div>
              <div class="side-cards">
                <table class="clean-tbl">
                  <thead><tr><th>Chỉ số (Validation)</th><th>E0</th><th>E1</th><th>E2 (Chốt)</th></tr></thead>
                  <tbody>
                    <tr class="tr-win"><td><strong>Ball AP@0.5</strong></td><td>0.184</td><td>0.482</td><td><strong>0.638</strong></td></tr>
                    <tr><td><strong>Ball Recall (r=5px)</strong></td><td>23.1%</td><td>57.1%</td><td><strong>74.0%</strong></td></tr>
                    <tr><td><strong>Person AP@0.5</strong></td><td>0.861</td><td>0.956</td><td><strong>0.966</strong></td></tr>
                  </tbody>
                </table>
                <div class="scard s-green">
                  <div class="sc-title">Tách bạch đóng góp từng bước</div>
                  <div class="sc-lbl">Fine-tune: <strong>+0.297</strong> AP bóng · Tăng 1280: <strong>+0.157</strong> nữa → Tổng <strong>3.46×</strong> so với E0.</div>
                </div>
                <div class="scard s-blue">
                  <div class="sc-title">Tốc độ suy luận E2 @ 1280</div>
                  <div class="sc-lbl"><strong>17.9 ms/ảnh (~33.5 FPS)</strong> trên RTX 4060 Laptop.</div>
                </div>
              </div>
            </div>
            """,
            "Nói: Hai bước cải tiến đều có đóng góp rõ: fine-tune tăng gần 0.30 AP, tăng độ phân giải cộng thêm gần 0.16 AP nữa — tổng gấp 3.46 lần E0 ở tốc độ ~33.5 FPS.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-res", "D · KẾT QUẢ", "So với Paper gốc trên tập Held-Out Test (Chấm đúng 1 lần)", 20)}
            <div class="stage col-center">
              <table class="test-tbl">
                <thead>
                  <tr>
                    <th>Chỉ số (Held-Out Test — 2,692 ảnh)</th>
                    <th>YOLOv8n @ 1200 (Paper gốc, Ep 56)</th>
                    <th class="th-win">E2: YOLO26n @ 1280 (Đồ án, Ep 28)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr><td><strong>Số tham số</strong></td><td>3.01M</td><td class="td-win"><strong>2.39M</strong> <span>(nhẹ hơn 20.5%)</span></td></tr>
                  <tr><td><strong>Ball AP11</strong></td><td>0.5361</td><td class="td-win"><strong>0.6301</strong> <span>(+0.094)</span></td></tr>
                  <tr><td><strong>Ball COCO mAP</strong></td><td>0.2362</td><td class="td-win"><strong>0.2745</strong> <span>(+0.038)</span></td></tr>
                  <tr><td><strong>Ball Recall (r=5px)</strong></td><td>70.7%</td><td class="td-win"><strong>74.7%</strong> <span>(+3.97 pts)</span></td></tr>
                  <tr><td><strong>Person COCO mAP</strong></td><td>0.7025</td><td class="td-win"><strong>0.7123</strong> <span>(+0.010)</span></td></tr>
                </tbody>
              </table>
              <div class="two-notes">
                <div class="note-card n-green"><strong>0% Data Leakage:</strong> Ngưỡng <code>conf_ball = 0.20</code> chọn hoàn toàn trên Validation, khóa cứng trước khi chấm Test 1 lần.</div>
                <div class="note-card n-blue"><strong>Tổng quát hóa tốt:</strong> Val → Test <code>Ball AP@0.5</code> lệch chỉ <strong>−0.0076</strong>; cả 5 giải lớn đều ổn định trong <strong>0.615 – 0.672</strong>.</div>
              </div>
            </div>
            """,
            "Nói: Cùng tập test, cùng cách đo, model nhẹ hơn 20.5% và mới học một nửa số epoch nhưng vượt paper ở mọi chỉ số. Chênh lệch Val sang Test cực nhỏ và ổn định qua 5 giải lớn.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-res", "D · PHÂN TÍCH LỖI", "Phân tích lỗi theo lát cắt trên Validation", 21)}
            <div class="stage split-63-37">
              <div class="vis-box">
                <img src="{imgs['slices']}" alt="Slice improvement E0 E1 E2" />
              </div>
              <div class="side-cards">
                <div class="scard s-red">
                  <div class="sc-num">3.2% → 59.3%</div>
                  <div class="sc-lbl"><strong>Bóng dính người nặng</strong> (<code>heavy_or_inside_person</code>): tăng gấp <strong>18.6 lần</strong> so với E0.</div>
                </div>
                <div class="scard s-blue">
                  <div class="sc-num">71.3% vs 75.2%</div>
                  <div class="sc-lbl">Ảnh <strong>1080p</strong> bật mạnh, gần bắt kịp ảnh <strong>720p</strong>.</div>
                </div>
                <div class="scard s-amber">
                  <div class="sc-num">51% tổng FN</div>
                  <div class="sc-lbl">Nhóm bóng dính người nặng vẫn chiếm hơn một nửa số quả bóng bị bỏ sót → đích ngắm cải tiến tiếp theo.</div>
                </div>
              </div>
            </div>
            """,
            "Nói: Cải thiện đều ở mọi nhóm tình huống, bóng dính người tăng 18.6 lần và ảnh 1080p gần đuổi kịp 720p. Còn lại khó nhất vẫn là bóng bị che nặng bởi cầu thủ, chiếm 51% tổng lỗi bỏ sót.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-res", "D · PHÂN TÍCH LỖI", "4 nguyên nhân lỗi qua Error Gallery (4× Zoom)", 22)}
            <div class="stage split-62-38">
              <div class="vis-box">
                <img src="{imgs['gallery']}" alt="Error gallery 2x2" />
              </div>
              <div class="side-cards">
                <div class="scard s-red">
                  <div class="sc-title">1. Bóng bị che nặng (51% FN)</div>
                  <div class="sc-lbl">Nằm sâu giữa chân/thân nhiều cầu thủ tranh chấp.</div>
                </div>
                <div class="scard s-red">
                  <div class="sc-title">2. Báo nhầm vật trắng tròn (True FP)</div>
                  <div class="sc-lbl">Găng tay trắng thủ môn đổ người, bàn tay mờ sát mặt cỏ.</div>
                </div>
                <div class="scard s-amber">
                  <div class="sc-title">3. Metric <code>r=5px</code> chặt trên bóng lớn</div>
                  <div class="sc-lbl">Bóng cận cảnh bắt rất khít nhưng lệch tâm nhẹ; nới <code>r=10px</code> Recall lên <strong>78.4%</strong>.</div>
                </div>
                <div class="scard s-blue">
                  <div class="sc-title">4. Nhiễu nhãn gốc (GT Noise)</div>
                  <div class="sc-lbl">Có khung hình bóng thật bị gắn sót là ảnh <code>0-ball</code> nhưng E2 bắt đúng.</div>
                </div>
              </div>
            </div>
            """,
            "Nói: Soi 4 ô ảnh cho thấy có lỗi do mô hình (che nặng, nhầm găng tay), có lỗi do thước đo r=5px quá chặt trên bóng lớn và nhiễu nhãn gốc. Phân biệt rõ giúp cải thiện đúng chỗ.",
        ),
        # =====================================================================
        # PART E: CONCLUSION & DEMO (CHƯƠNG 6 — SLIDES 23–26)
        # =====================================================================
        (
            "slide-light",
            f"""
            {hdr("t-end", "E · KẾT LUẬN", "Kết luận và Hướng phát triển", 23)}
            <div class="stage split-50-50">
              <div class="concl-box c-green-box">
                <div class="cb-hdr cb-green">KẾT LUẬN ĐẠT ĐƯỢC</div>
                <ul>
                  <li><strong>Pipeline ML sạch:</strong> 0 rò rỉ trận, tách ngưỡng riêng cho <code>ball</code>, chấm Test đúng <strong>1 lần</strong>.</li>
                  <li><strong>Giả thuyết EDA được kiểm chứng:</strong> Nâng <code>640 → 1280</code> tạo bước nhảy lớn nhất (Ep 1 ngang cả 80 ep của 640).</li>
                  <li><strong>Vượt toàn diện mốc mục tiêu:</strong> Vượt Baseline E0 (3.46×) và vượt Paper <code>YOLOv8n @ 1200</code> với mô hình nhẹ hơn <strong>20.5%</strong> (~33.5 FPS).</li>
                  <li><strong>Chỉ rõ giới hạn trung thực</strong> qua phân tích 7 lát cắt và Error Gallery.</li>
                </ul>
              </div>
              <div class="concl-box c-blue-box">
                <div class="cb-hdr cb-blue">HƯỚNG PHÁT TRIỂN TIẾP THEO</div>
                <ul>
                  <li><strong>Tối ưu tiếp Task 1:</strong> Chạy nối tiếp E2 (<code>Ep 29 → 80</code>), thử <strong>E3 (P2 head)</strong> và <strong>E5 (augmentation nhẹ)</strong> cho bóng dính người.</li>
                  <li><strong>Đóng gói triển khai:</strong> Export <code>ONNX / TensorRT</code> tăng tốc suy luận, tích hợp API <code>FastAPI</code> + giao diện <code>frontend</code>.</li>
                  <li><strong>Mở rộng chuỗi Video (Task 2 → 5):</strong> <code>Tracking</code> (ByteTrack + Kalman lọc găng tay đơn khung) → <code>Team</code> → <code>Pitch Mapping</code> → <code>Analytics</code>.</li>
                </ul>
              </div>
            </div>
            """,
            "Nói: Nhóm đã hoàn thành pipeline sạch không rò rỉ, kiểm chứng thành công giả thuyết độ phân giải và vượt paper gốc với model nhẹ hơn. Hướng phát triển gồm train tiếp E2, đóng gói triển khai web và mở rộng sang chuỗi video Tracking đến Analytics.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-end", "E · DEMO", "Demo trực quan: Trước (E0 — Trái) vs Sau (E2 — Phải)", 24)}
            <div class="stage demo-grid-2x2">
              <div class="demo-card">
                <div class="demo-img-wrap"><img src="{imgs['demo1']}" alt="Case 1 Live 1080p" /></div>
                <div class="demo-cap"><span class="d-badge">1 · BÓNG NHỎ 1080p</span> E0 bỏ sót → E2 bắt trúng (<code>0.67</code>) + 16 người</div>
              </div>
              <div class="demo-card">
                <div class="demo-img-wrap"><img src="{imgs['demo2']}" alt="Case 2 Overlap" /></div>
                <div class="demo-cap"><span class="d-badge">2 · DƯỚI CHÂN CẦU THỦ</span> E0 bỏ sót → E2 tách sạch bóng (<code>0.49</code>)</div>
              </div>
              <div class="demo-card">
                <div class="demo-img-wrap"><img src="{imgs['demo3']}" alt="Case 3 Motion Blur" /></div>
                <div class="demo-cap"><span class="d-badge">3 · NHÒE + THỦ MÔN BAY</span> E0 sót cả hai → E2 bắt cả hai (<code>0.73</code>)</div>
              </div>
              <div class="demo-card">
                <div class="demo-img-wrap"><img src="{imgs['demo4']}" alt="Case 4 Negative 0-Ball" /></div>
                <div class="demo-cap"><span class="d-badge d-badge-green">4 · ẢNH KHÔNG BÓNG</span> E0 báo nhầm chấm 11m → E2 sạch tuyệt đối</div>
              </div>
            </div>
            """,
            "Nói: Đây là ảnh thật trước và sau fine-tune, trái là E0 và phải là E2 — mỗi ảnh tương ứng đúng một khó khăn nhóm đã nêu ở phần EDA.",
        ),
        (
            "slide-light",
            f"""
            {hdr("t-end", "E · DEMO TRỰC TIẾP", "Demo trực tiếp trên Ảnh & Video (Streamlit App / CLI)", 25)}
            <div class="stage split-50-50">
              <div class="demo-live-card dl-green">
                <div class="dl-kicker">CÁCH 1 · GIAO DIỆN WEB TRỰC QUAN (ẢNH &amp; VIDEO)</div>
                <div class="dl-title">Streamlit Demo App</div>
                <pre class="cmd-box">streamlit run frontend/app.py</pre>
                <ul>
                  <li><strong>Tab Ảnh:</strong> Tải ảnh bất kỳ hoặc chọn 4 ca mẫu · bật so sánh song song <strong>E0 vs E2</strong> + Zoom 4×.</li>
                  <li><strong>Tab Video:</strong> Chạy trên clip 15–30s, vẽ <strong>đuôi quỹ đạo bóng</strong>, xuất MP4 H.264 phát ngay trên trình duyệt.</li>
                </ul>
              </div>
              <div class="demo-live-card dl-navy">
                <div class="dl-kicker">CÁCH 2 · DÒNG LỆNH TRỰC TIẾP (CLI)</div>
                <div class="dl-title">Ultralytics CLI Predict</div>
                <pre class="cmd-box">yolo detect predict ^
  model=modeling/models/final_e2_yolo26n_1280_ep28_best_ball.pt ^
  source=demo_clip.mp4 imgsz=1280 conf=0.20</pre>
                <div class="backup-note">
                  <strong>Phương án dự phòng:</strong> Chuẩn bị sẵn video đã render trước (<code>~33.5 FPS</code> trên RTX 4060) phòng trường hợp máy chiếu không có GPU.
                </div>
              </div>
            </div>
            """,
            "Nói: Nhóm đã chuẩn bị sẵn giao diện Streamlit demo cho cả ảnh và video, cùng lệnh chạy trực tiếp trên clip ngắn 15 đến 30 giây ở cỡ 1280. Em xin phép bật demo trực tiếp ạ.",
        ),
        (
            "slide-dark",
            """
            <div class="thanks-center">
              <div class="eyebrow-dark">NHÓM 8 · HỌC SÂU — [012012710502] · UTH</div>
              <h1 class="thanks-title">Cảm ơn Cô và các bạn đã lắng nghe!</h1>
              <p class="thanks-sub">Xin mời Cô và các bạn đặt câu hỏi &amp; góp ý (<strong>Q &amp; A</strong>)</p>
              <div class="repo-card">
                <div class="repo-lbl">MÃ NGUỒN, BÁO CÁO &amp; DEMO (GITHUB)</div>
                <div class="repo-url">https://github.com/notworLe/Football-Analysis-system</div>
              </div>
              <div class="thanks-kpis">
                <span>Ball AP11: <strong>0.6301</strong></span>
                <span>Recall r=5px: <strong>74.7%</strong></span>
                <span>Params: <strong>2.39M (-20.5%)</strong></span>
                <span>Tốc độ: <strong>~33.5 FPS</strong></span>
              </div>
            </div>
            """,
            "Nói: Phần trình bày của Nhóm 8 đến đây là kết thúc. Toàn bộ mã nguồn và báo cáo nằm tại GitHub của nhóm. Em xin cảm ơn cô và các bạn đã lắng nghe, xin mời đặt câu hỏi ạ!",
        ),
    ]

    slides_html = []
    for idx, (cls, body, notes) in enumerate(slides, start=1):
        active = " active" if idx == 1 else ""
        slides_html.append(
            f'<section class="slide {cls}{active}" data-index="{idx}" data-notes="{notes.replace(chr(34), "&quot;")}">\n{body}\n</section>'
        )

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Nhóm 8 — Football Object Detection (26 Slides · ML Pipeline)</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%; background: #0F172A;
    font-family: "Segoe UI", Arial, -apple-system, sans-serif;
    overflow: hidden;
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }}
  .deck-viewport {{
    width: 100vw; height: 100vh;
    display: flex; align-items: center; justify-content: center; position: relative;
  }}
  .slide {{
    width: 1280px; height: 720px; position: relative;
    display: none; flex-direction: column; overflow: hidden;
    box-shadow: 0 24px 70px rgba(0,0,0,0.45); transform-origin: center center;
  }}
  .slide.active {{ display: flex; }}
  .slide-light {{ background: #FFFFFF; color: #0F172A; padding: 24px 36px 20px 36px; }}
  .slide-dark {{
    background: linear-gradient(135deg, #0B132B 0%, #102542 58%, #0D3B3E 100%);
    color: #F8FAFC; padding: 40px 56px;
  }}
  .slide-cover {{ position: relative; color: #FFFFFF; padding: 52px 64px; justify-content: center; }}
  .cover-bg {{
    position: absolute; inset: -16px; width: calc(100% + 32px); height: calc(100% + 32px);
    object-fit: cover; filter: blur(6px) brightness(0.45); z-index: 0;
  }}
  .cover-overlay {{
    position: absolute; inset: 0; z-index: 1;
    background: linear-gradient(125deg, rgba(11,19,43,0.88) 0%, rgba(16,37,66,0.78) 55%, rgba(13,59,62,0.76) 100%);
  }}
  .cover-content {{ position: relative; z-index: 2; max-width: 1020px; }}
  .eyebrow-dark {{
    display: inline-block; background: rgba(16,185,129,0.22); color: #6EE7B7;
    border: 1px solid rgba(52,211,153,0.5); font-size: 13px; font-weight: 800;
    letter-spacing: 0.9px; padding: 6px 15px; border-radius: 999px; margin-bottom: 22px;
  }}
  .cover-title {{ font-size: 46px; line-height: 1.16; font-weight: 900; color: #FFFFFF; margin-bottom: 18px; }}
  .cover-sub {{ font-size: 21px; line-height: 1.45; color: #E2E8F0; margin-bottom: 34px; }}
  .cover-sub strong {{ color: #34D399; }}
  .cover-meta-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}
  .meta-pill {{
    background: rgba(255,255,255,0.09); border: 1px solid rgba(255,255,255,0.22);
    border-radius: 12px; padding: 14px 18px; display: flex; flex-direction: column; gap: 4px;
  }}
  .meta-pill span {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.7px; color: #94A3B8; font-weight: 700; }}
  .meta-pill strong {{ font-size: 16px; color: #FFFFFF; }}

  code {{
    font-family: "Cascadia Code", Consolas, monospace;
    background: rgba(15,23,42,0.07); padding: 1px 5px; border-radius: 4px; font-size: 0.91em;
  }}
  .slide-cover code, .slide-dark code {{ background: rgba(255,255,255,0.14); color: #A7F3D0; }}

  /* Header */
  .hdr {{
    display: flex; align-items: center; gap: 13px;
    padding-bottom: 10px; margin-bottom: 14px;
    border-bottom: 2px solid #E2E8F0; flex-shrink: 0;
  }}
  .hdr h2 {{ font-size: 22.5px; font-weight: 800; color: #0F172A; flex: 1; letter-spacing: -0.2px; }}
  .tag {{
    color: #FFFFFF; font-size: 11px; font-weight: 800; letter-spacing: 0.7px;
    padding: 5px 11px; border-radius: 6px; white-space: nowrap;
  }}
  .t-biz {{ background: #0F172A; }} .t-data {{ background: #1D4ED8; }}
  .t-ml {{ background: #B45309; }} .t-res {{ background: #047857; }} .t-end {{ background: #0F766E; }}
  .pnum {{ font-size: 13px; font-weight: 700; color: #64748B; white-space: nowrap; }}

  /* Stage layouts */
  .stage {{ flex: 1; min-height: 0; display: flex; gap: 20px; }}
  .col-center {{ flex-direction: column; justify-content: center; gap: 22px; }}
  .center-stage {{ align-items: center; justify-content: center; }}
  .top-vis {{ flex-direction: column; gap: 12px; }}
  .split-45-55 {{ display: grid; grid-template-columns: 44% 1fr; gap: 24px; align-items: center; }}
  .split-48-52 {{ display: grid; grid-template-columns: 47% 1fr; gap: 24px; align-items: center; }}
  .split-50-50 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; align-items: stretch; }}
  .split-54-46 {{ display: grid; grid-template-columns: 53% 1fr; gap: 20px; align-items: stretch; }}
  .split-55-45 {{ display: grid; grid-template-columns: 54% 1fr; gap: 24px; align-items: center; }}
  .split-62-38 {{ display: grid; grid-template-columns: 62% 1fr; gap: 18px; align-items: stretch; }}
  .split-63-37 {{ display: grid; grid-template-columns: 63% 1fr; gap: 18px; align-items: stretch; }}
  .split-64-36 {{ display: grid; grid-template-columns: 64% 1fr; gap: 18px; align-items: stretch; }}

  /* Agenda Slide 02 */
  .agenda-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; width: 100%; }}
  .ag-card {{
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-top: 5px solid #0F172A;
    border-radius: 14px; padding: 22px 22px;
  }}
  .ag-a {{ border-top-color: #0F172A; }} .ag-b {{ border-top-color: #1D4ED8; }}
  .ag-c {{ border-top-color: #D97706; }} .ag-d {{ border-top-color: #059669; }} .ag-e {{ border-top-color: #0F766E; }}
  .ag-num {{ font-size: 30px; font-weight: 900; color: #CBD5E1; line-height: 1; margin-bottom: 6px; }}
  .ag-part {{ font-size: 11px; font-weight: 800; color: #64748B; letter-spacing: 0.7px; margin-bottom: 5px; }}
  .ag-title {{ font-size: 20px; font-weight: 800; color: #0F172A; margin-bottom: 6px; }}
  .ag-sub {{ font-size: 13.5px; color: #475569; line-height: 1.4; }}

  /* Business cards Slides 03-06 */
  .panel-col {{ display: flex; flex-direction: column; gap: 14px; justify-content: center; }}
  .info-card {{
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-left: 5px solid #0F172A;
    border-radius: 12px; padding: 20px 22px;
  }}
  .border-navy {{ border-left-color: #0F172A; }} .border-blue {{ border-left-color: #2563EB; background: #EFF6FF; border-color: #BFDBFE; border-left-width: 5px; }}
  .card-kicker {{ font-size: 11.5px; font-weight: 800; color: #64748B; letter-spacing: 0.8px; margin-bottom: 6px; }}
  .card-big {{ font-size: 21px; font-weight: 800; color: #0F172A; line-height: 1.3; margin-bottom: 6px; }}
  .card-sub {{ font-size: 14px; color: #334155; line-height: 1.4; }}

  .pain-header {{ font-size: 12px; font-weight: 800; color: #B91C1C; letter-spacing: 0.9px; }}
  .pain-card {{
    display: flex; align-items: flex-start; gap: 14px;
    background: #FEF2F2; border: 1.5px solid #FECACA; border-radius: 12px; padding: 15px 18px;
  }}
  .pain-num {{
    background: #DC2626; color: #FFFFFF; font-size: 14px; font-weight: 900;
    padding: 5px 10px; border-radius: 8px; flex-shrink: 0;
  }}
  .pain-card strong {{ font-size: 16.5px; color: #7F1D1D; display: block; margin-bottom: 3px; }}
  .pain-card p {{ font-size: 13.8px; color: #334155; line-height: 1.4; }}

  .hero-callout {{
    background: linear-gradient(120deg, #0F172A 0%, #1E3A5F 100%);
    color: #FFFFFF; border-radius: 16px; padding: 28px 34px; text-align: center;
  }}
  .hc-label {{ font-size: 12px; font-weight: 800; color: #34D399; letter-spacing: 1.2px; margin-bottom: 8px; }}
  .hc-text {{ font-size: 31px; font-weight: 800; line-height: 1.25; margin-bottom: 10px; }}
  .hc-text strong {{ color: #6EE7B7; }}
  .hc-sub {{ font-size: 16px; color: #CBD5E1; }}

  .cards-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; }}
  .feat-card {{
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-top: 5px solid #64748B;
    border-radius: 12px; padding: 20px 20px;
  }}
  .top-red {{ border-top-color: #DC2626; }} .top-amber {{ border-top-color: #D97706; }} .top-blue {{ border-top-color: #2563EB; }}
  .fc-title {{ font-size: 18px; font-weight: 800; color: #0F172A; margin-bottom: 8px; }}
  .fc-body {{ font-size: 14.5px; color: #334155; line-height: 1.45; }}

  /* Scope & Experiment & Test Tables */
  .scope-tbl, .exp-tbl, .test-tbl {{
    width: 100%; border-collapse: collapse; background: #FFFFFF;
    border: 1.5px solid #CBD5E1; border-radius: 12px; overflow: hidden;
  }}
  .scope-tbl th {{ padding: 15px 20px; text-align: left; font-size: 15px; font-weight: 800; }}
  .th-req {{ background: #059669; color: #FFFFFF; width: 52%; }}
  .th-ext {{ background: #334155; color: #FFFFFF; width: 48%; }}
  .scope-tbl td {{ padding: 14px 20px; font-size: 15.5px; border-bottom: 1px solid #E2E8F0; color: #1E293B; }}
  .scope-tbl td:first-child {{ background: #F0FDF4; border-right: 1px solid #BBF7D0; }}
  .reason-banner {{
    background: #EFF6FF; border: 1.5px solid #BFDBFE; border-left: 5px solid #2563EB;
    border-radius: 10px; padding: 14px 18px; font-size: 15px; color: #1E293B;
  }}

  /* Slide 06 IO & Criteria */
  .io-card {{
    background: #F8FAFC; border: 1.5px solid #CBD5E1; border-radius: 12px; padding: 18px 20px;
  }}
  .io-out {{ background: #F0FDF4; border-color: #86EFAC; }}
  .io-tag {{
    display: inline-block; background: #0F172A; color: #FFFFFF;
    font-size: 11px; font-weight: 800; padding: 3px 10px; border-radius: 5px; margin-bottom: 8px;
  }}
  .io-tag-green {{ background: #059669; }}
  .io-val {{ font-size: 17px; font-weight: 700; color: #0F172A; }}
  .io-arrow-v {{ text-align: center; font-size: 24px; font-weight: 900; color: #64748B; line-height: 1; }}
  .goal-strip {{
    background: #FFFBEB; border: 1.5px solid #FDE68A; border-left: 5px solid #D97706;
    border-radius: 10px; padding: 13px 16px; font-size: 15px; color: #1E293B;
  }}
  .criteria-box {{
    background: #F8FAFC; border: 1.5px solid #CBD5E1; border-radius: 14px; padding: 22px 24px;
    display: flex; flex-direction: column; gap: 16px;
  }}
  .crit-title {{ font-size: 13px; font-weight: 800; color: #047857; letter-spacing: 0.8px; }}
  .crit-item {{ display: flex; gap: 12px; align-items: flex-start; font-size: 15px; line-height: 1.4; }}
  .crit-item span {{ font-size: 13.5px; color: #475569; }}
  .chk {{
    background: #059669; color: #FFFFFF; font-weight: 900; font-size: 13px;
    width: 24px; height: 24px; border-radius: 999px; display: flex; align-items: center; justify-content: center; flex-shrink: 0; margin-top: 2px;
  }}

  /* Dataset Slide 07 & Audit Slide 09 */
  .kpi-4-light {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }}
  .lkpi {{
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-radius: 14px;
    padding: 24px 16px; text-align: center;
  }}
  .lkpi-v {{ font-size: 34px; font-weight: 900; line-height: 1.1; margin-bottom: 6px; }}
  .lkpi-l {{ font-size: 15px; font-weight: 800; color: #0F172A; margin-bottom: 4px; }}
  .lkpi-s {{ font-size: 13px; color: #475569; }}
  .c-navy {{ color: #0F172A; }} .c-blue {{ color: #1D4ED8; }} .c-green {{ color: #047857; }} .c-amber {{ color: #B45309; }}

  .two-notes {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .note-card {{
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-radius: 11px;
    padding: 15px 18px; font-size: 14.5px; line-height: 1.45; color: #1E293B;
  }}
  .n-green {{ background: #F0FDF4; border-color: #BBF7D0; }}
  .n-blue {{ background: #EFF6FF; border-color: #BFDBFE; }}

  .audit-row-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; }}
  .audit-ok {{
    background: #ECFDF5; border: 2px solid #10B981; border-radius: 14px;
    padding: 20px; text-align: center; font-size: 15.5px; font-weight: 700; color: #065F46;
  }}
  .a-big {{ font-size: 42px; font-weight: 900; color: #059669; line-height: 1.05; margin-bottom: 4px; }}
  .clean-list {{
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-radius: 12px;
    padding: 18px 24px; display: flex; flex-direction: column; gap: 12px;
  }}
  .cl-item {{ display: flex; align-items: center; gap: 12px; font-size: 16px; color: #1E293B; }}
  .cl-dot {{ width: 10px; height: 10px; border-radius: 999px; background: #1D4ED8; flex-shrink: 0; }}
  .split-bar {{
    background: #0F172A; color: #F8FAFC; border-radius: 10px;
    padding: 14px 20px; text-align: center; font-size: 17px;
  }}
  .split-bar strong {{ color: #34D399; }}

  /* Visual boxes & strips */
  .vis-box {{
    background: #FFFFFF; border: 1.5px solid #E2E8F0; border-radius: 12px;
    padding: 8px; display: flex; align-items: center; justify-content: center;
    min-height: 0; overflow: hidden;
  }}
  .vis-box img {{ max-width: 100%; max-height: 100%; width: auto; height: auto; object-fit: contain; display: block; }}
  .vis-flex {{ flex: 1; }}
  .dual-vis {{ flex: 1; min-height: 0; display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .strip-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; flex-shrink: 0; }}
  .strip-3 div {{
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-top: 4px solid #1D4ED8;
    border-radius: 10px; padding: 10px 14px; font-size: 13.5px; line-height: 1.38; color: #334155;
  }}
  .strip-3 strong {{ color: #0F172A; font-size: 14.5px; }}

  /* Side stat cards */
  .side-cards {{ display: flex; flex-direction: column; justify-content: center; gap: 12px; min-height: 0; }}
  .scard {{
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-left: 5px solid #64748B;
    border-radius: 10px; padding: 13px 16px;
  }}
  .s-red {{ border-left-color: #DC2626; background: #FEF2F2; border-color: #FECACA; border-left-width: 5px; }}
  .s-blue {{ border-left-color: #2563EB; background: #EFF6FF; border-color: #BFDBFE; border-left-width: 5px; }}
  .s-green {{ border-left-color: #059669; background: #F0FDF4; border-color: #BBF7D0; border-left-width: 5px; }}
  .s-amber {{ border-left-color: #D97706; background: #FFFBEB; border-color: #FDE68A; border-left-width: 5px; }}
  .s-navy {{ border-left-color: #0F172A; }}
  .sc-num {{ font-size: 26px; font-weight: 900; color: #0F172A; line-height: 1.15; margin-bottom: 4px; }}
  .sc-title {{ font-size: 15px; font-weight: 800; color: #0F172A; margin-bottom: 4px; }}
  .sc-lbl {{ font-size: 13.5px; line-height: 1.4; color: #334155; }}

  /* Mini table on Slide 12 */
  .mini-tbl {{ width: 100%; border-collapse: collapse; border: 1.5px solid #CBD5E1; border-radius: 10px; overflow: hidden; }}
  .mini-tbl th {{ background: #0F172A; color: #FFFFFF; padding: 9px 14px; font-size: 13.5px; text-align: left; }}
  .mini-tbl td {{ padding: 10px 14px; font-size: 16px; border-bottom: 1px solid #E2E8F0; }}
  .tr-bad {{ background: #FEF2F2; color: #B91C1C; }}
  .tr-good {{ background: #ECFDF5; color: #047857; }}

  /* Slide 14 Pain Ball Pillars */
  .pain-pillar {{
    border-radius: 14px; padding: 26px 22px; text-align: center; border: 2px solid #E2E8F0;
  }}
  .p-red {{ background: #FEF2F2; border-color: #FCA5A5; }}
  .p-amber {{ background: #FFFBEB; border-color: #FCD34D; }}
  .p-blue {{ background: #EFF6FF; border-color: #93C5FD; }}
  .pp-kicker {{ font-size: 11.5px; font-weight: 800; color: #64748B; letter-spacing: 0.9px; margin-bottom: 8px; }}
  .pp-big {{ font-size: 28px; font-weight: 900; color: #0F172A; margin-bottom: 12px; }}
  .pp-stat {{ font-size: 15.5px; line-height: 1.55; color: #334155; }}
  .takeaway-dark {{
    background: #0F172A; color: #F8FAFC; border-radius: 12px;
    padding: 18px 24px; text-align: center; font-size: 19px;
  }}
  .takeaway-dark strong {{ color: #34D399; }}

  /* Slide 15 Horizontal Pipeline */
  .pipe-row {{ display: flex; align-items: center; justify-content: space-between; gap: 6px; }}
  .p-step {{
    flex: 1; background: #F8FAFC; border: 1.5px solid #CBD5E1; border-radius: 12px;
    padding: 20px 10px; text-align: center;
  }}
  .p-hi {{ background: #ECFDF5; border: 2.5px solid #059669; box-shadow: 0 8px 20px rgba(5,150,105,0.14); }}
  .p-idx {{
    width: 28px; height: 28px; margin: 0 auto 8px auto; border-radius: 999px;
    background: #0F172A; color: #FFFFFF; font-size: 13px; font-weight: 900;
    display: flex; align-items: center; justify-content: center;
  }}
  .p-hi .p-idx {{ background: #059669; }}
  .p-name {{ font-size: 15px; font-weight: 900; color: #0F172A; margin-bottom: 5px; }}
  .p-desc {{ font-size: 12.5px; color: #475569; line-height: 1.35; }}
  .p-arr {{ font-size: 20px; font-weight: 900; color: #94A3B8; }}
  .pipe-legend {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px;
  }}
  .pipe-legend span {{
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-radius: 10px;
    padding: 13px 16px; font-size: 13.5px; line-height: 1.4; color: #334155;
  }}

  /* Tables Slides 16, 17, 19, 20 */
  .base-box {{
    background: #F8FAFC; border: 1.5px solid #CBD5E1; border-radius: 14px;
    padding: 20px 22px; display: flex; flex-direction: column; gap: 12px;
  }}
  .base-note {{ font-size: 13.5px; color: #475569; }}
  .clean-tbl {{
    width: 100%; border-collapse: collapse; background: #FFFFFF;
    border: 1.5px solid #CBD5E1; border-radius: 10px; overflow: hidden; font-size: 13.5px;
  }}
  .clean-tbl th {{ background: #0F172A; color: #FFFFFF; padding: 9px 10px; text-align: left; font-weight: 700; }}
  .clean-tbl td {{ padding: 9px 10px; border-bottom: 1px solid #E2E8F0; color: #1E293B; line-height: 1.4; }}
  .tr-win {{ background: #ECFDF5 !important; }}
  .tr-win td {{ color: #065F46 !important; }}

  .exp-tbl th {{ background: #0F172A; color: #FFFFFF; padding: 13px 16px; text-align: left; font-size: 14.5px; }}
  .exp-tbl td {{ padding: 13px 16px; font-size: 15px; border-bottom: 1px solid #E2E8F0; }}
  .tr-muted td {{ color: #64748B; background: #F8FAFC; }}
  .st-done {{ background: #E2E8F0; color: #334155; font-size: 12px; font-weight: 800; padding: 4px 10px; border-radius: 999px; }}
  .st-win {{ background: #059669; color: #FFFFFF; font-size: 12px; font-weight: 800; padding: 4px 10px; border-radius: 999px; }}
  .st-ext {{ background: #FEF3C7; color: #92400E; font-size: 12px; font-weight: 800; padding: 4px 10px; border-radius: 999px; }}

  .test-tbl th {{ background: #0F172A; color: #FFFFFF; padding: 14px 18px; text-align: left; font-size: 15px; }}
  .test-tbl .th-win {{ background: #059669; }}
  .test-tbl td {{ padding: 13px 18px; font-size: 16px; border-bottom: 1px solid #E2E8F0; }}
  .test-tbl .td-win {{ background: #ECFDF5; color: #065F46; font-size: 17px; }}
  .test-tbl .td-win span {{ font-size: 13.5px; color: #047857; font-weight: 700; margin-left: 6px; }}

  /* Slide 23 Conclusion */
  .concl-box {{
    border-radius: 14px; border: 1.5px solid #CBD5E1; padding: 24px 26px;
    display: flex; flex-direction: column; gap: 16px;
  }}
  .c-green-box {{ background: #F0FDF4; border-color: #86EFAC; }}
  .c-blue-box {{ background: #EFF6FF; border-color: #93C5FD; }}
  .cb-hdr {{ font-size: 14px; font-weight: 900; letter-spacing: 0.9px; padding-bottom: 10px; border-bottom: 2px solid rgba(15,23,42,0.1); }}
  .cb-green {{ color: #047857; }} .cb-blue {{ color: #1D4ED8; }}
  .concl-box ul {{ padding-left: 20px; display: flex; flex-direction: column; gap: 15px; }}
  .concl-box li {{ font-size: 16px; line-height: 1.48; color: #1E293B; }}

  /* Slide 24 Demo 2x2 */
  .demo-grid-2x2 {{
    flex: 1; min-height: 0;
    display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: 1fr 1fr; gap: 13px;
  }}
  .demo-card {{
    background: #0F172A; border: 1.5px solid #CBD5E1; border-radius: 10px;
    overflow: hidden; display: flex; flex-direction: column; min-height: 0;
  }}
  .demo-img-wrap {{ flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center; background: #1E1E1E; }}
  .demo-img-wrap img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
  .demo-cap {{
    background: #F8FAFC; color: #1E293B; font-size: 12.5px; padding: 7px 11px;
    border-top: 1px solid #CBD5E1; flex-shrink: 0; display: flex; align-items: center; gap: 7px; white-space: nowrap;
  }}
  .d-badge {{ background: #0F172A; color: #FFFFFF; font-size: 10.5px; font-weight: 800; padding: 2px 7px; border-radius: 4px; flex-shrink: 0; }}
  .d-badge-green {{ background: #059669; }}

  /* Slide 25 Live Demo */
  .demo-live-card {{
    border-radius: 14px; border: 1.5px solid #CBD5E1; padding: 24px 26px;
    display: flex; flex-direction: column; gap: 14px; justify-content: center;
  }}
  .dl-green {{ background: #F0FDF4; border-color: #86EFAC; }}
  .dl-navy {{ background: #F8FAFC; border-color: #CBD5E1; }}
  .dl-kicker {{ font-size: 11.5px; font-weight: 800; color: #047857; letter-spacing: 0.8px; }}
  .dl-navy .dl-kicker {{ color: #1D4ED8; }}
  .dl-title {{ font-size: 24px; font-weight: 900; color: #0F172A; }}
  .cmd-box {{
    background: #0F172A; color: #6EE7B7; font-family: "Cascadia Code", Consolas, monospace;
    font-size: 13px; padding: 14px 16px; border-radius: 10px; line-height: 1.5; white-space: pre-wrap;
  }}
  .demo-live-card ul {{ padding-left: 18px; display: flex; flex-direction: column; gap: 10px; font-size: 15px; color: #1E293B; line-height: 1.45; }}
  .backup-note {{
    background: #FFFBEB; border: 1.5px solid #FDE68A; border-left: 5px solid #D97706;
    border-radius: 9px; padding: 12px 15px; font-size: 14px; color: #334155; line-height: 1.45;
  }}

  /* Slide 26 Thanks */
  .thanks-center {{
    flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center;
    text-align: center; gap: 20px;
  }}
  .thanks-title {{ font-size: 48px; font-weight: 900; color: #FFFFFF; }}
  .thanks-sub {{ font-size: 22px; color: #CBD5E1; }}
  .thanks-sub strong {{ color: #34D399; }}
  .repo-card {{
    background: rgba(255,255,255,0.08); border: 1.5px solid rgba(52,211,153,0.45);
    border-radius: 14px; padding: 18px 36px; margin-top: 8px;
  }}
  .repo-lbl {{ font-size: 11.5px; font-weight: 800; color: #6EE7B7; letter-spacing: 1.1px; margin-bottom: 6px; }}
  .repo-url {{ font-family: "Cascadia Code", Consolas, monospace; font-size: 20px; color: #FFFFFF; font-weight: 700; }}
  .thanks-kpis {{ display: flex; gap: 16px; margin-top: 10px; }}
  .thanks-kpis span {{
    background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.18);
    padding: 8px 16px; border-radius: 999px; font-size: 14px; color: #CBD5E1;
  }}
  .thanks-kpis strong {{ color: #34D399; }}

  /* Interactive HUD (hidden in PDF) */
  .hud {{ position: fixed; bottom: 14px; right: 18px; z-index: 100; display: flex; gap: 8px; opacity: 0.85; }}
  .hud button {{
    background: rgba(15,23,42,0.9); color: #F8FAFC; border: 1px solid rgba(255,255,255,0.22);
    padding: 6px 12px; border-radius: 8px; font-size: 12px; font-weight: 700; cursor: pointer;
  }}
  .hud button:hover {{ background: #059669; }}
  .notes-drawer {{
    position: fixed; bottom: 56px; left: 50%; transform: translateX(-50%);
    width: min(1120px, 92vw); max-height: 28vh; overflow-y: auto;
    background: rgba(15,23,42,0.96); color: #F8FAFC; border: 1px solid #34D399;
    border-radius: 12px; padding: 14px 18px; font-size: 14px; line-height: 1.55;
    display: none; z-index: 99; box-shadow: 0 12px 40px rgba(0,0,0,0.5);
  }}
  .notes-drawer.open {{ display: block; }}

  @page {{ size: 1280px 720px; margin: 0; }}
  @media print {{
    html, body {{ width: 1280px; height: auto; background: #FFFFFF; overflow: visible; }}
    .deck-viewport {{ display: block; width: 1280px; height: auto; }}
    .slide {{
      display: flex !important; width: 1280px !important; height: 720px !important;
      transform: none !important; box-shadow: none !important;
      page-break-after: always; break-after: page;
    }}
    .slide:last-child {{ page-break-after: auto; break-after: auto; }}
    .hud, .notes-drawer {{ display: none !important; }}
  }}
</style>
</head>
<body>
<div class="deck-viewport" id="deck">
{chr(10).join(slides_html)}
</div>
<div class="notes-drawer" id="notes"></div>
<div class="hud">
  <button onclick="go(-1)">← Trước</button>
  <button onclick="toggleNotes()">Lời thoại (N)</button>
  <button onclick="window.print()">In / PDF</button>
  <button onclick="go(1)">Sau →</button>
</div>
<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  const notesEl = document.getElementById('notes');
  let cur = 0;
  function fit() {{
    const s = Math.min(window.innerWidth / 1280, window.innerHeight / 720);
    slides.forEach(el => {{ el.style.transform = `scale(${{s}})`; }});
  }}
  function render() {{
    slides.forEach((el, i) => el.classList.toggle('active', i === cur));
    notesEl.innerHTML = `<strong>Slide ${{cur + 1}}/${{slides.length}}:</strong> ` + slides[cur].dataset.notes;
  }}
  function go(d) {{ cur = Math.max(0, Math.min(slides.length - 1, cur + d)); render(); }}
  function toggleNotes() {{ notesEl.classList.toggle('open'); }}
  window.addEventListener('resize', fit);
  window.addEventListener('keydown', e => {{
    if (['ArrowRight', 'PageDown', ' '].includes(e.key)) {{ e.preventDefault(); go(1); }}
    else if (['ArrowLeft', 'PageUp'].includes(e.key)) {{ e.preventDefault(); go(-1); }}
    else if (e.key.toLowerCase() === 'n') {{ toggleNotes(); }}
    else if (e.key.toLowerCase() === 'f') {{
      if (!document.fullscreenElement) document.documentElement.requestFullscreen();
      else document.exitFullscreen();
    }}
  }});
  fit(); render();
</script>
</body>
</html>
"""


def export_pdf(html_path: Path, pdf_path: Path) -> bool:
    browsers = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        shutil.which("chrome"),
        shutil.which("msedge"),
    ]
    browser = next((Path(b) for b in browsers if b and Path(b).exists()), None)
    if browser is None:
        return False
    tmp_pdf = pdf_path.with_suffix(".tmp.pdf")
    if tmp_pdf.exists():
        tmp_pdf.unlink()
    with tempfile.TemporaryDirectory(prefix="slides_pdf_") as tmp_profile:
        cmd = [
            str(browser), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
            f"--user-data-dir={tmp_profile}", f"--print-to-pdf={tmp_pdf.resolve()}",
            html_path.resolve().as_uri(),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=False)
        if not tmp_pdf.exists() or tmp_pdf.stat().st_size == 0:
            return False
        tmp_pdf.replace(pdf_path)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Build versioned slide deck under modeling/docs/slide/<version>/")
    parser.add_argument("--version", default="v3", help="Output version folder under modeling/docs/slide/ (default: v3)")
    args = parser.parse_args()

    out_dir = DOCS_DIR / "slide" / args.version
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "SLIDES.html"
    pdf_path = out_dir / "SLIDES.pdf"
    html_path.write_text(build_html(), encoding="utf-8")
    print(f"[OK] Generated HTML deck: {html_path} ({html_path.stat().st_size / 1e6:.2f} MB)")
    if export_pdf(html_path, pdf_path):
        print(f"[OK] Exported PDF: {pdf_path} ({pdf_path.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
