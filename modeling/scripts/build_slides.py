"""Build self-contained 16:9 Keynote HTML deck (`modeling/docs/SLIDES.html`)
and export crisp 16:9 PDF (`modeling/docs/SLIDES.pdf`) via headless Chrome/Edge.

Design principles:
  - 14 minimal-text (Hyperframe) slides, intuitive conceptual language (avoid dense numeric/layer jargon).
  - Every content slide clearly highlights WHAT / WHY / WHEN / WHICH / HOW alongside a large project visual.
  - Dedicated Slide 09 for Training Monitoring backed by real project logs (`slide_monitoring_dashboard.png`).
  - 100% factual & verified against `modeling/docs/FINAL_WORD.md` and `modeling/docs/OUTLINE_REPORT.md`.
"""

from __future__ import annotations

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
    jpeg_quality: int = 88,
    crop_box: tuple[int, int, int, int] | None = None,
) -> str:
    """Embed project image cleanly as base64 data URI (supports optional pixel crop)."""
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
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def ww_vertical(what: str, why: str, when: str, which: str, how: str, compact: bool = False) -> str:
    """Render clean 5-row WHAT / WHY / WHEN / WHICH / HOW card stack."""
    cls = "ww-stack ww-compact" if compact else "ww-stack"
    return f"""
    <div class="{cls}">
      <div class="ww-item ww-what"><span class="ww-badge b-what">WHAT</span><div class="ww-txt">{what}</div></div>
      <div class="ww-item ww-why"><span class="ww-badge b-why">WHY</span><div class="ww-txt">{why}</div></div>
      <div class="ww-item ww-when"><span class="ww-badge b-when">WHEN</span><div class="ww-txt">{when}</div></div>
      <div class="ww-item ww-which"><span class="ww-badge b-which">WHICH</span><div class="ww-txt">{which}</div></div>
      <div class="ww-item ww-how"><span class="ww-badge b-how">HOW</span><div class="ww-txt">{how}</div></div>
    </div>
    """


def ww_horizontal(what: str, why: str, when: str, which: str, how: str) -> str:
    """Render crisp 5-column horizontal WHAT | WHY | WHEN | WHICH | HOW ribbon."""
    return f"""
    <div class="ww-row-5">
      <div class="ww-col ww-what"><span class="ww-badge b-what">WHAT</span><div class="ww-txt">{what}</div></div>
      <div class="ww-col ww-why"><span class="ww-badge b-why">WHY</span><div class="ww-txt">{why}</div></div>
      <div class="ww-col ww-when"><span class="ww-badge b-when">WHEN</span><div class="ww-txt">{when}</div></div>
      <div class="ww-col ww-which"><span class="ww-badge b-which">WHICH</span><div class="ww-txt">{which}</div></div>
      <div class="ww-col ww-how"><span class="ww-badge b-how">HOW</span><div class="ww-txt">{how}</div></div>
    </div>
    """


def build_html() -> str:
    demo_rel = "modeling/experiments/comparison/plots/04_demo_e0_vs_e2_qualitative.jpg"
    imgs = {
        "hero": img_to_data_uri("modeling/experiments/comparison/demo_samples/case3_blur_e2_demo.jpg", max_w=1280),
        "samples": img_to_data_uri("modeling/experiments/eda/plots/00_dataset_samples_with_boxes.jpg", max_w=1400),
        "scale": img_to_data_uri("modeling/experiments/eda/plots/04_ball_scale_after_resize.png", max_w=1500),
        "occlusion": img_to_data_uri("modeling/experiments/eda/plots/06_occlusion_and_outliers.png", max_w=1500),
        "yolo26": img_to_data_uri("modeling/docs/figures/slide_yolo26_intuitive.png", max_w=1600),
        "pipeline": img_to_data_uri("modeling/docs/figures/slide_pipeline_intuitive.png", max_w=1600),
        "curves": img_to_data_uri("modeling/experiments/comparison/plots/01_training_curves_e1_vs_e2.png", max_w=1500),
        "monitor": img_to_data_uri("modeling/docs/figures/slide_monitoring_dashboard.png", max_w=1600),
        "ablation": img_to_data_uri("modeling/experiments/comparison/plots/02_ablation_e0_e1_e2_vs_paper.png", max_w=1500),
        "demo1": img_to_data_uri(demo_rel, max_w=1200, jpeg_quality=90, crop_box=(0, 54, 1930, 628)),
        "demo2": img_to_data_uri(demo_rel, max_w=1200, jpeg_quality=90, crop_box=(0, 640, 1930, 1215)),
        "demo3": img_to_data_uri(demo_rel, max_w=1200, jpeg_quality=90, crop_box=(0, 1227, 1930, 1800)),
        "demo4": img_to_data_uri(demo_rel, max_w=1200, jpeg_quality=90, crop_box=(0, 1813, 1930, 2386)),
        "slices": img_to_data_uri("modeling/experiments/comparison/plots/03_slice_improvement_e0_e1_e2.png", max_w=1500),
        "gallery": img_to_data_uri("modeling/docs/figures/ch5_fig_e2_error_gallery_2x2.jpg", max_w=1500),
    }

    slides = [
        # ---------------- SLIDE 01: COVER ----------------
        (
            "slide-dark",
            f"""
            <div class="cover-grid">
              <div class="cover-left">
                <div class="eyebrow-dark">HỌC SÂU · [012012710502] - CNS_CS1 · NHÓM 8</div>
                <h1 class="cover-title">Hệ thống Phân tích Trận Bóng đá từ Video Truyền hình</h1>
                <p class="cover-sub">Trọng tâm: Mô hình Phát hiện Cầu thủ &amp; Quả bóng (<strong>Object Detection — YOLO26n</strong>)</p>
                <div class="cover-pills">
                  <span class="pill-green">SoccerNet_v3_H250</span>
                  <span class="pill-blue">Vượt mốc Bài báo gốc</span>
                  <span class="pill-slate">Gọn nhẹ · ~33.5 FPS</span>
                </div>
                <div class="cover-meta">Nhóm thực hiện: <strong>Nhóm 8</strong> &nbsp;|&nbsp; Khung trình bày: <strong>What · Why · When · Which · How</strong></div>
              </div>
              <div class="cover-right">
                <div class="hero-frame">
                  <img src="{imgs['hero']}" alt="E2 Demo Motion Blur" />
                  <div class="hero-caption">Demo thực tế mô hình chốt E2: bắt trúng bóng kéo vệt mờ &amp; thủ môn bay ngang</div>
                </div>
              </div>
            </div>
            """,
            "Chào thầy/cô và các bạn. Em đại diện Nhóm 8 trình bày đề tài Xây dựng hệ thống phân tích trận bóng đá từ video truyền hình, tập trung vào bài toán cốt lõi là phát hiện cầu thủ và quả bóng. Mọi phần sẽ được trình bày rõ theo 5 góc nhìn: What – Why – When – Which – How.",
        ),
        # ---------------- SLIDE 02: PROBLEM & SCOPE ----------------
        (
            "slide-light",
            f"""
            <div class="hdr"><span class="tag">02 · BÀI TOÁN &amp; PHẠM VI</span><h2>Task 1 (Phát hiện Bóng &amp; Người) là nền tảng của toàn hệ thống</h2><span class="pnum">02 / 14</span></div>
            <div class="stage col-stack">
              <div class="flow-row">
                <div class="flow-card flow-active">
                  <div class="flow-badge">BẮT BUỘC · HOÀN THÀNH</div>
                  <div class="flow-num">Task 1</div>
                  <div class="flow-name">Object Detection</div>
                  <div class="flow-desc">Phát hiện <code>ball</code> &amp; <code>person</code></div>
                </div>
                <div class="flow-arrow">→</div>
                <div class="flow-card">
                  <div class="flow-badge-muted">MỞ RỘNG</div>
                  <div class="flow-num">Task 2</div>
                  <div class="flow-name">Tracking</div>
                  <div class="flow-desc">Gán ID theo chuỗi frame</div>
                </div>
                <div class="flow-arrow">→</div>
                <div class="flow-card">
                  <div class="flow-badge-muted">MỞ RỘNG</div>
                  <div class="flow-num">Task 3</div>
                  <div class="flow-name">Team Assign</div>
                  <div class="flow-desc">Phân đội / TM / trọng tài</div>
                </div>
                <div class="flow-arrow">→</div>
                <div class="flow-card">
                  <div class="flow-badge-muted">MỞ RỘNG</div>
                  <div class="flow-num">Task 4</div>
                  <div class="flow-name">Pitch 2D</div>
                  <div class="flow-desc">Chiếu tọa độ sân bóng</div>
                </div>
                <div class="flow-arrow">→</div>
                <div class="flow-card">
                  <div class="flow-badge-muted">MỞ RỘNG</div>
                  <div class="flow-num">Task 5</div>
                  <div class="flow-name">Analytics</div>
                  <div class="flow-desc">Tốc độ, cự ly, chiến thuật</div>
                </div>
              </div>
              {ww_horizontal(
                  what="Nhận diện 2D quả bóng (<code>ball</code>) &amp; người trên sân (<code>person</code>)",
                  why="Sai hoặc mất dấu quả bóng nhỏ sẽ làm hỏng mọi bước phân tích sau",
                  when="Bước đầu tiên ngay khi đưa khung hình video trận đấu vào",
                  which="<strong>PyTorch</strong> · <strong>Ultralytics YOLO26</strong> (Thị giác máy tính Học sâu)",
                  how="Khóa sâu <strong>Task 1</strong> trên ảnh tĩnh, vượt mốc bài báo gốc 2023",
              )}
            </div>
            """,
            "WHAT: Bài toán Object Detection 2D cho 2 lớp quả bóng và người trên sân. WHY: Là nền tảng của chuỗi 5 bước; bóng nhỏ, bay nhanh và hay dính chân nên phát hiện sai là hỏng hết các bước sau. WHEN: Chạy ngay bước đầu khi đưa video trận đấu vào (ưu tiên tự động hóa offline, tốc độ đủ mượt mở rộng gần realtime). WHICH: Hệ sinh thái PyTorch và Ultralytics YOLO26. HOW: Do dữ liệu gốc là ảnh rời không có nhãn ID hay tọa độ sân, nhóm tập trung làm sâu Task 1 và đặt mốc vượt bài báo Moutselos 2023.",
        ),
        # ---------------- SLIDE 03: DATASET & AUDIT ----------------
        (
            "slide-light",
            f"""
            <div class="hdr"><span class="tag">03 · DỮ LIỆU &amp; KIỂM TOÁN</span><h2><code>SoccerNet_v3_H250</code> — Kiểm toán sạch, 0% Rò rỉ Trận đấu</h2><span class="pnum">03 / 14</span></div>
            <div class="stage split-38-62">
              {ww_vertical(
                  what="Bộ ảnh bóng đá truyền hình (~20K ảnh, ~400 trận) + <strong>Kiểm toán tự động</strong>",
                  why="Chặn ảnh hỏng, lỗi nhãn &amp; rò rỉ cùng trận đấu giữa Train và Test",
                  when="Thực hiện đầu tiên ngay khi nhận dữ liệu, trước mọi bước huấn luyện",
                  which="<strong>Python</strong> · <strong>Pillow</strong> · <strong>hashlib (MD5)</strong> · <strong>Pandas</strong> · <strong>NTFS Hardlink</strong>",
                  how="Xác nhận <strong>0 lỗi &amp; 0 leakage</strong>; lọc ảnh trùng nội bộ ở train không tốn đĩa thừa",
              )}
              <div class="vis-box">
                <img src="{imgs['samples']}" alt="Dataset Samples" />
                <div class="vis-cap">6 khung mẫu thực tế từ <code>SoccerNet_v3_H250</code> (giữ nguyên Valid &amp; Test so 1–1 bài báo gốc)</div>
              </div>
            </div>
            """,
            "WHAT: Bộ dữ liệu mở SoccerNet_v3_H250 gồm gần 20,000 ảnh từ gần 400 trận đấu truyền hình châu Âu, kèm bước kiểm toán tự động. WHY: Tránh ảo giác hiệu năng do ảnh hỏng, lỗi định dạng nhãn hay cùng một trận bị rò rỉ chéo sang tập Test. WHEN: Chạy đầu tiên trước khi đụng đến mô hình. WHICH: Python, Pillow kiểm tra ảnh, hashlib MD5 phát hiện trùng lặp, Pandas thống kê và NTFS Hardlink gom tập sạch không tốn thêm ổ cứng. HOW: Xác nhận 0 ảnh hỏng, 0 lỗi nhãn, 0 trận rò rỉ chéo; lọc sạch 10 ảnh trùng nội bộ ở tập train và giữ nguyên Valid/Test.",
        ),
        # ---------------- SLIDE 04: EDA #1 SCALE ----------------
        (
            "slide-light",
            f"""
            <div class="hdr"><span class="tag">04 · PHÂN TÍCH EDA #1</span><h2>Nút thắt Độ phân giải: Ảnh nhỏ làm quả bóng bị hòa lẫn nền cỏ</h2><span class="pnum">04 / 14</span></div>
            <div class="stage split-60-40">
              <div class="vis-box">
                <img src="{imgs['scale']}" alt="Ball Scale After Resize" />
              </div>
              {ww_vertical(
                  what="Phân tích mức độ <strong>co nhỏ quả bóng</strong> khi thu ảnh về 640 / 960 / 1280",
                  why="Ở cỡ chuẩn <strong>640</strong>, hơn nửa số bóng quá nhỏ → dễ hòa lẫn cỏ &amp; tất",
                  when="Khâu khảo sát dữ liệu (EDA) trước khi chốt cấu hình huấn luyện",
                  which="<strong>Pandas</strong> · <strong>NumPy</strong> · <strong>Matplotlib</strong> (mô phỏng resize giữ tỉ lệ)",
                  how="Chứng minh cỡ <strong>1280</strong> giữ rõ hình bóng → ưu tiên số 1 cho vòng <strong>E2</strong>",
              )}
            </div>
            """,
            "WHAT: Phân tích độ suy giảm kích thước quả bóng khi đưa ảnh trận đấu vào các cỡ 640, 960 và 1280. WHY: Trên góc quay rộng, quả bóng vốn rất nhỏ; thu về 640 làm hơn một nửa số bóng co dưới một ô lưới đặc trưng, dễ biến mất vào cỏ và tất cầu thủ. WHEN: Làm ở bước EDA để thiết kế thí nghiệm dựa trên bằng chứng thay vì đoán mò. WHICH: Pandas, NumPy mô phỏng thu phóng giữ tỉ lệ letterbox và Matplotlib trực quan hóa. HOW: Ở 1280 hầu hết quả bóng giữ rõ hình khối, trở thành cơ sở trực tiếp để nhóm nâng độ phân giải lên 1280 ở vòng E2.",
        ),
        # ---------------- SLIDE 05: EDA #2 OCCLUSION ----------------
        (
            "slide-light",
            f"""
            <div class="hdr"><span class="tag">05 · PHÂN TÍCH EDA #2</span><h2>Bóng hay dính chân cầu thủ &amp; Nhiều khung hình không có bóng</h2><span class="pnum">05 / 14</span></div>
            <div class="stage split-60-40">
              <div class="vis-box">
                <img src="{imgs['occlusion']}" alt="Occlusion and Outliers" />
              </div>
              {ww_vertical(
                  what="Đo mức độ <strong>bóng chồng lấn người</strong> &amp; tỷ lệ <strong>khung hình âm (0-ball)</strong>",
                  why="Lọc đè chéo lớp sẽ xóa mất bóng dính chân; ảnh không bóng dễ gây báo ảo",
                  when="Khi thiết kế hậu xử lý dự đoán và xây bộ thước đo đánh giá",
                  which="<strong>Pandas</strong> · <strong>NumPy</strong> · <strong>Matplotlib</strong> + xuất thẻ <code>image_tags.csv</code>",
                  how="<strong>Tắt lọc chéo lớp</strong>, thêm chỉ số báo nhầm <code>0-ball</code> &amp; chia lát cắt soi lỗi",
              )}
            </div>
            """,
            "WHAT: Phân tích hai đặc thù thực tế: gần một nửa quả bóng chạm hoặc nằm trong hộp người cầu thủ, và hơn một phần năm số khung hình không có bóng. WHY: Nếu bật lọc chéo lớp thông thường sẽ xóa nhầm bóng dưới chân; còn nếu không đo ảnh không bóng, mô hình rất dễ báo nhầm chấm trắng hay găng tay thành bóng. WHEN: Dùng khi cấu hình hậu xử lý và thiết kế tiêu chí chấm điểm. WHICH: Pandas, NumPy, Matplotlib và tự động xuất tệp gắn thẻ tình huống image_tags.csv. HOW: Tắt agnostic_nms để bảo vệ bóng dính người, bổ sung chỉ số báo nhầm trên ảnh 0-ball và dùng thẻ tình huống để soi lỗi sau này.",
        ),
        # ---------------- SLIDE 06: YOLO26 ARCHITECTURE ----------------
        (
            "slide-light",
            f"""
            <div class="hdr"><span class="tag">06 · KIẾN TRÚC MÔ HÌNH</span><h2><code>YOLO26n</code>: Backbone Pretrained COCO &amp; Head NMS-Free gọn nhẹ</h2><span class="pnum">06 / 14</span></div>
            <div class="stage top-vis">
              <div class="vis-box vis-wide">
                <img src="{imgs['yolo26']}" alt="YOLO26 Intuitive Architecture" />
              </div>
              {ww_horizontal(
                  what="Mạng 1 giai đoạn gồm <strong>Backbone → Neck → Head NMS-Free</strong>",
                  why="Backbone <strong>pretrained COCO</strong> sẵn nền tảng nhận dáng người &amp; bóng; NMS-Free ít xóa nhầm bóng dính chân",
                  when="Khi cần mô hình gọn nhẹ chạy nhanh nhưng nhạy vật thể nhỏ &amp; chồng lấn",
                  which="<strong>PyTorch</strong> · <strong>Ultralytics YOLO26</strong> (kèm <strong>STAL</strong> &amp; tối ưu <strong>MuSGD</strong>)",
                  how="Kế thừa trọng số <strong>COCO</strong>, tinh chỉnh (fine-tune) riêng cho 2 lớp sân bóng ở cỡ 1280",
              )}
            </div>
            """,
            "WHAT: Kiến trúc phát hiện đối tượng 1 giai đoạn gọn nhẹ YOLO26n gồm 3 khối: Backbone trích xuất đặc trưng, Neck trộn đa tỉ lệ, và Head NMS-Free dự đoán trực tiếp. WHY: Backbone đã pretrained trên bộ trọng số COCO nên sẵn nền tảng nhận diện rất tốt dáng người và quả bóng; Neck giữ nét vật nhỏ song song ngữ cảnh sân rộng; còn Head NMS-Free cùng cơ chế STAL ưu tiên vật nhỏ giúp hạn chế xóa nhầm bóng khi dính chân cầu thủ. WHEN: Phù hợp khi cần chạy nhanh trên GPU 8 GB mà vẫn bắt tốt bóng nhỏ. WHICH: PyTorch và thư viện Ultralytics YOLO26 với tối ưu MuSGD. HOW: Tải trọng số COCO gốc của YOLO26n và fine-tune riêng cho 2 lớp ball và person.",
        ),
        # ---------------- SLIDE 07: PIPELINE & 3 SAFEGUARDS ----------------
        (
            "slide-light",
            f"""
            <div class="hdr"><span class="tag">07 · THIẾT KẾ PIPELINE</span><h2>Luồng Xử lý Khép kín &amp; 3 Cơ chế Bảo vệ Tự xây dựng</h2><span class="pnum">07 / 14</span></div>
            <div class="stage top-vis">
              <div class="vis-box vis-wide">
                <img src="{imgs['pipeline']}" alt="Intuitive System Pipeline" />
              </div>
              {ww_horizontal(
                  what="Pipeline di động (Local GPU 8 GB ↔ Colab) + <strong>3 chốt bảo vệ</strong> tự viết",
                  why="Chặn lỗi sập bộ nhớ Windows, tránh lớp người lấn át bóng &amp; chống rò rỉ Test",
                  when="Vận hành huấn luyện dài nhiều giờ và đánh giá chốt mô hình",
                  which="<strong>PyTorch CUDA</strong> · <strong>Ultralytics Trainer</strong> · <strong>YAML</strong> · <strong>pytest</strong>",
                  how="Trainer an toàn Windows, tách riêng <code>best_ball.pt</code>, khóa tập Test &amp; pass <strong>18/18 test</strong>",
              )}
            </div>
            """,
            "WHAT: Quy trình huấn luyện và đánh giá khép kín chạy linh hoạt giữa laptop Windows 8 GB và Colab, tích hợp 3 giải pháp kỹ thuật tự xây dựng. WHY: Chạy mặc định dễ gặp 3 bẫy: Windows sập bộ nhớ khi nạp ảnh lớn song song; cơ chế lưu best.pt mặc định bị lớp cầu thủ lấn át mất quả bóng; và dễ vô tình tune theo tập Test. WHEN: Xuyên suốt quá trình train dài giờ và chốt nghiệm thu. WHICH: PyTorch CUDA, kế thừa Ultralytics Trainer, cấu hình YAML và bộ kiểm thử tự động pytest. HOW: Tùy biến Trainer chạy liên tục gần 8 giờ không crash, lưu riêng best_ball.pt kèm chốt bảo vệ lớp người, khóa tập Test 1 lần và pass toàn bộ 18 bài unit test.",
        ),
        # ---------------- SLIDE 08: TRAINING LOOP ----------------
        (
            "slide-light",
            f"""
            <div class="hdr"><span class="tag">08 · TRAINING LOOP</span><h2>Vòng lặp Có kiểm soát <code>E0 → E1 → E2</code>: Đổi đúng 1 biến mỗi vòng</h2><span class="pnum">08 / 14</span></div>
            <div class="stage split-60-40">
              <div class="vis-box">
                <img src="{imgs['curves']}" alt="Training Curves E1 vs E2" />
              </div>
              {ww_vertical(
                  what="Chuỗi 3 vòng: <strong>E0</strong> (gốc COCO) → <strong>E1</strong> (học sân bóng 640) → <strong>E2</strong> (nâng 1280)",
                  why="Đổi đúng <strong>1 biến/vòng</strong> giúp chứng minh nguồn gốc bước nhảy hiệu năng",
                  when="Giai đoạn tinh chỉnh mô hình và quyết định hướng nâng cấp tiếp theo",
                  which="<strong>Ultralytics YOLO</strong> · <strong>YAML Config</strong> · <strong>PyTorch AMP</strong> &amp; gom batch",
                  how="E1 bão hòa ở 640 → E2 (1280) mới <strong>Ep 1 đã ngang cả E1</strong>, dừng sạch Ep 28 còn <code>--resume</code>",
              )}
            </div>
            """,
            "WHAT: Vòng lặp thí nghiệm có kiểm soát qua 3 mốc nối tiếp: E0 dùng thẳng mô hình COCO gốc, E1 fine-tune trên dữ liệu bóng đá ở cỡ 640, và E2 chỉ thay đổi duy nhất độ phân giải lên 1280. WHY: Mỗi vòng đổi đúng một yếu tố giúp biết chắc phần tăng trưởng đến từ học miền bóng đá hay từ tăng độ nét ảnh. WHEN: Trong giai đoạn huấn luyện và ra quyết định tối ưu. WHICH: Quản lý bằng YAML config, huấn luyện qua Ultralytics YOLO kết hợp tính toán hỗn hợp AMP và gom batch gradient ổn định trên GPU 8 GB. HOW: E1 sớm chạm trần bão hòa ở 640; sang E2 ngay Epoch 1 đã ngang cả 80 epoch của E1 và tiếp tục tăng đều tới Epoch 28 — dừng sạch theo tiến độ báo cáo và giữ nguyên trạng thái để resume sau.",
        ),
        # ---------------- SLIDE 09: TRAINING MONITORING (NEW!) ----------------
        (
            "slide-light",
            f"""
            <div class="hdr"><span class="tag">09 · MONITORING (GIÁM SÁT)</span><h2>Giám sát Huấn luyện Đa chiều: Hội tụ · Checkpoint Bóng · GPU · An toàn</h2><span class="pnum">09 / 14</span></div>
            <div class="stage split-60-40">
              <div class="vis-box">
                <img src="{imgs['monitor']}" alt="Real E2 Training Monitoring Dashboard" />
              </div>
              {ww_vertical(
                  what="Theo dõi <strong>4 trục</strong>: Loss hội tụ, Checkpoint bóng, Bộ nhớ GPU &amp; Tốc độ/Khôi phục",
                  why="Chặn sớm <strong>overfit</strong>, tránh lớp người kéo lệch <code>best.pt</code> &amp; chống sập máy",
                  when="Tự động ghi nhận sau <strong>mỗi epoch</strong> xuyên suốt nhiều giờ huấn luyện",
                  which="<strong>BallCheckpointCallback</strong> (tự viết) · <strong>Ultralytics Logger</strong> · <strong>CUDA / nvidia-smi</strong>",
                  how="Loss giảm đều; <code>best_ball.pt</code> giữ đỉnh Ep 24–27; VRAM ổn định ~6/8 GB, <strong>0 crash</strong>",
              )}
            </div>
            """,
            "WHAT: Hệ thống giám sát huấn luyện đa chiều theo dõi cùng lúc 4 nhóm tín hiệu: độ hội tụ Loss trên tập học và tập thẩm định, điểm số chọn checkpoint ưu tiên bóng, tài nguyên bộ nhớ GPU và độ ổn định tốc độ kèm khả năng khôi phục. WHY: Quá trình train ảnh lớn kéo dài nhiều giờ rất dễ bị học vẹt, bị lớp người lấn át khi lưu trọng số, hoặc tràn VRAM làm sập máy giữa chừng. WHEN: Chạy tự động sau từng epoch trong suốt vòng lặp huấn luyện. WHICH: Kết hợp Ultralytics Logger, Callback tự viết BallCheckpointCallback xuất tệp ball_metrics.csv, theo dõi bộ nhớ qua PyTorch CUDA Memory và nvidia-smi. HOW: Biểu đồ thực tế vòng E2 cho thấy Train và Val Loss cùng giảm đều không overfit; giai đoạn Ep 24–27 best_ball.pt bảo vệ đúng đỉnh quả bóng khi best.pt mặc định bị người kéo lệch; VRAM luôn giữ an toàn quanh 6 GB dưới trần 8 GB và lưu định kỳ để resume an toàn.",
        ),
        # ---------------- SLIDE 10: HELD-OUT TEST VS PAPER ----------------
        (
            "slide-light",
            f"""
            <div class="hdr"><span class="tag">10 · HELD-OUT TEST (1 LẦN)</span><h2>Vượt toàn diện Bài báo gốc với mô hình gọn nhẹ hơn ~20%</h2><span class="pnum">10 / 14</span></div>
            <div class="stage split-52-48">
              <div class="vis-box">
                <img src="{imgs['ablation']}" alt="Ablation vs Paper Table I" />
              </div>
              <div class="side-test">
                <table class="clean-tbl">
                  <thead>
                    <tr><th>Mô hình (Test 2,692 ảnh)</th><th>Params</th><th>Ball AP11</th><th>Recall 5px</th><th>Person mAP</th></tr>
                  </thead>
                  <tbody>
                    <tr><td>FootAndBall (Paper)</td><td>0.20M</td><td>0.0165</td><td>67.8%</td><td>0.1045</td></tr>
                    <tr><td>YOLOv8n @ 640 (Paper)</td><td>3.01M</td><td>0.3093</td><td>41.0%</td><td>0.6824</td></tr>
                    <tr><td><strong>YOLOv8n @ 1200 (Ep 56)</strong></td><td>3.01M</td><td>0.5361</td><td>70.7%</td><td>0.7025</td></tr>
                    <tr class="row-win"><td><strong>E2 YOLO26n @ 1280 (Ep 28)</strong></td><td><strong>2.39M</strong></td><td><strong>0.6301</strong></td><td><strong>74.67%</strong></td><td><strong>0.7123</strong></td></tr>
                  </tbody>
                </table>
                {ww_vertical(
                    what="Chấm <strong>1 lần duy nhất</strong> trên tập Test độc lập, so 1–1 bài báo 2023",
                    why="Đo năng lực tổng quát thật trên các trận đấu mô hình chưa từng gặp",
                    when="Cuối quy trình, sau khi đóng băng mô hình &amp; khóa ngưỡng từ Validation",
                    which="Bộ đánh giá tự xây <code>evaluate.py</code> (<code>AP11</code>, <code>COCO mAP</code>, <code>Center Recall</code>)",
                    how="Nhẹ hơn <strong>20.5%</strong> tham số, chạy 1/2 epoch nhưng vượt toàn diện · <strong>~33.5 FPS</strong>",
                    compact=True,
                )}
              </div>
            </div>
            """,
            "WHAT: Kiểm thử chính thức duy nhất 1 lần trên tập Held-Out Test độc lập gồm 2,692 ảnh và so sánh trực tiếp với bảng kết quả bài báo Moutselos 2023. WHY: Chỉ dữ liệu hoàn toàn mới mới chứng minh được mô hình không bị học thuộc theo tập Validation. WHEN: Sau khi chốt xong trọng số và khóa cứng ngưỡng tin cậy từ Validation. WHICH: Bộ đánh giá thống nhất evaluate.py tự viết đo cả chỉ số chuẩn bài báo lẫn chỉ số bắt tâm bóng và báo nhầm ảnh 0-ball. HOW: Dù nhẹ hơn 20.5% tham số và mới train một nửa số vòng, E2 vượt toàn diện mốc YOLOv8n @ 1200 của bài báo (Ball AP11 0.6301, Recall r=5px 74.67%, Person COCO mAP 0.7123), ổn định trên các giải đấu ở tốc độ ~33.5 FPS.",
        ),
        # ---------------- SLIDE 11: QUALITATIVE DEMO ----------------
        (
            "slide-light",
            f"""
            <div class="hdr"><span class="tag">11 · DEMO TRỰC QUAN</span><h2>Kiểm chứng Bằng mắt: Trước (<code>E0 Gốc</code>) vs Sau (<code>E2 Chốt · 5.3 MB</code>)</h2><span class="pnum">11 / 14</span></div>
            <div class="stage top-vis-tight">
              <div class="demo-grid-2x2">
                <div class="demo-card">
                  <div class="demo-img-wrap"><img src="{imgs['demo1']}" alt="Case 1 Live 1080p" /></div>
                  <div class="demo-cap"><span class="d-badge">1 · LIVE 1080p</span> E0 sót bóng → E2 bắt trúng bóng nhỏ &amp; đủ cầu thủ</div>
                </div>
                <div class="demo-card">
                  <div class="demo-img-wrap"><img src="{imgs['demo2']}" alt="Case 2 Overlap" /></div>
                  <div class="demo-cap"><span class="d-badge">2 · DÍNH CHÂN</span> E0 mất dấu → E2 tách rạch ròi cả người &amp; bóng</div>
                </div>
                <div class="demo-card">
                  <div class="demo-img-wrap"><img src="{imgs['demo3']}" alt="Case 3 Motion Blur" /></div>
                  <div class="demo-cap"><span class="d-badge">3 · MOTION-BLUR</span> E0 sót cả bóng &amp; thủ môn → E2 bắt trọn cả hai</div>
                </div>
                <div class="demo-card">
                  <div class="demo-img-wrap"><img src="{imgs['demo4']}" alt="Case 4 Negative 0-Ball" /></div>
                  <div class="demo-cap"><span class="d-badge d-badge-green">4 · ẢNH 0-BALL</span> E0 báo nhầm chấm 11m → E2 sạch tuyệt đối</div>
                </div>
              </div>
              <div class="ww-bar-compact">
                <span><b class="t-what">WHAT</b> So sánh ảnh suy luận thật</span>
                <span><b class="t-why">WHY</b> Kiểm chứng cảm quan trên ca khó</span>
                <span><b class="t-when">WHEN</b> Nghiệm thu trước bàn giao</span>
                <span><b class="t-which">WHICH</b> Ultralytics · OpenCV · Pillow</span>
                <span><b class="t-how">HOW</b> Kèm ô phóng to 4× vùng bóng</span>
              </div>
            </div>
            """,
            "WHAT: Đối chiếu trực quan giữa mô hình gốc chưa tinh chỉnh E0 và mô hình hoàn thiện E2 trên 4 tình huống thực tế khó nhất. WHY: Kiểm chứng bằng mắt giúp thấy rõ chất lượng sử dụng thực tế chứ không chỉ nhìn bảng số. WHEN: Thực hiện ở khâu nghiệm thu sản phẩm. WHICH: Suy luận qua Ultralytics, vẽ khung và ô phóng to 4 lần bằng OpenCV và Pillow. HOW: E2 khắc phục trọn vẹn cả 4 ca khó — từ bóng nhỏ góc rộng 1080p, bóng dính chân cầu thủ, bóng kéo vệt mờ kèm thủ môn bay ngang, cho tới lọc sạch lỗi báo nhầm chấm 11m trên ảnh không có bóng.",
        ),
        # ---------------- SLIDE 12: SLICE ERROR ANALYSIS ----------------
        (
            "slide-light",
            f"""
            <div class="hdr"><span class="tag">12 · PHÂN TÍCH LỖI (LÁT CẮT)</span><h2>Mọi tình huống đều bứt phá — Định vị rõ nút thắt còn lại</h2><span class="pnum">12 / 14</span></div>
            <div class="stage split-60-40">
              <div class="vis-box">
                <img src="{imgs['slices']}" alt="Slice Improvement E0 E1 E2" />
              </div>
              {ww_vertical(
                  what="Tách hiệu năng theo <strong>7 nhóm tình huống</strong> (chồng lấn, kích thước, góc quay...)",
                  why="Chỉ số trung bình dễ che giấu điểm yếu cục bộ của mô hình",
                  when="Sau mỗi vòng đánh giá để chọn đúng hướng cải tiến tiếp theo",
                  which="<strong>Pandas</strong> · <strong>Matplotlib</strong> + kết nối tệp thẻ <code>image_tags.csv</code>",
                  how="Full HD &amp; bóng nhỏ tăng mạnh; <strong>bóng dính nặng</strong> tăng ~19× nhưng vẫn là nửa số lỗi sót",
              )}
            </div>
            """,
            "WHAT: Phân rã chất lượng phát hiện bóng theo 7 nhóm tình huống thực tế như độ dính cầu thủ, cỡ bóng, độ phân giải khung hình và góc quay trực tiếp hay quay chậm. WHY: Điểm tổng dễ che lấp điểm yếu cục bộ, cần bóc tách để biết sửa ở đâu. WHEN: Chạy sau mỗi vòng đánh giá trên Validation. WHICH: Kết nối tệp thẻ tình huống image_tags.csv bằng Pandas và trực quan hóa với Matplotlib. HOW: Ảnh Full HD gần bắt kịp HD, bóng siêu nhỏ đạt kết quả rất tốt; đặc biệt bóng bị che nặng đã tăng gần 19 lần so với mốc gốc nhưng vẫn chiếm quá nửa số lỗi bỏ sót — chỉ rõ đích ngắm tối ưu tiếp theo.",
        ),
        # ---------------- SLIDE 13: ERROR GALLERY & LIMITATIONS ----------------
        (
            "slide-light",
            f"""
            <div class="hdr"><span class="tag">13 · SOI LỖI &amp; HẠN CHẾ</span><h2>Error Gallery 4× Zoom: Tách lỗi thật, giới hạn phép đo &amp; nhiễu nhãn</h2><span class="pnum">13 / 14</span></div>
            <div class="stage split-62-38">
              <div class="vis-box">
                <img src="{imgs['gallery']}" alt="E2 Error Gallery 2x2" />
              </div>
              {ww_vertical(
                  what="Trích xuất ảnh lỗi điển hình (<strong>4× Zoom</strong>) &amp; tổng kết hạn chế hệ thống",
                  why="Phân biệt rạch ròi <strong>lỗi thật của mô hình</strong> với nhiễu nhãn hay thước đo chặt",
                  when="Trước khi kết luận hạn chế và thiết kế giải pháp cho phiên bản sau",
                  which="<strong>Error Gallery</strong> tự viết (<strong>OpenCV</strong> · <strong>Pillow</strong> tự cắt phóng to ca lỗi)",
                  how="Lỗi thật: <strong>nhầm găng tay trắng</strong> · Hạn chế: chạy đơn khung, dừng Ep 28, gộp <code>person</code>",
              )}
            </div>
            """,
            "WHAT: Bộ sưu tập ảnh lỗi phóng to 4 lần Error Gallery và tổng kết trung thực các giới hạn hiện tại. WHY: Giúp phân tách rõ đâu là lỗi thật của mô hình, đâu là do thước đo quá chặt hay nhãn gốc gắn sót. WHEN: Trước khi chốt hạn chế và định hướng mở rộng. WHICH: Module tự xuất Error Gallery bằng OpenCV và Pillow. HOW: Soi thực tế cho thấy lỗi báo nhầm chủ yếu là găng tay trắng thủ môn hoặc bàn tay mờ sát cỏ; bóng cận cảnh lớn bắt rất khít nhưng lệch tâm nhẹ bị thước đo 5px phạt; thậm chí có ảnh nhãn gốc bỏ sót bóng thật nhưng E2 bắt đúng. Hạn chế hiện tại là suy luận đơn khung rời, mới dừng ở Ep 28 và chưa tách riêng vai trò trong lớp người.",
        ),
        # ---------------- SLIDE 14: CONCLUSION & ROADMAP ----------------
        (
            "slide-dark",
            """
            <div class="hdr-dark"><span class="tag-dark">14 · KẾT LUẬN &amp; HƯỚNG PHÁT TRIỂN</span><h2 class="h2-dark">Hoàn thành vượt mục tiêu Task 1 — Sẵn sàng mở rộng Pipeline Video</h2><span class="pnum-dark">14 / 14</span></div>
            <div class="stage col-stack-dark">
              <div class="kpi-row-4">
                <div class="dkpi">
                  <div class="dkpi-num c-emerald">0.6301</div>
                  <div class="dkpi-lbl">Ball AP11 (Test)</div>
                  <div class="dkpi-sub">Vượt rõ mốc Paper YOLOv8n</div>
                </div>
                <div class="dkpi">
                  <div class="dkpi-num c-emerald">74.67%</div>
                  <div class="dkpi-lbl">Recall bắt tâm bóng</div>
                  <div class="dkpi-sub">Ổn định cao · Ít báo nhầm</div>
                </div>
                <div class="dkpi">
                  <div class="dkpi-num c-sky">-20.5%</div>
                  <div class="dkpi-lbl">Nhẹ hơn về Tham số</div>
                  <div class="dkpi-sub">Gọn chỉ 5.3 MB (YOLO26n)</div>
                </div>
                <div class="dkpi">
                  <div class="dkpi-num c-sky">~33.5 FPS</div>
                  <div class="dkpi-lbl">Tốc độ thực tế @ 1280</div>
                  <div class="dkpi-sub">Chạy mượt trên GPU 8 GB</div>
                </div>
              </div>
              <div class="roadmap-3">
                <div class="rm-card">
                  <div class="rm-step">CHẶNG 1 · TỐI ƯU MÔ HÌNH</div>
                  <div class="rm-title">Train nối tiếp &amp; Xử lý bóng dính chân</div>
                  <div class="rm-desc"><strong>How:</strong> Dùng <code>--resume</code> chạy tiếp E2, giảm mức cắt ghép ảnh mạnh để nâng điểm bóng bị che nặng</div>
                </div>
                <div class="rm-card">
                  <div class="rm-step">CHẶNG 2 · ĐÓNG GÓI TRIỂN KHAI</div>
                  <div class="rm-title">Tăng tốc &amp; Tích hợp Dịch vụ Web</div>
                  <div class="rm-desc"><strong>Which:</strong> Xuất <code>ONNX / TensorRT</code> tăng tốc suy luận, gắn API bằng <code>FastAPI</code> nối giao diện web</div>
                </div>
                <div class="rm-card">
                  <div class="rm-step">CHẶNG 3 · PHÂN TÍCH VIDEO (TASK 2–5)</div>
                  <div class="rm-title">Theo dõi quỹ đạo → Thống kê Sân 2D</div>
                  <div class="rm-desc"><strong>Which:</strong> <code>ByteTrack + Kalman</code> lọc sạch lỗi găng tay đơn khung, nội suy bóng khuất &amp; phân đội tự động</div>
                </div>
              </div>
              <div class="thanks-bar">Cảm ơn Thầy/Cô và các bạn đã lắng nghe &nbsp;·&nbsp; <strong>Q &amp; A</strong></div>
            </div>
            """,
            "Tóm lại: Nhóm 8 đã hoàn thiện quy trình Học sâu sạch, không rò rỉ dữ liệu, có giám sát huấn luyện đa chiều trên GPU 8 GB và đạt kết quả vượt mốc bài báo gốc với mô hình gọn nhẹ hơn ở tốc độ ~33.5 FPS. Hướng phát triển gồm 3 chặng: chạy resume tối ưu thêm bóng dính người → xuất ONNX/TensorRT gắn FastAPI → tích hợp ByteTrack + Kalman để lọc lỗi găng tay đơn khung và mở rộng sang phân tích chiến thuật video. Cảm ơn thầy/cô và các bạn, xin mời đặt câu hỏi!",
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
<title>Nhóm 8 — Football Object Detection (YOLO26n · 14 Slides)</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%;
    background: #0F172A;
    font-family: "Segoe UI", Arial, -apple-system, sans-serif;
    overflow: hidden;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .deck-viewport {{
    width: 100vw; height: 100vh;
    display: flex; align-items: center; justify-content: center;
    position: relative;
  }}
  .slide {{
    width: 1280px; height: 720px;
    position: relative;
    display: none;
    flex-direction: column;
    overflow: hidden;
    box-shadow: 0 24px 70px rgba(0,0,0,0.45);
    transform-origin: center center;
  }}
  .slide.active {{ display: flex; }}
  .slide-light {{ background: #FFFFFF; color: #0F172A; padding: 24px 36px 20px 36px; }}
  .slide-dark {{
    background: linear-gradient(135deg, #0B132B 0%, #102542 60%, #0D3B3E 100%);
    color: #F8FAFC;
    padding: 32px 42px 24px 42px;
  }}
  code {{
    font-family: "Cascadia Code", Consolas, monospace;
    background: rgba(15, 23, 42, 0.07);
    padding: 1px 5px; border-radius: 4px; font-size: 0.91em;
  }}
  .slide-dark code {{ background: rgba(255,255,255,0.12); color: #A7F3D0; }}

  /* Header */
  .hdr {{
    display: flex; align-items: center; gap: 13px;
    padding-bottom: 10px; margin-bottom: 13px;
    border-bottom: 2px solid #E2E8F0;
    flex-shrink: 0;
  }}
  .hdr h2 {{ font-size: 21.5px; font-weight: 800; color: #0F172A; letter-spacing: -0.2px; flex: 1; }}
  .tag {{
    background: #0F172A; color: #FFFFFF;
    font-size: 11px; font-weight: 700; letter-spacing: 0.6px;
    padding: 5px 10px; border-radius: 6px; white-space: nowrap;
  }}
  .pnum {{ font-size: 13px; font-weight: 700; color: #64748B; white-space: nowrap; }}

  .hdr-dark {{
    display: flex; align-items: center; gap: 13px;
    padding-bottom: 11px; margin-bottom: 16px;
    border-bottom: 1px solid rgba(255,255,255,0.16);
    flex-shrink: 0;
  }}
  .tag-dark {{
    background: #10B981; color: #052E16;
    font-size: 11px; font-weight: 800; letter-spacing: 0.6px;
    padding: 5px 11px; border-radius: 6px; white-space: nowrap;
  }}
  .h2-dark {{ font-size: 22.5px; font-weight: 800; color: #FFFFFF; flex: 1; }}
  .pnum-dark {{ font-size: 13px; font-weight: 700; color: #94A3B8; }}

  /* Stage layouts */
  .stage {{ flex: 1; min-height: 0; display: flex; gap: 18px; }}
  .col-stack {{ flex-direction: column; justify-content: center; gap: 34px; }}
  .col-stack-dark {{ flex-direction: column; justify-content: center; gap: 26px; }}
  .split-38-62 {{ display: grid; grid-template-columns: 38% 1fr; gap: 20px; align-items: stretch; }}
  .split-60-40 {{ display: grid; grid-template-columns: 60% 1fr; gap: 20px; align-items: stretch; }}
  .split-62-38 {{ display: grid; grid-template-columns: 62% 1fr; gap: 20px; align-items: stretch; }}
  .split-52-48 {{ display: grid; grid-template-columns: 51% 1fr; gap: 18px; align-items: stretch; }}
  .top-vis {{ flex-direction: column; gap: 12px; }}
  .top-vis-tight {{ flex-direction: column; gap: 9px; }}

  /* Cover */
  .cover-grid {{ flex: 1; display: grid; grid-template-columns: 49% 51%; gap: 28px; align-items: center; }}
  .eyebrow-dark {{
    display: inline-block; background: rgba(16,185,129,0.18); color: #34D399;
    border: 1px solid rgba(52,211,153,0.4);
    font-size: 12px; font-weight: 800; letter-spacing: 1px;
    padding: 6px 14px; border-radius: 999px; margin-bottom: 18px;
  }}
  .cover-title {{ font-size: 38px; line-height: 1.18; font-weight: 900; color: #FFFFFF; margin-bottom: 16px; }}
  .cover-sub {{ font-size: 18px; line-height: 1.45; color: #CBD5E1; margin-bottom: 24px; }}
  .cover-sub strong {{ color: #34D399; }}
  .cover-pills {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 28px; }}
  .cover-pills span {{ font-size: 13.5px; font-weight: 700; padding: 7px 14px; border-radius: 8px; }}
  .pill-green {{ background: #059669; color: #FFFFFF; }}
  .pill-blue {{ background: rgba(56,189,248,0.18); color: #7DD3FC; border: 1px solid rgba(125,211,252,0.35); }}
  .pill-slate {{ background: rgba(255,255,255,0.10); color: #E2E8F0; border: 1px solid rgba(255,255,255,0.18); }}
  .cover-meta {{ font-size: 14px; color: #94A3B8; padding-top: 16px; border-top: 1px solid rgba(255,255,255,0.14); }}
  .cover-meta strong {{ color: #FFFFFF; }}
  .hero-frame {{
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.20);
    border-radius: 14px; padding: 12px; overflow: hidden;
  }}
  .hero-frame img {{ width: 100%; height: auto; max-height: 440px; object-fit: contain; border-radius: 9px; display: block; background: #0B132B; }}
  .hero-caption {{ font-size: 12.5px; color: #CBD5E1; margin-top: 10px; text-align: center; font-weight: 600; }}

  /* Visual container */
  .vis-box {{
    background: #FFFFFF; border: 1.5px solid #E2E8F0; border-radius: 12px;
    padding: 8px; display: flex; flex-direction: column; align-items: center; justify-content: center;
    min-height: 0; overflow: hidden;
  }}
  .vis-box img {{ max-width: 100%; max-height: 100%; width: auto; height: auto; object-fit: contain; display: block; }}
  .vis-wide {{ flex: 1; }}
  .vis-cap {{ font-size: 12px; color: #475569; margin-top: 6px; text-align: center; flex-shrink: 0; }}

  /* 5W Framework: Vertical Stack */
  .ww-stack {{ display: flex; flex-direction: column; justify-content: center; gap: 11px; min-height: 0; }}
  .ww-item {{
    display: flex; align-items: flex-start; gap: 11px;
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-left: 5px solid #64748B;
    border-radius: 10px; padding: 11px 13px;
  }}
  .ww-compact {{ gap: 7px; }}
  .ww-compact .ww-item {{ padding: 7px 11px; border-radius: 8px; }}
  .ww-compact .ww-txt {{ font-size: 12.5px; line-height: 1.32; }}
  .ww-compact .ww-badge {{ font-size: 10px; min-width: 52px; padding: 3px 0; }}

  .ww-badge {{
    display: inline-block; min-width: 58px; text-align: center;
    font-size: 10.5px; font-weight: 800; letter-spacing: 0.6px;
    padding: 4px 0; border-radius: 6px; color: #FFFFFF; flex-shrink: 0; margin-top: 1px;
  }}
  .ww-txt {{ font-size: 13.8px; line-height: 1.4; color: #1E293B; }}

  /* 5W Color System */
  .ww-what {{ border-left-color: #0F172A; background: #F8FAFC; }}
  .ww-why {{ border-left-color: #DC2626; background: #FEF2F2; border-color: #FECACA; border-left-width: 5px; }}
  .ww-when {{ border-left-color: #D97706; background: #FFFBEB; border-color: #FDE68A; border-left-width: 5px; }}
  .ww-which {{ border-left-color: #2563EB; background: #EFF6FF; border-color: #BFDBFE; border-left-width: 5px; }}
  .ww-how {{ border-left-color: #059669; background: #F0FDF4; border-color: #BBF7D0; border-left-width: 5px; }}

  .b-what {{ background: #0F172A; }}
  .b-why {{ background: #DC2626; }}
  .b-when {{ background: #D97706; }}
  .b-which {{ background: #2563EB; }}
  .b-how {{ background: #059669; }}

  /* 5W Framework: Horizontal 5-Column Ribbon */
  .ww-row-5 {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; flex-shrink: 0; }}
  .ww-col {{
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-top: 4px solid #64748B;
    border-radius: 10px; padding: 10px 11px; display: flex; flex-direction: column; gap: 6px;
  }}
  .ww-col.ww-what {{ border-top-color: #0F172A; border-left-width: 1.5px; border-left-color: #E2E8F0; }}
  .ww-col.ww-why {{ border-top-color: #DC2626; border-left-width: 1.5px; border-left-color: #FECACA; }}
  .ww-col.ww-when {{ border-top-color: #D97706; border-left-width: 1.5px; border-left-color: #FDE68A; }}
  .ww-col.ww-which {{ border-top-color: #2563EB; border-left-width: 1.5px; border-left-color: #BFDBFE; }}
  .ww-col.ww-how {{ border-top-color: #059669; border-left-width: 1.5px; border-left-color: #BBF7D0; }}
  .ww-col .ww-badge {{ align-self: flex-start; min-width: 54px; font-size: 10px; padding: 3px 8px; }}
  .ww-col .ww-txt {{ font-size: 12.6px; line-height: 1.35; }}

  /* Compact 5W bar on Demo Slide 11 */
  .ww-bar-compact {{
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; flex-shrink: 0;
  }}
  .ww-bar-compact span {{
    background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 7px;
    padding: 6px 9px; font-size: 11.8px; color: #1E293B; text-align: center;
  }}
  .t-what {{ color: #0F172A; margin-right: 4px; }}
  .t-why {{ color: #B91C1C; margin-right: 4px; }}
  .t-when {{ color: #B45309; margin-right: 4px; }}
  .t-which {{ color: #1D4ED8; margin-right: 4px; }}
  .t-how {{ color: #047857; margin-right: 4px; }}

  /* Slide 02 Flow */
  .flow-row {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; }}
  .flow-card {{
    flex: 1; background: #F8FAFC; border: 1.5px solid #CBD5E1; border-radius: 12px;
    padding: 20px 14px; text-align: center;
  }}
  .flow-active {{
    background: #ECFDF5; border: 2.5px solid #059669;
    box-shadow: 0 8px 22px rgba(5,150,105,0.14);
  }}
  .flow-badge {{
    display: inline-block; background: #059669; color: #FFFFFF;
    font-size: 10px; font-weight: 800; padding: 3px 8px; border-radius: 999px; margin-bottom: 8px;
  }}
  .flow-badge-muted {{
    display: inline-block; background: #E2E8F0; color: #475569;
    font-size: 10px; font-weight: 700; padding: 3px 8px; border-radius: 999px; margin-bottom: 8px;
  }}
  .flow-num {{ font-size: 13px; font-weight: 800; color: #64748B; text-transform: uppercase; }}
  .flow-active .flow-num {{ color: #047857; }}
  .flow-name {{ font-size: 18px; font-weight: 900; color: #0F172A; margin: 4px 0; }}
  .flow-desc {{ font-size: 12.5px; color: #475569; }}
  .flow-arrow {{ font-size: 24px; font-weight: 900; color: #94A3B8; }}

  /* Slide 10 Right Side (Table + Compact 5W) */
  .side-test {{ display: flex; flex-direction: column; justify-content: center; gap: 12px; min-height: 0; }}
  .clean-tbl {{
    width: 100%; border-collapse: collapse; font-size: 12.2px;
    background: #FFFFFF; border: 1.5px solid #CBD5E1; border-radius: 10px; overflow: hidden;
  }}
  .clean-tbl th {{
    background: #0F172A; color: #FFFFFF; padding: 8px 8px; text-align: right; font-weight: 700;
  }}
  .clean-tbl th:first-child, .clean-tbl td:first-child {{ text-align: left; padding-left: 10px; }}
  .clean-tbl td {{ padding: 7px 8px; text-align: right; border-bottom: 1px solid #E2E8F0; color: #1E293B; }}
  .clean-tbl tr.row-win {{ background: #ECFDF5; }}
  .clean-tbl tr.row-win td {{ color: #065F46; border-bottom: none; font-size: 12.8px; }}

  /* Demo 2x2 Grid Slide 11 */
  .demo-grid-2x2 {{
    flex: 1; min-height: 0;
    display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: 1fr 1fr;
    gap: 12px; align-items: stretch;
  }}
  .demo-card {{
    background: #0F172A; border: 1.5px solid #CBD5E1; border-radius: 10px;
    overflow: hidden; display: flex; flex-direction: column; min-height: 0;
  }}
  .demo-img-wrap {{
    flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center;
    background: #1E1E1E; overflow: hidden;
  }}
  .demo-img-wrap img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
  .demo-cap {{
    background: #F8FAFC; color: #1E293B; font-size: 12.2px; line-height: 1.25;
    padding: 6px 10px; border-top: 1px solid #CBD5E1; flex-shrink: 0;
    display: flex; align-items: center; gap: 7px; white-space: nowrap;
  }}
  .d-badge {{
    background: #0F172A; color: #FFFFFF; font-size: 10px; font-weight: 800;
    padding: 2px 7px; border-radius: 4px; flex-shrink: 0;
  }}
  .d-badge-green {{ background: #059669; }}

  /* Slide 14 Dark KPI & Roadmap */
  .kpi-row-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }}
  .dkpi {{
    background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.16);
    border-radius: 14px; padding: 20px 16px; text-align: center;
  }}
  .dkpi-num {{ font-size: 38px; font-weight: 900; line-height: 1.1; margin-bottom: 6px; }}
  .dkpi-lbl {{ font-size: 15px; font-weight: 700; color: #FFFFFF; margin-bottom: 4px; }}
  .dkpi-sub {{ font-size: 12.5px; color: #94A3B8; }}
  .c-emerald {{ color: #34D399; }} .c-sky {{ color: #38BDF8; }}

  .roadmap-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; }}
  .rm-card {{
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.15);
    border-top: 4px solid #10B981; border-radius: 12px; padding: 18px 20px;
  }}
  .rm-step {{ font-size: 11px; font-weight: 800; color: #34D399; letter-spacing: 0.8px; margin-bottom: 6px; }}
  .rm-title {{ font-size: 17.5px; font-weight: 800; color: #FFFFFF; margin-bottom: 8px; }}
  .rm-desc {{ font-size: 13.5px; line-height: 1.45; color: #CBD5E1; }}
  .rm-desc strong {{ color: #7DD3FC; }}

  .thanks-bar {{
    text-align: center; font-size: 18px; color: #E2E8F0;
    background: rgba(16,185,129,0.14); border: 1px solid rgba(52,211,153,0.35);
    border-radius: 10px; padding: 12px; letter-spacing: 0.4px;
  }}
  .thanks-bar strong {{ color: #34D399; }}

  /* Interactive HUD (hidden in print/PDF) */
  .hud {{
    position: fixed; bottom: 14px; right: 18px; z-index: 100;
    display: flex; gap: 8px; opacity: 0.85;
  }}
  .hud button {{
    background: rgba(15,23,42,0.88); color: #F8FAFC; border: 1px solid rgba(255,255,255,0.22);
    padding: 6px 12px; border-radius: 8px; font-size: 12px; font-weight: 700; cursor: pointer;
  }}
  .hud button:hover {{ background: #059669; }}
  .notes-drawer {{
    position: fixed; bottom: 56px; left: 50%; transform: translateX(-50%);
    width: min(1120px, 92vw); max-height: 30vh; overflow-y: auto;
    background: rgba(15,23,42,0.96); color: #F8FAFC; border: 1px solid #34D399;
    border-radius: 12px; padding: 14px 18px; font-size: 14px; line-height: 1.55;
    display: none; z-index: 99; box-shadow: 0 12px 40px rgba(0,0,0,0.5);
  }}
  .notes-drawer.open {{ display: block; }}

  /* Exact 16:9 Print / PDF Export */
  @page {{ size: 1280px 720px; margin: 0; }}
  @media print {{
    html, body {{ width: 1280px; height: auto; background: #FFFFFF; overflow: visible; }}
    .deck-viewport {{ display: block; width: 1280px; height: auto; }}
    .slide {{
      display: flex !important;
      width: 1280px !important; height: 720px !important;
      transform: none !important;
      box-shadow: none !important;
      page-break-after: always;
      break-after: page;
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
    notesEl.innerHTML = `<strong>Lời thoại Slide ${{cur + 1}}/${{slides.length}}:</strong> ` + slides[cur].dataset.notes;
  }}
  function go(d) {{
    cur = Math.max(0, Math.min(slides.length - 1, cur + d));
    render();
  }}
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
        print("[WARN] No Chrome/Edge executable found for headless PDF export.")
        return False

    tmp_pdf = pdf_path.with_suffix(".tmp.pdf")
    if tmp_pdf.exists():
        tmp_pdf.unlink()

    with tempfile.TemporaryDirectory(prefix="slides_pdf_") as tmp_profile:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={tmp_profile}",
            f"--print-to-pdf={tmp_pdf.resolve()}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if not tmp_pdf.exists() or tmp_pdf.stat().st_size == 0:
            print("[WARN] PDF export failed:", res.stderr)
            return False
        tmp_pdf.replace(pdf_path)
    print(f"[OK] Exported PDF: {pdf_path} ({pdf_path.stat().st_size / 1e6:.2f} MB)")
    return True


def main() -> int:
    html_path = DOCS_DIR / "SLIDES.html"
    pdf_path = DOCS_DIR / "SLIDES.pdf"
    html_path.write_text(build_html(), encoding="utf-8")
    print(f"[OK] Generated HTML deck: {html_path} ({html_path.stat().st_size / 1e6:.2f} MB)")
    export_pdf(html_path, pdf_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
