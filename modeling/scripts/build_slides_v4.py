"""Build minimalist 16:9 Slide Deck v4 (`modeling/docs/slide/v4/SLIDES.html` & `SLIDES.pdf`).

Follows Outline v4 strictly:
  - 21 main slides (exact 15:00 pacing) + Slide 22 Q&A + 7 Backup slides (B1-B7) = 29 slides.
  - Persistent 7-stage pipeline header bar highlighting active stage + Freeze gate.
  - Footer governance bar on every slide: `-> Decision [Rule]` + explicit `[Split]` badge.
  - Zero fabricated metrics: 100% verified from repo CSVs / FINAL_WORD.md / measured baselines.
"""

from __future__ import annotations

import base64
import html
import io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELING = REPO_ROOT / "modeling"
V4_DIR = MODELING / "docs" / "slide" / "v4"
FIG_V4 = V4_DIR / "figures"
FIG_DOC = MODELING / "docs" / "figures"
SCRATCH_BASELINES = Path(
    r"C:\Users\Huy Le\.gemini\antigravity\brain\5af2b1b0-ee99-4cc0-a7b4-b3708a897f21\scratch\missing_baselines_results.json"
)

STAGES = [
    ("biz", "① Business"),
    ("eda", "② EDA"),
    ("exp", "③ Experiment"),
    ("mon", "④ Monitor"),
    ("val", "⑤ Validation"),
    ("lock", "🔒"),
    ("eval", "⑥ Evaluation"),
    ("err", "⑦ Error"),
]
STAGE_ORDER = {k: i for i, (k, _) in enumerate(STAGES)}


def img_uri(
    path: Path,
    max_w: int = 1600,
    jpeg_quality: int = 88,
    crop_box: tuple[int, int, int, int] | None = None,
) -> str:
    p = path.resolve()
    if not p.exists():
        raise FileNotFoundError(f"Missing image: {p}")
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


def pipe_bar(active_stage: str | None, page_label: str) -> str:
    act_idx = STAGE_ORDER.get(active_stage, -1) if active_stage else -1
    pills: list[str] = []
    for key, label in STAGES:
        idx = STAGE_ORDER[key]
        if key == "lock":
            cls = "pb-lock done" if act_idx > idx else ("pb-lock active" if act_idx == idx else "pb-lock")
            pills.append(f'<span class="{cls}">{label}</span>')
            continue
        if active_stage == key:
            cls = "pb-step active"
        elif act_idx > idx and active_stage is not None:
            cls = "pb-step done"
        else:
            cls = "pb-step"
        pills.append(f'<span class="{cls}">{label}</span>')
    return (
        f'<div class="top-bar">'
        f'<div class="pipe-nav">{"".join(pills)}</div>'
        f'<div class="page-lbl">{page_label}</div>'
        f'</div>'
    )


def footer_bar(decision: str, rule_id: str, split_tag: str, split_cls: str = "sp-neutral") -> str:
    rule_html = f'<span class="rule-pill">{rule_id}</span>' if rule_id else ""
    return (
        f'<div class="foot-bar">'
        f'<div class="foot-dec"><span class="dec-arr">→ Decision</span> {rule_html} '
        f'<span class="dec-txt">{decision}</span></div>'
        f'<span class="split-pill {split_cls}">{split_tag}</span>'
        f'</div>'
    )


def slide_wrap(
    stage: str | None,
    page_label: str,
    title: str,
    body_html: str,
    decision: str,
    rule_id: str,
    split_tag: str,
    split_cls: str,
    notes: str,
    extra_cls: str = "",
) -> tuple[str, str, str]:
    inner = (
        f'{pipe_bar(stage, page_label)}'
        f'<div class="s-head"><h2>{title}</h2></div>'
        f'<div class="s-body {extra_cls}">{body_html}</div>'
        f'{footer_bar(decision, rule_id, split_tag, split_cls)}'
    )
    return ("slide-light", inner, notes)


def build_deck() -> tuple[str, list[dict[str, str]]]:
    with SCRATCH_BASELINES.open("r", encoding="utf-8") as fh:
        base = json.load(fh)
    e1_v20 = next(r for r in base["e1_best_ep68_val"]["r5px_sweep"] if abs(r["conf_ball"] - 0.20) < 1e-6)
    e0_t_b = base["e0_coco_test"]["ball_iou"]
    e0_t_p = base["e0_coco_test"]["person_iou"]
    e0_t20 = next(r for r in base["e0_coco_test"]["r5px_sweep"] if abs(r["conf_ball"] - 0.20) < 1e-6)

    demo_rel = MODELING / "experiments" / "comparison" / "plots" / "04_demo_e0_vs_e2_qualitative.jpg"

    imgs = {
        "logo": img_uri(FIG_DOC / "uth_logo.png", max_w=420),
        "bg": img_uri(MODELING / "experiments" / "comparison" / "demo_samples" / "case3_blur_e2_demo.jpg", max_w=1280, jpeg_quality=82),
        "s06": img_uri(FIG_V4 / "fig_s06_train_ball_resize.png", max_w=1500),
        "s07": img_uri(FIG_V4 / "fig_s07_train_overlap_league.png", max_w=1500),
        "s09_iou": img_uri(FIG_DOC / "ch2_fig2_iou_vs_center_distance.png", max_w=1100),
        "s11": img_uri(FIG_V4 / "fig_s11_e1_plateau.png", max_w=1500),
        "s12": img_uri(FIG_V4 / "fig_s12_e2_dynamics.png", max_w=1500),
        "s14": img_uri(FIG_V4 / "fig_s14_strategy_and_thr.png", max_w=1500),
        "s16": img_uri(FIG_V4 / "fig_s16_test_vs_paper.png", max_w=1450),
        "s17": img_uri(FIG_V4 / "fig_s17_league_stability.png", max_w=1150),
        "s18": img_uri(FIG_V4 / "fig_s18_slice_gain.png", max_w=1500),
        "s19_gal": img_uri(FIG_DOC / "ch5_fig_e2_error_gallery_2x2.jpg", max_w=1300),
        "demo1": img_uri(demo_rel, max_w=1100, jpeg_quality=86, crop_box=(0, 54, 1930, 628)),
        "demo2": img_uri(demo_rel, max_w=1100, jpeg_quality=86, crop_box=(0, 640, 1930, 1215)),
        "demo3": img_uri(demo_rel, max_w=1100, jpeg_quality=86, crop_box=(0, 1227, 1930, 1800)),
        "demo4": img_uri(demo_rel, max_w=1100, jpeg_quality=86, crop_box=(0, 1813, 1930, 2386)),
    }

    slides: list[tuple[str, str, str]] = []

    # ------------------------------------------------------------------
    # SLIDE 01 — COVER (0:15)
    # ------------------------------------------------------------------
    slides.append((
        "slide-cover",
        f"""
        <img class="cover-bg" src="{imgs['bg']}" alt="Football match detection preview" />
        <div class="cover-overlay"></div>
        <div class="cover-wrap">
          <div class="cover-top">
            <img class="cover-logo" src="{imgs['logo']}" alt="UTH Logo" />
            <div class="cover-uni">TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI TP.HCM (UTH) · HỌC PHẦN HỌC SÂU</div>
          </div>
          <div class="cover-mid">
            <div class="cover-eyebrow">PROJECT REPORT · OBJECT DETECTION · 15 PHÚT</div>
            <h1>Hệ thống Phân tích Trận Bóng đá:<br/><span>Player &amp; Ball Object Detection</span></h1>
            <p class="cover-sub">Phân tích đầy đủ vòng đời ML Pipeline: Business → EDA → Experiment → Monitor → Validation → Evaluation → Error</p>
          </div>
          <div class="cover-meta">
            <div><small>NHÓM THỰC HIỆN</small><strong>Nhóm 8</strong></div>
            <div><small>GIẢNG VIÊN HƯỚNG DẪN</small><strong>Ph.D. Nguyễn Thị Khánh Tiên</strong></div>
            <div><small>DỮ LIỆU CHUẨN</small><strong>SoccerNet_v3_H250 (19,786 ảnh)</strong></div>
            <div><small>KIẾN TRÚC CHÍNH</small><strong>YOLO26n (2.39M params)</strong></div>
          </div>
        </div>
        """,
        "[0:15] Em chào cô và các bạn. Em đại diện Nhóm 8 báo cáo đồ án phát hiện cầu thủ và quả bóng từ video bóng đá truyền hình, đi theo đúng 7 giai đoạn của một ML pipeline có kiểm soát.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 02 — PIPELINE OVERVIEW (0:25)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        None, "02 / 21 · 0:25",
        "Tổng quan ML Pipeline — 7 giai đoạn & Cổng khóa 🔒",
        """
        <div class="ov-wrap">
          <div class="ov-flow">
            <div class="ov-node">
              <div class="ov-idx">01</div>
              <div class="ov-name">Business</div>
              <div class="ov-q">Cần giải gì?</div>
              <div class="ov-t">1:35</div>
            </div>
            <div class="ov-arr">→</div>
            <div class="ov-node">
              <div class="ov-idx">02</div>
              <div class="ov-name">EDA</div>
              <div class="ov-q">Train nói gì?</div>
              <div class="ov-t">2:10</div>
            </div>
            <div class="ov-arr">→</div>
            <div class="ov-node ov-hi-blue">
              <div class="ov-idx">03</div>
              <div class="ov-name">Experiment</div>
              <div class="ov-q">Khóa luật &amp; biến</div>
              <div class="ov-t">2:05</div>
            </div>
            <div class="ov-arr">→</div>
            <div class="ov-node">
              <div class="ov-idx">04</div>
              <div class="ov-name">Monitor</div>
              <div class="ov-q">Hội tụ thế nào?</div>
              <div class="ov-t">1:35</div>
            </div>
            <div class="ov-arr">→</div>
            <div class="ov-node ov-hi-amber">
              <div class="ov-idx">05</div>
              <div class="ov-name">Validation</div>
              <div class="ov-q">Chọn &amp; Ablation</div>
              <div class="ov-t">2:25</div>
            </div>
            <div class="ov-gate">🔒<br/><span>FREEZE<br/>1 CONFIG</span></div>
            <div class="ov-node ov-hi-green">
              <div class="ov-idx">06</div>
              <div class="ov-name">Evaluation</div>
              <div class="ov-q">Chấm Held-Out Test</div>
              <div class="ov-t">1:40</div>
            </div>
            <div class="ov-arr">→</div>
            <div class="ov-node">
              <div class="ov-idx">07</div>
              <div class="ov-name">Error</div>
              <div class="ov-q">Sai ở đâu?</div>
              <div class="ov-t">2:10</div>
            </div>
          </div>

          <div class="ov-pillars">
            <div class="ov-p">
              <div class="ov-pt">1 · Luật chọn định trước (③)</div>
              <p>Metrics, <code>BallRank</code> và luật ngưỡng được cố định trong code trước khi train <code>E1/E2</code>.</p>
            </div>
            <div class="ov-p">
              <div class="ov-pt">2 · Cổng khóa 1 cấu hình (⑤ → ⑥)</div>
              <p>Mọi bước chọn diễn ra trên <code>Val</code> → khóa đúng <strong>1 config</strong> → chấm đối chiếu trên <code>Test</code>.</p>
            </div>
            <div class="ov-p">
              <div class="ov-pt">3 · Không dùng Test cho vòng sau (⑦)</div>
              <p>Phân tích lỗi đọc trên <code>Val</code> &amp; <code>Train</code>; vòng phát triển v2 bắt buộc dùng tập <code>Test</code> độc lập mới.</p>
            </div>
          </div>
        </div>
        """,
        "Toàn bộ báo cáo đi theo một mạch nhân quả duy nhất: mỗi bước đều gắn nhãn tập dữ liệu và dẫn tới một quyết định rõ ràng.",
        "[Spec]", "[Spec — Pre-train]", "sp-neutral",
        "[0:25] Toàn bộ bài trình bày đi qua đúng 7 giai đoạn ML pipeline. Ba điểm kỷ luật xuyên suốt là: khóa luật chọn ở bước 3 trước khi train, dựng cổng khóa một cấu hình duy nhất giữa Validation và Test, và chỉ đọc lỗi trên Train/Val để dẫn hướng vòng sau.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 03 — BUSINESS PROBLEM (0:45)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "biz", "03 / 21 · 0:45",
        "Bài toán nghiệp vụ — Tại sao cần tự động hóa?",
        """
        <div class="col-gap">
          <div class="wf-strip">
            <div class="wf-box">1. Quay trận</div><span class="wf-a">→</span>
            <div class="wf-box wf-bad">2. Cắt &amp; Tag thủ công ❌</div><span class="wf-a">→</span>
            <div class="wf-box">3. Vẽ chiến thuật</div><span class="wf-a">→</span>
            <div class="wf-box">4. Trình bày đội</div>
          </div>

          <div class="grid-3">
            <div class="m-card b-red">
              <div class="m-kicker c-red">NÚT THẮT THỜI GIAN</div>
              <div class="m-title">Gắn thẻ thủ công nhiều giờ/trận</div>
              <div class="m-sub">Analyst lặp lại hàng tuần sau mỗi vòng đấu [14], khó mở rộng quy mô.</div>
            </div>
            <div class="m-card b-amber">
              <div class="m-kicker c-amber">CHI PHÍ &amp; DỮ LIỆU</div>
              <div class="m-title">Tool thương mại đắt &amp; đóng</div>
              <div class="m-sub"><code>Hudl</code>, <code>Catapult</code>, <code>Veo</code> chi phí cao; thiếu tọa độ mở theo từng frame.</div>
            </div>
            <div class="m-card b-blue">
              <div class="m-kicker c-blue">NGOẠI LỆ THỰC TẾ</div>
              <div class="m-title">Bóng nhỏ, nhòe &amp; bị che</div>
              <div class="m-sub">Chuyển liên tục giữa góc rộng <code>live</code>, <code>replay</code> và <code>720p / 1080p</code>.</div>
            </div>
          </div>

          <div class="hero-line">
            Câu hỏi cốt lõi của HLV: <strong>“Ai và quả bóng đang ở đâu trong từng khung hình?”</strong>
          </div>
        </div>
        """,
        "Tự động hóa bước nền tảng bằng bài toán 2D Object Detection cho hai lớp cầu thủ (person) và quả bóng (ball).",
        "[P0]", "[Domain Context]", "sp-neutral",
        "[0:45] Trong quy trình thực tế, bước tốn công nhất là bóc băng và tag tình huống thủ công, còn giải pháp thương mại như Hudl hay Catapult rất đắt. Muốn phân tích chiến thuật tự động thì trước hết phải trả lời câu hỏi nền tảng: ai và quả bóng đang ở đâu trong từng frame.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 04 — PROBLEM DEFINITION & SUCCESS CRITERIA (0:50)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "biz", "04 / 21 · 0:50",
        "Định nghĩa bài toán, Phạm vi & Tiêu chí thành công",
        """
        <div class="col-gap">
          <div class="task-row">
            <div class="t-box t-req"><small>TASK 1 · BẮT BUỘC</small><strong>Object Detection</strong><span>ball &amp; person</span></div>
            <span class="wf-a">→</span>
            <div class="t-box t-proto"><small>TASK 2 · PROTOTYPE</small><strong>Tracking</strong><span>ByteTrack + Kalman</span></div>
            <span class="wf-a">→</span>
            <div class="t-box t-fut"><small>TASK 3 · MỞ RỘNG</small><strong>Team ID</strong><span>Phân đội áo</span></div>
            <span class="wf-a">→</span>
            <div class="t-box t-fut"><small>TASK 4 · MỞ RỘNG</small><strong>Pitch Map</strong><span>Homography 2D</span></div>
            <span class="wf-a">→</span>
            <div class="t-box t-fut"><small>TASK 5 · MỞ RỘNG</small><strong>Analytics</strong><span>Tốc độ · Đội hình</span></div>
          </div>

          <div class="grid-2-42">
            <div class="stack-gap">
              <div class="m-card">
                <div class="m-kicker">INPUT → OUTPUT (OFFLINE VIDEO)</div>
                <div class="m-title" style="font-size:17px;">RGB <code>720p / 1080p</code> → <code>[x₁, y₁, x₂, y₂, c, s]</code></div>
                <div class="m-sub"><code>c ∈ {ball, person}</code> · <strong><code>ball</code> là lớp quyết định</strong> chất lượng hệ thống.</div>
              </div>
              <div class="m-card b-slate">
                <div class="m-kicker">RÀNG BUỘC KỸ THUẬT</div>
                <div class="m-sub">• Chỉ dùng pretrain tổng quát công khai (không dùng weights bóng đá ngoài).<br/>• Khả thi trên GPU tiêu dùng <code>8 GB VRAM</code> · Giấy phép dữ liệu <code>CC BY 4.0</code>.</div>
              </div>
            </div>

            <div class="crit-panel">
              <div class="m-kicker c-green">4 SUCCESS CRITERIA [P0] — ĐỐI CHIẾU LẠI Ở SLIDE 17</div>
              <div class="crit-row"><b>①</b><span>Vượt rõ rệt Baseline zero-shot <code>E0</code> (cả trên <code>Val</code> lẫn đối chiếu trên <code>Test</code>).</span></div>
              <div class="crit-row"><b>②</b><span>Kiểm soát ảo giác bóng trên ảnh không bóng: <strong><code>0-ball FP/img ≤ 0.25</code></strong>.</span></div>
              <div class="crit-row"><b>③</b><span>Cạnh tranh/vượt mốc mạnh nhất <strong><code>YOLOv8n @1200</code></strong> của paper gốc [1] trên <code>Test</code>.</span></div>
              <div class="crit-row"><b>④</b><span><code>Test</code> không tham gia chọn config <em>(công khai 1 lần chấm sớm exploratory tại <code>Ep 28</code>)</em>.</span></div>
            </div>
          </div>
        </div>
        """,
        "Khóa phạm vi hoàn thiện sâu Task 1 (Object Detection), xây prototype cơ học cho Task 2 và chốt 4 tiêu chí định lượng [P0].",
        "[P0]", "[Spec — Pre-experiment]", "sp-neutral",
        "[0:50] Hệ thống đầy đủ có 5 bước, nhưng vì dữ liệu chuẩn là ảnh tĩnh rời nên nhóm chốt làm sâu Task 1 và dựng prototype cơ học cho Task 2. Lớp bóng là yếu tố quyết định. Nhóm đặt 4 tiêu chí thành công từ đầu — trong đó công khai minh bạch 1 lần chấm sớm exploratory ở Ep 28 — và sẽ đối chiếu lại 1–1 ở slide 17.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 05 — DATA AUDIT & SPLIT HYGIENE (0:40)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "eda", "05 / 21 · 0:40",
        "Kiểm toán dữ liệu & Kỷ luật chia tập (SoccerNet_v3_H250)",
        """
        <div class="col-gap">
          <div class="kpi-4">
            <div class="kpi-box k-green"><div class="kv">0</div><div class="kl">Ảnh hỏng / Lỗi nhãn</div><div class="ks">19,786 ảnh · 289,690 bbox</div></div>
            <div class="kpi-box k-green"><div class="kv">0</div><div class="kl">Match &amp; MD5 Leak</div><div class="ks">399 trận tách độc lập 3 tập</div></div>
            <div class="kpi-box k-amber"><div class="kv">−10</div><div class="kl">Duplicate trên Train</div><div class="ks">Loại ở tiền xử lý · giữ Val/Test</div></div>
            <div class="kpi-box k-blue"><div class="kv">3,187</div><div class="kl">Ảnh 0-ball Train (22.2%)</div><div class="ks">Giữ nguyên làm negative sample</div></div>
          </div>

          <div class="split-vis">
            <div class="sv-lbl">PHÂN CHIA THEO TRẬN ĐẤU SAU LÀM SẠCH (0% RÒ RỈ TRẬN)</div>
            <div class="sv-bar">
              <div class="sv-tr" style="width:72.6%"><strong>Train · 14,358 ảnh</strong> (290 trận)</div>
              <div class="sv-va" style="width:13.8%"><strong>Val · 2,726</strong> (55)</div>
              <div class="sv-te" style="width:13.6%"><strong>Test · 2,692</strong> (54)</div>
            </div>
          </div>

          <div class="note-strip">
            <strong>Kỷ luật EDA:</strong> Kiểm toán toàn vẹn file &amp; chống rò rỉ chạy trên <em>metadata 3 tập</em>; toàn bộ thống kê kích thước và chồng lấn sinh giả thuyết ở Slide 6–7 chỉ tính thuần trên tập <strong><code>Train</code></strong>.
          </div>
        </div>
        """,
        "Khóa bộ dữ liệu sạch 14,358 Train / 2,726 Val / 2,692 Test; giữ nguyên tập Val/Test gốc để đối chiếu công bằng với paper.",
        "[R4]", "[Audit Metadata: 3 tập | Clean: Train]", "sp-neutral",
        "[0:40] Dữ liệu gồm 19,786 ảnh từ 399 trận thuộc 6 giải châu Âu. Kiểm toán tự động cho thấy 0 ảnh hỏng, 0 rò rỉ trận hay trùng ảnh chéo tập. Nhóm chỉ loại 10 ảnh trùng nội bộ trên Train, giữ nguyên Val và Test để so với paper, đồng thời giữ 3,187 ảnh không bóng trên Train làm mẫu âm.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 06 — EDA INSIGHT #1: SMALL BALL (0:50)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "eda", "06 / 21 · 0:50",
        "EDA Insight #1 — Quả bóng bị nén dưới stride P3 ở 640",
        f"""
        <div class="col-tight">
          <div class="chip-row">
            <div class="chip"><code>person : ball</code> = <strong>17.8 : 1</strong></div>
            <div class="chip">Kích thước bóng trung vị: <strong>16.5 px</strong></div>
            <div class="chip c-chip-red"><code>@640</code>: <strong>60.2%</strong> bóng &lt; 8 px</div>
            <div class="chip c-chip-green"><code>@1280</code>: chỉ còn <strong>2.5%</strong> bóng &lt; 8 px</div>
          </div>
          <div class="fig-frame">
            <img src="{imgs['s06']}" alt="Train ball size under letterbox resize" />
          </div>
        </div>
        """,
        "Đặt nâng độ phân giải 640 → 1280 (E2) làm giả thuyết thực nghiệm ưu tiên #1 để cứu tín hiệu bóng nhỏ.",
        "[R0]", "[Train — 11,189 balls]", "sp-train",
        "[0:50] Đây là phát hiện quan trọng nhất của EDA, tính thuần trên 11,189 quả bóng tập Train. Bóng có kích thước trung vị chỉ 16.5 pixel. Khi thu nhỏ về 640, tới 60.2% quả bóng nhỏ hơn 8 pixel — tức nhỏ hơn 1 ô lưới tầng P3. Nâng lên 1280 kéo tỷ lệ này giảm 24 lần xuống chỉ còn 2.5%. Từ đó nhóm đặt độ phân giải 1280 là ưu tiên số 1.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 07 — EDA INSIGHT #2: OVERLAP & IMBALANCE (0:40)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "eda", "07 / 21 · 0:40",
        "EDA Insight #2 — Chồng lấn bóng–người & Lệch giải đấu",
        f"""
        <div class="col-tight">
          <div class="chip-row">
            <div class="chip c-chip-amber">Chạm người (IoA &gt; 0): <strong>46.7%</strong></div>
            <div class="chip c-chip-red">Che nặng (IoA ≥ 0.5): <strong>30.8%</strong></div>
            <div class="chip">Replay: <strong>39.8%</strong> · max <code>w/h</code> = <strong>3.43</strong></div>
            <div class="chip">Bundesliga chỉ <strong>5.8%</strong> Train</div>
          </div>
          <div class="fig-frame">
            <img src="{imgs['s07']}" alt="Train IoA overlap and league distribution" />
          </div>
        </div>
        """,
        "Hậu xử lý/WBF bắt buộc tách riêng từng lớp; định nghĩa sẵn 7 trục lát cắt lỗi trên Val và kiểm tra độ ổn định theo giải đấu.",
        "[R0, R4]", "[Train — 14,358 ảnh]", "sp-train",
        "[0:40] Cũng thuần trên tập Train: gần một nửa số bóng (46.7%) chạm khung người, trong đó 30.8% chồng lấn từ một nửa diện tích trở lên; 39.8% là khung replay và tỷ lệ khung bóng kéo dài tới 3.43 do motion blur. Cơ cấu giải đấu không đều (Bundesliga chỉ 5.8%). Những đặc điểm này định hình trực tiếp 7 trục phân tích lỗi và bước kiểm tra độ lệch giải đấu sau này.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 08 — MODEL ARCHITECTURE SETUP (0:30)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "exp", "08 / 21 · 0:30",
        "Kiến trúc mô hình — YOLO26n gọn nhẹ & phù hợp vật nhỏ",
        """
        <div class="col-gap">
          <div class="arch-flow">
            <div class="arch-box ab-blue">
              <div class="m-kicker c-blue">1 · BACKBONE</div>
              <div class="arch-t">Pretrain Objects365 + COCO</div>
              <p>Giữ nguyên toàn mạng khi fine-tune (không đóng băng) để thích nghi nền cỏ &amp; motion blur.</p>
            </div>
            <div class="wf-a">→</div>
            <div class="arch-box ab-amber">
              <div class="m-kicker c-amber">2 · NECK (FPN / PAN)</div>
              <div class="arch-t">3 tầng P3 / P4 / P5</div>
              <p>Stride <code>8 / 16 / 32</code> — kết hợp chi tiết biên bóng nhỏ với ngữ cảnh cầu thủ lớn.</p>
            </div>
            <div class="wf-a">→</div>
            <div class="arch-box ab-green">
              <div class="m-kicker c-green">3 · END-TO-END HEAD</div>
              <div class="arch-t">Dual-Assign · NMS-Free</div>
              <p>Nhánh <em>one-to-many</em> tăng gradient lúc train; nhánh <em>one-to-one</em> xuất trực tiếp không cần NMS.</p>
            </div>
          </div>

          <div class="grid-3">
            <div class="m-card">
              <div class="m-kicker">QUY MÔ GỌN NHẸ</div>
              <div class="m-title">2.39M params · 5.4 GFLOPs</div>
              <div class="m-sub">Ít hơn 20.5% tham số so với <code>YOLOv8n</code> (3.01M), chạy ổn định trên <code>8 GB VRAM</code>.</div>
            </div>
            <div class="m-card b-green">
              <div class="m-kicker c-green">GÁN NHÃN VẬT NHỎ</div>
              <div class="m-title">Cơ chế STAL [9]</div>
              <div class="m-sub">Tạm nới sàn khung chuẩn nhỏ khi chọn ứng viên dương, giữ nguyên hộp gốc khi hồi quy.</div>
            </div>
            <div class="m-card b-blue">
              <div class="m-kicker c-blue">TỐI ƯU ỔN ĐỊNH</div>
              <div class="m-title">MuSGD · Nominal Batch 64</div>
              <div class="m-sub">Đặt tường minh <code>MuSGD</code> + cộng dồn gradient giữ quy mô cập nhật giống nhau giữa 640 và 1280.</div>
            </div>
          </div>
        </div>
        """,
        "Chọn YOLO26n (2.39M params, NMS-free, STAL, MuSGD, nbs=64) để đủ ngân sách huấn luyện @1280 trên GPU 8 GB.",
        "[R0]", "[Architecture Spec]", "sp-neutral",
        "[0:30] Nhóm chọn YOLO26n bản nano chỉ 2.39 triệu tham số sau hợp nhất tầng, tiền huấn luyện tổng quát trên Objects365 và COCO. Kiến trúc này có 3 điểm phù hợp trực tiếp: suy luận End-to-End không cần NMS, cơ chế STAL hỗ trợ gán nhãn vật thể nhỏ, và bộ tối ưu MuSGD kết hợp nominal batch size 64 giữ bước học đồng nhất khi train ở 1280.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 09 — PROTOCOL, METRICS & SELECTION RULES (0:55)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "exp", "09 / 21 · 0:55",
        "Giao thức dữ liệu, Thước đo & Bộ luật chọn [R0–R4]",
        f"""
        <div class="grid-2-48">
          <div class="stack-tight">
            <div class="m-card b-slate" style="padding:11px 14px;">
              <div class="m-kicker">DATA PROTOCOL [R4]</div>
              <div class="m-sub"><strong>Train:</strong> học trọng số · <strong>Val:</strong> monitor &amp; toàn bộ lựa chọn · <strong>Test:</strong> chỉ chấm sau freeze <em>(1 lần chấm sớm Ep 28 exploratory được công khai)</em>.</div>
            </div>
            <table class="bt-tbl compact">
              <thead><tr><th>Metric (tách từng lớp)</th><th>Vai trò đo lường</th></tr></thead>
              <tbody>
                <tr><td><code>AP@0.5</code> · <code>COCO mAP</code></td><td>Độ khít bounding box</td></tr>
                <tr><td><code>AP11</code> (IoU &gt; 0.5)</td><td>Khớp định nghĩa paper [1]</td></tr>
                <tr><td><strong><code>Center R / F1 (r=5px)</code></strong></td><td>Khớp nhu cầu tracking bóng nhỏ</td></tr>
                <tr><td><strong><code>0-Ball FP/img</code></strong></td><td>Chặn ảo giác bóng trên ảnh âm</td></tr>
              </tbody>
            </table>
            <div class="mini-fig">
              <img src="{imgs['s09_iou']}" alt="IoU vs Center Distance intuition" />
            </div>
          </div>

          <div class="rules-card">
            <div class="m-kicker c-green">SELECTION RULES TRÊN VAL — CỐ ĐỊNH TRONG CODE TRƯỚC KHI TRAIN</div>
            <div class="rule-item">
              <span class="r-badge">R0</span>
              <div><strong>Design &amp; Stop:</strong> Đổi <strong>1 biến/vòng</strong> (seed 42, 80 ep); dừng nhánh khi <code>Val</code> đi ngang bão hòa hoặc <code>val loss</code> nhích tăng.</div>
            </div>
            <div class="rule-item">
              <span class="r-badge r-green">R1</span>
              <div><strong>Checkpoint (<code>BallRank</code>):</strong><br/>
              <code class="formula">0.40·R₅ₚₓ + 0.35·AP₅₀ + 0.15·AP₅₀:₉₅ + 0.10·P₅ₚₓ − 0.15·FP₀</code><br/>
              <span class="r-sub">Ràng buộc bảo vệ lớp người: <code>Person AP@0.5 ≥ 0.80</code>.</span></div>
            </div>
            <div class="rule-item">
              <span class="r-badge r-green">R2</span>
              <div><strong>Inference Strategy:</strong> Xếp hạng theo đúng công thức <code>BallRank</code> trên checkpoint đã khóa trong miền thỏa <code>0-ball FP/img ≤ 0.25</code>.</div>
            </div>
            <div class="rule-item">
              <span class="r-badge r-green">R3</span>
              <div><strong>Threshold:</strong> Chọn <code>conf_ball</code> đạt <strong><code>Center F1 (r=5px)</code> cao nhất</strong> thỏa <code>0-ball FP/img ≤ 0.25</code> (giữ <code>conf_person = 0.25</code>).</div>
            </div>
            <div class="rule-item">
              <span class="r-badge r-navy">R4</span>
              <div><strong>Freeze &amp; Holdout:</strong> Khóa trọn 1 bộ <code>(Ckpt, Strategy, Thr)</code> trên <code>Val</code> rồi mới chấm <code>Test</code>; đọc lỗi chỉ trên <code>Train/Val</code>.</div>
            </div>
          </div>
        </div>
        """,
        "Toàn bộ thước đo và 5 luật chọn [R0–R4] được cố định trong mã nguồn (evaluate.py) trước khi huấn luyện E1 và E2.",
        "[R1–R4]", "[Protocol Spec — Pre-train]", "sp-neutral",
        "[0:55] Trước khi chạy train, nhóm cố định toàn bộ luật đo và luật chọn trong code. Vì bóng chỉ khoảng 16 pixel nên IoU rất nhạy; do đó nhóm dùng song song AP11 để so với paper, Center Recall/F1 bán kính 5 pixel cho tracking, và 0-ball FP/img để chặn ảo giác bóng. Cả 5 luật R0 đến R4 — gồm công thức BallRank cho checkpoint, strategy và luật chọn ngưỡng F1 — đều đã được lập trình trước khi chạy E1 và E2.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 10 — EXPERIMENT MATRIX (0:40)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "exp", "10 / 21 · 0:40",
        "Ma trận thí nghiệm — Đổi 1 biến / vòng (Quyết định A Priori)",
        """
        <div class="grid-2-52">
          <div class="panel-box pb-green">
            <div class="m-kicker c-green">CHUỖI CHẠY CHÍNH ✅ (CỐ ĐỊNH SEED 42 · MuSGD · NBS 64 · 80 EP)</div>
            <table class="bt-tbl">
              <thead><tr><th>Vòng</th><th>Biến đổi thêm (+1)</th><th>Câu hỏi kiểm chứng</th></tr></thead>
              <tbody>
                <tr><td><strong>E0</strong></td><td>Zero-shot <code>@640</code></td><td>Mốc đáy trước fine-tune</td></tr>
                <tr><td><strong>E1</strong></td><td>+ Domain fine-tune <code>@640</code></td><td>Lợi ích ròng của fine-tune</td></tr>
                <tr class="tr-hi"><td><strong>E2</strong></td><td>+ Nâng phân giải <code>1280</code></td><td>Kiểm chứng giả thuyết EDA</td></tr>
                <tr class="tr-hi"><td><strong>Inf Opt</strong></td><td>+ Tối ưu suy luận trên <code>Val</code></td><td>Tăng thêm không cần train lại</td></tr>
              </tbody>
            </table>
            <div class="mini-note">Mọi cấu hình đều qua smoke test <code>1.5%</code> dữ liệu trên GPU <code>8 GB</code> (0 OOM).</div>
          </div>

          <div class="panel-box pb-muted">
            <div class="m-kicker c-red">CHỦ ĐỘNG BỎ ❌ (LÝ DO A PRIORI TRƯỚC KHI CÓ KẾT QUẢ VAL)</div>
            <div class="skip-list">
              <div class="skip-it">
                <strong>E3 — Head P2 (stride 4 @ 1280)</strong>
                <p>Tăng <code>+61% GFLOPs</code> (9.5 vs 5.9); trong khi ở <code>1280</code> bóng <code>&lt; 8 px</code> trên <code>Train</code> chỉ còn <code>2.5%</code>.</p>
              </div>
              <div class="skip-it">
                <strong>E4 — YOLO26s (~10M params @ 1280)</strong>
                <p>Số tham số gấp <code>~4×</code> bản nano, thu hẹp biên VRAM &amp; tốc độ trên GPU <code>8 GB</code>; ưu tiên biến độ phân giải trước.</p>
              </div>
              <div class="skip-it">
                <strong>Auto HPO (Dò siêu tham số tự động)</strong>
                <p>Chi phí <em>a priori</em> vượt ngân sách phần cứng &amp; thời gian (<code>~8.6 giờ / 1 vòng 80 ep @1280</code>).</p>
              </div>
            </div>
          </div>
        </div>
        """,
        "Tuân thủ chặt nguyên tắc 1 biến/vòng; dồn ngân sách GPU 8 GB vào hai biến cấu trúc lớn nhất là fine-tune và resolution.",
        "[R0]", "[Design Spec + 1.5% Smoke Probe]", "sp-neutral",
        "[0:40] Ma trận thí nghiệm đổi đúng một biến mỗi vòng: E0 lập mốc đáy, E1 cô lập fine-tune ở 640, E2 cô lập việc nâng lên 1280, rồi tối ưu suy luận không cần train lại. Ba nhánh P2, YOLO26s và Auto HPO được chủ động bỏ ngay từ pha thiết kế vì lý do chi phí cấu trúc và ngân sách GPU 8 GB.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 11 — TRAINING MONITOR: E0 -> E1 (0:45)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "mon", "11 / 21 · 0:45",
        "Training Monitor — Vòng 0 (E0) → Vòng 1 (E1 @640, 80 ep)",
        f"""
        <div class="col-tight">
          <div class="chip-row">
            <div class="chip"><code>E0</code>: Ball AP@0.5 = <strong>0.1843</strong> · Che nặng R = <strong>3.2%</strong></div>
            <div class="chip c-chip-blue"><code>E1</code>: nhảy <strong>×2.6</strong> → <strong>0.4816</strong> (3.46h · 5.30 GB)</div>
            <div class="chip c-chip-amber"><strong>Plateau Ep 55–80</strong> · Trần PR Recall ~<strong>0.65</strong></div>
          </div>
          <div class="fig-frame">
            <img src="{imgs['s11']}" alt="E1 80-epoch convergence and plateau" />
          </div>
        </div>
        """,
        "E1 không overfit nhưng chạm trần độ phân giải ở 640 (Val Loss đứng ~1.02) → dừng nhánh 640, chuyển sang E2 @1280.",
        "[R0]", "[Train + Val]", "sp-val",
        "[0:45] Ở vòng 0, baseline zero-shot chỉ đạt 0.1843 Ball AP@0.5 và gần như mù ở nhóm bóng che nặng (3.2%). Sang vòng 1, fine-tune 80 epoch ở 640 kéo Ball AP@0.5 tăng 2.6 lần lên 0.4816. Tuy nhiên đồ thị cho thấy cả AP lẫn Val Box Loss đi ngang phẳng suốt từ epoch 55 đến 80 kể cả sau khi tắt Mosaic — dấu hiệu chạm trần độ phân giải chứ không phải thiếu epoch. Theo luật R0, nhóm chuyển sang E2 ở 1280.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 12 — TRAINING MONITOR: E2 80-EPOCH DYNAMICS (0:50)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "mon", "12 / 21 · 0:50",
        "Training Monitor — Động học 80 Epoch của E2 (@1280)",
        f"""
        <div class="col-tight">
          <div class="chip-row">
            <div class="chip c-chip-green"><strong>Ep 1 E2 = 0.4804</strong> ≈ trọn 80 ep E1</div>
            <div class="chip"><strong>Ep 1–45:</strong> hội tụ, đáy Val Loss <code>0.9392</code></div>
            <div class="chip c-chip-green"><strong>Ep 50–65:</strong> bão hòa ổn định</div>
            <div class="chip c-chip-red"><strong>Ep 71–80:</strong> tắt Mosaic, Val ↑ <code>0.9442</code></div>
          </div>
          <div class="fig-frame">
            <img src="{imgs['s12']}" alt="E1 vs E2 80-epoch training dynamics" />
          </div>
        </div>
        """,
        "E2 đã khai thác hết dư địa hội tụ (bắt đầu nhích tăng Val Box Loss sau Ep 70) → dừng ở 80 ep, đưa vùng hội tụ sang bước chọn trên Val.",
        "[R0]", "[Train + Val]", "sp-val",
        "[0:50] Khi giữ nguyên mọi thứ và chỉ đổi độ phân giải lên 1280, kết quả xác nhận ngay dự báo của EDA: chỉ sau đúng Epoch 1, E2 đã đạt 0.4804, ngang trọn 80 epoch của E1. Zoom từ epoch 40 đến 80 chia rõ 3 pha: chạm đáy Val Box Loss tại epoch 45, đi ngang ổn định ở epoch 50 đến 65, và sau khi tắt Mosaic ở epoch 71 thì Train Loss tụt mạnh trong khi Val Loss nhích tăng nhẹ. Nhóm dừng đúng 80 epoch theo luật R0.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 13 — VALIDATION (1/3): CHECKPOINT SELECTION (0:45)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "val", "13 / 21 · 0:45",
        "Validation (1/3) — Chọn Checkpoint theo BallRank [R1]",
        """
        <div class="grid-2-60">
          <div>
            <table class="bt-tbl">
              <thead>
                <tr>
                  <th>Ứng viên E2 (@1280, 1 lượt)</th>
                  <th class="num">BallRank ★</th>
                  <th class="num">Ball AP@0.5</th>
                  <th class="num">Center F1</th>
                  <th class="num">0-Ball FP/img</th>
                </tr>
              </thead>
              <tbody>
                <tr class="tr-win">
                  <td><strong>Mốc 50 (Epoch 51) ★ Chốt</strong></td>
                  <td class="num"><strong>0.63000</strong></td>
                  <td class="num">0.6430 <em>(thấp nhất)</em></td>
                  <td class="num"><strong>0.7989</strong></td>
                  <td class="num"><strong>0.1756</strong></td>
                </tr>
                <tr><td>Mốc 60 (Ep 61 — best mặc định)</td><td class="num">0.62971</td><td class="num">0.6463</td><td class="num">0.7969</td><td class="num">0.1813</td></tr>
                <tr><td>Mốc 75 (Epoch 76)</td><td class="num">0.62904</td><td class="num"><strong>0.6481</strong></td><td class="num">0.7980</td><td class="num">0.1908</td></tr>
                <tr><td>Mốc 70 (Epoch 71)</td><td class="num">0.62898</td><td class="num">0.6449</td><td class="num">0.7980</td><td class="num">0.1870</td></tr>
                <tr><td>Mốc 65 (Epoch 66)</td><td class="num">0.62822</td><td class="num">0.6458</td><td class="num">0.7983</td><td class="num">0.2290</td></tr>
                <tr><td>Epoch 80 (last)</td><td class="num">0.62653</td><td class="num">0.6446</td><td class="num">0.7959</td><td class="num">0.1889</td></tr>
              </tbody>
            </table>
            <div class="mini-note">Tất cả 6 ứng viên đều vượt xa ngưỡng bảo vệ lớp người (<code>Person AP@0.5 = 0.9665 ≥ 0.80</code>).</div>
          </div>

          <div class="stack-gap">
            <div class="m-card b-green">
              <div class="m-kicker c-green">VÌ SAO MỐC 50 THẮNG DÙ AP@0.5 THẤP NHẤT?</div>
              <div class="m-sub">Đạt <strong>#1 Center F1 (0.7989)</strong>, <strong>Precision cao nhất (86.11%)</strong> và <strong>0-ball FP/img thấp nhất (0.1756)</strong> — đúng trọng số ưu tiên của <code>BallRank</code>.</div>
            </div>
            <div class="m-card b-amber">
              <div class="m-kicker c-amber">HẬU KIỂM THỐNG KÊ (POST-HOC CHECK)</div>
              <div class="m-sub">Trên <code>2,205</code> bóng <code>Val</code>, sai số chuẩn <strong><code>SE ≈ ±0.9%</code> Recall</strong>. Biên độ chênh giữa cả 6 ứng viên chỉ <strong><code>0.0035</code></strong> (nằm trong cùng vùng nhiễu lấy mẫu) → giữ đúng luật định trước để chống chọn cảm tính.</div>
            </div>
          </div>
        </div>
        """,
        "Khóa Checkpoint Mốc 50 (Epoch 51) theo đúng công thức BallRank [R1] đã định trước, không cherry-pick theo AP@0.5.",
        "[R1]", "[Val — 2,726 ảnh]", "sp-val",
        "[0:45] Sang giai đoạn Validation, bước chọn 1 là xếp hạng 6 checkpoint vùng hội tụ bằng công thức BallRank. Tôi nói thẳng một điểm: Mốc 50 (Epoch 51) có Ball AP@0.5 thấp nhất trong 6 ứng viên (0.6430), nhưng nó đạt hạng 1 BallRank nhờ Center F1 cao nhất và 0-ball FP/img thấp nhất (0.1756). Hậu kiểm thống kê cho thấy cả 6 mốc chỉ chênh 0.0035, nhỏ hơn sai số lấy mẫu ±0.9%, nên tuân thủ đúng công thức đã khóa trước là lựa chọn khoa học nhất.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 14 — VALIDATION (2/3): STRATEGY & THRESHOLD (0:55)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "val", "14 / 21 · 0:55",
        "Validation (2/3) — Chọn Inference Strategy [R2] & Threshold [R3]",
        f"""
        <div class="col-tight">
          <div class="chip-row">
            <div class="chip c-chip-red">Default TTA tụt <strong>−0.45% AP</strong> (scale 0.83/0.67 ép bóng &lt; 8 px)</div>
            <div class="chip c-chip-green"><strong>#1 [R2]: 3-View WBF TTA</strong> (<code>1280</code> + Flip + <code>1536</code>, tách lớp)</div>
            <div class="chip c-chip-green"><strong>#1 [R3]: conf_ball = 0.20</strong> (<code>F1 = 0.8184</code> · <code>FP = 0.1985</code>)</div>
          </div>
          <div class="fig-frame">
            <img src="{imgs['s14']}" alt="8 inference strategies and threshold sweep on Validation" />
          </div>
        </div>
        """,
        "Chọn 3-View WBF TTA (tăng đồng đều cả 720p lẫn 1080p, độ trễ offline 92.9 ms) và chốt ngưỡng conf_ball = 0.20 (conf_person = 0.25).",
        "[R2, R3]", "[Val — 2,726 ảnh]", "sp-val",
        "[0:55] Bước 2: trên Mốc 50, nhóm thử 8 chiến lược suy luận không cần train lại. Điểm thú vị là TTA mặc định làm tụt điểm (−0.45% AP) vì nó thu nhỏ ảnh 0.83 và 0.67 lần, đẩy bóng nhỏ lại dưới 8 pixel. Ngược lại, 3-View WBF TTA gồm 1280 gốc, lật ngang và phóng 1536 hợp nhất tách lớp đứng hạng 1 BallRank (0.6546). Bước 3: quét ngưỡng trên cấu hình này cho đỉnh F1 = 0.8184 tại conf_ball = 0.20, thỏa ràng buộc FP/img ≤ 0.25. (Hồ sơ 1 lượt tốc độ cao được đặt ở Backup B2.)",
    ))

    # ------------------------------------------------------------------
    # SLIDE 15 — VALIDATION (3/3): FIXED-THR ABLATION & FREEZE (0:45)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "val", "15 / 21 · 0:45",
        "Validation (3/3) — Ablation cùng ngưỡng (thr = 0.20) → 🔒 Freeze",
        f"""
        <div class="col-gap">
          <table class="bt-tbl lg">
            <thead>
              <tr>
                <th>Giai đoạn trong Pipeline (tất cả đo tại cùng <code>conf_ball = 0.20</code>)</th>
                <th class="num">Ball AP@0.5</th>
                <th class="num">Center R (5px)</th>
                <th class="num">Center F1 (5px)</th>
                <th class="num">0-Ball FP/img</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>E0</strong> — Pretrained zero-shot <code>@640</code></td>
                <td class="num">0.1843</td>
                <td class="num">23.08%</td>
                <td class="num">0.3123</td>
                <td class="num">0.1927</td>
              </tr>
              <tr>
                <td><strong>+ Fine-tune</strong> (<code>E1 @640</code>, Ep 68)</td>
                <td class="num">0.4816 <span class="d-pos">(+0.297)</span></td>
                <td class="num">{e1_v20['recall']*100:.2f}% <span class="d-pos">(+35.8)</span></td>
                <td class="num">{e1_v20['f1']:.4f}</td>
                <td class="num">{e1_v20['fp_per_zero_ball_img']:.4f}</td>
              </tr>
              <tr>
                <td><strong>+ Resolution 1280</strong> (<code>E2 Mốc 50</code>, 1 lượt)</td>
                <td class="num">0.6443 <span class="d-pos">(+0.163)</span></td>
                <td class="num">75.87% <span class="d-pos">(+17.0)</span></td>
                <td class="num">0.7927</td>
                <td class="num">0.2176</td>
              </tr>
              <tr class="tr-win">
                <td><strong>+ 3-View WBF TTA (Cấu hình chốt ★)</strong></td>
                <td class="num"><strong>0.6742</strong> <span class="d-pos">(+0.030)</span></td>
                <td class="num"><strong>77.78%</strong> <span class="d-pos">(+1.9)</span></td>
                <td class="num"><strong>0.8184</strong></td>
                <td class="num"><strong>0.1985</strong> <span class="d-pos">(↓0.019)</span></td>
              </tr>
            </tbody>
          </table>

          <div class="note-strip">
            <strong>Insight công bằng cùng ngưỡng <code>0.20</code>:</strong> Fine-tune (+0.297 AP) và Resolution (+0.163 AP) đóng góp chính. Khi khóa cùng ngưỡng <code>0.20</code>, <strong>3-View WBF vừa tăng Recall vừa kéo giảm <code>FP/img</code> (0.2176 → 0.1985)</strong> nhờ hạ điểm báo nhầm đơn góc nhìn.
          </div>

          <div class="freeze-banner">
            <span class="fz-ico">🔒</span>
            <div>
              <div class="fz-kicker">FREEZE 1 CONFIG DUY NHẤT TRƯỚC KHI MỞ TEST [RULE R4]</div>
              <div class="fz-val">YOLO26n · E2 Mốc 50 (Epoch 51) + 3-View WBF TTA + conf_ball = 0.20 (conf_person = 0.25)</div>
            </div>
          </div>
        </div>
        """,
        "Khóa cứng đúng 1 cấu hình duy nhất trên Validation; từ đây trở đi tuyệt đối không chỉnh lại mô hình hay ngưỡng.",
        "[R4]", "[Val — 2,726 ảnh, cố định thr = 0.20]", "sp-val",
        "[0:45] Sau khi đã chọn xong, bảng Ablation này đo đóng góp ròng của từng bước tại cùng một ngưỡng 0.20 để so công bằng cả FP/img. Đóng góp lớn nhất là fine-tune (+0.297 AP) và nâng lên 1280 (+0.163 AP). Đặc biệt tại cùng ngưỡng 0.20, 3-View WBF không những kéo Recall lên 77.78% mà còn giảm báo nhầm từ 0.2176 xuống 0.1985. Đến đây nhóm đóng băng đúng 1 cấu hình duy nhất để mở tập Test.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 16 — EVALUATION: HELD-OUT TEST VS E0 & PAPER (0:55)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "eval", "16 / 21 · 0:55",
        "Held-Out Test — Đối chiếu Baseline E0 & Paper gốc [1]",
        f"""
        <div class="col-tight">
          <div class="grid-2-50" style="align-items:center;">
            <table class="bt-tbl compact">
              <thead>
                <tr>
                  <th>Chỉ số trên Test (2,692 ảnh)</th>
                  <th class="num">E0 @640<br/><small>(thr=0.20)</small></th>
                  <th class="num">YOLOv8n @1200<br/><small>(Paper, 1 lượt)</small></th>
                  <th class="num th-win">Ours (Frozen)<br/><small>(3 lượt, thr=0.20)</small></th>
                </tr>
              </thead>
              <tbody>
                <tr><td><strong>Ball AP@0.5</strong></td><td class="num">{e0_t_b['ap50']:.4f}</td><td class="num">—</td><td class="num td-win"><strong>0.6660</strong></td></tr>
                <tr><td><strong>Ball AP11</strong></td><td class="num">{e0_t_b['ap11']:.4f}</td><td class="num">0.5361</td><td class="num td-win"><strong>0.6576</strong> <small>(+0.122)</small></td></tr>
                <tr><td><strong>Ball COCO mAP</strong></td><td class="num">{e0_t_b['ap50_95']:.4f}</td><td class="num">0.2362</td><td class="num td-win"><strong>0.3091</strong> <small>(+0.073)</small></td></tr>
                <tr><td><strong>Center R (5px)</strong></td><td class="num">{e0_t20['recall']*100:.2f}%</td><td class="num">70.70%</td><td class="num td-win"><strong>78.27%</strong> <small>(+7.6 pts)</small></td></tr>
                <tr><td><strong>0-Ball FP/img</strong></td><td class="num">{e0_t20['fp_per_zero_ball_img']:.4f}</td><td class="num">—</td><td class="num td-win"><strong>0.1884</strong> <small>(≤0.25)</small></td></tr>
                <tr><td><strong>Person COCO / AP11</strong></td><td class="num">{e0_t_p['ap50_95']:.3f} / {e0_t_p['ap11']:.3f}</td><td class="num">0.703 / <strong>0.906</strong></td><td class="num td-win"><strong>0.725</strong> / <strong>0.906</strong> <small>(hòa)</small></td></tr>
              </tbody>
            </table>
            <div class="fig-frame" style="padding:4px;">
              <img src="{imgs['s16']}" alt="Held-Out Test comparison E0 vs Paper vs Ours" />
            </div>
          </div>

          <div class="fair-note">
            <strong>Minh bạch độ công bằng:</strong> Bản chốt chạy offline 3 lượt (<code>~93 ms/ảnh</code>), pretrain <code>Objects365 + COCO</code>, khác GPU đo với bài gốc; <code>Person AP11 = 0.9058</code> hòa ở trần toán học <code>10/11</code> (<code>AP@0.5 = 0.9728</code>). <code>E0</code> chấm hậu kiểm sau freeze để kiểm tra Tiêu chí ①; đối chiếu 1 lượt đặt ở <em>Backup B7</em>.
          </div>
        </div>
        """,
        "Giữ nguyên kết quả sau freeze: vượt xa E0 (×4.1 AP@0.5) và vượt paper mọi chỉ số ball & Person COCO.",
        "[R4, P0]", "[Test — 2,692 ảnh · Frozen thr = 0.20]", "sp-test",
        "[0:55] Mở tập Test 2,692 ảnh với đúng ngưỡng khóa 0.20: cấu hình chốt đạt Ball AP@0.5 = 0.6660 (gấp hơn 4 lần E0 trên cùng tập Test), Ball AP11 = 0.6576 (+0.122 so với YOLOv8n @1200 của paper), Ball COCO mAP = 0.3091, Center Recall 78.27% và 0-ball FP/img = 0.1884. Riêng Person AP11 hòa 0.9058 do trần toán học 10/11 của thước đo 11-point AP. Nhóm ghi chú minh bạch sự khác biệt về 3 lượt suy luận và nguồn pretrain so với bài gốc.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 17 — GENERALIZATION & SUCCESS CRITERIA CHECK (0:45)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "eval", "17 / 21 · 0:45",
        "Độ tổng quát (Val vs Test) & Nghiệm thu 4 Tiêu chí [P0]",
        f"""
        <div class="grid-2-48">
          <div class="stack-gap">
            <table class="bt-tbl compact">
              <thead>
                <tr><th>Cùng Metric · Cùng thr = 0.20</th><th class="num">Val (2,726)</th><th class="num">Test (2,692)</th><th class="num">Δ (Test − Val)</th></tr>
              </thead>
              <tbody>
                <tr><td><strong>Ball AP@0.5</strong></td><td class="num">0.6742</td><td class="num"><strong>0.6660</strong></td><td class="num"><code>−0.0082</code></td></tr>
                <tr><td><strong>Ball AP11</strong></td><td class="num">0.6623</td><td class="num"><strong>0.6576</strong></td><td class="num"><code>−0.0047</code></td></tr>
                <tr><td><strong>Center Recall (r=5px)</strong></td><td class="num">77.78%</td><td class="num"><strong>78.27%</strong></td><td class="num d-pos"><code>+0.49 pts</code></td></tr>
                <tr><td><strong>0-Ball FP/img</strong></td><td class="num">0.1985</td><td class="num"><strong>0.1884</strong></td><td class="num d-pos"><code>−0.0101</code></td></tr>
              </tbody>
            </table>

            <div class="crit-panel" style="padding:12px 16px;">
              <div class="m-kicker c-green">NGHIỆM THU 4 SUCCESS CRITERIA (ĐẶT Ở SLIDE 4)</div>
              <div class="crit-row"><span class="ok-dot">✓</span><span><strong>① Vượt E0:</strong> Val <code>0.184→0.674</code> · Test <code>0.162→0.666</code></span></div>
              <div class="crit-row"><span class="ok-dot">✓</span><span><strong>② FP/img ≤ 0.25:</strong> Val <code>0.1985</code> · Test <code>0.1884</code></span></div>
              <div class="crit-row"><span class="ok-dot">✓</span><span><strong>③ So Paper:</strong> Vượt mọi chỉ số <code>ball</code> &amp; <code>Person COCO</code> (hòa AP11)</span></div>
              <div class="crit-row"><span class="ok-dot">✓</span><span><strong>④ Cách ly chọn:</strong> Test không chọn config <em>(Ep 28 ở B7)</em></span></div>
            </div>
          </div>

          <div class="stack-tight">
            <div class="fig-frame" style="flex:1;">
              <img src="{imgs['s17']}" alt="League shift audit across 5 major leagues on Test" />
            </div>
            <div class="mini-note">Ligue 1 chỉ có 1 trận (<code>N = 46</code> ảnh) nên tách riêng ở Backup B4, không dùng kết luận tổng quát.</div>
          </div>
        </div>
        """,
        "Mô hình không overfit Validation hay giải đấu (AP@0.5 lệch chỉ −0.0082) và đạt 4/4 tiêu chí thành công [P0].",
        "[P0]", "[Val vs Test — cùng metric, thr = 0.20]", "sp-test",
        "[0:45] Đối chiếu cùng metric ở cùng ngưỡng 0.20 giữa Val và Test: Ball AP@0.5 chỉ lệch −0.0082, AP11 lệch −0.0047, trong khi Recall tăng nhẹ +0.49 điểm % và FP/img giảm xuống 0.1884. Bên phải, dù tỷ trọng Bundesliga trên Test tăng gấp đôi so với Train (5.8% lên 11.9%), cả 5 giải cỡ mẫu lớn đều ổn định trong dải 0.636–0.706. Khép lại vòng Business → Evaluation: đạt đủ 4/4 tiêu chí.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 18 — ERROR ANALYSIS: SLICE BREAKDOWN (0:45)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "err", "18 / 21 · 0:45",
        "Error Analysis (1/3) — Phân tích 7 lát cắt lỗi trên Val",
        f"""
        <div class="col-tight">
          <div class="chip-row">
            <div class="chip c-chip-green">Che nặng <code>IoA ≥ 0.5</code>: <strong>3.2% → 64.7% (×20.2)</strong></div>
            <div class="chip c-chip-red">Nhưng vẫn chiếm <strong>51.8% (254/490)</strong> FN còn lại</div>
            <div class="chip"><code>1080p</code>: <strong>20.4% → 75.0%</strong> · tăng đều mọi cỡ bóng nhỏ</div>
          </div>
          <div class="fig-frame">
            <img src="{imgs['s18']}" alt="Slice recall improvement and remaining FN breakdown on Val" />
          </div>
        </div>
        """,
        "Bộ phát hiện 1 khung ảnh đã gần chạm giới hạn vật lý ở nhóm che khuất nặng IoA ≥ 0.5 (chiếm hơn một nửa tổng FN).",
        "[R4]", "[Val — 2,726 ảnh, thr = 0.20]", "sp-val",
        "[0:45] Chuyển sang phân tích lỗi — toàn bộ chỉ đọc trên Validation và Train, không đọc từ Test. So với E0, Recall nhóm bóng chồng lấn nặng tăng hơn 20 lần từ 3.2% lên 64.7%, ảnh 1080p lên 75.0%. Tuy nhiên biểu đồ bên phải chỉ rõ: hơn một nửa số bóng bị bỏ sót còn lại (254 trên 490 FN) nằm ở đúng nhóm chồng lấn nặng với cầu thủ.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 19 — ERROR GALLERY & LABEL AUDIT (0:45)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "err", "19 / 21 · 0:45",
        "Error Analysis (2/3) — 4 nguyên nhân lỗi & Kiểm toán nhãn",
        f"""
        <div class="grid-2-54">
          <div class="fig-frame" style="padding:4px;">
            <img src="{imgs['s19_gal']}" alt="4x zoom Error Gallery on Validation" />
          </div>

          <div class="stack-tight">
            <div class="m-card" style="padding:11px 14px;">
              <div class="m-kicker c-red">4 NGUYÊN NHÂN GỐC [VAL — 2,726 ẢNH]</div>
              <div class="rc-list">
                <div><strong>1. Chồng lấn nặng:</strong> <code>51.8%</code> FN (dưới chân / sau thân người).</div>
                <div><strong>2. True FP vật trắng:</strong> găng tay thủ môn, bàn tay sát cỏ.</div>
                <div><strong>3. Giới hạn <code>r = 5 px</code> bóng lớn:</strong> bắt khít nhưng lệch tâm 6–8 px <em>(nới <code>r=10px</code> trên Val: Recall <code>77.8% → 80.7%</code>)</em>.</div>
                <div><strong>4. Nhiễu nhãn GT:</strong> ảnh <code>0-ball</code> thực tế có bóng bị bỏ sót.</div>
              </div>
            </div>

            <div class="m-card b-blue" style="padding:12px 14px;">
              <div class="m-kicker c-blue">LABEL AUDIT [TRAIN — 14,358 ẢNH]</div>
              <div class="m-title" style="font-size:18px;">76 / 14,358 ảnh (<strong>0.53%</strong>) mâu thuẫn ở <code>conf &gt; 0.60</code></div>
              <div class="m-sub">45 khung vẽ lệch rộng · 26 bỏ sót bóng · 5 gắn nhầm vật xa.<br/><em>Diễn giải trung thực:</em> đây là <strong>cận dưới</strong> (không đọc thành “99.5% sạch”), đủ xác nhận không có lỗi hệ thống quy mô lớn.</div>
            </div>
          </div>
        </div>
        """,
        "Không tồn tại lỗi nhãn hệ thống → chưa cần tốn chi phí relabel Train; ưu tiên xử lý che khuất & FP 1 frame bằng ngữ cảnh thời gian.",
        "[R4]", "[Gallery: Val 2,726 | Audit: Train 14,358]", "sp-val",
        "[0:45] Soi trực quan Error Gallery 4× trên Val tách rõ 4 nguyên nhân: che khuất nặng, báo nhầm thật với găng tay hay bàn tay trắng, giới hạn bán kính 5 pixel trên bóng cận cảnh lớn (nới lên 10 pixel trên Val kéo Recall lên 80.7%), và nhiễu nhãn gốc. Quét mâu thuẫn trên 14,358 ảnh Train tìm thấy 0.53% — hiểu đúng là cận dưới chứ không phải 99.5% sạch — đủ xác nhận không có lỗi hệ thống để phải relabel.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 20 — ERROR -> TRACKING PROTOTYPE & V2 GOVERNANCE (0:40)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        "err", "20 / 21 · 0:40",
        "Error Analysis (3/3) — Prototype Tracking & Kỷ luật vòng v2",
        """
        <div class="col-gap">
          <div class="arch-flow">
            <div class="arch-box ab-green">
              <div class="m-kicker c-green">NHẮM VÀO TRUE FP 1 FRAME</div>
              <div class="arch-t">Kalman Spatial Gate</div>
              <p>Lọc báo nhầm chớp tắt 1 khung ở xa quỹ đạo (như găng tay thủ môn).</p>
            </div>
            <div class="wf-a">+</div>
            <div class="arch-box ab-blue">
              <div class="m-kicker c-blue">NHẮM VÀO FN CHE KHUẤT NGẮN</div>
              <div class="arch-t">Nội suy Hermite 1–5 frame</div>
              <p>Nối mượt bóng khuất ngắn giữa 2 điểm neo; ngừng nối nếu mất <code>&gt; 5</code> frame.</p>
            </div>
            <div class="wf-a">+</div>
            <div class="arch-box ab-amber">
              <div class="m-kicker c-amber">THEO DÕI CẦU THỦ</div>
              <div class="arch-t">ByteTrack 2-Stage</div>
              <p>Liên kết ngưỡng cao trước, tận dụng ngưỡng thấp giữ ổn định ID qua tranh chấp.</p>
            </div>
          </div>

          <div class="grid-2-50">
            <div class="m-card b-red">
              <div class="m-kicker c-red">GIỚI HẠN TRUNG THỰC CỦA PROTOTYPE</div>
              <div class="m-sub">• <code>SoccerNet_v3_H250</code> là <strong>ảnh tĩnh rời</strong>, không có Track ID.<br/>• Mới kiểm chứng cơ học trên kịch bản tổng hợp &amp; clip ngắn → <strong>chưa có chỉ số <code>MOTA / IDF1 / HOTA</code></strong>.</div>
            </div>
            <div class="m-card b-navy">
              <div class="m-kicker">KỶ LUẬT CHO VÒNG PHÁT TRIỂN V2 [RULE R4]</div>
              <div class="m-sub">• Vì tập <code>Test</code> hiện tại đã mở ở v1 để báo cáo kết quả cuối, mọi cải tiến vòng sau (<code>Tracking</code> / <code>E5 motion-blur</code>) <strong>bắt buộc đánh giá trên tập <code>Val/Test</code> độc lập mới</strong> (<em>SoccerNet-Tracking</em> [4]).</div>
            </div>
          </div>
        </div>
        """,
        "Chốt bước tiếp theo là đánh giá định lượng MOT (MOTA, IDF1, HOTA) trên tập video độc lập mới để giữ chuẩn held-out.",
        "[P0, R4]", "[Prototype kịch bản thử | Quy tắc vòng v2]", "sp-neutral",
        "[0:40] Để giải quyết 51.8% FN do che khuất và các FP chớp tắt 1 frame, nhóm dựng prototype tầng Tracking gồm cổng Kalman lọc nhiễu, nội suy Hermite 1–5 frame và ByteTrack cho cầu thủ. Nhóm nêu rõ giới hạn: dữ liệu gốc là ảnh rời nên chưa có chỉ số MOT thực tế. Đặc biệt, vì tập Test v1 đã mở, vòng phát triển v2 bắt buộc phải đánh giá trên một tập video held-out độc lập mới như SoccerNet-Tracking.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 21 — CONCLUSION & FUTURE WORK (0:40)
    # ------------------------------------------------------------------
    slides.append(slide_wrap(
        None, "21 / 21 · 0:40",
        "Kết luận & Hướng phát triển tiếp theo",
        """
        <div class="col-gap">
          <div class="grid-2-50">
            <div class="panel-box pb-green">
              <div class="m-kicker c-green">ĐÃ HOÀN THÀNH (TASK 1 ✅)</div>
              <ul class="clean-ul">
                <li><strong>Pipeline khép kín &amp; minh bạch:</strong> Luật chọn <code>[R0–R4]</code> cố định trước khi train; tách bạch <code>Train / Val / Test</code>, không rò rỉ ngược chiều thời gian.</li>
                <li><strong>Đạt 4/4 tiêu chí trên Held-Out Test:</strong> <code>Ball AP@0.5 = 0.6660</code>, <code>AP11 = 0.6576</code>, <code>Recall r=5px = 78.27%</code>, <code>0-ball FP/img = 0.1884</code>.</li>
                <li><strong>Chẩn đoán lỗi có bằng chứng:</strong> Tách rõ giới hạn vật lý (<code>51.8%</code> FN che nặng), giới hạn thước đo (<code>r=5px</code>) và nhiễu nhãn Train (cận dưới <code>0.53%</code>).</li>
              </ul>
            </div>

            <div class="panel-box pb-blue">
              <div class="m-kicker c-blue">HƯỚNG PHÁT TRIỂN (TRÊN TẬP ĐỘC LẬP MỚI)</div>
              <ul class="clean-ul">
                <li><strong>1. Đánh giá chuẩn MOT (Task 2):</strong> Đo <code>MOTA / IDF1 / HOTA</code> và FPS toàn tuyến trên <em>SoccerNet-Tracking</em> [4].</li>
                <li><strong>2. Thử nghiệm ngắn <code>E5 Pilot</code>:</strong> Giảm <code>scale</code>/<code>mosaic</code> + tăng cường <em>Motion Blur</em> (20 ep trên Val mới).</li>
                <li><strong>3. Hoàn thiện chuỗi chiến thuật (Task 3–5):</strong> Team Assignment → Pitch Homography → Thống kê quãng đường, tốc độ, đội hình.</li>
              </ul>
            </div>
          </div>

          <div class="hero-line hero-emerald">
            <strong>EDA dự báo</strong> → <strong>Validation chọn</strong> → <strong>Test xác nhận</strong> → <strong>Error dẫn hướng</strong>
          </div>
        </div>
        """,
        "Hoàn thành trọn vẹn mục tiêu bắt buộc Task 1 với quy trình khoa học chặt chẽ, sẵn sàng mở rộng sang đánh giá MOT ở vòng v2.",
        "[P0]", "[Summary]", "sp-test",
        "[0:40] Tổng kết lại: nhóm đã hoàn thành trọn vẹn Task 1 với kỷ luật ML chặt chẽ từ EDA thuần Train, luật chọn định trước, khóa 1 cấu hình trên Val, đạt đủ 4/4 tiêu chí trên Held-Out Test và phân tích lỗi khép kín. Bước tiếp theo ưu tiên nhất là đo MOT chuẩn trên SoccerNet-Tracking rồi nối sang các bài toán chiến thuật. Một câu đúc kết toàn bộ đồ án: EDA dự báo, Validation chọn, Test xác nhận, và Error dẫn hướng.",
    ))

    # ------------------------------------------------------------------
    # SLIDE 22 — Q&A
    # ------------------------------------------------------------------
    slides.append((
        "slide-qa",
        """
        <div class="qa-wrap">
          <div class="cover-eyebrow">NHÓM 8 · ĐẠI HỌC GIAO THÔNG VẬN TẢI TP.HCM (UTH)</div>
          <div class="qa-title">Cảm ơn Cô và các bạn đã lắng nghe</div>
          <div class="qa-sub">Mời Cô đặt câu hỏi phản biện — <strong>Q&amp;A</strong></div>
          <div class="qa-pills">
            <span>Ball AP11 <strong>0.6576</strong></span>
            <span>Recall r=5px <strong>78.27%</strong></span>
            <span>0-Ball FP/img <strong>0.1884</strong></span>
            <span>Success Criteria <strong>4 / 4 ✅</strong></span>
          </div>
          <div class="qa-hint">Nhấn phím <code>B</code> hoặc <code>→</code> để mở 7 Backup Slides (B1–B7) khi phản biện</div>
        </div>
        """,
        "Cảm ơn cô và các bạn đã lắng nghe. Em xin sẵn sàng trả lời câu hỏi phản biện. Nhấn phím B hoặc mũi tên phải để mở 7 Backup Slides (B1 Demo, B2 8 Strategy & Single-pass, B3 Threshold Sweep, B4 League Audit, B5 7 Slices, B6 Paper Table I, B7 Exploratory Ep 28).",
    ))

    # ==================================================================
    # BACKUP SLIDES (B1–B7) — NOT COUNTED IN 15 MINUTES
    # ==================================================================

    # B1 — Qualitative Demo (E0 vs E2) [Val]
    slides.append(slide_wrap(
        None, "BACKUP B1",
        "Backup B1 — Minh họa định tính: E0 (trái) vs E2 @1280 (phải)",
        f"""
        <div class="demo-grid">
          <div class="d-card"><div class="d-img"><img src="{imgs['demo1']}" alt="Case 1" /></div><div class="d-cap"><span class="db">1</span> <strong>1080p bóng siêu nhỏ:</strong> E0 bỏ sót bóng → E2 bắt trúng bóng &amp; đủ 16 cầu thủ</div></div>
          <div class="d-card"><div class="d-img"><img src="{imgs['demo2']}" alt="Case 2" /></div><div class="d-cap"><span class="db">2</span> <strong>Bóng sát chân (IoA ≥ 0.5):</strong> E0 bỏ sót → E2 tách rõ bóng &amp; cầu thủ</div></div>
          <div class="d-card"><div class="d-img"><img src="{imgs['demo3']}" alt="Case 3" /></div><div class="d-cap"><span class="db">3</span> <strong>Motion blur + thủ môn bay:</strong> E0 sót cả hai → E2 bắt trúng đủ 19 người</div></div>
          <div class="d-card"><div class="d-img"><img src="{imgs['demo4']}" alt="Case 4" /></div><div class="d-cap"><span class="db db-g">4</span> <strong>Khung âm 0-ball:</strong> E0 báo nhầm chấm phạt đền (0.42) → E2 sạch 0 bóng</div></div>
        </div>
        """,
        "Trực quan hóa 4 tình huống thực tế thuộc tập Validation (không dùng ảnh Test) đối chiếu E0 và E2 đơn lượt.",
        "[Ref]", "[Val — 4 ca minh họa]", "sp-val",
        "Backup B1: Minh họa trực quan trên 4 khung hình Validation giữa E0 (640) và E2 đơn lượt (1280, Ep 28).",
    ))

    # B2 — Full 8 Inference Strategies & Single-pass Profile [Val]
    slides.append(slide_wrap(
        "val", "BACKUP B2",
        "Backup B2 — 8 Inference Strategies & Hồ sơ Single-pass (Bảng 5.2)",
        """
        <div class="col-tight">
          <table class="bt-tbl compact">
            <thead>
              <tr>
                <th>#</th><th>Chiến lược suy luận (Mốc 50 · RTX 4060)</th>
                <th class="num">BallRank</th><th class="num">Ball AP@0.5</th><th class="num">Center R</th>
                <th class="num">Center F1</th><th class="num">Thr*</th><th class="num">0-Ball FP</th>
                <th class="num">1080p R</th><th class="num">Latency (FPS*)</th>
              </tr>
            </thead>
            <tbody>
              <tr class="tr-win"><td><strong>1</strong></td><td><strong>3-View WBF TTA (1280+Flip+1536) ★</strong></td><td class="num"><strong>0.6546</strong></td><td class="num"><strong>0.6742</strong></td><td class="num"><strong>77.78%</strong></td><td class="num"><strong>0.8184</strong></td><td class="num">0.20</td><td class="num">0.1985</td><td class="num">74.96%</td><td class="num">92.9 ms (~10.8)</td></tr>
              <tr><td>2</td><td>2-View WBF TTA (1280 + Flip)</td><td class="num">0.6446</td><td class="num">0.6586</td><td class="num">77.01%</td><td class="num">0.8123</td><td class="num">0.20</td><td class="num">0.1927</td><td class="num">75.26%</td><td class="num">50.5 ms (~19.8)</td></tr>
              <tr class="tr-blue"><td>3</td><td><strong>Single-pass 1536 (Tốc độ cao)</strong></td><td class="num">0.6427</td><td class="num">0.6630</td><td class="num">76.28%</td><td class="num">0.8071</td><td class="num">0.25</td><td class="num">0.1947</td><td class="num">73.04%</td><td class="num"><strong>41.7 ms (~24.0)</strong></td></tr>
              <tr class="tr-blue"><td>4</td><td><strong>Single-pass 1408 (Tốc độ cao)</strong></td><td class="num">0.6414</td><td class="num">0.6587</td><td class="num">76.15%</td><td class="num">0.8092</td><td class="num">0.25</td><td class="num">0.1889</td><td class="num">72.44%</td><td class="num"><strong>33.4 ms (~30.0)</strong></td></tr>
              <tr><td>5</td><td>Baseline đơn lượt 1280</td><td class="num">0.6304</td><td class="num">0.6443</td><td class="num">74.56%</td><td class="num">0.7992</td><td class="num">0.25</td><td class="num">0.1775</td><td class="num">71.85%</td><td class="num">35.7 ms† (~28.0)</td></tr>
              <tr><td>6</td><td>SAHI 1080p (Hybrid — chỉ lát bóng)</td><td class="num">0.6303</td><td class="num">0.6448</td><td class="num">74.33%</td><td class="num">0.7960</td><td class="num">0.30</td><td class="num"><strong>0.1756</strong></td><td class="num">76.00%</td><td class="num">57.7 ms</td></tr>
              <tr><td>7</td><td>SAHI 1080p (Full 2 lớp + NMM)</td><td class="num">0.6295</td><td class="num">0.6455</td><td class="num">74.60%</td><td class="num">0.7939</td><td class="num">0.30</td><td class="num">0.1832</td><td class="num"><strong>76.89%</strong></td><td class="num">58.5 ms</td></tr>
              <tr class="tr-bad"><td>8</td><td>TTA mặc định (thu nhỏ 1.0/0.83/0.67)</td><td class="num">0.6260</td><td class="num">0.6398</td><td class="num">74.56%</td><td class="num">0.7927</td><td class="num">0.30</td><td class="num">0.1775</td><td class="num">71.70%</td><td class="num">89.2 ms</td></tr>
            </tbody>
          </table>
          <div class="mini-note">*FPS tính riêng cho detector (chưa gồm Tracking &amp; giải mã video). †1280 đo độc lập ổn định đạt ~29.9 ms. Nếu triển khai gần thời gian thực, chọn Single-pass 1408/1536 (đánh đổi ~1.1–1.5% AP@0.5 lấy 24–30 FPS).</div>
        </div>
        """,
        "Tách hồ sơ Single-pass ra khỏi luồng chính để giữ tính nhất quán 1 cấu hình khóa; dùng trả lời câu hỏi về triển khai thời gian thực.",
        "[R2]", "[Val — 2,726 ảnh]", "sp-val",
        "Backup B2: Bảng đầy đủ 8 chiến lược tối ưu suy luận trên Validation (Bảng 5.2), kèm giải thích SAHI và hồ sơ Single-pass 1408/1536 đạt ~24–30 FPS riêng detector.",
    ))

    # B3 — Full Threshold Sweep & FP/img trade-off [Val]
    slides.append(slide_wrap(
        "val", "BACKUP B3",
        "Backup B3 — Threshold Sweep đầy đủ & Đánh đổi 0-Ball FP/img (Bảng 5.4)",
        """
        <div class="col-tight">
          <table class="bt-tbl compact">
            <thead>
              <tr>
                <th class="num">conf_ball</th><th class="num">TP (5px)</th><th class="num">FP</th><th class="num">FN</th>
                <th class="num">Precision</th><th class="num">Recall (5px)</th><th class="num">F1 (5px)</th>
                <th class="num">Recall (10px)</th><th class="num">0-Ball FP/img</th><th class="num">% 0-ball sạch</th>
              </tr>
            </thead>
            <tbody>
              <tr><td class="num">0.05</td><td class="num">1,847</td><td class="num">1,364</td><td class="num">358</td><td class="num">57.52%</td><td class="num">83.76%</td><td class="num">0.6821</td><td class="num">87.30%</td><td class="num c-red">0.6374</td><td class="num">53.44%</td></tr>
              <tr><td class="num">0.10</td><td class="num">1,801</td><td class="num">574</td><td class="num">404</td><td class="num">75.83%</td><td class="num">81.68%</td><td class="num">0.7865</td><td class="num">84.90%</td><td class="num c-red">0.3569</td><td class="num">69.27%</td></tr>
              <tr><td class="num">0.15</td><td class="num">1,754</td><td class="num">368</td><td class="num">451</td><td class="num">82.66%</td><td class="num">79.55%</td><td class="num">0.8107</td><td class="num">82.68%</td><td class="num c-red">0.2576</td><td class="num">75.76%</td></tr>
              <tr class="tr-win"><td class="num"><strong>0.20 ★</strong></td><td class="num"><strong>1,715</strong></td><td class="num"><strong>271</strong></td><td class="num"><strong>490</strong></td><td class="num"><strong>86.35%</strong></td><td class="num"><strong>77.78%</strong></td><td class="num"><strong>0.8184</strong></td><td class="num"><strong>80.68%</strong></td><td class="num"><strong>0.1985</strong></td><td class="num"><strong>80.92%</strong></td></tr>
              <tr class="tr-blue"><td class="num"><strong>0.25</strong></td><td class="num">1,672</td><td class="num">217</td><td class="num">533</td><td class="num">88.51%</td><td class="num">75.83%</td><td class="num">0.8168</td><td class="num">78.73%</td><td class="num"><strong>0.1584</strong></td><td class="num"><strong>84.54%</strong></td></tr>
              <tr><td class="num">0.30</td><td class="num">1,610</td><td class="num">173</td><td class="num">595</td><td class="num">90.30%</td><td class="num">73.02%</td><td class="num">0.8074</td><td class="num">75.83%</td><td class="num">0.1240</td><td class="num">87.98%</td></tr>
              <tr><td class="num">0.40</td><td class="num">1,440</td><td class="num">108</td><td class="num">765</td><td class="num">93.02%</td><td class="num">65.31%</td><td class="num">0.7674</td><td class="num">67.57%</td><td class="num">0.0725</td><td class="num">92.94%</td></tr>
              <tr><td class="num">0.50</td><td class="num">980</td><td class="num">51</td><td class="num">1,225</td><td class="num">95.05%</td><td class="num">44.44%</td><td class="num">0.6057</td><td class="num">45.71%</td><td class="num">0.0344</td><td class="num">96.56%</td></tr>
            </tbody>
          </table>
          <div class="note-strip">
            <strong>Giải đáp Q&amp;A về FP/img:</strong> Tại <code>thr = 0.25</code>, <code>0-ball FP/img</code> giảm mạnh còn <strong><code>0.1584</code></strong> (84.5% sạch) trong khi <code>F1</code> chỉ giảm <code>0.0016</code> (<code>0.8184 → 0.8168</code>). Tuy nhiên theo luật <code>[R3]</code> định trước (cực đại F1 trong miền <code>FP ≤ 0.25</code>), <code>0.20</code> được chọn và khóa cứng.
          </div>
        </div>
        """,
        "Bảng tra cứu đầy đủ đường đánh đổi F1 vs 0-ball FP/img trên Validation cho cấu hình chốt.",
        "[R3]", "[Val — 2,726 ảnh]", "sp-val",
        "Backup B3: Quét ngưỡng đầy đủ từ 0.05 đến 0.50 trên Validation. Nếu cần siết báo nhầm, ngưỡng 0.25 hạ FP/img xuống 0.1584 mà F1 chỉ giảm 0.0016.",
    ))

    # B4 — League Shift Audit [Test]
    slides.append(slide_wrap(
        "eval", "BACKUP B4",
        "Backup B4 — Kiểm toán độ ổn định theo 6 Giải đấu (Bảng 5.6)",
        """
        <div class="col-gap">
          <table class="bt-tbl lg">
            <thead>
              <tr>
                <th>Giải đấu trên Tập Test</th><th class="num">Tỷ trọng Train / Test</th>
                <th class="num">Số ảnh Test (N)</th><th class="num">GT Balls</th>
                <th class="num">Ball AP@0.5</th><th class="num">Ball COCO mAP</th>
                <th class="num">Center R (5px)</th><th class="num">Center F1 (5px)</th>
              </tr>
            </thead>
            <tbody>
              <tr><td><strong>Ngoại hạng Anh (EPL)</strong></td><td class="num">23.9% / 17.9%</td><td class="num">483</td><td class="num">366</td><td class="num"><strong>0.7060</strong></td><td class="num">0.3206</td><td class="num">79.78%</td><td class="num">0.8343</td></tr>
              <tr><td><strong>La Liga (Tây Ban Nha)</strong></td><td class="num">20.2% / 28.7%</td><td class="num">773</td><td class="num">634</td><td class="num"><strong>0.6741</strong></td><td class="num">0.3192</td><td class="num">74.45%</td><td class="num">0.7913</td></tr>
              <tr><td><strong>UEFA Champions League</strong></td><td class="num">23.9% / 23.0%</td><td class="num">619</td><td class="num">490</td><td class="num"><strong>0.6661</strong></td><td class="num">0.2968</td><td class="num"><strong>81.63%</strong></td><td class="num"><strong>0.8439</strong></td></tr>
              <tr><td><strong>Serie A (Ý)</strong></td><td class="num">15.7% / 16.7%</td><td class="num">450</td><td class="num">322</td><td class="num"><strong>0.6469</strong></td><td class="num">0.3018</td><td class="num">80.75%</td><td class="num">0.8176</td></tr>
              <tr><td><strong>Bundesliga (Đức)</strong></td><td class="num">5.8% / <strong>11.9%</strong></td><td class="num">321</td><td class="num">257</td><td class="num"><strong>0.6358</strong></td><td class="num">0.3142</td><td class="num">74.32%</td><td class="num">0.7733</td></tr>
              <tr class="tr-muted"><td><em>Ligue 1 (chỉ 1 trận — tách riêng)</em></td><td class="num"><em>10.5% / 1.7%</em></td><td class="num"><em>46</em></td><td class="num"><em>39</em></td><td class="num"><em>0.8946</em></td><td class="num"><em>0.4985</em></td><td class="num"><em>89.74%</em></td><td class="num"><em>0.8974</em></td></tr>
            </tbody>
          </table>
          <div class="note-strip">
            5 giải cỡ mẫu lớn (<code>321–773</code> ảnh) giữ <code>Ball AP@0.5</code> ổn định trong dải hẹp <code>0.636–0.706</code>, bất chấp tỷ trọng Bundesliga tăng gấp đôi và La Liga tăng +8.5 pts trên Test.
          </div>
        </div>
        """,
        "Xác nhận mô hình bền vững trước dịch chuyển tỷ trọng giải đấu; tách riêng Ligue 1 (1 trận) để tránh sai lệch mẫu nhỏ.",
        "[P0]", "[Test — 2,692 ảnh, Frozen Config]", "sp-test",
        "Backup B4: Kiểm toán chi tiết cả 6 giải đấu trên Held-Out Test. Ligue 1 chỉ còn 1 trận nên tách riêng không dùng kết luận.",
    ))

    # B5 — Full 7-Axis Slice Table [Val]
    slides.append(slide_wrap(
        "err", "BACKUP B5",
        "Backup B5 — Bảng đầy đủ 7 trục lát cắt lỗi trên Validation (Bảng 5.7)",
        """
        <div class="col-tight">
          <table class="bt-tbl xs">
            <thead>
              <tr>
                <th>Trục</th><th>Lát cắt</th><th class="num">Ảnh (N)</th><th>Độ tin cậy</th>
                <th class="num">E0 AP50 / R</th><th class="num">E1 AP50 / R</th>
                <th class="num">E2 1280 AP50 / R</th><th class="num th-win">Chốt AP50 / R</th><th class="num">Chốt F1</th>
              </tr>
            </thead>
            <tbody>
              <tr><td rowspan="3"><strong>Chồng lấn</strong></td><td>Cô lập (IoA = 0)</td><td class="num">1,117</td><td>Đủ mẫu</td><td class="num">0.357 / 40.2%</td><td class="num">0.657 / 73.7%</td><td class="num">0.767 / 82.5%</td><td class="num td-win"><strong>0.783 / 85.1%</strong></td><td class="num">0.882</td></tr>
              <tr><td>Chạm nhẹ</td><td class="num">366</td><td>Đủ mẫu</td><td class="num">0.075 / 10.1%</td><td class="num">0.440 / 60.8%</td><td class="num">0.627 / 76.6%</td><td class="num td-win"><strong>0.647 / 81.2%</strong></td><td class="num">0.855</td></tr>
              <tr class="tr-bad"><td><strong>Che nặng (IoA ≥ 0.5)</strong></td><td class="num"><strong>719</strong></td><td>Đủ mẫu</td><td class="num">0.022 / 3.2%</td><td class="num">0.233 / 29.2%</td><td class="num">0.494 / 61.3%</td><td class="num"><strong>0.546 / 64.7%</strong></td><td class="num">0.756</td></tr>
              <tr><td rowspan="4"><strong>Cỡ gốc</strong></td><td>Siêu nhỏ (&lt; 10 px)</td><td class="num">418</td><td>Đủ mẫu</td><td class="num">0.184 / 19.9%</td><td class="num">0.542 / 58.9%</td><td class="num">0.711 / 76.3%</td><td class="num td-win"><strong>0.748 / 78.9%</strong></td><td class="num">0.865</td></tr>
              <tr><td>Nhỏ (10–16 px)</td><td class="num">999</td><td>Đủ mẫu</td><td class="num">0.210 / 21.9%</td><td class="num">0.522 / 58.0%</td><td class="num">0.725 / 76.9%</td><td class="num td-win"><strong>0.754 / 79.6%</strong></td><td class="num">0.868</td></tr>
              <tr><td>Trung bình (16–32 px)</td><td class="num">589</td><td>Đủ mẫu</td><td class="num">0.170 / 25.3%</td><td class="num">0.432 / 56.7%</td><td class="num">0.559 / 74.0%</td><td class="num td-win"><strong>0.587 / 78.4%</strong></td><td class="num">0.842</td></tr>
              <tr><td>Lớn cận (≥ 32 px)</td><td class="num">196</td><td>Đủ mẫu</td><td class="num">0.258 / 29.4%</td><td class="num">0.489 / 48.7%</td><td class="num">0.567 / 60.4%</td><td class="num td-win"><strong>0.579 / 64.0%</strong></td><td class="num">0.648</td></tr>
              <tr><td rowspan="2"><strong>Phân giải</strong></td><td>1280×720 / 1920×1080</td><td class="num">1,876 / 850</td><td>Đủ mẫu</td><td class="num">24.2% / 20.4%</td><td class="num">59.5% / 51.4%</td><td class="num">75.8% / 71.9%</td><td class="num td-win"><strong>79.0% / 75.0%</strong></td><td class="num">0.83 / 0.79</td></tr>
              <tr><td>Live / Replay</td><td class="num">1,699 / 1,027</td><td>Đủ mẫu</td><td class="num">19.2% / 29.3%</td><td class="num">55.2% / 59.9%</td><td class="num">74.5% / 74.6%</td><td class="num td-win"><strong>78.0% / 77.5%</strong></td><td class="num">0.83 / 0.80</td></tr>
              <tr><td><strong>Vị trí / Đám đông</strong></td><td>Rìa khung / 0 người</td><td class="num">46 / 15</td><td><strong>Mẫu nhỏ / N&lt;20</strong></td><td class="num">31.9% / 66.7%</td><td class="num">55.3% / 73.3%</td><td class="num">63.8% / 73.3%</td><td class="num">70.2% / 73.3%</td><td class="num">0.78 / —</td></tr>
            </tbody>
          </table>
          <div class="mini-note">Ngưỡng tin cậy mẫu: <code>N &lt; 20</code> (0 người) không kết luận; <code>20 ≤ N &lt; 100</code> (rìa khung, ±6–7 pts) chỉ tham khảo xu hướng. Mức tăng <code>E1→E2</code> đều ở cả 3 cỡ nhỏ/TB (+17.4 / +18.9 / +17.3 pts).</div>
        </div>
        """,
        "Bảng đối chiếu đầy đủ 7 trục lát cắt với phân bậc độ tin cậy cỡ mẫu trên tập Validation.",
        "[R4]", "[Val — 2,726 ảnh]", "sp-val",
        "Backup B5: Toàn bộ 7 trục lát cắt trên Validation kèm cảnh báo mẫu nhỏ ở rìa khung (N=46) và không kết luận ở 0 người (N=15).",
    ))

    # B6 — Original Paper Benchmark Table I [Test — Paper]
    slides.append(slide_wrap(
        "eval", "BACKUP B6",
        "Backup B6 — Benchmark gốc của Moutselos & Maglogiannis (2023) [1]",
        """
        <div class="col-gap">
          <table class="bt-tbl lg">
            <thead>
              <tr>
                <th>Mô hình (Tập Test SoccerNet_v3_H250 — 2,692 ảnh)</th>
                <th class="num">Tham số</th><th class="num">Person AP11</th><th class="num">Person COCO</th>
                <th class="num">Ball AP11</th><th class="num">Ball COCO</th>
                <th class="num">Ball R (5px)</th><th class="num">Thời gian (ms)*</th>
              </tr>
            </thead>
            <tbody>
              <tr><td>FootAndBall gốc / train lại (200 ep)</td><td class="num">0.20M</td><td class="num">0.325 / 0.391</td><td class="num">0.077 / 0.105</td><td class="num">0.010 / 0.017</td><td class="num">0.0003 / 0.003</td><td class="num">2.2% / 67.8%</td><td class="num">9.5 / 9.4</td></tr>
              <tr><td>YOLOv8n COCO gốc @ 640</td><td class="num">3.01M</td><td class="num">0.7127</td><td class="num">0.5195</td><td class="num">0.1333</td><td class="num">0.0370</td><td class="num">11.8%</td><td class="num">7.2 / 9.0</td></tr>
              <tr><td>YOLOv8n fine-tune @ 640</td><td class="num">3.01M</td><td class="num">0.9052</td><td class="num">0.6824</td><td class="num">0.3093</td><td class="num">0.1207</td><td class="num">41.0%</td><td class="num">7.3 / 9.2</td></tr>
              <tr class="tr-blue"><td><strong>YOLOv8n fine-tune @ 1200 (Ep 56) — Mốc đối chiếu</strong></td><td class="num"><strong>3.01M</strong></td><td class="num"><strong>0.9058</strong></td><td class="num"><strong>0.7025</strong></td><td class="num"><strong>0.5361</strong></td><td class="num"><strong>0.2362</strong></td><td class="num"><strong>70.7%</strong></td><td class="num"><strong>7.4 / 10.2</strong></td></tr>
            </tbody>
          </table>
          <div class="note-strip">
            *Ghi chú cột Thời gian (RTX 3080): với FootAndBall, dấu <code>/</code> là <em>(bản gốc / train lại)</em>; với YOLOv8n là <em>(inference mạng / tổng thời gian khung)</em>. Paper chưa đo <code>0-ball FP/img</code>, chưa khảo sát kiến trúc NMS-free có STAL và chưa thực hiện phân tích lỗi 7 lát cắt.
          </div>
        </div>
        """,
        "Cung cấp toàn bộ số liệu gốc Table I của Moutselos & Maglogiannis (2023) làm cơ sở đối chiếu cho Slide 16.",
        "[Ref]", "[Test — Paper Table I]", "sp-neutral",
        "Backup B6: Toàn bộ số liệu Table I của bài báo gốc Moutselos & Maglogiannis (2023) trên RTX 3080.",
    ))

    # B7 — Transparent Disclosure: Early Exploratory Test Run (Ep 28 Single-Pass)
    slides.append(slide_wrap(
        "eval", "BACKUP B7",
        "Backup B7 — Test lần 1 (Exploratory, trước khi khóa): E2 Ep 28 Single-Pass",
        """
        <div class="col-gap">
          <div class="warn-banner">
            <strong>Công khai minh bạch [Tiêu chí ④]:</strong> Tập Test từng được chấm sớm 1 lần mang tính <em>exploratory</em> tại mốc dừng trung gian <code>E2 Ep 28</code> (đơn lượt <code>1280</code>) trước khi nhóm quyết định resume lên trọn 80 epoch. Kết quả này <strong>không điều khiển việc chọn cấu hình</strong> — bằng chứng là checkpoint chốt cuối là <strong><code>Mốc 50 (Ep 51)</code></strong> chọn thuần trên <code>Val</code> bằng <code>BallRank</code>.
          </div>

          <table class="bt-tbl lg">
            <thead>
              <tr>
                <th>Đối chiếu đơn lượt trên Test (2,692 ảnh)</th>
                <th class="num">Số lượt / Params</th><th class="num">Ball AP11</th><th class="num">Ball COCO</th>
                <th class="num">Center R (5px)</th><th class="num">Person COCO</th><th class="num">0-Ball FP/img</th>
              </tr>
            </thead>
            <tbody>
              <tr><td>YOLOv8n fine-tune @ 1200 (Paper [1])</td><td class="num">1 lượt / 3.01M</td><td class="num">0.5361</td><td class="num">0.2362</td><td class="num">70.70%</td><td class="num">0.7025</td><td class="num">—</td></tr>
              <tr class="tr-blue"><td><strong>E2 Ep 28 (Exploratory · Single-pass @1280)</strong></td><td class="num"><strong>1 lượt / 2.39M</strong></td><td class="num"><strong>0.6301</strong> <small>(+0.094)</small></td><td class="num"><strong>0.2745</strong> <small>(+0.038)</small></td><td class="num"><strong>74.67%</strong> <small>(+4.0 pts)</small></td><td class="num"><strong>0.7123</strong> <small>(+0.010)</small></td><td class="num">0.1849</td></tr>
              <tr class="tr-win"><td><strong>Ours — Frozen Config (Mốc 50 + 3-View WBF)</strong></td><td class="num">3 lượt / 2.39M</td><td class="num"><strong>0.6576</strong></td><td class="num"><strong>0.3091</strong></td><td class="num"><strong>78.27%</strong></td><td class="num"><strong>0.7254</strong></td><td class="num">0.1884</td></tr>
            </tbody>
          </table>

          <div class="note-strip">
            <strong>Ý nghĩa đối chiếu công bằng:</strong> Ngay cả khi xét chế độ <strong>1 lượt suy luận</strong> (<code>2.39M</code> params, ít hơn <code>20.5%</code> tham số, mới học 28 ep), <code>E2</code> vẫn vượt rõ <code>YOLOv8n @1200</code> của bài gốc (lưu ý vẫn khác nguồn pretrain Objects365+COCO và phần cứng).
          </div>
        </div>
        """,
        "Tách riêng mốc chấm sớm Ep 28 khỏi luồng chính để giữ kỷ luật khoa học, đồng thời làm bằng chứng đối chiếu 1 lượt khi phản biện.",
        "[R4]", "[Test — Exploratory, trước khi khóa]", "sp-warn",
        "Backup B7: Công khai minh bạch lần chấm sớm exploratory tại Ep 28 trước khi resume 80 epoch. Kết quả này không ảnh hưởng lựa chọn cuối (Mốc 50 thắng trên Val), và cũng là bằng chứng cho thấy ngay cả ở chế độ 1 lượt ít tham số hơn 20.5%, mô hình vẫn vượt mốc YOLOv8n @1200 của bài gốc.",
    ))

    # Build HTML sections
    slides_html: list[str] = []
    manifest: list[dict[str, str]] = []
    for idx, (cls, inner, notes) in enumerate(slides, start=1):
        safe_notes = html.escape(notes, quote=True)
        slides_html.append(
            f'<section class="slide {cls}" data-idx="{idx}" data-notes="{safe_notes}">\n{inner}\n</section>'
        )
        manifest.append({"index": str(idx), "notes": notes})

    doc_html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Football Player &amp; Ball Detection — Nhóm 8 (v4)</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%; height: 100%; background: #0B1120;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    color: #0F172A; overflow: hidden; -webkit-font-smoothing: antialiased;
  }}
  code {{
    font-family: "Cascadia Code", Consolas, monospace; font-size: 0.90em;
    background: #F1F5F9; color: #0F172A; padding: 1px 5px; border-radius: 4px;
  }}

  .deck {{ width: 100vw; height: 100vh; display: flex; align-items: center; justify-content: center; }}
  .slide {{
    width: 1280px; height: 720px; position: relative; display: none; flex-direction: column;
    overflow: hidden; background: #FFFFFF; box-shadow: 0 24px 64px rgba(0,0,0,0.55);
    transform-origin: center center;
  }}
  .slide.active {{ display: flex; }}

  /* Cover & Q&A */
  .slide-cover, .slide-qa {{ background: #0F172A; color: #F8FAFC; }}
  .cover-bg {{
    position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover;
    opacity: 0.24; filter: saturate(0.85) contrast(1.05);
  }}
  .cover-overlay {{
    position: absolute; inset: 0;
    background: linear-gradient(115deg, rgba(15,23,42,0.95) 0%, rgba(15,23,42,0.82) 55%, rgba(6,78,59,0.65) 100%);
  }}
  .cover-wrap {{
    position: relative; z-index: 2; flex: 1; padding: 42px 58px;
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .cover-top {{ display: flex; align-items: center; gap: 16px; }}
  .cover-logo {{ height: 48px; background: #FFFFFF; padding: 5px 10px; border-radius: 8px; }}
  .cover-uni {{ font-size: 13px; font-weight: 700; letter-spacing: 1px; color: #CBD5E1; }}
  .cover-eyebrow {{
    display: inline-block; font-size: 12px; font-weight: 800; letter-spacing: 1.5px;
    color: #34D399; margin-bottom: 14px;
  }}
  .cover-mid h1 {{ font-size: 46px; font-weight: 800; line-height: 1.15; letter-spacing: -0.5px; color: #FFFFFF; margin-bottom: 16px; }}
  .cover-mid h1 span {{ color: #34D399; }}
  .cover-sub {{ font-size: 18px; color: #CBD5E1; max-width: 920px; line-height: 1.45; }}
  .cover-meta {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px;
    border-top: 1px solid rgba(255,255,255,0.16); padding-top: 20px;
  }}
  .cover-meta small {{ display: block; font-size: 10.5px; font-weight: 700; letter-spacing: 1px; color: #94A3B8; margin-bottom: 4px; }}
  .cover-meta strong {{ font-size: 15.5px; font-weight: 700; color: #FFFFFF; }}

  .qa-wrap {{
    flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center;
    text-align: center; padding: 48px; gap: 18px;
    background: radial-gradient(circle at 50% 35%, #1E293B 0%, #0F172A 72%);
  }}
  .qa-title {{ font-size: 46px; font-weight: 800; color: #FFFFFF; letter-spacing: -0.5px; }}
  .qa-sub {{ font-size: 22px; color: #CBD5E1; }}
  .qa-sub strong {{ color: #34D399; }}
  .qa-pills {{ display: flex; gap: 14px; margin-top: 10px; }}
  .qa-pills span {{
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.16);
    padding: 10px 18px; border-radius: 999px; font-size: 15px; color: #CBD5E1;
  }}
  .qa-pills strong {{ color: #34D399; margin-left: 5px; }}
  .qa-hint {{ margin-top: 22px; font-size: 13px; color: #94A3B8; }}
  .qa-hint code {{ background: rgba(255,255,255,0.12); color: #E2E8F0; }}

  /* Top 7-stage pipeline bar */
  .top-bar {{
    height: 40px; padding: 0 36px; border-bottom: 1px solid #E2E8F0; background: #F8FAFC;
    display: flex; align-items: center; justify-content: space-between; flex-shrink: 0;
  }}
  .pipe-nav {{ display: flex; align-items: center; gap: 6px; }}
  .pb-step {{
    font-size: 11px; font-weight: 600; color: #94A3B8; padding: 3px 9px; border-radius: 999px;
    letter-spacing: 0.2px;
  }}
  .pb-step.done {{ color: #059669; background: #ECFDF5; font-weight: 700; }}
  .pb-step.active {{ color: #FFFFFF; background: #0F172A; font-weight: 700; }}
  .pb-lock {{ font-size: 12px; padding: 0 3px; opacity: 0.45; }}
  .pb-lock.done {{ opacity: 1; }}
  .page-lbl {{ font-size: 11.5px; font-weight: 700; color: #64748B; font-family: "Cascadia Code", Consolas, monospace; }}

  /* Slide Title */
  .s-head {{ padding: 14px 40px 8px 40px; flex-shrink: 0; }}
  .s-head h2 {{ font-size: 25px; font-weight: 800; color: #0F172A; letter-spacing: -0.3px; }}

  /* Main Body Canvas */
  .s-body {{
    flex: 1; min-height: 0; padding: 6px 40px 12px 40px;
    display: flex; flex-direction: column; justify-content: center;
  }}

  /* Bottom Governance Bar */
  .foot-bar {{
    height: 44px; padding: 0 36px; border-top: 1px solid #E2E8F0; background: #F8FAFC;
    display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-shrink: 0;
  }}
  .foot-dec {{ display: flex; align-items: center; gap: 8px; min-width: 0; overflow: hidden; }}
  .dec-arr {{ font-size: 12px; font-weight: 800; color: #059669; white-space: nowrap; }}
  .rule-pill {{
    font-family: "Cascadia Code", Consolas, monospace; font-size: 10.5px; font-weight: 700;
    background: #0F172A; color: #FFFFFF; padding: 2px 7px; border-radius: 5px; white-space: nowrap;
  }}
  .dec-txt {{ font-size: 12.8px; font-weight: 600; color: #1E293B; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

  .split-pill {{
    font-family: "Cascadia Code", Consolas, monospace; font-size: 11px; font-weight: 700;
    padding: 3px 10px; border-radius: 999px; white-space: nowrap; flex-shrink: 0; border: 1px solid transparent;
  }}
  .sp-neutral {{ background: #F1F5F9; color: #475569; border-color: #CBD5E1; }}
  .sp-train {{ background: #EFF6FF; color: #1D4ED8; border-color: #BFDBFE; }}
  .sp-val {{ background: #FFFBEB; color: #B45309; border-color: #FDE68A; }}
  .sp-test {{ background: #ECFDF5; color: #047857; border-color: #A7F3D0; }}
  .sp-warn {{ background: #FEF2F2; color: #B91C1C; border-color: #FECACA; }}

  /* Layout primitives */
  .col-gap {{ display: flex; flex-direction: column; gap: 16px; height: 100%; justify-content: center; }}
  .col-tight {{ display: flex; flex-direction: column; gap: 10px; height: 100%; min-height: 0; }}
  .stack-gap {{ display: flex; flex-direction: column; gap: 14px; justify-content: center; }}
  .stack-tight {{ display: flex; flex-direction: column; gap: 10px; justify-content: center; min-height: 0; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}
  .grid-2-42 {{ display: grid; grid-template-columns: 42% 1fr; gap: 18px; align-items: stretch; }}
  .grid-2-48 {{ display: grid; grid-template-columns: 48% 1fr; gap: 20px; align-items: stretch; height: 100%; min-height: 0; }}
  .grid-2-50 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; align-items: stretch; }}
  .grid-2-52 {{ display: grid; grid-template-columns: 52% 1fr; gap: 18px; align-items: stretch; }}
  .grid-2-54 {{ display: grid; grid-template-columns: 54% 1fr; gap: 18px; align-items: stretch; height: 100%; min-height: 0; }}
  .grid-2-60 {{ display: grid; grid-template-columns: 62% 1fr; gap: 18px; align-items: center; }}

  /* Minimalist Cards */
  .m-card {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 3.5px solid #94A3B8;
    border-radius: 10px; padding: 14px 16px;
  }}
  .b-red {{ border-left-color: #DC2626; }} .b-amber {{ border-left-color: #D97706; }}
  .b-blue {{ border-left-color: #2563EB; }} .b-green {{ border-left-color: #059669; background: #F0FDF4; border-color: #BBF7D0; border-left-width: 3.5px; }}
  .b-slate {{ border-left-color: #475569; background: #F8FAFC; }}
  .b-navy {{ border-left-color: #0F172A; background: #F8FAFC; }}
  .m-kicker {{ font-size: 10.5px; font-weight: 800; letter-spacing: 0.9px; color: #64748B; margin-bottom: 5px; }}
  .c-red {{ color: #DC2626 !important; }} .c-amber {{ color: #B45309 !important; }}
  .c-blue {{ color: #1D4ED8 !important; }} .c-green {{ color: #047857 !important; }}
  .m-title {{ font-size: 17px; font-weight: 800; color: #0F172A; margin-bottom: 5px; line-height: 1.25; }}
  .m-sub {{ font-size: 13.5px; color: #334155; line-height: 1.48; }}

  /* Overview Slide 02 */
  .ov-wrap {{ display: flex; flex-direction: column; gap: 26px; justify-content: center; height: 100%; }}
  .ov-flow {{ display: flex; align-items: center; justify-content: space-between; gap: 6px; }}
  .ov-node {{
    flex: 1; background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 10px;
    padding: 16px 8px; text-align: center;
  }}
  .ov-hi-blue {{ background: #EFF6FF; border-color: #93C5FD; }}
  .ov-hi-amber {{ background: #FFFBEB; border-color: #FCD34D; }}
  .ov-hi-green {{ background: #ECFDF5; border-color: #6EE7B7; }}
  .ov-idx {{ font-size: 11px; font-weight: 800; color: #64748B; font-family: "Cascadia Code", Consolas, monospace; margin-bottom: 4px; }}
  .ov-name {{ font-size: 14.5px; font-weight: 800; color: #0F172A; margin-bottom: 4px; }}
  .ov-q {{ font-size: 11.5px; color: #475569; margin-bottom: 8px; line-height: 1.3; }}
  .ov-t {{ display: inline-block; font-size: 11px; font-weight: 700; color: #0F172A; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 999px; padding: 1px 8px; font-family: "Cascadia Code", Consolas, monospace; }}
  .ov-arr {{ font-size: 16px; font-weight: 700; color: #94A3B8; }}
  .ov-gate {{
    background: #0F172A; color: #34D399; border-radius: 10px; padding: 12px 10px;
    text-align: center; font-size: 16px; font-weight: 800; line-height: 1.25; flex-shrink: 0;
  }}
  .ov-gate span {{ font-size: 9.5px; letter-spacing: 0.6px; color: #FFFFFF; display: block; margin-top: 3px; }}
  .ov-pillars {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}
  .ov-p {{ border-top: 2px solid #0F172A; padding-top: 12px; }}
  .ov-pt {{ font-size: 14.5px; font-weight: 800; color: #0F172A; margin-bottom: 5px; }}
  .ov-p p {{ font-size: 13.2px; color: #475569; line-height: 1.45; }}

  /* Business & Scope */
  .wf-strip {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; }}
  .wf-box {{
    flex: 1; text-align: center; padding: 14px 12px; border-radius: 10px;
    background: #F8FAFC; border: 1px solid #CBD5E1; font-size: 15px; font-weight: 700; color: #334155;
  }}
  .wf-bad {{ background: #FEF2F2; border: 1.5px solid #DC2626; color: #B91C1C; }}
  .wf-a {{ font-size: 18px; font-weight: 800; color: #94A3B8; }}
  .hero-line {{
    background: #0F172A; color: #E2E8F0; border-radius: 10px; padding: 15px 22px;
    text-align: center; font-size: 17.5px;
  }}
  .hero-line strong {{ color: #34D399; }}
  .hero-emerald {{ background: #064E3B; color: #ECFDF5; }}
  .hero-emerald strong {{ color: #6EE7B7; }}

  .task-row {{ display: flex; align-items: center; gap: 8px; }}
  .t-box {{
    flex: 1; border-radius: 10px; padding: 11px 12px; border: 1px solid #E2E8F0; background: #F8FAFC;
    display: flex; flex-direction: column; gap: 2px;
  }}
  .t-box small {{ font-size: 9.5px; font-weight: 800; letter-spacing: 0.7px; color: #64748B; }}
  .t-box strong {{ font-size: 15px; color: #0F172A; }}
  .t-box span {{ font-size: 12px; color: #475569; }}
  .t-req {{ background: #ECFDF5; border: 2px solid #059669; }}
  .t-req small {{ color: #047857; }}
  .t-proto {{ background: #EFF6FF; border: 1.5px solid #93C5FD; }}
  .t-proto small {{ color: #1D4ED8; }}
  .t-fut {{ opacity: 0.72; }}

  .crit-panel {{
    background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 10px; padding: 15px 18px;
    display: flex; flex-direction: column; gap: 10px; justify-content: center;
  }}
  .crit-row {{ display: flex; align-items: flex-start; gap: 10px; font-size: 13.5px; line-height: 1.4; color: #1E293B; }}
  .crit-row b {{ color: #059669; font-size: 15px; line-height: 1.25; }}
  .ok-dot {{
    width: 20px; height: 20px; border-radius: 999px; background: #059669; color: #FFFFFF;
    font-size: 12px; font-weight: 900; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
  }}

  /* Data Audit Slide 05 */
  .kpi-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }}
  .kpi-box {{
    border: 1px solid #E2E8F0; border-top: 3.5px solid #94A3B8; border-radius: 10px;
    padding: 18px 14px; text-align: center; background: #FFFFFF;
  }}
  .k-green {{ border-top-color: #059669; }} .k-green .kv {{ color: #059669; }}
  .k-amber {{ border-top-color: #D97706; }} .k-amber .kv {{ color: #B45309; }}
  .k-blue {{ border-top-color: #2563EB; }} .k-blue .kv {{ color: #1D4ED8; }}
  .kv {{ font-size: 36px; font-weight: 900; line-height: 1.05; margin-bottom: 6px; }}
  .kl {{ font-size: 14px; font-weight: 800; color: #0F172A; margin-bottom: 3px; }}
  .ks {{ font-size: 12px; color: #64748B; }}

  .split-vis {{ display: flex; flex-direction: column; gap: 8px; }}
  .sv-lbl {{ font-size: 11px; font-weight: 800; letter-spacing: 0.8px; color: #64748B; }}
  .sv-bar {{ display: flex; height: 42px; border-radius: 8px; overflow: hidden; font-size: 13px; color: #FFFFFF; }}
  .sv-tr {{ background: #1D4ED8; display: flex; align-items: center; justify-content: center; gap: 6px; }}
  .sv-va {{ background: #D97706; display: flex; align-items: center; justify-content: center; gap: 4px; border-left: 2px solid #FFFFFF; }}
  .sv-te {{ background: #059669; display: flex; align-items: center; justify-content: center; gap: 4px; border-left: 2px solid #FFFFFF; }}
  .note-strip {{
    background: #F8FAFC; border: 1px solid #E2E8F0; border-left: 3.5px solid #0F172A;
    border-radius: 8px; padding: 10px 14px; font-size: 13px; color: #334155; line-height: 1.45;
  }}
  .fair-note {{
    background: #FFFBEB; border: 1px solid #FDE68A; border-left: 3.5px solid #D97706;
    border-radius: 8px; padding: 8px 13px; font-size: 12px; color: #334155; line-height: 1.4;
  }}
  .warn-banner {{
    background: #FEF2F2; border: 1px solid #FECACA; border-left: 4px solid #DC2626;
    border-radius: 8px; padding: 12px 16px; font-size: 13.5px; color: #7F1D1D; line-height: 1.45;
  }}

  /* Chips & Figures */
  .chip-row {{ display: flex; flex-wrap: wrap; gap: 10px; justify-content: center; flex-shrink: 0; }}
  .chip {{
    background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 999px;
    padding: 5px 14px; font-size: 13px; color: #1E293B;
  }}
  .c-chip-red {{ background: #FEF2F2; border-color: #FCA5A5; color: #991B1B; }}
  .c-chip-green {{ background: #ECFDF5; border-color: #6EE7B7; color: #065F46; }}
  .c-chip-blue {{ background: #EFF6FF; border-color: #93C5FD; color: #1E40AF; }}
  .c-chip-amber {{ background: #FFFBEB; border-color: #FCD34D; color: #92400E; }}

  .fig-frame {{
    flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center;
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 8px; overflow: hidden;
  }}
  .fig-frame img {{ max-width: 100%; max-height: 100%; width: auto; height: auto; object-fit: contain; display: block; }}
  .mini-fig {{
    flex: 1; min-height: 0; border: 1px solid #E2E8F0; border-radius: 8px; padding: 4px;
    display: flex; align-items: center; justify-content: center; background: #FFFFFF; overflow: hidden;
  }}
  .mini-fig img {{ max-width: 100%; max-height: 100%; object-fit: contain; display: block; }}

  /* Architecture & Tracking Flow */
  .arch-flow {{ display: flex; align-items: stretch; gap: 12px; }}
  .arch-box {{
    flex: 1; border: 1px solid #E2E8F0; border-top: 4px solid #64748B; border-radius: 10px;
    padding: 18px 18px; background: #FFFFFF;
  }}
  .ab-blue {{ border-top-color: #2563EB; }} .ab-amber {{ border-top-color: #D97706; }} .ab-green {{ border-top-color: #059669; background: #F0FDF4; }}
  .arch-t {{ font-size: 18px; font-weight: 800; color: #0F172A; margin-bottom: 6px; }}
  .arch-box p {{ font-size: 13.5px; color: #334155; line-height: 1.45; }}

  /* Rules Card Slide 09 */
  .rules-card {{
    background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 10px; padding: 14px 16px;
    display: flex; flex-direction: column; gap: 11px; justify-content: center;
  }}
  .rule-item {{ display: flex; align-items: flex-start; gap: 10px; font-size: 12.8px; line-height: 1.42; color: #1E293B; }}
  .r-badge {{
    font-family: "Cascadia Code", Consolas, monospace; font-size: 11px; font-weight: 800;
    background: #475569; color: #FFFFFF; padding: 2px 7px; border-radius: 5px; flex-shrink: 0; margin-top: 1px;
  }}
  .r-green {{ background: #059669; }} .r-navy {{ background: #0F172A; }}
  .formula {{ display: inline-block; margin: 3px 0; font-size: 11.2px; background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; padding: 3px 7px; }}
  .r-sub {{ font-size: 11.8px; color: #475569; }}

  /* Panels Slide 10 & 21 */
  .panel-box {{ border: 1px solid #E2E8F0; border-radius: 10px; padding: 16px 18px; display: flex; flex-direction: column; gap: 12px; }}
  .pb-green {{ border-top: 3.5px solid #059669; background: #FFFFFF; }}
  .pb-blue {{ border-top: 3.5px solid #2563EB; background: #FFFFFF; }}
  .pb-muted {{ border-top: 3.5px solid #DC2626; background: #FAFAFA; }}
  .skip-list {{ display: flex; flex-direction: column; gap: 12px; }}
  .skip-it strong {{ display: block; font-size: 14.5px; color: #0F172A; margin-bottom: 3px; }}
  .skip-it p {{ font-size: 13px; color: #475569; line-height: 1.42; }}
  .clean-ul {{ padding-left: 18px; display: flex; flex-direction: column; gap: 12px; font-size: 14px; color: #1E293B; line-height: 1.48; }}

  /* Booktabs Minimalist Tables */
  .bt-tbl {{ width: 100%; border-collapse: collapse; font-size: 13.5px; background: #FFFFFF; }}
  .bt-tbl th {{
    border-top: 2px solid #0F172A; border-bottom: 1.5px solid #0F172A;
    padding: 8px 10px; text-align: left; font-weight: 800; color: #0F172A; background: #F8FAFC;
  }}
  .bt-tbl td {{ border-bottom: 1px solid #E2E8F0; padding: 8px 10px; color: #1E293B; }}
  .bt-tbl tbody tr:last-child td {{ border-bottom: 2px solid #0F172A; }}
  .bt-tbl th.num, .bt-tbl td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .bt-tbl.lg {{ font-size: 14.5px; }} .bt-tbl.lg th, .bt-tbl.lg td {{ padding: 10px 12px; }}
  .bt-tbl.compact {{ font-size: 12.2px; }} .bt-tbl.compact th, .bt-tbl.compact td {{ padding: 6.5px 8px; }}
  .bt-tbl.xs {{ font-size: 11.4px; }} .bt-tbl.xs th, .bt-tbl.xs td {{ padding: 5.5px 7px; }}
  .tr-win td {{ background: #ECFDF5; color: #065F46; }}
  .tr-hi td {{ background: #F0FDF4; }}
  .tr-blue td {{ background: #EFF6FF; }}
  .tr-bad td {{ background: #FEF2F2; color: #991B1B; }}
  .tr-muted td {{ color: #64748B; background: #F8FAFC; }}
  .th-win {{ background: #ECFDF5 !important; color: #047857 !important; }}
  .td-win {{ background: #ECFDF5; color: #065F46; }}
  .d-pos {{ color: #059669; font-weight: 700; font-size: 0.88em; }}
  .mini-note {{ font-size: 11.8px; color: #64748B; margin-top: 6px; line-height: 1.4; }}

  /* Freeze Banner Slide 15 */
  .freeze-banner {{
    background: #0F172A; color: #FFFFFF; border-radius: 10px; padding: 14px 20px;
    display: flex; align-items: center; gap: 16px; border-left: 6px solid #10B981;
  }}
  .fz-ico {{ font-size: 28px; }}
  .fz-kicker {{ font-size: 10.5px; font-weight: 800; letter-spacing: 1px; color: #34D399; margin-bottom: 3px; }}
  .fz-val {{ font-size: 16.5px; font-weight: 800; font-family: "Cascadia Code", Consolas, monospace; }}

  /* Error Root Cause List Slide 19 */
  .rc-list {{ display: flex; flex-direction: column; gap: 7px; font-size: 13px; color: #1E293B; line-height: 1.4; }}

  /* Backup B1 Demo Grid */
  .demo-grid {{ flex: 1; min-height: 0; display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: 1fr 1fr; gap: 12px; }}
  .d-card {{ border: 1px solid #CBD5E1; border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; min-height: 0; background: #1E1E1E; }}
  .d-img {{ flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center; }}
  .d-img img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
  .d-cap {{ background: #F8FAFC; padding: 6px 10px; font-size: 12px; color: #1E293B; border-top: 1px solid #E2E8F0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .db {{ display: inline-block; background: #0F172A; color: #FFF; font-size: 10.5px; font-weight: 800; padding: 1px 6px; border-radius: 4px; margin-right: 4px; }}
  .db-g {{ background: #059669; }}

  /* Interactive HUD (hidden when printing PDF) */
  .hud {{ position: fixed; bottom: 12px; right: 16px; z-index: 100; display: flex; gap: 6px; opacity: 0.88; }}
  .hud button {{
    background: rgba(15,23,42,0.92); color: #F8FAFC; border: 1px solid rgba(255,255,255,0.2);
    padding: 5px 11px; border-radius: 7px; font-size: 11.5px; font-weight: 700; cursor: pointer;
  }}
  .hud button:hover {{ background: #059669; }}
  .notes-box {{
    position: fixed; bottom: 52px; left: 50%; transform: translateX(-50%);
    width: min(1100px, 92vw); max-height: 26vh; overflow-y: auto;
    background: rgba(15,23,42,0.96); color: #F8FAFC; border: 1px solid #34D399;
    border-radius: 10px; padding: 12px 16px; font-size: 13.5px; line-height: 1.55;
    display: none; z-index: 99; box-shadow: 0 12px 36px rgba(0,0,0,0.45);
  }}
  .notes-box.open {{ display: block; }}

  @page {{ size: 1280px 720px; margin: 0; }}
  @media print {{
    html, body {{ width: 1280px; height: auto; background: #FFFFFF; overflow: visible; }}
    .deck {{ display: block; width: 1280px; height: auto; }}
    .slide {{
      display: flex !important; width: 1280px !important; height: 720px !important;
      transform: none !important; box-shadow: none !important;
      page-break-after: always; break-after: page;
    }}
    .slide:last-child {{ page-break-after: auto; break-after: auto; }}
    .hud, .notes-box {{ display: none !important; }}
  }}
</style>
</head>
<body>
<div class="deck" id="deck">
{chr(10).join(slides_html)}
</div>
<div class="notes-box" id="notes"></div>
<div class="hud">
  <button onclick="go(-1)">← Trước</button>
  <button onclick="toggleNotes()">Lời thoại (N)</button>
  <button onclick="jumpBackup()">Backup (B)</button>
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
  function jumpBackup() {{ cur = 22; render(); }}
  function toggleNotes() {{ notesEl.classList.toggle('open'); }}
  window.addEventListener('resize', fit);
  window.addEventListener('keydown', e => {{
    if (['ArrowRight', 'PageDown', ' '].includes(e.key)) {{ e.preventDefault(); go(1); }}
    else if (['ArrowLeft', 'PageUp'].includes(e.key)) {{ e.preventDefault(); go(-1); }}
    else if (e.key.toLowerCase() === 'n') {{ toggleNotes(); }}
    else if (e.key.toLowerCase() === 'b') {{ jumpBackup(); }}
    else if (e.key === 'Home') {{ cur = 0; render(); }}
    else if (e.key === 'End') {{ cur = slides.length - 1; render(); }}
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
    return doc_html, manifest


def export_pdf(html_path: Path, pdf_path: Path) -> bool:
    browsers = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        shutil.which("msedge"),
        shutil.which("chrome"),
    ]
    browser = next((Path(b) for b in browsers if b and Path(b).exists()), None)
    if browser is None:
        return False
    tmp_pdf = pdf_path.with_suffix(".tmp.pdf")
    if tmp_pdf.exists():
        tmp_pdf.unlink()
    with tempfile.TemporaryDirectory(prefix="slides_v4_pdf_") as tmp_profile:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={tmp_profile}",
            f"--print-to-pdf={tmp_pdf.resolve()}",
            html_path.resolve().as_uri(),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=45)
        except subprocess.TimeoutExpired:
            print("[WARN] Headless PDF timed out.")
            return False
        if not tmp_pdf.exists() or tmp_pdf.stat().st_size == 0:
            print("[WARN] Headless PDF failed:", res.stderr[:400])
            return False
        tmp_pdf.replace(pdf_path)
    return True


def main() -> int:
    import sys
    skip_pdf = "--no-pdf" in sys.argv[1:]
    V4_DIR.mkdir(parents=True, exist_ok=True)
    html_path = V4_DIR / "SLIDES.html"
    pdf_path = V4_DIR / "SLIDES.pdf"
    doc_html, manifest = build_deck()
    html_path.write_text(doc_html, encoding="utf-8")
    print(f"[OK] Built HTML deck ({len(manifest)} slides): {html_path} ({html_path.stat().st_size / 1e6:.2f} MB)")
    if skip_pdf:
        return 0
    if export_pdf(html_path, pdf_path):
        print(f"[OK] Exported 16:9 PDF: {pdf_path} ({pdf_path.stat().st_size / 1e6:.2f} MB)")
    else:
        print("[INFO] PDF export skipped in sandbox — will retry if needed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
