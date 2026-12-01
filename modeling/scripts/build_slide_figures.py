"""Generate intuitive, conceptual, presentation-ready figures for SLIDES.html / SLIDES.pdf.

Outputs (separate from FINAL_WORD.md figures so the written report stays intact):
  1. modeling/docs/figures/slide_yolo26_intuitive.png
  2. modeling/docs/figures/slide_pipeline_intuitive.png
  3. modeling/docs/figures/slide_monitoring_dashboard.png  (plotted 100% from real E2 logs)
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "modeling" / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    fc: str,
    ec: str,
    title_color: str = "#0F172A",
    lw: float = 2.0,
    title_fs: float = 11.5,
    body_fs: float = 9.5,
):
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    cy = y + h * 0.72 if lines else y + h * 0.50
    ax.text(
        x + w / 2,
        cy,
        title,
        ha="center",
        va="center",
        fontsize=title_fs,
        fontweight="bold",
        color=title_color,
    )
    if lines:
        body = "\n".join(lines)
        ax.text(
            x + w / 2,
            y + h * 0.34,
            body,
            ha="center",
            va="center",
            fontsize=body_fs,
            color="#334155",
            linespacing=1.35,
        )


def draw_arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = "#475569"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=color, lw=2.0),
    )


def make_yolo26_intuitive() -> Path:
    """Slide 06: Conceptual, jargon-free YOLO26n architecture + resolution intuition."""
    fig, ax = plt.subplots(figsize=(13.0, 5.2), dpi=260)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A header
    ax.text(
        0.31,
        0.95,
        "Kiến trúc 3 phần của YOLO26n (Phát hiện 1 giai đoạn, gọn nhẹ)",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )

    # 3 main conceptual blocks stacked left-to-right inside left 62%
    draw_box(
        ax,
        0.015,
        0.34,
        0.178,
        0.50,
        "1. Backbone\n(Trích xuất đặc trưng)",
        [
            "Pretrained trọng số",
            "bộ dữ liệu COCO",
            "→ Sẵn nền tảng học tốt",
            "dáng người & quả bóng",
        ],
        fc="#EFF6FF",
        ec="#2563EB",
        title_color="#1D4ED8",
        title_fs=10.2,
        body_fs=8.8,
    )
    draw_box(
        ax,
        0.228,
        0.34,
        0.178,
        0.50,
        "2. Neck\n(Trộn đa tỉ lệ)",
        [
            "Kết hợp ảnh chi tiết",
            "và ngữ cảnh toàn sân",
            "→ Giữ nét quả bóng nhỏ",
            "lẫn cầu thủ cỡ lớn",
        ],
        fc="#FFFBEB",
        ec="#D97706",
        title_color="#B45309",
        title_fs=10.2,
        body_fs=8.8,
    )
    draw_box(
        ax,
        0.441,
        0.34,
        0.178,
        0.50,
        "3. Head NMS-Free\n(Dự đoán trực tiếp)",
        [
            "Dự đoán khung 1-1",
            "không cần lọc NMS",
            "→ Hạn chế xóa nhầm",
            "bóng dính chân cầu thủ",
        ],
        fc="#ECFDF5",
        ec="#059669",
        title_color="#047857",
        title_fs=10.2,
        body_fs=8.8,
    )
    draw_arrow(ax, 0.202, 0.59, 0.220, 0.59)
    draw_arrow(ax, 0.415, 0.59, 0.433, 0.59)

    # Bottom supporting mechanisms box (left)
    draw_box(
        ax,
        0.015,
        0.06,
        0.604,
        0.20,
        "Điểm cộng hỗ trợ bóng nhỏ khi tinh chỉnh (Fine-tuning)",
        [
            "• STAL: Tự động ưu tiên gán nhãn mẫu dương cho vật thể rất nhỏ (như quả bóng xa)",
            "• MuSGD + Gom batch: Giữ quá trình học ổn định dù chạy trên GPU dung lượng 8 GB",
        ],
        fc="#F8FAFC",
        ec="#94A3B8",
        title_color="#0F172A",
        lw=1.5,
        title_fs=10.2,
        body_fs=9.0,
    )

    # Vertical divider
    ax.plot([0.648, 0.648], [0.06, 0.94], color="#CBD5E1", lw=1.4, ls="--")

    # Panel B header
    ax.text(
        0.825,
        0.95,
        "Trực giác: Vì sao cần ảnh lớn (1280)?",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )

    # Aspect ratio factor for perfect circles on (13.0 x 5.2) canvas: width/height = 2.5
    aspect = 13.0 / 5.2

    # Low-res box (640)
    box_lo = patches.FancyBboxPatch(
        (0.675, 0.50),
        0.305,
        0.34,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor="#FEF2F2",
        edgecolor="#DC2626",
        linewidth=1.9,
    )
    ax.add_patch(box_lo)
    ax.text(0.828, 0.78, "Ảnh thu nhỏ (640) — Mất nét", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#B91C1C")
    gx, gy, gs = 0.695, 0.54, 0.024
    for r in range(3):
        for c in range(3):
            ax.add_patch(patches.Rectangle((gx + c * gs, gy + r * gs * aspect), gs, gs * aspect, fill=False, ec="#94A3B8", lw=0.8))
    ax.add_patch(patches.Ellipse((gx + 1.5 * gs, gy + 1.5 * gs * aspect), 0.012, 0.012 * aspect, fc="#DC2626", ec="#7F1D1D", lw=1.0))
    ax.text(
        0.875,
        0.625,
        "Bóng co nhỏ hơn\n1 ô lưới đặc trưng\n→ Dễ hòa vào cỏ/tất",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#7F1D1D",
        linespacing=1.35,
    )

    # High-res box (1280)
    box_hi = patches.FancyBboxPatch(
        (0.675, 0.06),
        0.305,
        0.36,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor="#F0FDF4",
        edgecolor="#059669",
        linewidth=1.9,
    )
    ax.add_patch(box_hi)
    ax.text(0.828, 0.36, "Ảnh sắc nét (1280) — Rõ khối", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#047857")
    gx2, gy2 = 0.695, 0.105
    for r in range(3):
        for c in range(3):
            ax.add_patch(patches.Rectangle((gx2 + c * gs, gy2 + r * gs * aspect), gs, gs * aspect, fill=False, ec="#94A3B8", lw=0.8))
    ax.add_patch(patches.Ellipse((gx2 + 1.5 * gs, gy2 + 1.5 * gs * aspect), 0.032, 0.032 * aspect, fc="#10B981", ec="#065F46", lw=1.2))
    ax.text(
        0.875,
        0.20,
        "Bóng phủ nhiều ô lưới\nGiữ rõ hình tròn\n→ Tách sạch khỏi chân",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#065F46",
        linespacing=1.35,
    )

    out = FIG_DIR / "slide_yolo26_intuitive.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def make_pipeline_intuitive() -> Path:
    """Slide 07: Clean, conceptual pipeline + 3 engineering safeguards (no jargon dump)."""
    fig, ax = plt.subplots(figsize=(13.0, 5.2), dpi=260)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(
        0.5,
        0.94,
        "Luồng xử lý Khép kín & 3 Cơ chế Bảo vệ Hệ thống (Local GPU 8 GB ↔ Colab)",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )

    # Top row: 5 clean steps
    steps = [
        ("1. Khung hình\nTrận đấu", ["Ảnh truyền hình", "HD / Full HD"], "#F8FAFC", "#64748B", "#0F172A"),
        ("2. Tiền xử lý\nGiữ đúng tỉ lệ", ["Thu phóng không méo", "Chuẩn hóa đầu vào"], "#EFF6FF", "#2563EB", "#1D4ED8"),
        ("3. Mô hình\nYOLO26n", ["Backbone COCO", "Head NMS-Free"], "#ECFDF5", "#059669", "#047857"),
        ("4. Hậu xử lý\nTách riêng lớp", ["Ngưỡng riêng cho bóng", "Không xóa chéo lớp"], "#FFFBEB", "#D97706", "#B45309"),
        ("5. Đầu ra\nChuẩn hóa", ["Tọa độ Bóng & Người", "Sẵn sàng gắn Tracking"], "#F5F3FF", "#7C3AED", "#6D28D9"),
    ]
    xs = [0.015, 0.214, 0.413, 0.612, 0.811]
    bw = 0.168
    for i, (t, ls, fc, ec, tc) in enumerate(steps):
        draw_box(ax, xs[i], 0.54, bw, 0.30, t, ls, fc=fc, ec=ec, title_color=tc, title_fs=10.2, body_fs=8.8)
        if i < len(steps) - 1:
            draw_arrow(ax, xs[i] + bw + 0.010, 0.69, xs[i + 1] - 0.010, 0.69)

    ax.text(
        0.5,
        0.46,
        "3 Giải pháp Kỹ thuật Nhóm tự xây dựng xung quanh Pipeline",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color="#334155",
    )

    # Bottom row: 3 conceptual engineering pillars
    draw_box(
        ax,
        0.015,
        0.06,
        0.305,
        0.34,
        "1. Huấn luyện An toàn trên Windows",
        [
            "• Tự điều phối tiến trình nạp dữ liệu",
            "• Chặn lỗi sập bộ nhớ Windows khi train lâu",
            "• Chạy ổn định nhiều giờ, hỗ trợ --resume",
        ],
        fc="#F8FAFC",
        ec="#0F172A",
        title_color="#0F172A",
        title_fs=10.4,
        body_fs=9.1,
    )
    draw_box(
        ax,
        0.348,
        0.06,
        0.305,
        0.34,
        "2. Chọn Checkpoint Ưu tiên Quả bóng",
        [
            "• Mặc định lớp người dễ lấn át mô hình tốt nhất",
            "• Tự lưu riêng trọng số tối ưu cho quả bóng",
            "• Kèm chốt chặn giữ độ chính xác cầu thủ",
        ],
        fc="#FDF2F8",
        ec="#BE185D",
        title_color="#9D174D",
        title_fs=10.4,
        body_fs=9.1,
    )
    draw_box(
        ax,
        0.680,
        0.06,
        0.305,
        0.34,
        "3. Khóa Chặt Chống Rò rỉ Dữ liệu",
        [
            "• Chỉ chọn ngưỡng dự đoán trên Validation",
            "• Tập Test bị khóa, chỉ chấm 1 lần duy nhất",
            "• Kiểm thử tự động toàn bộ module trước khi chạy",
        ],
        fc="#F0FDF4",
        ec="#059669",
        title_color="#047857",
        title_fs=10.4,
        body_fs=9.1,
    )

    out = FIG_DIR / "slide_pipeline_intuitive.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def make_monitoring_dashboard() -> Path:
    """Slide 09: 4-panel REAL Training Monitoring Dashboard from E2 logs."""
    res_path = REPO_ROOT / "modeling" / "experiments" / "runs" / "e2_yolo26n_1280" / "results.csv"
    ball_path = REPO_ROOT / "modeling" / "experiments" / "runs" / "e2_yolo26n_1280" / "monitor" / "ball_metrics.csv"

    with res_path.open("r", encoding="utf-8") as fh:
        res_rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(fh)]
    with ball_path.open("r", encoding="utf-8") as fh:
        ball_rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(fh)]

    ep = np.array([int(r["epoch"]) for r in res_rows])
    tr_box = np.array([float(r["train/box_loss"]) for r in res_rows])
    va_box = np.array([float(r["val/box_loss"]) for r in res_rows])
    tr_cls = np.array([float(r["train/cls_loss"]) for r in res_rows])
    va_cls = np.array([float(r["val/cls_loss"]) for r in res_rows])

    b_ep = np.array([int(r["epoch"]) for r in ball_rows])
    b_ap50 = np.array([float(r["ball_ap50"]) for r in ball_rows])
    p_ap50 = np.array([float(r["person_ap50"]) for r in ball_rows])
    vram_alloc = np.array([float(r["peak_vram_alloc_gb"]) for r in ball_rows])
    vram_res = np.array([float(r["peak_vram_reserved_gb"]) for r in ball_rows])
    saved_ball = np.array([r["saved_best_ball"] == "True" for r in ball_rows])
    ep_min = np.array([float(r["epoch_time_sec"]) / 60.0 for r in ball_rows])

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "Bảng Giám sát Huấn luyện Thực tế — Vòng E2 (YOLO26n @ 1280, log trực tiếp từ monitor/)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )

    # (a) Train vs Val Loss (Overfitting Check)
    ax = axes[0, 0]
    ax.plot(ep, tr_box, color="#2563EB", lw=2.0, label="Train Box Loss")
    ax.plot(ep, va_box, color="#2563EB", lw=2.0, ls="--", label="Val Box Loss")
    ax.plot(ep, tr_cls, color="#059669", lw=2.0, label="Train Class Loss")
    ax.plot(ep, va_cls, color="#059669", lw=2.0, ls="--", label="Val Class Loss")
    ax.set_title("(a) Theo dõi Hội tụ & Chống Overfit", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Epoch", fontsize=9)
    ax.set_ylabel("Loss", fontsize=9)
    ax.set_ylim(0.32, 1.32)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, ncol=2, loc="upper right", framealpha=0.95)
    ax.annotate(
        "Train & Val cùng giảm đều\n→ Học thật, không overfit",
        xy=(22, va_box[21]),
        xytext=(6.0, 0.72),
        fontsize=8.3,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#10B981"),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
    )

    # (b) Ball-Priority Checkpoint Monitoring
    ax = axes[0, 1]
    ax.plot(b_ep, b_ap50, color="#DC2626", lw=2.2, label="Ball AP@0.5 (Val)")
    ax.scatter(b_ep[saved_ball], b_ap50[saved_ball], color="#059669", s=38, zorder=5, label="Lưu best_ball.pt")
    ax.axvspan(24, 27, color="#FEF3C7", alpha=0.65, label="Vùng best.pt bị person kéo lệch")
    ax.set_title("(b) Giám sát Checkpoint Ưu tiên Quả bóng", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Epoch", fontsize=9)
    ax.set_ylabel("Ball AP@0.5", fontsize=9)
    ax.set_ylim(0.45, 0.675)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower right", framealpha=0.92)
    ax.annotate(
        "Ep 24–27: best_ball.pt giữ đỉnh\nEp 28: Lập đỉnh mới (0.640)",
        xy=(28, b_ap50[-1]),
        xytext=(7.5, 0.625),
        fontsize=8.2,
        fontweight="bold",
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#D97706"),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.2),
    )

    # (c) GPU VRAM Safety Monitoring
    ax = axes[1, 0]
    ax.fill_between(b_ep, 0, vram_res, color="#DBEAFE", alpha=0.7)
    ax.plot(b_ep, vram_res, color="#1D4ED8", lw=2.2, label="Peak VRAM Reserved (~6.0 GB)")
    ax.plot(b_ep, vram_alloc, color="#0284C7", lw=1.8, ls="--", label="Peak VRAM Allocated (~5.1 GB)")
    ax.axhline(6.8, color="#D97706", lw=1.6, ls=":", label="Ngưỡng cảnh báo tràn bộ nhớ (6.8 GB)")
    ax.axhline(8.0, color="#DC2626", lw=1.6, ls="--", label="Giới hạn GPU RTX 4060 (8.0 GB)")
    ax.set_title("(c) Giám sát Bộ nhớ GPU (0 OOM · 0 Crash)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Epoch", fontsize=9)
    ax.set_ylabel("VRAM (GB)", fontsize=9)
    ax.set_ylim(3.5, 8.6)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower right", framealpha=0.92)

    # (d) Person Guard & Epoch Stability
    ax = axes[1, 1]
    ax2 = ax.twinx()
    l1 = ax.plot(b_ep, p_ap50 * 100.0, color="#059669", lw=2.2, label="Person AP@0.5 (%) — Ổn định ~98%")
    l2 = ax.axhline(80.0, color="#DC2626", lw=1.5, ls="--", label="Ngưỡng bảo vệ Person Guard (80%)")
    l3 = ax2.plot(b_ep, ep_min, color="#6366F1", lw=1.8, ls="-.", marker="o", ms=3, label="Thời gian / epoch (~9.4 phút)")
    ax.set_title("(d) Bảo vệ Lớp Cầu thủ & Tốc độ ổn định", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Epoch", fontsize=9)
    ax.set_ylabel("Person AP@0.5 (%)", fontsize=9, color="#047857")
    ax2.set_ylabel("Phút / Epoch", fontsize=9, color="#4338CA")
    ax.set_ylim(75, 102)
    ax2.set_ylim(5.5, 11.8)
    ax.grid(True, alpha=0.25)
    lines = l1 + [l2] + l3
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, fontsize=7.6, loc="lower left", bbox_to_anchor=(0.02, 0.22), framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "slide_monitoring_dashboard.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return out


def main() -> int:
    for fn in (make_yolo26_intuitive, make_pipeline_intuitive, make_monitoring_dashboard):
        p = fn()
        print(f"[OK] Built {p} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
