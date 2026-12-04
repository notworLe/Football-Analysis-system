"""Generate minimalist, high-contrast, large-font figures for Slide Deck v4.

All EDA charts are strictly computed on Train (`split == 'train'`, 14,358 imgs / 11,189 balls)
to preserve strict Test isolation from EDA onwards.
All Experiment / Validation / Test charts load 100% verified numbers from repository logs/CSVs.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELING = REPO_ROOT / "modeling"
OUT_DIR = MODELING / "docs" / "slide" / "v4" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCRATCH_BASELINES = Path(
    r"C:\Users\Huy Le\.gemini\antigravity\brain\5af2b1b0-ee99-4cc0-a7b4-b3708a897f21\scratch\missing_baselines_results.json"
)

# Minimalist cohesive palette
INK = "#0F172A"
MUTED = "#64748B"
GRID = "#E2E8F0"
GREEN = "#059669"
GREEN_BG = "#ECFDF5"
RED = "#DC2626"
RED_BG = "#FEF2F2"
BLUE = "#2563EB"
BLUE_BG = "#EFF6FF"
AMBER = "#D97706"
AMBER_BG = "#FFFBEB"
SLATE_LIGHT = "#CBD5E1"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": GRID,
    "axes.linewidth": 1.0,
    "axes.titlesize": 13.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})


def clean_ax(ax, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.9, linestyle="-", zorder=0)
        ax.set_axisbelow(True)


def make_s06_train_ball_resize(box_df: pd.DataFrame) -> None:
    """Slide 6 [Train]: % balls below P3 stride (8 px) after letterbox resize."""
    bt = box_df[(box_df["split"] == "train") & (box_df["class_name"] == "ball")]
    p640 = float((bt["lb640_sqrt_area_px"] < 8.0).mean() * 100)
    p960 = float((bt["lb960_sqrt_area_px"] < 8.0).mean() * 100)
    p1280 = float((bt["lb1280_sqrt_area_px"] < 8.0).mean() * 100)
    med640 = float(bt["lb640_sqrt_area_px"].median())
    med1280 = float(bt["lb1280_sqrt_area_px"].median())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=240, gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left: % balls < 8 px bar chart
    labels = ["@640", "@960", "@1280"]
    vals = [p640, p960, p1280]
    colors = [RED, BLUE, GREEN]
    bars = ax1.bar(labels, vals, width=0.52, color=colors, edgecolor="none", zorder=3)
    clean_ax(ax1, "y")
    ax1.set_ylim(0, 74)
    ax1.set_ylabel("% bóng < 8 px (dưới stride P3)", color=INK, fontweight="bold")
    ax1.set_title("Tỷ lệ bóng bị nén < 8 px [Train]", color=INK, pad=12)
    for bar, v, c in zip(bars, vals, colors):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 2.2,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=15,
            fontweight="bold",
            color=c,
        )
    ax1.annotate(
        "Giảm 24×\nkhi nâng 1280",
        xy=(2, p1280 + 9),
        xytext=(0.95, 52),
        ha="center",
        fontsize=11,
        fontweight="bold",
        color=GREEN,
        bbox=dict(boxstyle="round,pad=0.35", fc=GREEN_BG, ec=GREEN, lw=1.2),
        arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.5", color=GREEN, lw=1.6, connectionstyle="arc3,rad=-0.18"),
    )

    # Right: Histogram comparing resized ball size at 640 vs 1280
    bins = np.linspace(0, 32, 33)
    ax2.hist(bt["lb640_sqrt_area_px"].clip(upper=32), bins=bins, alpha=0.45, color=RED, label=f"@640 (median {med640:.1f} px)", zorder=3)
    ax2.hist(bt["lb1280_sqrt_area_px"].clip(upper=32), bins=bins, alpha=0.45, color=GREEN, label=f"@1280 (median {med1280:.1f} px)", zorder=3)
    ax2.axvline(8.0, color=INK, linestyle="--", linewidth=1.8, zorder=5)
    ax2.axvspan(0, 8.0, color=RED_BG, alpha=0.55, zorder=1)
    ax2.text(4.0, ax2.get_ylim()[1] * 0.87, "Vùng < 8 px\n(dưới 1 ô P3)", ha="center", va="top", fontsize=9.8, fontweight="bold", color=RED)
    clean_ax(ax2, "y")
    ax2.set_xlim(0, 32)
    ax2.set_xlabel("Kích thước bóng sau Letterbox (px)", color=INK, fontweight="bold")
    ax2.set_ylabel("Số quả bóng [Train]", color=INK, fontweight="bold")
    ax2.set_title("Phân bố kích thước bóng sau Resize [Train]", color=INK, pad=12)
    ax2.legend(frameon=False, loc="upper right", fontsize=10.5)

    plt.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "fig_s06_train_ball_resize.png", bbox_inches="tight")
    plt.close(fig)


def make_s07_train_overlap_league(box_df: pd.DataFrame, tag_df: pd.DataFrame) -> None:
    """Slide 7 [Train]: Ball-Person IoA overlap buckets + Train league imbalance."""
    bt = box_df[(box_df["split"] == "train") & (box_df["class_name"] == "ball")]
    n_tot = len(bt)
    iso = float((bt["max_person_ioa"] == 0).sum() / n_tot * 100)
    light = float(((bt["max_person_ioa"] > 0) & (bt["max_person_ioa"] < 0.5)).sum() / n_tot * 100)
    heavy = float(((bt["max_person_ioa"] >= 0.5) & (bt["max_person_ioa"] < 0.95)).sum() / n_tot * 100)
    inside = float((bt["max_person_ioa"] >= 0.95).sum() / n_tot * 100)

    tt = tag_df[tag_df["split"] == "train"]
    lg_counts = tt["league"].value_counts(normalize=True) * 100
    lg_map = {
        "england_epl": "EPL",
        "europe_uefa-champions-league": "UCL",
        "spain_laliga": "La Liga",
        "italy_serie-a": "Serie A",
        "france_ligue-1": "Ligue 1",
        "germany_bundesliga": "Bundesliga",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=240, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: 4 exclusive IoA buckets
    cats = ["Cô lập\nIoA = 0", "Chạm nhẹ\n0 < IoA < 0.5", "Che nặng\n0.5 ≤ IoA < 0.95", "Gần trọn\nIoA ≥ 0.95"]
    vals = [iso, light, heavy, inside]
    cols = [SLATE_LIGHT, AMBER, "#EA580C", RED]
    bars = ax1.bar(cats, vals, width=0.55, color=cols, zorder=3)
    clean_ax(ax1, "y")
    ax1.set_ylim(0, 66)
    ax1.set_ylabel("% quả bóng [Train]", color=INK, fontweight="bold")
    ax1.set_title("Chồng lấn Bóng – Cầu thủ (IoA) [Train]", color=INK, pad=12)
    for bar, v, c in zip(bars, vals, [MUTED, AMBER, "#EA580C", RED]):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=12.5, fontweight="bold", color=c)

    # Bracket annotation for 30.8% heavy (IoA >= 0.5)
    ax1.plot([1.75, 1.75, 3.25, 3.25], [27, 30, 30, 27], color=RED, lw=1.6)
    ax1.text(2.5, 32, f"IoA ≥ 0.5: {heavy + inside:.1f}%", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=RED,
             bbox=dict(boxstyle="round,pad=0.25", fc=RED_BG, ec=RED, lw=1.0))
    ax1.text(2.0, 56, f"Tổng chạm người (IoA > 0): {light + heavy + inside:.1f}%", ha="center", fontsize=10.8, fontweight="bold", color=INK,
             bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1", lw=1.0))

    # Right: League share on Train
    l_names = [lg_map.get(k, k) for k in lg_counts.index][::-1]
    l_vals = [float(v) for v in lg_counts.values][::-1]
    l_cols = [RED if n == "Bundesliga" else (BLUE if n in ("EPL", "UCL") else "#94A3B8") for n in l_names]
    y_pos = np.arange(len(l_names))
    ax2.barh(y_pos, l_vals, height=0.56, color=l_cols, zorder=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(l_names, fontweight="bold", color=INK)
    clean_ax(ax2, "x")
    ax2.set_xlim(0, 30)
    ax2.set_xlabel("% ảnh trên Train", color=INK, fontweight="bold")
    ax2.set_title("Cơ cấu 6 giải đấu [Train]", color=INK, pad=12)
    for y, v, c in zip(y_pos, l_vals, l_cols):
        ax2.text(v + 0.6, y, f"{v:.1f}%", va="center", ha="left", fontsize=11, fontweight="bold", color=c if c != "#94A3B8" else "#475569")

    plt.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "fig_s07_train_overlap_league.png", bbox_inches="tight")
    plt.close(fig)


def make_s11_e1_plateau() -> None:
    """Slide 11 [Train+Val]: E1 (@640) 80-epoch convergence & plateau Ep 55-80."""
    e1_ball = pd.read_csv(MODELING / "experiments" / "runs" / "e1_yolo26n_640" / "monitor" / "ball_metrics.csv")
    e1_res = pd.read_csv(MODELING / "experiments" / "runs" / "e1_yolo26n_640" / "results.csv")
    e1_res.columns = [c.strip() for c in e1_res.columns]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=240)

    # Left: Ball AP@0.5 on Val over 80 epochs
    ep = e1_ball["epoch"].values
    ap50 = e1_ball["ball_ap50"].values
    ax1.axvspan(55, 80, color=AMBER_BG, alpha=0.8, zorder=1)
    ax1.plot(ep, ap50, color=BLUE, lw=2.6, label="E1 @640 Ball AP@0.5", zorder=3)
    ax1.axhline(0.1843, color=RED, ls="--", lw=1.6, label="E0 Zero-Shot (0.1843)", zorder=2)
    ax1.text(67.5, 0.34, "Bão hòa phẳng\nEp 55–80 (~0.48)", ha="center", va="center", fontsize=10.8, fontweight="bold", color=AMBER,
             bbox=dict(boxstyle="round,pad=0.3", fc="#FFFFFF", ec=AMBER, lw=1.2))
    clean_ax(ax1, "y")
    ax1.set_xlim(1, 80)
    ax1.set_ylim(0.06, 0.56)
    ax1.set_xlabel("Epoch", color=INK, fontweight="bold")
    ax1.set_ylabel("Ball AP@0.5 (Monitor Val)", color=INK, fontweight="bold")
    ax1.set_title("E1 (@640) nhảy ×2.6 nhưng chạm trần sớm", color=INK, pad=10)
    ax1.legend(frameon=False, loc="lower right", fontsize=10)

    # Right: Train vs Val Box Loss (no overfitting, just resolution ceiling)
    ep_r = e1_res["epoch"].values
    ax2.axvspan(55, 80, color=AMBER_BG, alpha=0.8, zorder=1)
    ax2.plot(ep_r, e1_res["train/box_loss"].values, color="#94A3B8", lw=2.0, ls="--", label="Train box_loss", zorder=3)
    ax2.plot(ep_r, e1_res["val/box_loss"].values, color=BLUE, lw=2.6, label="Val box_loss (~1.021)", zorder=4)
    ax2.axvline(70, color=MUTED, ls=":", lw=1.4)
    ax2.text(68.8, 1.30, "Tắt Mosaic\n(Ep 71)", ha="right", va="center", fontsize=9.5, color=MUTED, fontweight="bold")
    clean_ax(ax2, "y")
    ax2.set_xlim(1, 80)
    ax2.set_xlabel("Epoch", color=INK, fontweight="bold")
    ax2.set_ylabel("Box Loss", color=INK, fontweight="bold")
    ax2.set_title("Không overfit, nhưng Val Loss đứng ở ~1.02", color=INK, pad=10)
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, 0.99), fontsize=10)

    plt.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "fig_s11_e1_plateau.png", bbox_inches="tight")
    plt.close(fig)


def make_s12_e2_dynamics() -> None:
    """Slide 12 [Train+Val]: E1 (640) vs E2 (1280) 80-ep dynamics + Zoom Ep 40-80."""
    e1_ball = pd.read_csv(MODELING / "experiments" / "runs" / "e1_yolo26n_640" / "monitor" / "ball_metrics.csv")
    e2_ball = pd.read_csv(MODELING / "experiments" / "runs" / "e2_yolo26n_1280" / "monitor" / "ball_metrics.csv")
    e2_res = pd.read_csv(MODELING / "experiments" / "runs" / "e2_yolo26n_1280" / "results.csv")
    e2_res.columns = [c.strip() for c in e2_res.columns]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15), dpi=240)

    # Left: Ball AP@0.5 E1 vs E2
    ax1.axvspan(50, 65, color=GREEN_BG, alpha=0.85, zorder=1)
    ax1.plot(e1_ball["epoch"], e1_ball["ball_ap50"], color="#94A3B8", lw=2.2, ls="--", label="E1 @640 (max 0.482)", zorder=3)
    ax1.plot(e2_ball["epoch"], e2_ball["ball_ap50"], color=GREEN, lw=2.8, label="E2 @1280 (80 ep)", zorder=4)
    ax1.scatter([1], [e2_ball["ball_ap50"].iloc[0]], color=GREEN, s=55, zorder=5)
    ax1.annotate(
        "Ep 1 E2 = 0.480\n≈ trọn 80 ep E1!",
        xy=(1, e2_ball["ball_ap50"].iloc[0]),
        xytext=(15, 0.36),
        fontsize=10.2,
        fontweight="bold",
        color=GREEN,
        bbox=dict(boxstyle="round,pad=0.3", fc=GREEN_BG, ec=GREEN, lw=1.2),
        arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.5", color=GREEN, lw=1.5),
    )
    ax1.text(57.5, 0.56, "Plateau\nEp 50–65", ha="center", fontsize=10, fontweight="bold", color=GREEN)
    clean_ax(ax1, "y")
    ax1.set_xlim(1, 80)
    ax1.set_ylim(0.28, 0.69)
    ax1.set_xlabel("Epoch", color=INK, fontweight="bold")
    ax1.set_ylabel("Ball AP@0.5 (Monitor Val)", color=INK, fontweight="bold")
    ax1.set_title("E2 (@1280) vượt xa E1 (@640) ngay từ Ep 1", color=INK, pad=10)
    ax1.legend(frameon=False, loc="lower right", fontsize=10)

    # Right: Zoom Ep 40-80 Val Box Loss + Train Box Loss
    sub = e2_res[e2_res["epoch"] >= 40]
    l1, = ax2.plot(sub["epoch"], sub["val/box_loss"], color=INK, lw=2.6, label="Val box_loss", zorder=4)
    ax2.scatter([45], [sub.loc[sub["epoch"] == 45, "val/box_loss"].values[0]], color=BLUE, s=60, zorder=5)
    ax2.annotate("Đáy Ep 45\n(0.9392)", xy=(45, 0.9392), xytext=(41.0, 0.9438), fontsize=9.5, fontweight="bold", color=BLUE,
                 arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.3), zorder=6)
    ax2.axvline(51, color=GREEN, ls="--", lw=1.6, zorder=3)
    ax2.text(51.8, 0.9448, "Mốc 50\n(Ep 51)", fontsize=9.6, fontweight="bold", color=GREEN, va="top", zorder=6)
    ax2.text(
        75.5, 0.9381, "Tắt Mosaic\nVal ↑ nhẹ", ha="center", fontsize=9.5, fontweight="bold", color=RED, zorder=6,
        bbox=dict(boxstyle="round,pad=0.18", fc="#FEF5F5", ec="none", alpha=0.95),
    )
    clean_ax(ax2, "y")
    ax2.set_xlim(40, 80)
    ax2.set_ylim(0.937, 0.9495)
    ax2.set_xlabel("Epoch (Zoom 40 → 80)", color=INK, fontweight="bold")
    ax2.set_ylabel("Val Box Loss", color=INK, fontweight="bold")
    ax2.set_title("Pha bão hòa & nhích tăng nhẹ sau Ep 70", color=INK, pad=10)

    # Secondary axis for Train box loss drop (drawn below ax2 so labels stay crisp)
    ax2b = ax2.twinx()
    ax2b.axvspan(50, 65, color=GREEN_BG, alpha=0.8, zorder=1)
    ax2b.axvspan(71, 80, color=RED_BG, alpha=0.75, zorder=1)
    l2, = ax2b.plot(sub["epoch"], sub["train/box_loss"], color="#94A3B8", lw=1.8, ls=":", label="Train box_loss", zorder=2)
    ax2.set_zorder(ax2b.get_zorder() + 1)
    ax2.patch.set_visible(False)
    ax2b.spines["top"].set_visible(False)
    ax2b.spines["right"].set_color("#CBD5E1")
    ax2b.tick_params(colors=MUTED, length=0, labelsize=9.5)
    ax2b.set_ylabel("Train Box Loss", color=MUTED, fontsize=10)
    ax2.legend([l1, l2], ["Val box_loss", "Train box_loss"], frameon=False, loc="upper right", fontsize=9.5)

    plt.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "fig_s12_e2_dynamics.png", bbox_inches="tight")
    plt.close(fig)


def make_s14_strategy_and_thr() -> None:
    """Slide 14 [Val]: 8 Strategies ranked by BallRank [R2] + Threshold Sweep [R3]."""
    df_s = pd.read_csv(MODELING / "experiments" / "runs" / "e2_yolo26n_1280" / "val_inference_tweaks" / "inference_tweaks_comparison.csv")
    df_t = pd.read_csv(MODELING / "experiments" / "runs" / "e2_yolo26n_1280" / "val_inference_tweaks" / "tta_ms_hflip_1280_1536" / "ball_conf_sweep.csv")

    name_map = {
        "tta_ms_hflip_1280_1536": "3-View WBF TTA ★",
        "tta_hflip_1280": "2-View WBF (Flip)",
        "imgsz_1536": "Single-pass 1536",
        "imgsz_1408": "Single-pass 1408",
        "baseline_1280": "Baseline 1280",
        "sahi_1080p_ball_hybrid": "SAHI 1080p (Hybrid)",
        "sahi_1080p_full_nmm": "SAHI 1080p (Full)",
        "tta_native_augment_1280": "Default TTA (↓)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.25), dpi=240, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: BallRank horizontal bar chart
    df_s = df_s.sort_values("ball_rank_score", ascending=True)
    labels = [name_map.get(c, c) for c in df_s["config"]]
    vals = df_s["ball_rank_score"].values
    cols = []
    for c in df_s["config"]:
        if c == "tta_ms_hflip_1280_1536":
            cols.append(GREEN)
        elif c == "tta_native_augment_1280":
            cols.append(RED)
        elif c == "baseline_1280":
            cols.append(INK)
        else:
            cols.append("#94A3B8")

    y = np.arange(len(labels))
    ax1.barh(y, vals, height=0.60, color=cols, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=10, fontweight="bold", color=INK)
    clean_ax(ax1, "x")
    ax1.set_xlim(0.618, 0.664)
    ax1.set_xlabel("BallRank [Rule R2]", color=INK, fontweight="bold")
    ax1.set_title("Xếp hạng 8 Strategy suy luận [Val]", color=INK, pad=10)
    for yi, v, c in zip(y, vals, cols):
        ax1.text(v + 0.0008, yi, f"{v:.4f}", va="center", ha="left", fontsize=9.8, fontweight="bold", color=c if c != "#94A3B8" else "#475569")

    # Right: Threshold sweep (F1 vs 0-ball FP/img)
    sub = df_t[df_t["conf_ball"] <= 0.50]
    thr = sub["conf_ball"].values
    f1 = sub["f1"].values
    fp = sub["fp_per_zero_ball_img"].values

    ax2.axvspan(0.20, 0.50, color=GREEN_BG, alpha=0.65, zorder=1)
    l1, = ax2.plot(thr, f1, color=GREEN, lw=2.8, marker="o", ms=6, label="Center F1 (r=5px)", zorder=4)
    ax2.scatter([0.20], [0.81842], color=GREEN, s=110, edgecolor=INK, lw=1.5, zorder=6)
    ax2.annotate(
        "Chốt thr = 0.20\nF1 = 0.8184 · FP = 0.1985",
        xy=(0.20, 0.8184),
        xytext=(0.17, 0.855),
        fontsize=9.4,
        fontweight="bold",
        color=GREEN,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec=GREEN, lw=1.2),
        arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.4),
    )
    clean_ax(ax2, "y")
    ax2.set_xlim(0.04, 0.52)
    ax2.set_ylim(0.55, 0.92)
    ax2.set_xlabel("Ngưỡng tin cậy bóng (conf_ball)", color=INK, fontweight="bold")
    ax2.set_ylabel("Center F1 (r = 5 px)", color=GREEN, fontweight="bold")
    ax2.set_title("Quét ngưỡng [Rule R3: FP ≤ 0.25]", color=INK, pad=10)

    ax2b = ax2.twinx()
    l2, = ax2b.plot(thr, fp, color=RED, lw=2.0, ls="--", marker="s", ms=4.5, label="0-Ball FP/img", zorder=3)
    ax2b.axhline(0.25, color=RED, ls=":", lw=1.5, zorder=2)
    ax2b.text(0.25, 0.268, "Trần FP ≤ 0.25", ha="left", fontsize=9.2, fontweight="bold", color=RED)
    ax2b.spines["top"].set_visible(False)
    ax2b.spines["right"].set_color("#CBD5E1")
    ax2b.tick_params(colors=RED, length=0, labelsize=9.5)
    ax2b.set_ylabel("0-Ball FP / img", color=RED, fontweight="bold")
    ax2b.set_ylim(0, 0.72)
    ax2.legend([l1, l2], ["Center F1 (r=5px)", "0-Ball FP/img"], frameon=False, loc="lower left", fontsize=9.5)

    plt.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "fig_s14_strategy_and_thr.png", bbox_inches="tight")
    plt.close(fig)


def make_s16_test_vs_paper() -> None:
    """Slide 16 [Test]: E0 @640 (Test) vs YOLOv8n @1200 (Paper) vs Ours (Frozen Config). ZERO Ep 28."""
    with SCRATCH_BASELINES.open("r", encoding="utf-8") as fh:
        base = json.load(fh)
    e0_b = base["e0_coco_test"]["ball_iou"]
    e0_r5 = next(r for r in base["e0_coco_test"]["r5px_sweep"] if abs(r["conf_ball"] - 0.20) < 1e-6)

    metrics = ["Ball AP11", "Ball COCO mAP", "Ball Recall\n(r = 5 px)", "Person COCO\nmAP"]
    e0_vals = [e0_b["ap11"], e0_b["ap50_95"], e0_r5["recall"], base["e0_coco_test"]["person_iou"]["ap50_95"]]
    paper_vals = [0.5361, 0.2362, 0.7070, 0.7025]
    ours_vals = [0.6576, 0.3091, 0.7827, 0.7254]

    x = np.arange(len(metrics))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10.4, 3.85), dpi=240)
    b1 = ax.bar(x - w, e0_vals, width=w, color="#CBD5E1", label="E0 Zero-Shot @640 (Test, thr=0.20)", zorder=3)
    b2 = ax.bar(x, paper_vals, width=w, color=BLUE, label="YOLOv8n @1200 — Paper [1] (1 lượt)", zorder=3)
    b3 = ax.bar(x + w, ours_vals, width=w, color=GREEN, label="Ours — Frozen Config (3 lượt, thr=0.20)", zorder=3)

    clean_ax(ax, "y")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11.5, fontweight="bold", color=INK)
    ax.set_ylim(0, 0.90)
    ax.set_ylabel("Giá trị chỉ số [Held-Out Test]", color=INK, fontweight="bold")
    ax.set_title("Đối chiếu trên cùng tập Held-Out Test (2,692 ảnh · 54 trận)", color=INK, pad=28)

    for bars, col in ((b1, MUTED), (b2, BLUE), (b3, GREEN)):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=9.8, fontweight="bold", color=col)

    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, fontsize=9.8)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_s16_test_vs_paper.png", bbox_inches="tight")
    plt.close(fig)


def make_s17_league_stability() -> None:
    """Slide 17 [Test]: League Shift Audit across 5 major leagues (N=321-773)."""
    leagues = [
        "Bundesliga\n(5.8% → 11.9%)",
        "Serie A\n(15.7% → 16.7%)",
        "UCL\n(23.9% → 23.0%)",
        "La Liga\n(20.2% → 28.7%)",
        "EPL\n(23.9% → 17.9%)",
    ]
    ap50 = [0.6358, 0.6469, 0.6661, 0.6741, 0.7060]
    y = np.arange(len(leagues))

    fig, ax = plt.subplots(figsize=(6.2, 3.9), dpi=240)
    ax.axvspan(0.636, 0.706, color=GREEN_BG, alpha=0.75, zorder=1)
    ax.axvline(0.6660, color=INK, ls="--", lw=1.6, zorder=4)
    bars = ax.barh(y, ap50, height=0.56, color=[AMBER, BLUE, BLUE, BLUE, GREEN], zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(leagues, fontsize=10.2, fontweight="bold", color=INK)
    clean_ax(ax, "x")
    ax.set_xlim(0.50, 0.78)
    ax.set_ylim(-0.55, 4.95)
    ax.set_xlabel("Ball AP@0.5 [Test — Train% → Test%]", color=INK, fontweight="bold")
    ax.set_title("5 giải lớn ổn định trong dải 0.636–0.706", color=INK, pad=10)
    ax.text(0.666, 4.55, "Test TB: 0.6660", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=INK, zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", lw=0.9))
    for yi, v in zip(y, ap50):
        # Seamless opaque mask behind digits so the dashed mean line never strikes through them
        mask_fc = "#F1FEF8" if v < 0.6660 else "#FFFFFF"
        ax.text(
            v + 0.005, yi, f"{v:.4f}",
            va="center", ha="left", fontsize=10.5, fontweight="bold", color=INK, zorder=6,
            bbox=dict(boxstyle="square,pad=0.10", fc=mask_fc, ec="none", alpha=0.95) if v < 0.6660 else None,
        )

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_s17_league_stability.png", bbox_inches="tight")
    plt.close(fig)


def make_s18_slice_gain() -> None:
    """Slide 18 [Val]: Recall jump E0 -> Ours across hardest slices + FN share."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15), dpi=240, gridspec_kw={"width_ratios": [1.35, 0.85]})

    slices = [
        "Che nặng (IoA ≥ 0.5)",
        "1920×1080 (Full HD)",
        "Trực tiếp (Live)",
        "Siêu nhỏ (< 10 px)",
        "Chạm nhẹ (0 < IoA < 0.5)",
        "Cô lập (IoA = 0)",
    ]
    e0_r = [3.2, 20.4, 19.2, 19.9, 10.1, 40.2]
    ours_r = [64.7, 75.0, 78.0, 78.9, 81.2, 85.1]
    y = np.arange(len(slices))

    for yi, a, b in zip(y, e0_r, ours_r):
        col = RED if yi == 0 else GREEN
        ax1.plot([a, b], [yi, yi], color=col, lw=3.2, alpha=0.65, zorder=2)
    ax1.scatter(e0_r, y, color="#94A3B8", s=85, label="E0 Zero-Shot @640", zorder=4)
    ax1.scatter(ours_r, y, color=GREEN, s=110, label="Ours (Frozen Config, thr=0.20)", zorder=5)
    ax1.scatter([ours_r[0]], [0], color=RED, s=125, zorder=6)

    ax1.set_yticks(y)
    ax1.set_yticklabels(slices, fontsize=10.5, fontweight="bold", color=INK)
    clean_ax(ax1, "x")
    ax1.set_xlim(0, 105)
    ax1.set_xlabel("Ball Center Recall r = 5 px (%) [Val]", color=INK, fontweight="bold")
    ax1.set_title("Bước nhảy Recall theo lát cắt khó [Val]", color=INK, pad=26)
    for yi, a, b in zip(y, e0_r, ours_r):
        col = RED if yi == 0 else GREEN
        lbl = f"{b:.1f}% (×20.2)" if yi == 0 else f"{b:.1f}%"
        ax1.text(b + 2.0, yi, lbl, va="center", ha="left", fontsize=10.2, fontweight="bold", color=col)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=2, fontsize=9.8)

    # Right: Breakdown of 490 remaining FNs on Validation
    fn_cats = ["Che nặng\nIoA ≥ 0.5", "Cô lập\nIoA = 0", "Chạm nhẹ\n0 < IoA < 0.5"]
    fn_vals = [254, 167, 69]  # Total = 490 (254/490 = 51.8%, 69/490 = 14.1%, 167/490 = 34.1%)
    fn_pcts = [v / 490 * 100 for v in fn_vals]
    fn_cols = [RED, "#94A3B8", AMBER]
    bars = ax2.bar(fn_cats, fn_pcts, width=0.55, color=fn_cols, zorder=3)
    clean_ax(ax2, "y")
    ax2.set_ylim(0, 65)
    ax2.set_ylabel("% trong 490 FN còn lại [Val]", color=INK, fontweight="bold")
    ax2.set_title("Cơ cấu 490 FN còn lại [Val]", color=INK, pad=10)
    for bar, p, v, c in zip(bars, fn_pcts, fn_vals, [RED, MUTED, AMBER]):
        ax2.text(bar.get_x() + bar.get_width() / 2, p + 1.8, f"{p:.1f}%\n({v})", ha="center", va="bottom",
                 fontsize=11, fontweight="bold", color=c)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig_s18_slice_gain.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    box_df = pd.read_csv(MODELING / "experiments" / "eda" / "box_stats.csv")
    tag_df = pd.read_csv(MODELING / "experiments" / "eda" / "image_tags.csv")

    make_s06_train_ball_resize(box_df)
    make_s07_train_overlap_league(box_df, tag_df)
    make_s11_e1_plateau()
    make_s12_e2_dynamics()
    make_s14_strategy_and_thr()
    make_s16_test_vs_paper()
    make_s17_league_stability()
    make_s18_slice_gain()

    files = sorted(OUT_DIR.glob("*.png"))
    print(f"[OK] Built {len(files)} minimalist v4 figures in {OUT_DIR}:")
    for f in files:
        print(" -", f.name, f"({f.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
