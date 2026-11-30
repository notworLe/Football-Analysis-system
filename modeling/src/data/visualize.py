"""Visualization & visual label-inspection generator for Layer 6.3 EDA.

Generates 6 quantitative diagnostic plots under `experiments/eda/plots/` and
stratified sample visualizations (with 4x zoomed ball inset crops) under
`experiments/eda/samples/` using only train/valid splits to avoid test-set inspection bias.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )


def generate_eda_plots(
    summary: dict[str, Any],
    image_tags_df: pd.DataFrame,
    boxes_df: pd.DataFrame,
    plots_dir: Path,
    cfg: dict[str, Any],
) -> list[Path]:
    """Generate all 6 EDA diagnostic charts and return their file paths."""
    _setup_style()
    plots_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(cfg["visualization"].get("dpi", 150))
    splits: list[str] = list(cfg["dataset"]["splits"])
    target_imgsz_list: list[int] = [int(s) for s in cfg["eda"]["target_imgsz"]]
    stride_thresholds: list[float] = [float(t) for t in cfg["eda"]["stride_thresholds_px"]]
    saved: list[Path] = []

    # ------------------------------------------------------------------
    # Plot 1: Split, Resolution, League, Live vs Replay
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("01. Dataset Split, Resolution, League & Frame Type (SoccerNet_v3_H250)", fontsize=13, fontweight="bold")

    # 1a: Images & matches per split
    ax = axes[0, 0]
    img_counts = [summary["by_split"][s]["num_images"] for s in splits]
    match_counts = [summary["by_split"][s]["num_matches"] for s in splits]
    bars = ax.bar(splits, img_counts, color=["#2b6cb0", "#38a169", "#d69e2e"])
    ax.set_ylim(0, max(img_counts) * 1.18 if img_counts else 1)
    ax.set_title("Images & Unique Matches per Split")
    ax.set_ylabel("Number of Images")
    for bar, n_img, n_m in zip(bars, img_counts, match_counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{n_img:,}\n({n_m} matches)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # 1b: Resolution distribution per split
    ax = axes[0, 1]
    res_ct = pd.crosstab(image_tags_df["resolution"], image_tags_df["split"]).reindex(columns=splits, fill_value=0)
    res_ct = res_ct.loc[res_ct.sum(axis=1).sort_values(ascending=False).index]
    res_ct.plot(kind="bar", ax=ax, color=["#2b6cb0", "#38a169", "#d69e2e"])
    ax.set_title("Image Resolutions by Split (Post-H250 Filter)")
    ax.set_ylabel("Images")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=25)

    # 1c: League share (%) across splits
    ax = axes[1, 0]
    league_df = image_tags_df[image_tags_df["league"] != ""]
    if not league_df.empty:
        lg_ct = pd.crosstab(league_df["league"], league_df["split"], normalize="columns") * 100.0
        lg_ct = lg_ct.reindex(columns=splits, fill_value=0.0)
        lg_ct.plot(kind="barh", ax=ax, color=["#2b6cb0", "#38a169", "#d69e2e"])
        ax.set_xlabel("Share within Split (%)")
        ax.set_ylabel("")
    ax.set_title("League Distribution Share (%) per Split")

    # 1d: Live vs Replay frames per split
    ax = axes[1, 1]
    live_pct = [100.0 - summary["by_split"][s]["pct_replay_frames"] for s in splits]
    replay_pct = [summary["by_split"][s]["pct_replay_frames"] for s in splits]
    ax.bar(splits, live_pct, label="Live action frame", color="#4299e1")
    ax.bar(splits, replay_pct, bottom=live_pct, label="Replay frame", color="#ed8936")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Live vs Replay Frame Share per Split")
    ax.legend(loc="upper right")
    for idx, (lp, rp) in enumerate(zip(live_pct, replay_pct)):
        ax.text(idx, lp / 2, f"{lp:.1f}%", ha="center", va="center", color="white", fontweight="bold")
        if rp > 5:
            ax.text(idx, lp + rp / 2, f"{rp:.1f}%", ha="center", va="center", color="white", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = plots_dir / "01_split_resolution_league.png"
    fig.savefig(p1, dpi=dpi)
    plt.close(fig)
    saved.append(p1)

    # ------------------------------------------------------------------
    # Plot 2: Class Balance & Per-Image Object Counts
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("02. Class Imbalance & Object Density per Image", fontsize=13, fontweight="bold")

    # 2a: Total boxes ball vs person
    ax = axes[0]
    tot_ball = summary["overall"]["total_ball_boxes"]
    tot_person = summary["overall"]["total_person_boxes"]
    ratio = summary["overall"]["person_to_ball_ratio"]
    bars = ax.bar(["ball (0)", "person (1)"], [tot_ball, tot_person], color=["#e53e3e", "#3182ce"])
    ax.set_ylim(0, max(tot_ball, tot_person) * 1.15 if max(tot_ball, tot_person) else 1)
    ax.set_title(f"Total Boxes (person:ball = {ratio}:1)")
    ax.set_ylabel("Number of Bounding Boxes")
    for b, v in zip(bars, [tot_ball, tot_person]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:,}", ha="center", va="bottom", fontweight="bold")

    # 2b: % images with 0, 1, >=2 balls per split
    ax = axes[1]
    x = np.arange(len(splits))
    w = 0.27
    n0 = [summary["by_split"][s]["images_with_0_ball"] for s in splits]
    n1 = [summary["by_split"][s]["images_with_1_ball"] for s in splits]
    n2 = [summary["by_split"][s]["images_with_ge2_ball"] for s in splits]
    p0 = [100.0 * c / max(1, summary["by_split"][s]["num_images"]) for c, s in zip(n0, splits)]
    p1_b = [100.0 * c / max(1, summary["by_split"][s]["num_images"]) for c, s in zip(n1, splits)]
    p2 = [100.0 * c / max(1, summary["by_split"][s]["num_images"]) for c, s in zip(n2, splits)]
    b0 = ax.bar(x - w, p0, w, label="0 balls", color="#a0aec0")
    b1 = ax.bar(x, p1_b, w, label="1 ball", color="#e53e3e")
    b2 = ax.bar(x + w, p2, w, label=">=2 balls", color="#805ad5")
    for b, pct in zip(b0, p0):
        ax.text(b.get_x() + b.get_width() / 2, pct + 1.0, f"{pct:.1f}%", ha="center", va="bottom", fontsize=8)
    for b, pct in zip(b1, p1_b):
        ax.text(b.get_x() + b.get_width() / 2, pct + 1.0, f"{pct:.1f}%", ha="center", va="bottom", fontsize=8)
    for b, pct, cnt in zip(b2, p2, n2):
        ax.text(b.get_x() + b.get_width() / 2, pct + 1.0, f"{pct:.2f}%\n(n={cnt})", ha="center", va="bottom", fontsize=7.5, color="#553c9a")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylim(0, 104)
    ax.set_ylabel("Percentage of Images (%)")
    ax.set_title("Ball Presence per Image by Split")
    ax.legend(loc="upper center", ncol=3, fontsize=8.5)

    # 2c: Person count distribution per image
    ax = axes[2]
    max_p = int(image_tags_df["person_count"].max()) if len(image_tags_df) else 30
    bins = np.arange(0, min(max_p + 2, 45)) - 0.5
    for sp, color in zip(splits, ["#2b6cb0", "#38a169", "#d69e2e"]):
        sp_vals = image_tags_df.loc[image_tags_df["split"] == sp, "person_count"]
        if len(sp_vals):
            ax.hist(sp_vals, bins=bins, density=True, alpha=0.45, label=f"{sp} (med={sp_vals.median():.0f})", color=color)
    ax.set_xlabel("Persons per Image")
    ax.set_ylabel("Density")
    ax.set_title("Person Count Distribution per Image")
    ax.legend()

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p2_path = plots_dir / "02_class_balance_counts.png"
    fig.savefig(p2_path, dpi=dpi)
    plt.close(fig)
    saved.append(p2_path)

    # ------------------------------------------------------------------
    # Plot 3: Box Sizes by Resolution (Raw Pixels & Normalized Height)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("03. Box Geometry by Image Resolution (Testing Fixed H<=250px Filter)", fontsize=13, fontweight="bold")

    ball_df = boxes_df[boxes_df["class_id"] == 0] if not boxes_df.empty else pd.DataFrame()
    person_df = boxes_df[boxes_df["class_id"] == 1] if not boxes_df.empty else pd.DataFrame()
    res_colors = {"1920x1080": "#2b6cb0", "1280x720": "#38a169", "<720p": "#e53e3e", "other": "#718096"}

    # 3a: Ball sqrt(area) in raw pixels by resolution
    ax = axes[0, 0]
    if len(ball_df):
        upper = float(np.quantile(ball_df["sqrt_area_px"].dropna(), 0.995))
        bins_b = np.linspace(0, max(upper, 40.0), 50)
        for rg in ["1920x1080", "1280x720", "<720p", "other"]:
            sub = ball_df.loc[ball_df["resolution_group"] == rg, "sqrt_area_px"].dropna()
            if len(sub):
                ax.hist(sub, bins=bins_b, density=True, alpha=0.45, color=res_colors[rg],
                        label=f"{rg} (n={len(sub):,}, med={sub.median():.1f}px)")
        ax.set_xlabel("Ball sqrt(width * height) [raw px]")
        ax.set_ylabel("Density")
        ax.legend()
    ax.set_title("Ball Size in Raw Pixels by Resolution")

    # 3b: Ball normalized height by resolution
    ax = axes[0, 1]
    if len(ball_df):
        upper = float(np.quantile(ball_df["h_norm"].dropna(), 0.995))
        bins_bn = np.linspace(0, max(upper, 0.04), 50)
        for rg in ["1920x1080", "1280x720", "<720p", "other"]:
            sub = ball_df.loc[ball_df["resolution_group"] == rg, "h_norm"].dropna()
            if len(sub):
                ax.hist(sub, bins=bins_bn, density=True, alpha=0.45, color=res_colors[rg],
                        label=f"{rg} (med={sub.median()*100:.2f}% H)")
        ax.set_xlabel("Ball Normalized Height (h / img_H)")
        ax.set_ylabel("Density")
        ax.legend()
    ax.set_title("Ball Normalized Height by Resolution")

    # 3c: Person height in raw pixels by resolution (with H=250 line)
    ax = axes[1, 0]
    if len(person_df):
        bins_p = np.linspace(0, 270, 55)
        for rg in ["1920x1080", "1280x720", "<720p", "other"]:
            sub = person_df.loc[person_df["resolution_group"] == rg, "h_px"].dropna()
            if len(sub):
                ax.hist(sub, bins=bins_p, density=True, alpha=0.45, color=res_colors[rg],
                        label=f"{rg} (med={sub.median():.1f}px, p95={np.quantile(sub, 0.95):.0f}px)")
        ax.axvline(250.0, color="#c53030", linestyle="--", linewidth=1.5, label="H250 filter (250 px)")
        ax.set_xlabel("Person Bounding Box Height [raw px]")
        ax.set_ylabel("Density")
        ax.legend()
    ax.set_title("Person Height in Raw Pixels by Resolution")

    # 3d: Person normalized height by resolution
    ax = axes[1, 1]
    if len(person_df):
        bins_pn = np.linspace(0, 0.45, 55)
        for rg in ["1920x1080", "1280x720", "<720p", "other"]:
            sub = person_df.loc[person_df["resolution_group"] == rg, "h_norm"].dropna()
            if len(sub):
                ax.hist(sub, bins=bins_pn, density=True, alpha=0.45, color=res_colors[rg],
                        label=f"{rg} (med={sub.median()*100:.1f}% H)")
        ax.set_xlabel("Person Normalized Height (h / img_H)")
        ax.set_ylabel("Density")
        ax.legend()
    ax.set_title("Person Relative Height (h / img_H) by Resolution")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p3 = plots_dir / "03_box_size_by_resolution.png"
    fig.savefig(p3, dpi=dpi)
    plt.close(fig)
    saved.append(p3)

    # ------------------------------------------------------------------
    # Plot 4: Ball Scale After Letterbox Resize (640 / 960 / 1280)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle("04. Ball Scale Degradation Under Letterbox Resize (Critical for imgsz & Stride P2/P3)", fontsize=13, fontweight="bold")

    ax = axes[0]
    if len(ball_df):
        colors_lb = ["#e53e3e", "#dd6b20", "#2b6cb0", "#38a169"]
        bins_lb = np.linspace(0, 32, 65)
        for imgsz, col in zip(target_imgsz_list, colors_lb):
            col_name = f"lb{imgsz}_sqrt_area_px"
            vals = ball_df[col_name].dropna()
            if len(vals):
                ax.hist(vals, bins=bins_lb, density=True, alpha=0.45, color=col,
                        label=f"imgsz={imgsz} (med={vals.median():.1f}px, p10={np.quantile(vals, 0.10):.1f}px)")
        ax.axvline(4.0, color="#742a2a", linestyle=":", linewidth=1.6, label="P2 stride = 4 px")
        ax.axvline(8.0, color="#1a202c", linestyle="--", linewidth=1.8, label="P3 stride = 8 px")
        ax.set_xlabel("Resized Ball sqrt(w * h) [px]")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)
    ax.set_title("Distribution of Resized Ball Size")

    ax = axes[1]
    x = np.arange(len(stride_thresholds))
    width_bar = 0.8 / max(1, len(target_imgsz_list))
    colors_lb = ["#e53e3e", "#dd6b20", "#2b6cb0", "#38a169"]
    for i, (imgsz, col) in enumerate(zip(target_imgsz_list, colors_lb)):
        lb_stats = summary["letterbox_ball_scale"].get(str(imgsz), {})
        pct_map = lb_stats.get("pct_sqrt_area_below", {})
        ys = [pct_map.get(f"lt_{int(t)}px", 0.0) for t in stride_thresholds]
        offset = (i - (len(target_imgsz_list) - 1) / 2.0) * width_bar
        bars = ax.bar(x + offset, ys, width_bar, label=f"imgsz={imgsz}", color=col)
        for b, yv in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{yv:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"< {int(t)} px" for t in stride_thresholds])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage of Balls (%)")
    ax.set_title("% of Balls Shrinking Below Stride Thresholds")
    ax.legend()

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p4 = plots_dir / "04_ball_scale_after_resize.png"
    fig.savefig(p4, dpi=dpi)
    plt.close(fig)
    saved.append(p4)

    # ------------------------------------------------------------------
    # Plot 5: Spatial Distribution Heatmaps (Ball vs Person)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("05. Spatial Distribution of Box Centers (Normalized Frame Coordinates)", fontsize=13, fontweight="bold")

    for ax, sub_df, title, cmap in [
        (axes[0], ball_df, "Ball Center Heatmap (x_c, y_c)", "inferno"),
        (axes[1], person_df, "Person Center Heatmap (x_c, y_c)", "viridis"),
    ]:
        if len(sub_df):
            h, xedges, yedges = np.histogram2d(
                sub_df["xc"].to_numpy(),
                sub_df["yc"].to_numpy(),
                bins=[50, 30],
                range=[[0.0, 1.0], [0.0, 1.0]],
            )
            im = ax.imshow(
                h.T,
                origin="upper",
                extent=[0.0, 1.0, 1.0, 0.0],
                aspect="auto",
                cmap=cmap,
            )
            fig.colorbar(im, ax=ax, label="Box Count")
        ax.set_xlabel("x_center (0=Left, 1=Right)")
        ax.set_ylabel("y_center (0=Top, 1=Bottom)")
        ax.set_title(title)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p5 = plots_dir / "05_spatial_heatmaps.png"
    fig.savefig(p5, dpi=dpi)
    plt.close(fig)
    saved.append(p5)

    # ------------------------------------------------------------------
    # Plot 6: Ball-Person Overlap (Occlusion) & Aspect Ratio / Outliers
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("06. Ball-Person Overlap (Occlusion) & Aspect Ratio Diagnostics", fontsize=13, fontweight="bold")

    # 6a: Ball-Person overlap categories (mutually exclusive bins summing to 100%)
    ax = axes[0]
    occ = summary["ball_person_occlusion"]
    tot_b = max(1, occ.get("total_balls", 0))
    touch_cnt = occ.get("balls_touching_person_count", 0)
    heavy_cnt = occ.get("balls_heavy_overlap_count", 0)
    inside_cnt = occ.get("balls_inside_person_ge95_count", 0)
    clean_cnt = max(0, tot_b - touch_cnt)
    light_cnt = max(0, touch_cnt - heavy_cnt)
    mid_heavy_cnt = max(0, heavy_cnt - inside_cnt)

    cats = [
        "Isolated\nIoA = 0",
        "Light\n0 < IoA < 0.5",
        "Heavy\n0.5–0.95",
        "Inside\nIoA >= 0.95",
    ]
    cnts = [clean_cnt, light_cnt, mid_heavy_cnt, inside_cnt]
    vals = [100.0 * c / tot_b for c in cnts]
    bars = ax.bar(cats, vals, color=["#38a169", "#ecc94b", "#dd6b20", "#c53030"])
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_ylim(0, 72)
    ax.set_ylabel("% of All Ball Boxes (Sum = 100%)")
    ax.set_title(
        f"Ball-Person Overlap (Mutually Exclusive, n={tot_b:,})\n"
        f"Cumulative: IoA>0 = {100.0*touch_cnt/tot_b:.1f}% | IoA>=0.5 = {100.0*heavy_cnt/tot_b:.1f}% | IoA>=0.95 = {100.0*inside_cnt/tot_b:.1f}%",
        fontsize=9.5,
    )
    for b, v, c in zip(bars, vals, cnts):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 1.2,
            f"{v:.1f}%\n({c:,})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    # 6b: Ball aspect ratio (full range, log Y to reveal full tail without clipping)
    ax = axes[1]
    if len(ball_df):
        ar_b = ball_df["aspect_ratio"].dropna()
        ax.hist(ar_b, bins=60, color="#e53e3e", alpha=0.75)
        ax.set_yscale("log")
        ax.axvline(1.0, color="#1a202c", linestyle="--", linewidth=1.2, label=f"Square (1.0), med={ar_b.median():.2f}")
        ax.axvline(2.5, color="#742a2a", linestyle=":", linewidth=1.3, label=f"w/h=2.5 (max={ar_b.max():.2f})")
        ax.set_xlabel("Ball Aspect Ratio (w / h) — full range (unclipped)")
        ax.set_ylabel("Count (log scale)")
        ax.legend(fontsize=8.5)
    ax.set_title("Ball Aspect Ratio (Full Tail, Log Y)")

    # 6c: Person aspect ratio (full range, log Y to reveal w/h >= 2.5 tail up to max)
    ax = axes[2]
    if len(person_df):
        ar_p = person_df["aspect_ratio"].dropna()
        n_ge_25 = int((ar_p >= 2.5).sum())
        ax.hist(ar_p, bins=70, color="#3182ce", alpha=0.75)
        ax.set_yscale("log")
        ax.axvline(float(ar_p.median()), color="#1a202c", linestyle="--", linewidth=1.2, label=f"Median ({ar_p.median():.2f})")
        ax.axvline(2.5, color="#c53030", linestyle=":", linewidth=1.5, label=f"w/h>=2.5 (n={n_ge_25}, max={ar_p.max():.2f})")
        ax.set_xlabel("Person Aspect Ratio (w / h) — full range (unclipped)")
        ax.set_ylabel("Count (log scale)")
        ax.legend(fontsize=8.5)
    ax.set_title("Person Aspect Ratio (Full Tail, Log Y)")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p6 = plots_dir / "06_occlusion_and_outliers.png"
    fig.savefig(p6, dpi=dpi)
    plt.close(fig)
    saved.append(p6)

    return saved


def _draw_annotated_sample(
    image_path: Path,
    img_boxes: pd.DataFrame,
    zoom_factor: int = 4,
    crop_context_px: int = 36,
) -> np.ndarray | None:
    """Draw person/ball bounding boxes and a zoomed inset crop around the smallest ball."""
    img = cv2.imread(str(image_path))
    if img is None:
        return None

    raw_img = img.copy()
    h_img, w_img = img.shape[:2]
    ball_rows = []

    for row in img_boxes.itertuples(index=False):
        x1 = int(round(max(0.0, row.x1 * w_img)))
        y1 = int(round(max(0.0, row.y1 * h_img)))
        x2 = int(round(min(float(w_img - 1), row.x2 * w_img)))
        y2 = int(round(min(float(h_img - 1), row.y2 * h_img)))

        if int(row.class_id) == 1:
            # Person: crisp green
            cv2.rectangle(img, (x1, y1), (x2, y2), (50, 220, 90), 2)
        else:
            # Ball: bright red box + outer yellow halo for visibility on long-shot frames
            cv2.rectangle(img, (max(0, x1 - 3), max(0, y1 - 3)), (min(w_img - 1, x2 + 3), min(h_img - 1, y2 + 3)), (0, 230, 255), 2)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 40, 255), 2)
            label = f"ball {row.w_px:.0f}x{row.h_px:.0f}px"
            cv2.putText(
                img,
                label,
                (max(4, x1 - 10), max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 230, 255),
                2,
                cv2.LINE_AA,
            )
            ball_rows.append((row, x1, y1, x2, y2))

    # Add 4x zoomed inset crop of the smallest ball in top-right corner
    if ball_rows:
        ball_rows.sort(key=lambda item: float(item[0].sqrt_area_px))
        b_row, bx1, by1, bx2, by2 = ball_rows[0]
        cx = (bx1 + bx2) // 2
        cy = (by1 + by2) // 2
        cx1 = max(0, cx - crop_context_px)
        cy1 = max(0, cy - crop_context_px)
        cx2 = min(w_img, cx + crop_context_px)
        cy2 = min(h_img, cy + crop_context_px)

        if cx2 > cx1 and cy2 > cy1:
            crop = raw_img[cy1:cy2, cx1:cx2].copy()
            # Draw exact ball box inside crop before zooming
            cv2.rectangle(crop, (bx1 - cx1, by1 - cy1), (bx2 - cx1, by2 - cy1), (0, 40, 255), 1)
            inset_w = min(w_img // 3, crop.shape[1] * zoom_factor)
            inset_h = min(h_img // 3, crop.shape[0] * zoom_factor)
            inset = cv2.resize(crop, (inset_w, inset_h), interpolation=cv2.INTER_NEAREST)
            margin = 12
            ix1 = w_img - inset_w - margin
            iy1 = margin
            img[iy1 : iy1 + inset_h, ix1 : ix1 + inset_w] = inset
            cv2.rectangle(img, (ix1, iy1), (ix1 + inset_w, iy1 + inset_h), (0, 230, 255), 2)
            cv2.putText(
                img,
                f"Ball {zoom_factor}x ({b_row.w_px:.1f}x{b_row.h_px:.1f}px)",
                (ix1 + 4, iy1 + inset_h + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 230, 255),
                2,
                cv2.LINE_AA,
            )

    return img


def generate_visual_samples(
    dataset_root: Path,
    images_df: pd.DataFrame,
    image_tags_df: pd.DataFrame,
    boxes_df: pd.DataFrame,
    samples_dir: Path,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Export stratified annotated sample images (train/valid only) for human label audit."""
    vis_cfg = cfg["visualization"]
    seed = int(vis_cfg.get("seed", 42))
    quotas: dict[str, int] = dict(vis_cfg.get("sample_quotas", {}))
    zoom_factor = int(vis_cfg.get("ball_crop_zoom", 4))
    crop_context_px = int(vis_cfg.get("ball_crop_context_px", 36))
    rng = np.random.default_rng(seed)

    samples_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale sample JPGs before writing fresh stratified set
    for old_jpg in samples_dir.glob("*.jpg"):
        old_jpg.unlink()

    # Keep held-out `test` split untouched from manual visual tuning/inspection
    pool = image_tags_df[image_tags_df["split"].isin(["train", "valid"])].merge(
        images_df[["split", "stem", "image_rel", "corrupted"]],
        on=["split", "stem"],
        how="left",
    )
    pool = pool[~pool["corrupted"].fillna(True)].copy()

    bucket_filters = {
        "tiny_ball": pool["ball_size_bin"] == "tiny",
        "ball_overlap_person": pool["has_ball"] & pool["ball_overlaps_person"],
        "standard_ball": pool["ball_size_bin"].isin(["small", "medium", "large"]) & (~pool["ball_overlaps_person"]),
        "no_ball": ~pool["has_ball"],
        "crowded_scene": pool["person_count_bin"] == "crowded",
        "outlier_case": pool["has_outlier"],
    }

    selected_keys: set[tuple[str, str]] = set()
    chosen_records: list[dict[str, Any]] = []

    for bucket_name, quota in quotas.items():
        if quota <= 0 or bucket_name not in bucket_filters:
            continue
        candidates = pool[bucket_filters[bucket_name]].copy()
        candidates = candidates[
            ~candidates.apply(lambda r: (str(r["split"]), str(r["stem"])) in selected_keys, axis=1)
        ]
        if candidates.empty:
            continue

        take = min(int(quota), len(candidates))
        chosen_idx = rng.choice(candidates.index.to_numpy(), size=take, replace=False)
        for idx in sorted(chosen_idx):
            row = candidates.loc[idx]
            key = (str(row["split"]), str(row["stem"]))
            selected_keys.add(key)
            chosen_records.append(
                {
                    "bucket": bucket_name,
                    "split": str(row["split"]),
                    "stem": str(row["stem"]),
                    "image_rel": str(row["image_rel"]),
                    "resolution": str(row["resolution"]),
                    "ball_count": int(row["ball_count"]),
                    "ball_size_bin": str(row["ball_size_bin"]),
                    "person_count": int(row["person_count"]),
                    "ball_overlaps_person": bool(row["ball_overlaps_person"]),
                    "has_outlier": bool(row["has_outlier"]),
                }
            )

    index_rows: list[dict[str, Any]] = []
    for order_idx, rec in enumerate(chosen_records, start=1):
        img_path = dataset_root / rec["image_rel"]
        img_boxes = boxes_df[(boxes_df["split"] == rec["split"]) & (boxes_df["stem"] == rec["stem"])]
        annotated = _draw_annotated_sample(
            image_path=img_path,
            img_boxes=img_boxes,
            zoom_factor=zoom_factor,
            crop_context_px=crop_context_px,
        )
        if annotated is None:
            continue

        # Header banner for quick visual context
        banner = (
            f"[{rec['bucket']}] {rec['split']} | {rec['resolution']} | "
            f"ball={rec['ball_count']} ({rec['ball_size_bin']}) | person={rec['person_count']}"
        )
        cv2.rectangle(annotated, (0, 0), (min(annotated.shape[1], 780), 30), (20, 20, 20), -1)
        cv2.putText(
            annotated,
            banner,
            (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        out_name = f"{order_idx:02d}_{rec['bucket']}_{rec['split']}_{rec['stem']}.jpg"
        cv2.imwrite(str(samples_dir / out_name), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        index_rows.append({"sample_file": out_name, **rec})

    samples_index_df = pd.DataFrame(index_rows)
    samples_index_df.to_csv(samples_dir / "samples_index.csv", index=False)
    return samples_index_df
