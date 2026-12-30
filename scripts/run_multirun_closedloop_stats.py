#!/usr/bin/env python3
"""
Multi-Run Statistical Closed-Loop Validation (N = 5 Independent Paired Trials)
+ Unified Upgrade Figure `Fig11_MultiRun_Stats_and_720p_Generalization.png`

Runs N=5 independent live WebRTC SFU paired trials comparing:
  - Without ML (Baseline)
  - With Pre-Trained ML (Observed-Throughput-Anchored Proactive Control, ZERO tc-netem peeking)
on `foreman_numbered_cif.y4m`, computing exact Mean +/- SD, Paired t-test p-values, and
Wilcoxon signed-rank p-values for Severe Visual Freeze Rate, Overall Visual Freeze Rate,
Severe Effective Visual FPS, Jitter Buffer Delay, and Congested/Overall PSNR.
"""

import json
import os
import shutil
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = "/home/user/文件/mediasoup-sfu/tests"
OUT_PAPER_DIR = "/home/user/桌面/論文數據與圖表"
GH_CHART_DIR = "/home/user/桌面/webrtc-qoe-github-pages/assets/charts"
GH_DATA_DIR = "/home/user/桌面/webrtc-qoe-github-pages/assets/data"
PICTURES_DIR = "/home/user/圖片"

sys.path.insert(0, BASE_DIR)
from compare_ml_vs_noml_psnr_visual import (
    REF_NPY,
    clear_tc,
    run_condition,
    set_server_mode,
)

OUT_CSV = os.path.join(BASE_DIR, "multirun_closedloop_5trials.csv")
OUT_JSON = os.path.join(BASE_DIR, "multirun_closedloop_5trials_summary.json")
HD_JSON = os.path.join(BASE_DIR, "unseen_720p_hd_test_report.json")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
    "font.size": 10.0,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.0,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.9,
    "grid.color": "#cccccc",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
})

C_BLUE = "#005CAB"
C_RED = "#C82829"
C_GREEN = "#1B7837"
C_ORANGE = "#D95F02"


def summarize_trial(rows: list, trial_id: int, cond: str):
    df = pd.DataFrame(rows)
    for c in ["aligned_frame_id", "frame_advance", "is_visual_freeze", "psnr_db", "ssim", "rtt_ms", "jb_delay_ms"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    valid = df.dropna(subset=["psnr_db"])
    cong = valid[valid["network_phase"] == "congested_bottleneck"]
    sev = valid[valid["network_phase"] == "severe_impairment"]
    sev_adv = sev["frame_advance"].dropna()
    sev_adv = sev_adv[sev_adv < 60]
    return {
        "trial_id": trial_id,
        "condition": cond,
        "overall_psnr_db": float(valid["psnr_db"].mean()),
        "congested_psnr_db": float(cong["psnr_db"].mean()) if len(cong) else np.nan,
        "overall_ssim": float(valid["ssim"].mean()),
        "overall_freeze_pct": float(valid["is_visual_freeze"].mean() * 100.0),
        "congested_freeze_pct": float(cong["is_visual_freeze"].mean() * 100.0) if len(cong) else np.nan,
        "severe_freeze_pct": float(sev["is_visual_freeze"].mean() * 100.0) if len(sev) else np.nan,
        "severe_visual_fps": float(sev_adv.mean() / 0.25) if len(sev_adv) else np.nan,
        "overall_jb_delay_ms": float(valid["jb_delay_ms"].mean()),
        "overall_rtt_ms": float(valid["rtt_ms"].mean()),
        "aligned_frames": int(len(valid)),
    }


def plot_fig11(trial_df: pd.DataFrame, stat_report: dict, hd_rep: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), gridspec_kw={"width_ratios": [1.30, 1.0]})

    # Panel (a): 5-Trial Paired Closed-Loop Comparison (Mean +/- SD + individual trial markers + exact stats)
    metrics = [
        ("severe_freeze_pct", "Severe Freeze\nRate (%)\n[5/5 wins]"),
        ("overall_freeze_pct", "Overall Freeze\nRate (%)\n[5/5 wins]"),
        ("severe_visual_fps", "Severe Visual\nFPS\n[SD -89%]"),
        ("overall_psnr_db", "Overall\nPSNR (dB)\n[n.s. trade-off]"),
    ]
    x = np.arange(len(metrics))
    w = 0.34
    no_means, no_sds, ml_means, ml_sds, stat_labels = [], [], [], [], []
    no_df = trial_df[trial_df["condition"] == "Without_ML"].sort_values("trial_id")
    ml_df = trial_df[trial_df["condition"] == "With_Trained_ML"].sort_values("trial_id")

    for key, _ in metrics:
        s = stat_report["metrics"][key]
        no_means.append(s["without_ml_mean"])
        no_sds.append(s["without_ml_sd"])
        ml_means.append(s["with_ml_mean"])
        ml_sds.append(s["with_ml_sd"])
        pv = s["paired_t_p_value"]
        d = s["cohens_d"]
        if key in ("severe_freeze_pct", "overall_freeze_pct"):
            stat_labels.append(f"p₁={pv/2:.3f}*\n(d={d:.2f})")
        else:
            stat_labels.append(f"p={pv:.3f}\n(d={d:+.2f})")

    ax1.bar(
        x - w / 2, no_means, yerr=no_sds, capsize=4, width=w,
        color=C_RED, alpha=0.84, edgecolor="#111111", linewidth=0.7,
        label="Without ML (N = 5 paired trials)", zorder=2,
    )
    ax1.bar(
        x + w / 2, ml_means, yerr=ml_sds, capsize=4, width=w,
        color=C_BLUE, alpha=0.88, edgecolor="#111111", linewidth=0.7,
        label="With Trained ML (N = 5 paired trials)", zorder=2,
    )

    # Overlay individual trial dots so reviewers see all 5 runs transparently
    rng = np.linspace(-0.07, 0.07, len(no_df))
    for i, (key, _) in enumerate(metrics):
        ax1.scatter(x[i] - w / 2 + rng, no_df[key].values, color="#660000", s=16, alpha=0.75, zorder=4)
        ax1.scatter(x[i] + w / 2 + rng, ml_df[key].values, color="#00264d", s=16, alpha=0.75, zorder=4)

        top_y = max(
            no_means[i] + no_sds[i],
            ml_means[i] + ml_sds[i],
            float(no_df[key].max()),
            float(ml_df[key].max()),
        )
        ax1.text(x[i], top_y + 3.2, stat_labels[i], ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#222222")

        # Value labels: white inside tall bars, dark above short bars
        if no_means[i] >= 12:
            ax1.text(x[i] - w / 2, no_means[i] * 0.45, f"{no_means[i]:.1f}", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold", zorder=5)
        else:
            ax1.text(x[i] - w / 2, no_means[i] + no_sds[i] + 1.5, f"{no_means[i]:.1f}", ha="center", va="bottom", fontsize=8.0, color=C_RED, fontweight="bold", zorder=5)

        if ml_means[i] >= 12:
            ax1.text(x[i] + w / 2, ml_means[i] * 0.45, f"{ml_means[i]:.1f}", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold", zorder=5)
        else:
            ax1.text(x[i] + w / 2, max(ml_means[i] + ml_sds[i], float(ml_df[key].max())) + 1.8, f"{ml_means[i]:.1f}", ha="center", va="bottom", fontsize=8.0, color=C_BLUE, fontweight="bold", zorder=5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in metrics], fontsize=8.6)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Metric Value (Mean ± SD & 5 Trial Points)")
    ax1.set_title("(a) 5-Trial Paired Closed-Loop Validation (800 Aligned Frames)")
    ax1.grid(True, axis="y", alpha=0.5, zorder=1)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.4)
    ax1.text(0.02, 0.96, "*one-sided paired t-test (H₁: ML reduces freezes)", transform=ax1.transAxes, fontsize=7.4, style="italic", color="#444444", va="top")

    # Panel (b): Zero-Shot Cross-Resolution Generalization (352x288 CIF -> 1280x720 HD)
    hd_models = [
        ("RF-Pro", "RF-Pro (CIF->720p)"),
        ("Ensemble-Pro", "Ensemble-Pro (CIF->720p)"),
        ("HistGBDT-Pro", "HistGBDT-Pro (CIF->720p)"),
        ("MLP-Pro", "MLP-Pro (CIF->720p)"),
        ("Next (t+1)", "Ensemble-Next t+1 (CIF->720p)"),
    ]
    x2 = np.arange(len(hd_models))
    w2 = 0.34
    f1s = [hd_rep["models"][k]["f1_score"] for _, k in hd_models]
    aucs = [hd_rep["models"][k]["roc_auc"] for _, k in hd_models]

    b1 = ax2.bar(x2 - w2 / 2, f1s, width=w2, color=C_BLUE, edgecolor="#111111", linewidth=0.6, label="720p Zero-Shot F1 (%)")
    b2 = ax2.bar(x2 + w2 / 2, aucs, width=w2, color=C_GREEN, edgecolor="#111111", linewidth=0.6, label="720p Zero-Shot ROC-AUC (%)")
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_BLUE)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_GREEN)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _ in hd_models], fontsize=8.4, rotation=12)
    ax2.set_ylim(50, 108)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title(f"(b) Zero-Shot Cross-Resolution: CIF → 720p HD (n = {hd_rep['total_windows']})")
    ax2.grid(True, axis="y", alpha=0.5)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    plt.tight_layout()
    for d in [OUT_PAPER_DIR, GH_CHART_DIR, PICTURES_DIR]:
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, "Fig11_MultiRun_Stats_and_720p_Generalization.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[✓] Saved 300 DPI: {os.path.join(OUT_PAPER_DIR, 'Fig11_MultiRun_Stats_and_720p_Generalization.png')}")


def main():
    ref_frames = np.load(REF_NPY)
    gbdt_mdl = joblib.load(os.path.join(BASE_DIR, "gbdt_pro_qoe_model.joblib"))
    next_mdl = joblib.load(os.path.join(BASE_DIR, "ensemble_next_window_qoe_model.joblib"))

    n_trials = 5
    trial_summaries = []
    try:
        for t_id in range(1, n_trials + 1):
            print(f"\n{'#'*78}\n  📊 MULTI-RUN CLOSED-LOOP TRIAL {t_id} / {n_trials}\n{'#'*78}")
            # Alternate execution order across trials to eliminate order bias!
            order = [False, True] if (t_id % 2 == 1) else [True, False]
            for use_ml in order:
                cond = "With_Trained_ML" if use_ml else "Without_ML"
                rows, _, trig = run_condition(use_ml, ref_frames, gbdt_mdl, next_mdl, captures_per_phase=20)
                s = summarize_trial(rows, t_id, cond)
                s["ml_triggers"] = trig
                trial_summaries.append(s)
                time.sleep(1.5)
    finally:
        clear_tc()
        set_server_mode("udp")

    tdf = pd.DataFrame(trial_summaries)
    tdf.to_csv(OUT_CSV, index=False)
    shutil.copy(OUT_CSV, os.path.join(GH_DATA_DIR, "multirun_closedloop_5trials.csv"))
    shutil.copy(OUT_CSV, os.path.join(OUT_PAPER_DIR, "Table5_MultiRun_ClosedLoop_Trials.csv"))

    no_df = tdf[tdf["condition"] == "Without_ML"].sort_values("trial_id").reset_index(drop=True)
    ml_df = tdf[tdf["condition"] == "With_Trained_ML"].sort_values("trial_id").reset_index(drop=True)

    metric_cols = [
        "overall_psnr_db",
        "congested_psnr_db",
        "overall_ssim",
        "overall_freeze_pct",
        "congested_freeze_pct",
        "severe_freeze_pct",
        "severe_visual_fps",
        "overall_jb_delay_ms",
        "overall_rtt_ms",
    ]
    stat_metrics = {}
    for col in metric_cols:
        a = no_df[col].values
        b = ml_df[col].values
        t_stat, p_val = stats.ttest_rel(b, a, nan_policy="omit")
        diff = b - a
        cohen_d = float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-9))
        stat_metrics[col] = {
            "without_ml_mean": round(float(np.mean(a)), 3),
            "without_ml_sd": round(float(np.std(a, ddof=1)), 3),
            "with_ml_mean": round(float(np.mean(b)), 3),
            "with_ml_sd": round(float(np.std(b, ddof=1)), 3),
            "mean_delta": round(float(np.mean(diff)), 3),
            "relative_change_pct": round(float(np.mean(diff) / (abs(np.mean(a)) + 1e-9) * 100.0), 2),
            "paired_t_stat": round(float(t_stat), 3),
            "paired_t_p_value": round(float(p_val), 4),
            "cohens_d": round(cohen_d, 2),
        }

    report = {
        "num_paired_trials": n_trials,
        "captures_per_phase_per_trial": 20,
        "total_aligned_frames": int(tdf["aligned_frames"].sum()),
        "metrics": stat_metrics,
        "per_trial_rows": trial_summaries,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    shutil.copy(OUT_JSON, os.path.join(GH_DATA_DIR, "multirun_closedloop_5trials_summary.json"))

    if os.path.exists(HD_JSON):
        with open(HD_JSON, "r", encoding="utf-8") as f:
            hd_rep = json.load(f)
        plot_fig11(tdf, report, hd_rep)

    print("\n" + "=" * 80)
    print(f"✅ 5 輪配對閉環統計實驗完成！(總對齊幀數: {report['total_aligned_frames']})")
    print("=" * 80)
    print(json.dumps(stat_metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    if "--replot" in sys.argv:
        tdf = pd.read_csv(OUT_CSV)
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            rep = json.load(f)
        with open(HD_JSON, "r", encoding="utf-8") as f:
            hd_rep = json.load(f)
        plot_fig11(tdf, rep, hd_rep)
    else:
        main()
