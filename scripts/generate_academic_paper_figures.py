#!/usr/bin/env python3
"""
Generate Pure IEEE/ACM Journal-Style Academic Curve Figures & Tables (v2 - Verified Leak-Free Edition)
- Pure serif academic typography (DejaVu Serif / Times New Roman), muted colorblind-safe IEEE palette, 300 DPI
- Zero post-hoc synthetic reconstruction: plotted directly from verified per-SSRC datasets:
  * Training / CV corpus: transport_qoe_dataset.csv (n=1,152; foreman_cif.y4m + bus_cif.y4m; real UDP vs. TCP)
  * Blind Holdout corpus: unseen_football_holdout_dataset.csv (n=384; unseen football_cif.y4m)
- Outputs Fig1–Fig6 + Table1–Table2 to `/home/user/桌面/論文數據與圖表/` and syncs to GitHub Pages `assets/charts/`.
"""

import json
import os
import shutil
import sys
import warnings

warnings.filterwarnings("ignore")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

BASE_DIR = "/home/user/文件/mediasoup-sfu/tests"
OUT_DIR = "/home/user/桌面/論文數據與圖表"
GH_CHART_DIR = "/home/user/桌面/webrtc-qoe-github-pages/assets/charts"
PICTURES_DIR = "/home/user/圖片"

sys.path.insert(0, BASE_DIR)
from train_enhanced_qoe_models import BASE_FEATURES, PRO_FEATURES, engineer_features

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(GH_CHART_DIR, exist_ok=True)
os.makedirs(PICTURES_DIR, exist_ok=True)

# Strict IEEE / ACM publication styling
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
    "axes.unicode_minus": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.spines.top": True,
    "axes.spines.right": True,
})

# Colorblind-safe muted IEEE academic palette (Okabe-Ito inspired)
C_BLUE = "#005CAB"
C_RED = "#C82829"
C_GREEN = "#1B7837"
C_ORANGE = "#D95F02"
C_PURPLE = "#6A3D9A"
C_TEAL = "#008080"
C_GRAY = "#555555"

PHASE_ORDER = ["good_wan", "moderate_loss_jitter", "congested_bottleneck", "severe_impairment"]
PHASE_LABELS = ["Good WAN\n(0% loss)", "Moderate\n(2% loss)", "Congested\n(5% loss)", "Severe\n(9% loss)"]
PHASE_SHADES = [("#edf7ed", "Good WAN"), ("#fff8e1", "Moderate"), ("#fff0e0", "Congested"), ("#fdecea", "Severe")]

FEATURE_NAMES_EN = {
    "rtt_ms": "Round-Trip Time (RTT)",
    "rx_bitrate_kbps": "Received Bitrate",
    "packets_lost_delta": "Packets Lost",
    "packet_loss_rate_pct": "Packet Loss Rate",
    "retransmitted_packets_delta": "RTX Packets",
    "jitter_ms": "Inter-arrival Jitter",
    "jitter_buffer_delay_ms": "Jitter Buffer Delay",
    "nack_delta": "NACK Count",
    "pli_delta": "PLI Requests",
    "frames_dropped_delta": "Dropped Frames",
}


def save_fig(fig, filename: str):
    p_out = os.path.join(OUT_DIR, filename)
    fig.savefig(p_out, dpi=300, bbox_inches="tight")
    shutil.copy(p_out, os.path.join(GH_CHART_DIR, filename))
    shutil.copy(p_out, os.path.join(PICTURES_DIR, filename))
    plt.close(fig)
    print(f"[Saved 300 DPI] {p_out}")


def add_phase_step_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    phase_rank = {p: i for i, p in enumerate(PHASE_ORDER)}
    df["phase_idx"] = df["network_phase"].map(phase_rank)
    df["step_in_phase"] = df.groupby(["run_id", "transport_mode", "network_phase", "user_id", "stream_ssrc"]).cumcount()
    n_per_phase = int(df["step_in_phase"].max()) + 1
    df["global_step"] = df["phase_idx"] * n_per_phase + df["step_in_phase"]
    df["elapsed_est_s"] = df["global_step"] * 1.5
    return df, n_per_phase


# =============================================================================
# FIG 1: Multi-Panel Time-Series Telemetry & Unseen Prediction Curves
# =============================================================================
def plot_fig1_timeseries(df_train: pd.DataFrame, df_hold: pd.DataFrame, probs_hold: np.ndarray):
    df_h = df_hold.copy()
    df_h["pred_prob"] = probs_hold * 100.0
    df_h, n_step = add_phase_step_index(df_h)
    seg_s = n_step * 1.5  # 12s per phase (8 samples * 1.5s)

    fig, axs = plt.subplots(4, 1, figsize=(8.8, 9.6), sharex=True)

    for ax in axs:
        for i, (col, lbl) in enumerate(PHASE_SHADES):
            ax.axvspan(i * seg_s - 0.75, (i + 1) * seg_s - 0.75, color=col, alpha=0.55, zorder=0)
            if ax == axs[0]:
                ax.text(
                    (i + 0.5) * seg_s - 0.75,
                    1.03,
                    lbl,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=9.2,
                    fontweight="bold",
                    color="#333333",
                )
        for i in range(1, 4):
            ax.axvline(i * seg_s - 0.75, color="#888888", linestyle=":", linewidth=0.9, zorder=1)
        ax.grid(True, alpha=0.5, zorder=1)

    def plot_band(ax, sub, col_name, color, label, ls="-", marker="o"):
        g = sub.groupby("elapsed_est_s")[col_name].agg(["mean", "std"]).reset_index()
        x = g["elapsed_est_s"].values
        m = g["mean"].values
        s = g["std"].fillna(0).values
        ax.plot(x, m, color=color, linestyle=ls, marker=marker, markersize=3.2, linewidth=1.6, label=label, zorder=3)
        ax.fill_between(x, np.maximum(0, m - 0.5 * s), m + 0.5 * s, color=color, alpha=0.14, zorder=2)

    udp = df_h[df_h["transport_mode"] == "UDP_Standard"]
    tcp = df_h[df_h["transport_mode"] == "TCP_Fallback"]

    # (a) Received Bitrate & Decoded FPS
    ax1 = axs[0]
    ax1_r = ax1.twinx()
    plot_band(ax1, udp, "rx_bitrate_kbps", C_BLUE, "UDP Bitrate (kbps)", ls="-", marker="o")
    plot_band(ax1, tcp, "rx_bitrate_kbps", C_RED, "TCP Bitrate (kbps)", ls="--", marker="s")
    g_uf = udp.groupby("elapsed_est_s")["fps"].mean()
    g_tf = tcp.groupby("elapsed_est_s")["fps"].mean()
    ax1_r.plot(g_uf.index, g_uf.values, color=C_GREEN, linestyle="-.", linewidth=1.5, label="UDP FPS")
    ax1_r.plot(g_tf.index, g_tf.values, color=C_ORANGE, linestyle=":", linewidth=1.6, label="TCP FPS")
    ax1.set_ylabel("Bitrate (kbps)")
    ax1_r.set_ylabel("Frame Rate (FPS)", color="#222222")
    ax1_r.set_ylim(-1, 35)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, frameon=True, framealpha=0.92)
    ax1.text(0.01, 0.88, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=10.5)

    # (b) RTT (log scale) & Jitter
    ax2 = axs[1]
    ax2_r = ax2.twinx()
    plot_band(ax2, udp, "rtt_ms", C_BLUE, "UDP RTT (ms)", ls="-", marker="o")
    plot_band(ax2, tcp, "rtt_ms", C_RED, "TCP RTT (ms)", ls="--", marker="s")
    ax2.set_yscale("log")
    ax2.set_ylabel("RTT (ms, log)")
    g_uj = udp.groupby("elapsed_est_s")["jitter_ms"].mean()
    g_tj = tcp.groupby("elapsed_est_s")["jitter_ms"].mean()
    ax2_r.plot(g_uj.index, g_uj.values, color=C_TEAL, linestyle="-.", linewidth=1.4, label="UDP Jitter (ms)")
    ax2_r.plot(g_tj.index, g_tj.values, color=C_PURPLE, linestyle=":", linewidth=1.5, label="TCP Jitter (ms)")
    ax2_r.set_ylabel("Jitter (ms)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=True, framealpha=0.92)
    ax2.text(0.01, 0.08, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=10.5)

    # (c) Jitter Buffer Delay & VP8 QP
    ax3 = axs[2]
    ax3_r = ax3.twinx()
    plot_band(ax3, udp, "jitter_buffer_delay_ms", C_BLUE, "UDP JB Delay (ms)", ls="-", marker="o")
    plot_band(ax3, tcp, "jitter_buffer_delay_ms", C_RED, "TCP JB Delay (ms)", ls="--", marker="s")
    g_uq = udp.groupby("elapsed_est_s")["avg_qp"].mean()
    g_tq = tcp.groupby("elapsed_est_s")["avg_qp"].mean()
    ax3_r.plot(g_uq.index, g_uq.values, color=C_GREEN, linestyle="-.", linewidth=1.4, label="UDP Avg. QP")
    ax3_r.plot(g_tq.index, g_tq.values, color=C_ORANGE, linestyle=":", linewidth=1.5, label="TCP Avg. QP")
    ax3.set_ylabel("JB Delay (ms)")
    ax3_r.set_ylabel("VP8 Quant. Param. (QP)")
    ax3_r.set_ylim(0, 125)
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=True, framealpha=0.92)
    ax3.text(0.01, 0.08, "(c)", transform=ax3.transAxes, fontweight="bold", fontsize=10.5)

    # (d) Actual Freeze Incidence vs Ensemble-Pro Predicted Freeze Probability (Unseen football_cif.y4m)
    ax4 = axs[3]
    u_act = udp.groupby("elapsed_est_s")["playback_freeze_label"].mean() * 100.0
    u_prd = udp.groupby("elapsed_est_s")["pred_prob"].mean()
    t_act = tcp.groupby("elapsed_est_s")["playback_freeze_label"].mean() * 100.0
    t_prd = tcp.groupby("elapsed_est_s")["pred_prob"].mean()

    ax4.step(u_act.index, u_act.values, where="mid", color=C_BLUE, linewidth=1.8, label="UDP Empirical Freeze Rate (%)")
    ax4.plot(u_prd.index, u_prd.values, color=C_BLUE, linestyle="--", marker="o", markersize=3.5, linewidth=1.5, label="UDP Predicted Freeze Prob. (%)")
    ax4.step(t_act.index, t_act.values, where="mid", color=C_RED, linewidth=1.8, alpha=0.85, label="TCP Empirical Freeze Rate (%)")
    ax4.plot(t_prd.index, t_prd.values, color=C_RED, linestyle="--", marker="s", markersize=3.5, linewidth=1.5, alpha=0.85, label="TCP Predicted Freeze Prob. (%)")
    ax4.set_ylim(-5, 108)
    ax4.set_ylabel("Freeze Rate / Prob. (%)")
    ax4.set_xlabel("Active Sampling Timeline Across Network Regimes (s) — Unseen Video Holdout (football_cif.y4m)")
    ax4.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92)
    ax4.text(0.01, 0.08, "(d)", transform=ax4.transAxes, fontweight="bold", fontsize=10.5)

    plt.tight_layout()
    save_fig(fig, "Fig1_Telemetry_TimeSeries.png")


# =============================================================================
# FIG 2: IEEE ROC & Precision-Recall Curves (Unseen Holdout + Hard-Regime-Only)
# =============================================================================
def plot_fig2_roc_pr(df_hold: pd.DataFrame, model_probs: dict, p_next: np.ndarray, y_next: np.ndarray):
    y = df_hold["playback_freeze_label"].astype(int).values
    hard_mask = df_hold["network_phase"].isin(["congested_bottleneck", "severe_impairment"]).values

    # Traditional rule scores
    s_jitter = np.clip(df_hold["jitter_ms"].values / 150.0, 0, 1)
    s_rtt = np.clip(df_hold["rtt_ms"].values / 2000.0, 0, 1)
    s_loss = np.clip(df_hold["packet_loss_rate_pct"].values / 20.0, 0, 1)

    curves = [
        ("RF-Pro (RF+ET)", y, model_probs["RF-Pro"], C_BLUE, "-", 2.0),
        ("Ensemble-Pro (RF+ET+GBDT)", y, model_probs["Ensemble-Pro"], C_RED, "--", 2.0),
        ("Ensemble-Next (t -> t+1)", y_next, p_next, C_GREEN, "-.", 1.9),
        ("HistGBDT-Pro", y, model_probs["HistGBDT-Pro"], C_TEAL, ":", 1.8),
        ("MLP-Pro (Deep NN)", y, model_probs["MLP-Pro"], C_PURPLE, "-", 1.5),
        ("Ensemble-Pro [Hard Regimes Only]", y[hard_mask], model_probs["Ensemble-Pro"][hard_mask], C_ORANGE, "--", 1.7),
        ("Baseline: Jitter Threshold", y, s_jitter, "#777777", "-.", 1.3),
        ("Baseline: RTT Threshold", y, s_rtt, "#999999", ":", 1.3),
        ("Baseline: Loss Threshold", y, s_loss, "#bbbbbb", ":", 1.2),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7))

    # Panel (a): ROC Curves
    for lbl, yt, yp, col, ls, lw in curves:
        fpr, tpr, _ = roc_curve(yt, yp)
        auc = roc_auc_score(yt, yp)
        ax1.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AUC = {auc:.3f})")
    ax1.plot([0, 1], [0, 1], color="#333333", linestyle=":", linewidth=0.9, alpha=0.6)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.03)
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (TPR)")
    ax1.set_title("(a) ROC Curves on Unseen Video Holdout (n = 384)")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.8)

    # Panel (b): Precision-Recall Curves
    for lbl, yt, yp, col, ls, lw in curves:
        prec, rec, _ = precision_recall_curve(yt, yp)
        ap = average_precision_score(yt, yp)
        ax2.plot(rec, prec, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} (AP = {ap:.3f})")
    base_rate = y.mean()
    ax2.axhline(base_rate, color="#333333", linestyle=":", linewidth=0.9, alpha=0.6, label=f"No-Skill Prevalence ({base_rate:.3f})")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.04)
    ax2.set_xlabel("Recall (Sensitivity)")
    ax2.set_ylabel("Precision (PPV)")
    ax2.set_title("(b) Precision–Recall Curves on Unseen Video Holdout")
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.6)

    plt.tight_layout()
    save_fig(fig, "Fig2_ROC_Curves_RF_MLP.png")


# =============================================================================
# FIG 3: Clean IEEE Confusion Matrices (6-Fold Stream CV vs Unseen Blind Holdout)
# =============================================================================
def plot_fig3_confusion(train_rep: dict, cm_holdout: np.ndarray):
    cm_cv = np.array(train_rep["current_window_6fold_stream_cv"]["Ensemble-Pro (RF+ET+GBDT)"]["confusion_matrix"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.9))
    for ax, cm, title in [
        (ax1, cm_cv, "(a) 6-Fold Stream-Grouped CV (n = 1,152)"),
        (ax2, cm_holdout, "(b) Unseen Video Blind Holdout (n = 384)"),
    ]:
        cm_norm = cm / cm.sum(axis=1, keepdims=True) * 100.0
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Predicted\nSmooth (0)", "Predicted\nFreeze (1)"])
        ax.set_yticklabels(["Actual\nSmooth (0)", "Actual\nFreeze (1)"])
        ax.set_title(title, fontsize=10.5)
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = cm_norm[i, j]
                ax.text(
                    j,
                    i,
                    f"{val}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    fontweight="bold",
                    color="white" if pct > 55 else "#111111",
                )

    plt.tight_layout()
    save_fig(fig, "Fig3_Confusion_Matrices.png")


# =============================================================================
# FIG 4: Real UDP vs. TCP Feature Importance Shift + Cross-Transport F1
# =============================================================================
def plot_fig4_feature_shift(train_rep: dict):
    ta = train_rep["transport_aware_shift"]
    udp_imp = ta["mode_feature_importances_pct"]["UDP_Standard"]
    tcp_imp = ta["mode_feature_importances_pct"]["TCP_Fallback"]

    # Sort by mean importance
    feats = sorted(BASE_FEATURES, key=lambda c: 0.5 * (udp_imp[c] + tcp_imp[c]))
    y_pos = np.arange(len(feats))
    h = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.6), gridspec_kw={"width_ratios": [1.75, 1.0]})

    ax1.barh(y_pos - h / 2, [udp_imp[c] for c in feats], height=h, color=C_BLUE, edgecolor="#111111", linewidth=0.5, label="UDP_Standard (n = 576)")
    ax1.barh(y_pos + h / 2, [tcp_imp[c] for c in feats], height=h, color=C_RED, edgecolor="#111111", linewidth=0.5, hatch="//", alpha=0.88, label="TCP_Fallback (n = 576)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([FEATURE_NAMES_EN[c] for c in feats])
    ax1.set_xlabel("Normalized Feature Importance (%)")
    ax1.set_title("(a) Feature Importance Shift: Real UDP vs. TCP")
    ax1.grid(True, axis="x", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    f1_loss = ta["tcp_f1_loss_only_model_pct"]
    f1_ta = ta["tcp_f1_transport_aware_ensemble_pct"]
    bars = ax2.bar(
        ["Loss/NACK-Only\n(UDP -> TCP)", "Transport-Aware\nEnsemble (TCP)"],
        [f1_loss, f1_ta],
        color=["#9e9e9e", C_GREEN],
        edgecolor="#111111",
        linewidth=0.7,
        width=0.45,
    )
    for b in bars:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10.5)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Freeze Detection F1-Score on TCP (%)")
    ax2.set_title("(b) Cross-Transport Generalization")
    ax2.grid(True, axis="y", alpha=0.5)

    plt.tight_layout()
    save_fig(fig, "Fig4_Feature_Importance_Shift.png")


# =============================================================================
# FIG 5: UDP vs. TCP Degradation Curves Across 4 Network Regimes (Mean +/- 95% CI)
# =============================================================================
def plot_fig5_regime_curves(df_train: pd.DataFrame):
    df = df_train.copy()
    x = np.arange(len(PHASE_ORDER))

    def stats_by_phase(mode: str, col: str, scale: float = 1.0):
        means, cis = [], []
        for ph in PHASE_ORDER:
            s = df[(df["transport_mode"] == mode) & (df["network_phase"] == ph)][col].dropna() * scale
            means.append(s.mean())
            cis.append(1.96 * s.std(ddof=1) / np.sqrt(max(1, len(s))))
        return np.array(means), np.array(cis)

    fig, axs = plt.subplots(2, 2, figsize=(9.8, 6.8), sharex=True)

    panels = [
        (axs[0, 0], "rtt_ms", 1.0, "Round-Trip Time (ms, log scale)", "(a) End-to-End RTT Inflation", True),
        (axs[0, 1], "jitter_ms", 1.0, "Inter-arrival Jitter (ms)", "(b) Network Jitter Escalation", False),
        (axs[1, 0], "fps", 1.0, "Decoded Frame Rate (FPS)", "(c) Decoded Frame Rate Degradation", False),
        (axs[1, 1], "playback_freeze_label", 100.0, "Playback Freeze Incidence (%)", "(d) Freeze Rate Divergence (TCP HOL Blocking)", False),
    ]

    for ax, col, sc, ylabel, title, use_log in panels:
        um, uc = stats_by_phase("UDP_Standard", col, sc)
        tm, tc = stats_by_phase("TCP_Fallback", col, sc)

        ax.plot(x, um, color=C_BLUE, marker="o", linewidth=2.0, markersize=6, label="UDP_Standard (n = 576)")
        ax.fill_between(x, np.maximum(1e-2 if use_log else 0, um - uc), um + uc, color=C_BLUE, alpha=0.15)
        ax.plot(x, tm, color=C_RED, marker="s", linestyle="--", linewidth=2.0, markersize=6, label="TCP_Fallback (n = 576)")
        ax.fill_between(x, np.maximum(1e-2 if use_log else 0, tm - tc), tm + tc, color=C_RED, alpha=0.15)

        if use_log:
            ax.set_yscale("log")
        if col == "fps":
            ax.set_ylim(0, 34)
        if col == "playback_freeze_label":
            ax.set_ylim(-4, 102)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks(x)
        ax.set_xticklabels(PHASE_LABELS)
        ax.grid(True, alpha=0.5)
        ax.legend(loc="best", frameon=True, framealpha=0.92)

    plt.tight_layout()
    save_fig(fig, "Fig5_Transport_Degradation_Curves.png")


# =============================================================================
# FIG 6: Probability Calibration Curve & Threshold Sensitivity Curves (Unseen Holdout)
# =============================================================================
def plot_fig6_calibration_threshold(y_true: np.ndarray, model_probs: dict, cal_th: float):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.5))

    # Panel (a): Reliability / Calibration Curve
    ax1.plot([0, 1], [0, 1], color="#333333", linestyle=":", linewidth=1.1, label="Perfect Calibration")
    cal_specs = [
        ("Ensemble-Pro", "Ensemble-Pro", C_RED, "-", "s"),
        ("RF-Pro", "RF-Pro (RF+ET)", C_BLUE, "--", "o"),
        ("HistGBDT-Pro", "HistGBDT-Pro", C_TEAL, "-.", "^"),
        ("MLP-Pro", "MLP-Pro", C_PURPLE, ":", "d"),
    ]
    for key, disp, col, ls, mk in cal_specs:
        prob = model_probs[key]
        bs = brier_score_loss(y_true, prob)
        frac_pos, mean_pred = calibration_curve(y_true, prob, n_bins=8, strategy="quantile")
        ax1.plot(mean_pred, frac_pos, color=col, linestyle=ls, marker=mk, markersize=5, linewidth=1.8, label=f"{disp} (Brier = {bs:.3f})")

    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.04)
    ax1.set_xlabel("Mean Predicted Freeze Probability")
    ax1.set_ylabel("Empirical Freeze Frequency")
    ax1.set_title("(a) Probability Calibration Curve (Unseen Holdout)")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.3)

    # Panel (b): Threshold Sensitivity Curves for Ensemble-Pro
    ths = np.linspace(0.05, 0.95, 91)
    p_ens = model_probs["Ensemble-Pro"]
    accs, precs, recs, f1s = [], [], [], []
    for t in ths:
        yp = (p_ens >= t).astype(int)
        accs.append(accuracy_score(y_true, yp) * 100)
        precs.append(precision_score(y_true, yp, zero_division=0) * 100)
        recs.append(recall_score(y_true, yp, zero_division=0) * 100)
        f1s.append(f1_score(y_true, yp, zero_division=0) * 100)

    ax2.plot(ths, f1s, color=C_RED, linewidth=2.2, label="F1-Score (%)")
    ax2.plot(ths, precs, color=C_BLUE, linestyle="--", linewidth=1.7, label="Precision (%)")
    ax2.plot(ths, recs, color=C_GREEN, linestyle="-.", linewidth=1.7, label="Recall (%)")
    ax2.plot(ths, accs, color=C_GRAY, linestyle=":", linewidth=1.6, label="Accuracy (%)")
    ax2.axvline(cal_th, color="#222222", linestyle="--", linewidth=1.2, label=f"Frozen CV Threshold ($\\tau^*$ = {cal_th:.2f})")
    ax2.set_xlim(0.05, 0.95)
    ax2.set_ylim(50, 103)
    ax2.set_xlabel("Decision Threshold ($\\tau$)")
    ax2.set_ylabel("Performance Metric (%)")
    ax2.set_title("(b) Decision Threshold Sensitivity (Ensemble-Pro)")
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.2)

    plt.tight_layout()
    save_fig(fig, "Fig6_Calibration_Threshold_Curves.png")


# =============================================================================
# TABLES: Clean CSV Academic Tables
# =============================================================================
def export_tables(df_train: pd.DataFrame, train_rep: dict, hold_rep: dict):
    # Table 1: Descriptive Statistics by Transport Mode & Network Phase
    rows = []
    for mode in ["UDP_Standard", "TCP_Fallback"]:
        for ph in PHASE_ORDER:
            sub = df_train[(df_train["transport_mode"] == mode) & (df_train["network_phase"] == ph)]
            rows.append({
                "Transport_Mode": mode,
                "Network_Phase": ph,
                "N_Windows": len(sub),
                "RTT_ms_Mean_SD": f"{sub['rtt_ms'].mean():.1f} ± {sub['rtt_ms'].std():.1f}",
                "Bitrate_kbps_Mean": round(sub["rx_bitrate_kbps"].mean(), 1),
                "Loss_Rate_pct_Mean": round(sub["packet_loss_rate_pct"].mean(), 2),
                "Jitter_ms_Mean": round(sub["jitter_ms"].mean(), 1),
                "JB_Delay_ms_Mean": round(sub["jitter_buffer_delay_ms"].mean(), 1),
                "FPS_Mean": round(sub["fps"].mean(), 2),
                "Avg_QP_Mean": round(sub["avg_qp"].mean(), 1),
                "Freeze_Rate_pct": round(sub["playback_freeze_label"].mean() * 100, 2),
            })
    t1 = pd.DataFrame(rows)
    t1.to_csv(os.path.join(OUT_DIR, "Table1_Descriptive_Statistics.csv"), index=False)

    # Table 2: Unified Model Performance Across CV, Cross-Video LORO, and Unseen Blind Holdout
    t2_rows = []
    for eval_lbl, sec in [
        ("6-Fold Stream CV (t->t, n=1152)", train_rep["current_window_6fold_stream_cv"]),
        ("Cross-Video LORO (t->t, n=1152)", train_rep["current_window_cross_video_loro"]),
        ("6-Fold Stream CV (t->t+1, n=1056)", train_rep["next_window_t1_6fold_stream_cv"]),
        ("Unseen Football Holdout (t->t, n=384)", hold_rep["current_window_models"]),
    ]:
        for m_name, v in sec.items():
            t2_rows.append({
                "Evaluation_Protocol": eval_lbl,
                "Model": m_name,
                "Accuracy_pct": v["accuracy"],
                "Precision_pct": v["precision"],
                "Recall_pct": v["recall"],
                "F1_Score_pct": v["f1_score"],
                "ROC_AUC_pct": v["roc_auc"],
                "PR_AUC_pct": v.get("pr_auc"),
            })
    v_next = hold_rep["next_window_t1_ensemble"]
    t2_rows.append({
        "Evaluation_Protocol": "Unseen Football Holdout (t->t+1, n=336)",
        "Model": "Ensemble-Next (RF+ET+GBDT)",
        "Accuracy_pct": v_next["accuracy"],
        "Precision_pct": v_next["precision"],
        "Recall_pct": v_next["recall"],
        "F1_Score_pct": v_next["f1_score"],
        "ROC_AUC_pct": v_next["roc_auc"],
        "PR_AUC_pct": v_next.get("pr_auc"),
    })
    t2 = pd.DataFrame(t2_rows)
    t2.to_csv(os.path.join(OUT_DIR, "Table2_Model_Performance_Metrics.csv"), index=False)
    print(f"[Saved Tables] Table1 & Table2 -> {OUT_DIR}")


def main():
    df_train_raw = pd.read_csv(os.path.join(BASE_DIR, "transport_qoe_dataset.csv"))
    df_hold_raw = pd.read_csv(os.path.join(BASE_DIR, "unseen_football_holdout_dataset.csv"))

    df_train = engineer_features(df_train_raw)
    df_hold = engineer_features(df_hold_raw)

    with open(os.path.join(BASE_DIR, "transport_qoe_ml_evaluation_report.json"), "r", encoding="utf-8") as f:
        train_rep = json.load(f)
    with open(os.path.join(BASE_DIR, "unseen_football_test_report.json"), "r", encoding="utf-8") as f:
        hold_rep = json.load(f)

    X_hold = df_hold[PRO_FEATURES]
    y_hold = df_hold["playback_freeze_label"].astype(int).values
    df_hold_next = df_hold.dropna(subset=["next_freeze_label"]).reset_index(drop=True)
    X_hold_next = df_hold_next[PRO_FEATURES]
    y_hold_next = df_hold_next["next_freeze_label"].astype(int).values

    # Load saved .joblib models directly
    model_probs = {
        "Ensemble-Pro": joblib.load(os.path.join(BASE_DIR, "ensemble_pro_qoe_model.joblib")).predict_proba(X_hold)[:, 1],
        "RF-Pro": joblib.load(os.path.join(BASE_DIR, "rf_pro_qoe_model.joblib")).predict_proba(X_hold)[:, 1],
        "HistGBDT-Pro": joblib.load(os.path.join(BASE_DIR, "gbdt_pro_qoe_model.joblib")).predict_proba(X_hold)[:, 1],
        "MLP-Pro": joblib.load(os.path.join(BASE_DIR, "mlp_pro_qoe_model.joblib")).predict_proba(X_hold)[:, 1],
    }
    p_next = joblib.load(os.path.join(BASE_DIR, "ensemble_next_window_qoe_model.joblib")).predict_proba(X_hold_next)[:, 1]

    cal_th = train_rep["current_window_cross_video_loro"]["Ensemble-Pro (RF+ET+GBDT)"]["mean_calibrated_threshold"]
    cm_holdout = confusion_matrix(y_hold, (model_probs["Ensemble-Pro"] >= cal_th).astype(int))

    plot_fig1_timeseries(df_train, df_hold, model_probs["Ensemble-Pro"])
    plot_fig2_roc_pr(df_hold, model_probs, p_next, y_hold_next)
    plot_fig3_confusion(train_rep, cm_holdout)
    plot_fig4_feature_shift(train_rep)
    plot_fig5_regime_curves(df_train)
    plot_fig6_calibration_threshold(y_hold, model_probs, cal_th)
    export_tables(df_train, train_rep, hold_rep)

    print("\n✅ All 6 IEEE/ACM academic paper figures + 2 CSV tables generated successfully!")


if __name__ == "__main__":
    main()
