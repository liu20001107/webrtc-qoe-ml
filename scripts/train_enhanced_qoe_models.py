#!/usr/bin/env python3
"""
Leak-Free Transport-Aware WebRTC QoE Model Training & Evaluation Suite (v3 Pro)

Trained exclusively on the calibrated per-SSRC `transport_qoe_dataset.csv` (1,152 stream windows,
2 independent video runs: foreman_cif.y4m & bus_cif.y4m, real UDP_Standard vs TCP_Fallback).

Design guarantees:
1. ZERO target leakage: never uses fps, avg_inter_frame_delay_ms, frames_decoded_delta,
   avg_decode_time_ms, freeze_*, or NaN-cheat indicators.
2. Strictly causal (past-only) scale-invariant transport & jitter-buffer feature engineering
   per individual SSRC stream (packets/sec normalized by dt_sec, log-compressed delays,
   relative-to-baseline inflation/drop ratios, causal EMA-3 / rolling-3 / delta / lag-1).
3. Rigorous nested validation:
   - 6-Fold Stream-Grouped CV (StratifiedGroupKFold by stream_group; same stream never spans train/test)
   - Cross-Video Leave-One-Run-Out CV (Train on Foreman -> Test on Bus, and vice versa)
   - Optimal F1 probability threshold calibrated strictly inside inner training folds (zero test leakage).
4. Evaluates both Current-Window Detection (t -> t) and Next-Window Proactive Forecasting (t -> t+1).
5. Saves production-ready joblib models + JSON report + 300 DPI publication charts.
"""

import json
import os
import shutil
import time
import warnings

warnings.filterwarnings("ignore")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

# Configure CJK font
font_names = [f.name for f in fm.fontManager.ttflist]
for f in ["Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK SC", "Droid Sans Fallback", "DejaVu Sans"]:
    if f in font_names:
        plt.rcParams["font.sans-serif"] = [f] + plt.rcParams["font.sans-serif"]
        break
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = "/home/user/文件/mediasoup-sfu/tests"
PAGES_DIR = "/home/user/桌面/webrtc-qoe-github-pages"
DATASET_CSV = os.path.join(BASE_DIR, "transport_qoe_dataset.csv")

OUTPUT_CHARTS_DIR = os.path.join(BASE_DIR, "output_charts")
PAGES_CHARTS_DIR = os.path.join(PAGES_DIR, "assets/charts")
PAGES_MODELS_DIR = os.path.join(PAGES_DIR, "models")
PAGES_DATA_DIR = os.path.join(PAGES_DIR, "assets/data")
PICTURES_DIR = "/home/user/圖片"
DESKTOP_DIR = "/home/user/桌面"

for d in [OUTPUT_CHARTS_DIR, PAGES_CHARTS_DIR, PAGES_MODELS_DIR, PAGES_DATA_DIR, PICTURES_DIR]:
    os.makedirs(d, exist_ok=True)

# 10 base features (kept compatible with live inference / compare_with_and_without_ml.py)
BASE_FEATURES = [
    "rtt_ms",
    "rx_bitrate_kbps",
    "packets_lost_delta",
    "packet_loss_rate_pct",
    "retransmitted_packets_delta",
    "jitter_ms",
    "jitter_buffer_delay_ms",
    "nack_delta",
    "pli_delta",
    "frames_dropped_delta",
]

# 45 strictly causal, scale-invariant transport & jitter-buffer features (ZERO playback-layer leakage)
PRO_FEATURES = [
    "pkts_rx_per_sec",
    "pkts_lost_per_sec",
    "packet_loss_rate_pct",
    "retx_per_sec",
    "retransmission_ratio_pct",
    "jitter_buffer_headroom_ms",
    "nack_per_sec",
    "pli_delta",
    "frames_dropped_delta",
    "bytes_per_pkt",
    "is_tcp_transport",
    "log_rtt",
    "log_jitter",
    "log_jb_delay",
    "log_bitrate",
    "rtt_inflation_ratio",
    "bitrate_drop_ratio",
    "pps_drop_ratio",
    "jitter_inflation_ratio",
    "jb_inflation_ratio",
    "log_rtt_ema3",
    "log_rtt_delta",
    "bw_ratio_ema3",
    "bw_ratio_delta",
    "pps_ratio_ema3",
    "pps_ratio_delta",
    "log_jit_ema3",
    "log_jit_delta",
    "log_jbd_ema3",
    "log_jbd_delta",
    "nack_ps_ema3",
    "loss_pct_ema3",
    "bw_ratio_min3",
    "pps_ratio_min3",
    "log_rtt_max3",
    "jb_target_gap",
    "jb_target_ratio",
    "unrecovered_loss_ps",
    "congestion_pressure",
    "bw_to_rtt_efficiency",
    "bitrate_drop_ratio_lag1",
    "pps_drop_ratio_lag1",
    "log_rtt_lag1",
    "log_jitter_lag1",
    "log_jb_delay_lag1",
]

FEATURE_LABELS_ZH = {
    "rtt_ms": "往返延遲 (RTT ms)",
    "rx_bitrate_kbps": "接收碼率 (Bitrate Kbps)",
    "packets_lost_delta": "單窗掉包數 (Packets Lost)",
    "packet_loss_rate_pct": "掉包率 (Loss Rate %)",
    "retransmitted_packets_delta": "RTX 重傳封包數",
    "jitter_ms": "網路抖動 (Jitter ms)",
    "jitter_buffer_delay_ms": "緩衝區延遲 (JitterBuffer ms)",
    "nack_delta": "NACK 請求數",
    "pli_delta": "PLI 關鍵幀請求數",
    "frames_dropped_delta": "解碼器掉幀數",
    "pkts_rx_per_sec": "接收封包速率 (pkt/s)",
    "pkts_lost_per_sec": "掉包速率 (lost/s)",
    "retx_per_sec": "RTX 重傳速率 (retx/s)",
    "retransmission_ratio_pct": "重傳佔比 (%)",
    "jitter_buffer_headroom_ms": "緩衝區餘裕 (Headroom ms)",
    "nack_per_sec": "NACK 頻率 (/s)",
    "bytes_per_pkt": "平均封包大小 (Bytes/pkt)",
    "is_tcp_transport": "傳輸協定識別 (ICE-TCP)",
    "log_rtt": "對數延遲 log(RTT)",
    "log_jitter": "對數抖動 log(Jitter)",
    "log_jb_delay": "對數緩衝延遲 log(JB Delay)",
    "log_bitrate": "對數接收碼率 log(Bitrate)",
    "rtt_inflation_ratio": "RTT 相對基線膨脹比",
    "bitrate_drop_ratio": "碼率相對峰值衰減比",
    "pps_drop_ratio": "封包率相對峰值衰減比",
    "jitter_inflation_ratio": "抖動相對基線膨脹比",
    "jb_inflation_ratio": "緩衝延遲相對基線膨脹比",
    "log_rtt_ema3": "對數 RTT 滑動趨勢 (EMA-3)",
    "log_rtt_delta": "對數 RTT 瞬時變化 (ΔRTT)",
    "bw_ratio_ema3": "碼率衰減比趨勢 (EMA-3)",
    "bw_ratio_delta": "碼率衰減比變化 (ΔRatio)",
    "pps_ratio_ema3": "封包率衰減比趨勢 (EMA-3)",
    "pps_ratio_delta": "封包率衰減比變化 (ΔPPS)",
    "log_jit_ema3": "對數抖動趨勢 (EMA-3)",
    "log_jit_delta": "對數抖動瞬時變化 (ΔJitter)",
    "log_jbd_ema3": "對數緩衝延遲趨勢 (EMA-3)",
    "log_jbd_delta": "對數緩衝延遲變化 (ΔJB)",
    "nack_ps_ema3": "NACK 頻率趨勢 (EMA-3)",
    "loss_pct_ema3": "掉包率滑動趨勢 (EMA-3)",
    "bw_ratio_min3": "近3窗最低碼率比 (Min-3)",
    "pps_ratio_min3": "近3窗最低封包率比 (Min-3)",
    "log_rtt_max3": "近3窗最高對數 RTT (Max-3)",
    "jb_target_gap": "緩衝區目標差值 (Target-Delay)",
    "jb_target_ratio": "緩衝區飽和比 (Delay/Target)",
    "unrecovered_loss_ps": "未救回淨掉包速率 (/s)",
    "congestion_pressure": "複合擁塞壓力 log(RTT×Jitter)",
    "bw_to_rtt_efficiency": "頻寬延遲效率 log(BW/RTT)",
    "bitrate_drop_ratio_lag1": "前一窗碼率衰減比 (Lag-1)",
    "pps_drop_ratio_lag1": "前一窗封包率衰減比 (Lag-1)",
    "log_rtt_lag1": "前一窗對數 RTT (Lag-1)",
    "log_jitter_lag1": "前一窗對數抖動 (Lag-1)",
    "log_jb_delay_lag1": "前一窗對數緩衝延遲 (Lag-1)",
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["stream_group"] = (
        "r" + df["run_id"].astype(str) + "_"
        + df["transport_mode"].astype(str) + "_"
        + df["user_id"].astype(str) + "_"
        + df["stream_ssrc"].astype(str)
    )
    df["phase_stream_group"] = df["stream_group"] + "_" + df["network_phase"].astype(str)
    df["row_order"] = np.arange(len(df))
    df = df.sort_values(["stream_group", "row_order"]).reset_index(drop=True)

    g = df.groupby("stream_group", group_keys=False)
    for c in [
        "jitter_buffer_delay_ms",
        "jitter_buffer_target_delay_ms",
        "jitter_buffer_min_delay_ms",
        "jitter_buffer_headroom_ms",
    ]:
        df[c] = g[c].ffill()

    dt = df["dt_sec"].clip(lower=0.1)
    df["is_tcp_transport"] = (df["candidate_protocol"].astype(str).str.lower() == "tcp").astype(float)
    df["pkts_rx_per_sec"] = df["packets_received_delta"] / dt
    df["pkts_lost_per_sec"] = df["packets_lost_delta"] / dt
    df["nack_per_sec"] = df["nack_delta"] / dt
    df["retx_per_sec"] = df["retransmitted_packets_delta"] / dt
    df["bytes_per_pkt"] = np.where(
        df["packets_received_delta"] > 0,
        df["rx_bitrate_kbps"] * dt * 125.0 / df["packets_received_delta"],
        0.0,
    )

    df["log_rtt"] = np.log1p(df["rtt_ms"].clip(lower=0))
    df["log_jitter"] = np.log1p(df["jitter_ms"].clip(lower=0))
    df["log_jb_delay"] = np.log1p(df["jitter_buffer_delay_ms"].clip(lower=0))
    df["log_bitrate"] = np.log1p(df["rx_bitrate_kbps"].clip(lower=0))

    min_rtt = g["rtt_ms"].transform(lambda s: s.expanding(min_periods=1).min().clip(lower=10.0))
    max_bw = g["rx_bitrate_kbps"].transform(lambda s: s.expanding(min_periods=1).max().clip(lower=200.0))
    max_pps = g["pkts_rx_per_sec"].transform(lambda s: s.expanding(min_periods=1).max().clip(lower=10.0))
    min_jit = g["jitter_ms"].transform(lambda s: s.expanding(min_periods=1).min().clip(lower=2.0))
    min_jbd = g["jitter_buffer_delay_ms"].transform(lambda s: s.expanding(min_periods=1).min().clip(lower=10.0))

    df["rtt_inflation_ratio"] = np.log1p((df["rtt_ms"] / min_rtt).clip(lower=0.5))
    df["bitrate_drop_ratio"] = (df["rx_bitrate_kbps"] / max_bw).clip(0.0, 1.5)
    df["pps_drop_ratio"] = (df["pkts_rx_per_sec"] / max_pps).clip(0.0, 1.5)
    df["jitter_inflation_ratio"] = np.log1p((df["jitter_ms"] / min_jit).clip(lower=0.5))
    df["jb_inflation_ratio"] = np.log1p((df["jitter_buffer_delay_ms"] / min_jbd).clip(lower=0.5))

    for src, name in [
        ("log_rtt", "log_rtt"),
        ("bitrate_drop_ratio", "bw_ratio"),
        ("pps_drop_ratio", "pps_ratio"),
        ("log_jitter", "log_jit"),
        ("log_jb_delay", "log_jbd"),
        ("nack_per_sec", "nack_ps"),
        ("packet_loss_rate_pct", "loss_pct"),
    ]:
        df[f"{name}_ema3"] = g[src].transform(lambda s: s.ewm(span=3, min_periods=1).mean())
        df[f"{name}_delta"] = g[src].transform(lambda s: s.diff().fillna(0.0))

    df["bw_ratio_min3"] = g["bitrate_drop_ratio"].transform(lambda s: s.rolling(3, min_periods=1).min())
    df["pps_ratio_min3"] = g["pps_drop_ratio"].transform(lambda s: s.rolling(3, min_periods=1).min())
    df["log_rtt_max3"] = g["log_rtt"].transform(lambda s: s.rolling(3, min_periods=1).max())
    df["jb_target_gap"] = df["jitter_buffer_target_delay_ms"] - df["jitter_buffer_delay_ms"]
    df["jb_target_ratio"] = df["jitter_buffer_delay_ms"] / df["jitter_buffer_target_delay_ms"].clip(lower=1.0)
    df["unrecovered_loss_ps"] = (df["pkts_lost_per_sec"] - df["retx_per_sec"]).clip(lower=0.0)
    df["congestion_pressure"] = np.log1p(df["rtt_ms"] * df["jitter_ms"] / 100.0)
    df["bw_to_rtt_efficiency"] = np.log1p(df["rx_bitrate_kbps"] / df["rtt_ms"].clip(lower=10.0))

    for c in ["bitrate_drop_ratio", "pps_drop_ratio", "log_rtt", "log_jitter", "log_jb_delay"]:
        df[f"{c}_lag1"] = g[c].shift(1).bfill()

    # Strictly within-phase next-window target (never crosses tc-netem phase boundary!)
    df["next_freeze_label"] = df.groupby("phase_stream_group")["playback_freeze_label"].shift(-1)
    return df


def build_models():
    rf = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=400, max_depth=9, min_samples_leaf=3, max_features="sqrt",
            class_weight="balanced_subsample", random_state=42, n_jobs=1,
        )),
    ])
    et = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", ExtraTreesClassifier(
            n_estimators=400, max_depth=11, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", random_state=42, n_jobs=1,
        )),
    ])
    rf_pro = VotingClassifier(
        estimators=[("rf", rf), ("et", et)],
        voting="soft",
        weights=[1.0, 1.2],
    )
    gbdt_pro = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.04, max_depth=4, min_samples_leaf=15,
        l2_regularization=2.0, class_weight="balanced", random_state=42,
    )
    mlp_pro = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("qt", QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=42)),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(128, 64, 32), activation="relu", alpha=0.05,
            learning_rate="adaptive", learning_rate_init=0.001,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
            max_iter=500, random_state=42,
        )),
    ])
    ensemble_pro = VotingClassifier(
        estimators=[("rf", rf), ("et", et), ("gbdt", gbdt_pro)],
        voting="soft",
        weights=[1.1, 1.3, 1.4],
    )
    return {
        "RF-Pro (RF+ET)": rf_pro,
        "HistGBDT-Pro": gbdt_pro,
        "MLP-Pro (Deep NN)": mlp_pro,
        "Ensemble-Pro (RF+ET+GBDT)": ensemble_pro,
    }


def evaluate_nested_cv(X: pd.DataFrame, y: np.ndarray, outer_groups: np.ndarray, inner_groups: np.ndarray, splitter):
    results = {}
    oof_store = {}
    for m_name, model in build_models().items():
        oof_prob = np.zeros(len(y))
        oof_pred = np.zeros(len(y), dtype=int)
        fold_ths = []

        for tr_idx, te_idx in splitter.split(X, y, outer_groups):
            X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
            inner_cv = StratifiedGroupKFold(n_splits=3)
            in_prob = np.zeros(len(tr_idx))
            for itr, iva in inner_cv.split(X_tr, y_tr, inner_groups[tr_idx]):
                model.fit(X_tr.iloc[itr], y_tr[itr])
                in_prob[iva] = model.predict_proba(X_tr.iloc[iva])[:, 1]

            best_th, best_f1 = 0.5, -1.0
            for th in np.linspace(0.25, 0.75, 51):
                f1_t = f1_score(y_tr, (in_prob >= th).astype(int), zero_division=0)
                if f1_t > best_f1:
                    best_f1, best_th = f1_t, th
            fold_ths.append(best_th)

            model.fit(X_tr, y_tr)
            p_te = model.predict_proba(X.iloc[te_idx])[:, 1]
            oof_prob[te_idx] = p_te
            oof_pred[te_idx] = (p_te >= best_th).astype(int)

        fpr, tpr, _ = roc_curve(y, oof_prob)
        results[m_name] = {
            "mean_calibrated_threshold": round(float(np.mean(fold_ths)), 3),
            "accuracy": round(accuracy_score(y, oof_pred) * 100, 2),
            "precision": round(precision_score(y, oof_pred, zero_division=0) * 100, 2),
            "recall": round(recall_score(y, oof_pred, zero_division=0) * 100, 2),
            "f1_score": round(f1_score(y, oof_pred, zero_division=0) * 100, 2),
            "roc_auc": round(roc_auc_score(y, oof_prob) * 100, 2),
            "pr_auc": round(average_precision_score(y, oof_prob) * 100, 2),
            "confusion_matrix": confusion_matrix(y, oof_pred).tolist(),
        }
        oof_store[m_name] = {"prob": oof_prob, "pred": oof_pred, "fpr": fpr, "tpr": tpr}
    return results, oof_store


def save_chart(fig, filename_en: str, filename_zh: str = None):
    p_out = os.path.join(OUTPUT_CHARTS_DIR, filename_en)
    fig.savefig(p_out, dpi=300, bbox_inches="tight")
    shutil.copy(p_out, os.path.join(PAGES_CHARTS_DIR, filename_en))
    shutil.copy(p_out, os.path.join(PICTURES_DIR, filename_en))
    if filename_zh:
        shutil.copy(p_out, os.path.join(DESKTOP_DIR, filename_zh))
        shutil.copy(p_out, os.path.join(PICTURES_DIR, filename_zh))
    plt.close(fig)
    print(f"[✓] 已產出圖表: {p_out}")


def analyze_transport_shift(df: pd.DataFrame):
    """Compare real UDP_Standard vs TCP_Fallback feature importance shift + cross-transport generalization."""
    modes = ["UDP_Standard", "TCP_Fallback"]
    mode_importances = {}
    for m in modes:
        sub = df[df["transport_mode"] == m].copy()
        X_m = sub[BASE_FEATURES].fillna(0.0)
        y_m = sub["playback_freeze_label"].astype(int).values
        rf = RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=42
        )
        rf.fit(X_m, y_m)
        perm = permutation_importance(rf, X_m, y_m, n_repeats=15, random_state=42, scoring="f1")
        imp = np.maximum(0.0, rf.feature_importances_ * 0.5 + np.maximum(0.0, perm.importances_mean) * 0.5)
        if imp.sum() > 0:
            imp = imp / imp.sum() * 100.0
        mode_importances[m] = {BASE_FEATURES[i]: round(float(imp[i]), 2) for i in range(len(BASE_FEATURES))}

    # Cross-transport test: UDP-trained Loss/NACK-only model evaluated on TCP vs Transport-Aware Ensemble-Pro OOF on TCP
    loss_only_cols = ["packets_lost_delta", "packet_loss_rate_pct", "retransmitted_packets_delta", "nack_delta", "frames_dropped_delta"]
    udp_sub = df[df["transport_mode"] == "UDP_Standard"]
    tcp_sub = df[df["transport_mode"] == "TCP_Fallback"]

    rf_loss = RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42)
    rf_loss.fit(udp_sub[loss_only_cols].fillna(0.0), udp_sub["playback_freeze_label"].astype(int))
    pred_tcp_loss = rf_loss.predict(tcp_sub[loss_only_cols].fillna(0.0))
    f1_tcp_loss_only = round(f1_score(tcp_sub["playback_freeze_label"].astype(int), pred_tcp_loss, zero_division=0) * 100, 2)

    return mode_importances, f1_tcp_loss_only


def main():
    t0 = time.time()
    print("=" * 80)
    print("  🧠 Leak-Free Transport-Aware WebRTC QoE ML Training Pipeline (v3 Pro)")
    print("=" * 80)

    df_raw = pd.read_csv(DATASET_CSV)
    df = engineer_features(df_raw)
    print(f"[*] 載入乾淨資料集: {len(df)} 筆單流樣本 | 正樣本凍結率: {df['playback_freeze_label'].mean()*100:.2f}%")

    X_curr = df[PRO_FEATURES]
    y_curr = df["playback_freeze_label"].astype(int).values
    sg_curr = df["stream_group"].values
    run_curr = df["run_id"].values

    df_next = df.dropna(subset=["next_freeze_label"]).reset_index(drop=True)
    X_next = df_next[PRO_FEATURES]
    y_next = df_next["next_freeze_label"].astype(int).values
    sg_next = df_next["stream_group"].values
    run_next = df_next["run_id"].values

    print("\n[1/5] 執行 6-Fold 跨串流群組驗證 (Current-Window t -> t)...")
    res_curr_sg, oof_curr_sg = evaluate_nested_cv(X_curr, y_curr, sg_curr, sg_curr, StratifiedGroupKFold(n_splits=6))

    print("[2/5] 執行跨影片留一輪驗證 (Current-Window: Foreman <-> Bus)...")
    res_curr_loro, oof_curr_loro = evaluate_nested_cv(X_curr, y_curr, run_curr, sg_curr, LeaveOneGroupOut())

    print("[3/5] 執行 6-Fold 跨串流群組驗證 (Next-Window Proactive t -> t+1)...")
    res_next_sg, oof_next_sg = evaluate_nested_cv(X_next, y_next, sg_next, sg_next, StratifiedGroupKFold(n_splits=6))

    print("[4/5] 執行跨影片留一輪驗證 (Next-Window t -> t+1: Foreman <-> Bus)...")
    res_next_loro, oof_next_loro = evaluate_nested_cv(X_next, y_next, run_next, sg_next, LeaveOneGroupOut())

    print("[5/5] 訓練最終模型並產出高解析圖表與報告...")
    # Fit full-dataset Pro models (Current Window)
    full_models = build_models()
    for m_name, mdl in full_models.items():
        mdl.fit(X_curr, y_curr)

    # Fit Next-Window (t+1) Ensemble-Pro model
    next_ensemble = build_models()["Ensemble-Pro (RF+ET+GBDT)"]
    next_ensemble.fit(X_next, y_next)

    # Fit 10-feature compatibility base models (rf_qoe_model.joblib & mlp_qoe_model.joblib)
    X_base = df[BASE_FEATURES].fillna(0.0).values
    rf_base = RandomForestClassifier(
        n_estimators=300, max_depth=9, min_samples_leaf=3, class_weight="balanced_subsample", random_state=42
    )
    rf_base.fit(X_base, y_curr)
    mlp_base = Pipeline([
        ("sc", StandardScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-2, max_iter=600, random_state=42)),
    ])
    mlp_base.fit(X_base, y_curr)

    model_files = {
        "rf_qoe_model.joblib": rf_base,
        "mlp_qoe_model.joblib": mlp_base,
        "rf_pro_qoe_model.joblib": full_models["RF-Pro (RF+ET)"],
        "gbdt_pro_qoe_model.joblib": full_models["HistGBDT-Pro"],
        "mlp_pro_qoe_model.joblib": full_models["MLP-Pro (Deep NN)"],
        "ensemble_pro_qoe_model.joblib": full_models["Ensemble-Pro (RF+ET+GBDT)"],
        "ensemble_next_window_qoe_model.joblib": next_ensemble,
    }
    for fname, obj in model_files.items():
        p1 = os.path.join(BASE_DIR, fname)
        p2 = os.path.join(PAGES_MODELS_DIR, fname)
        joblib.dump(obj, p1)
        shutil.copy(p1, p2)
    print(f"[✓] 已儲存並同步 {len(model_files)} 份模型權重檔 (.joblib)")

    # Permutation importance of Ensemble-Pro on Current Window (evaluated cleanly via OOF or full model)
    perm_imp = permutation_importance(
        full_models["Ensemble-Pro (RF+ET+GBDT)"], X_curr, y_curr, n_repeats=10, random_state=42, scoring="roc_auc"
    )
    raw_imp = np.maximum(0.0, perm_imp.importances_mean)
    norm_imp = (raw_imp / raw_imp.sum() * 100.0) if raw_imp.sum() > 0 else raw_imp
    top_features_ranked = [
        {"feature": PRO_FEATURES[i], "label_zh": FEATURE_LABELS_ZH.get(PRO_FEATURES[i], PRO_FEATURES[i]), "importance_pct": round(float(norm_imp[i]), 2)}
        for i in np.argsort(norm_imp)[::-1][:15]
    ]

    # Compare Traditional No-Model Rules vs Leak-Free ML Models (6-Fold Stream CV OOF)
    rule_loss = (df["packet_loss_rate_pct"] > 2.0).astype(int).values
    rule_rtt = (df["rtt_ms"] > 400.0).astype(int).values
    rule_jitter = (df["jitter_ms"] > 40.0).astype(int).values

    rules_vs_ml = {}
    for label, preds, probs in [
        ("傳統規則 1: 單看掉包率 (Loss > 2%)", rule_loss, np.clip(df["packet_loss_rate_pct"].values / 20.0, 0, 1)),
        ("傳統規則 2: 單看延遲 (RTT > 400ms)", rule_rtt, np.clip(df["rtt_ms"].values / 2000.0, 0, 1)),
        ("傳統規則 3: 單看抖動 (Jitter > 40ms)", rule_jitter, np.clip(df["jitter_ms"].values / 150.0, 0, 1)),
        ("ML 模型: MLP-Pro (Deep NN)", oof_curr_sg["MLP-Pro (Deep NN)"]["pred"], oof_curr_sg["MLP-Pro (Deep NN)"]["prob"]),
        ("ML 模型: RF-Pro (RF+ET)", oof_curr_sg["RF-Pro (RF+ET)"]["pred"], oof_curr_sg["RF-Pro (RF+ET)"]["prob"]),
        ("ML 模型: HistGBDT-Pro", oof_curr_sg["HistGBDT-Pro"]["pred"], oof_curr_sg["HistGBDT-Pro"]["prob"]),
        ("ML 模型: Ensemble-Pro (最佳集成)", oof_curr_sg["Ensemble-Pro (RF+ET+GBDT)"]["pred"], oof_curr_sg["Ensemble-Pro (RF+ET+GBDT)"]["prob"]),
    ]:
        rules_vs_ml[label] = {
            "accuracy": round(accuracy_score(y_curr, preds) * 100, 2),
            "precision": round(precision_score(y_curr, preds, zero_division=0) * 100, 2),
            "recall": round(recall_score(y_curr, preds, zero_division=0) * 100, 2),
            "f1_score": round(f1_score(y_curr, preds, zero_division=0) * 100, 2),
            "roc_auc": round(roc_auc_score(y_curr, probs) * 100, 2),
        }

    # Transport-Aware Feature Shift (Real UDP vs TCP)
    mode_importances, f1_tcp_loss_only = analyze_transport_shift(df)
    tcp_mask = (df["transport_mode"] == "TCP_Fallback").values
    f1_tcp_ta = round(
        f1_score(y_curr[tcp_mask], oof_curr_sg["Ensemble-Pro (RF+ET+GBDT)"]["pred"][tcp_mask], zero_division=0) * 100, 2
    )

    # =========================================================================
    # CHART 1: 2x2 ML Model Evaluation (6-Fold Stream CV, ROC, Confusion Matrix, Top-12 Features)
    # =========================================================================
    fig1, axs = plt.subplots(2, 2, figsize=(16, 11.5), dpi=300)
    fig1.patch.set_facecolor("#ffffff")

    ax_a = axs[0, 0]
    m_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    m_lbls = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    x_pos = np.arange(len(m_keys))
    w = 0.2
    ax_a.bar(x_pos - 1.5 * w, [res_curr_sg["Ensemble-Pro (RF+ET+GBDT)"][k] for k in m_keys], width=w, color="#1d4ed8", label="Ensemble-Pro (當窗 t)")
    ax_a.bar(x_pos - 0.5 * w, [res_curr_sg["HistGBDT-Pro"][k] for k in m_keys], width=w, color="#60a5fa", label="HistGBDT-Pro (當窗 t)")
    ax_a.bar(x_pos + 0.5 * w, [res_next_sg["Ensemble-Pro (RF+ET+GBDT)"][k] for k in m_keys], width=w, color="#059669", label="Ensemble-Pro (預警 t+1)")
    ax_a.bar(x_pos + 1.5 * w, [res_curr_sg["MLP-Pro (Deep NN)"][k] for k in m_keys], width=w, color="#f59e0b", label="MLP-Pro (當窗 t)")
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(m_lbls, fontweight="bold")
    ax_a.set_ylim(65, 104)
    ax_a.set_ylabel("百分比 (%)", fontweight="bold")
    ax_a.set_title("(A) 無洩漏跨串流 6-Fold CV 凍結預測效能 (n=1,152)", fontsize=12, fontweight="bold")
    ax_a.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_a.legend(fontsize=8.5, loc="lower right")

    ax_b = axs[0, 1]
    curve_specs = [
        ("Ensemble-Pro [當窗 t]", oof_curr_sg["Ensemble-Pro (RF+ET+GBDT)"], res_curr_sg["Ensemble-Pro (RF+ET+GBDT)"]["roc_auc"], "#1d4ed8", "-"),
        ("HistGBDT-Pro [當窗 t]", oof_curr_sg["HistGBDT-Pro"], res_curr_sg["HistGBDT-Pro"]["roc_auc"], "#0284c7", "-."),
        ("Ensemble-Pro [預警 t+1]", oof_next_sg["Ensemble-Pro (RF+ET+GBDT)"], res_next_sg["Ensemble-Pro (RF+ET+GBDT)"]["roc_auc"], "#059669", "--"),
        ("Ensemble-Pro [跨影片 LORO]", oof_curr_loro["Ensemble-Pro (RF+ET+GBDT)"], res_curr_loro["Ensemble-Pro (RF+ET+GBDT)"]["roc_auc"], "#dc2626", ":"),
        ("MLP-Pro [當窗 t]", oof_curr_sg["MLP-Pro (Deep NN)"], res_curr_sg["MLP-Pro (Deep NN)"]["roc_auc"], "#d97706", "-."),
    ]
    for lbl, o_d, auc_v, col, ls in curve_specs:
        ax_b.plot(o_d["fpr"], o_d["tpr"], color=col, linestyle=ls, linewidth=2.2, label=f"{lbl} (AUC={auc_v:.2f}%)")
    ax_b.plot([0, 1], [0, 1], "k:", alpha=0.4)
    ax_b.set_xlabel("False Positive Rate (誤報率)", fontweight="bold")
    ax_b.set_ylabel("True Positive Rate (召回率)", fontweight="bold")
    ax_b.set_title("(B) 跨串流與跨影片 (Foreman↔Bus) ROC 曲線對比", fontsize=12, fontweight="bold")
    ax_b.grid(True, linestyle="--", alpha=0.4)
    ax_b.legend(fontsize=8.5, loc="lower right")

    ax_c = axs[1, 0]
    cm = np.array(res_curr_sg["Ensemble-Pro (RF+ET+GBDT)"]["confusion_matrix"])
    ax_c.imshow(cm, cmap="Blues")
    ax_c.set_xticks([0, 1])
    ax_c.set_yticks([0, 1])
    ax_c.set_xticklabels(["預測: 順暢 (0)", "預測: 凍結 (1)"], fontweight="bold")
    ax_c.set_yticklabels(["實際: 順暢 (0)", "實際: 凍結 (1)"], fontweight="bold")
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            ax_c.text(
                j, i, f"{v} 筆\n({v/cm.sum()*100:.1f}%)",
                ha="center", va="center", fontsize=12, fontweight="bold",
                color="white" if v > cm.max() / 2 else "#0f172a",
            )
    ax_c.set_title(f"(C) Ensemble-Pro 混淆矩陣 (6-Fold 跨串流 OOF, n={len(y_curr)})", fontsize=12, fontweight="bold")

    ax_d = axs[1, 1]
    top12 = top_features_ranked[:12][::-1]
    y_d = np.arange(len(top12))
    vals_d = [t["importance_pct"] for t in top12]
    ax_d.barh(y_d, vals_d, height=0.62, color="#2563eb")
    for idx_b, val in enumerate(vals_d):
        ax_d.text(val + 0.3, idx_b, f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels([t["label_zh"] for t in top12], fontsize=9, fontweight="bold")
    ax_d.set_xlim(0, max(vals_d) * 1.22 if vals_d else 10)
    ax_d.set_xlabel("正規化置換重要度 (Permutation Importance %)", fontweight="bold")
    ax_d.set_title("(D) Top-12 無洩漏傳輸層關鍵特徵排序", fontsize=12, fontweight="bold")
    ax_d.grid(True, axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    save_chart(fig1, "qoe_ml_model_comparison_roc_cm.png", "WebRTC_機器學習凍結預測評估圖.png")

    # =========================================================================
    # CHART 2: Real UDP vs TCP Transport-Aware Feature Shift
    # =========================================================================
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(16, 7.2), dpi=300, gridspec_kw={"width_ratios": [1.8, 1.0]})
    fig2.patch.set_facecolor("#ffffff")

    y_p = np.arange(len(BASE_FEATURES))
    h = 0.35
    u_v = [mode_importances["UDP_Standard"][c] for c in BASE_FEATURES]
    t_v = [mode_importances["TCP_Fallback"][c] for c in BASE_FEATURES]
    ax2a.barh(y_p - h / 2, u_v, height=h, color="#2563eb", label="UDP_Standard (實測 576 筆)")
    ax2a.barh(y_p + h / 2, t_v, height=h, color="#dc2626", label="TCP_Fallback (實測 576 筆)")
    ax2a.set_yticks(y_p)
    ax2a.set_yticklabels([FEATURE_LABELS_ZH[c] for c in BASE_FEATURES], fontsize=10, fontweight="bold")
    ax2a.set_xlabel("正規化特徵重要度 (%)", fontweight="bold")
    ax2a.set_title("(A) 真實 UDP vs. TCP 傳輸層特徵重要度位移 (Per-SSRC 校正資料)", fontsize=12, fontweight="bold")
    ax2a.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax2a.legend(fontsize=10, loc="lower right")

    bars = ax2b.bar(
        ["僅看掉包/NACK 模型\n(UDP訓練 → 測於 TCP)", "Transport-Aware 集成\n(含延遲/緩衝/協定感知)"],
        [f1_tcp_loss_only, f1_tcp_ta],
        color=["#94a3b8", "#16a34a"],
        width=0.46,
    )
    for b in bars:
        v = b.get_height()
        ax2b.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=13, fontweight="bold")
    ax2b.set_ylim(0, 112)
    ax2b.set_ylabel("TCP 測試集凍結預測 F1-Score (%)", fontweight="bold")
    ax2b.set_title("(B) 跨傳輸層凍結預測 F1-Score 對比\n(驗證 Transport-Aware 建模必要性)", fontsize=12, fontweight="bold")
    ax2b.grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    save_chart(fig2, "qoe_transport_feature_importance.png", "WebRTC_跨傳輸層特徵重要度對比圖.png")

    # =========================================================================
    # CHART 3: Traditional Rules vs ML Models + Cross-Video Generalization
    # =========================================================================
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(16.5, 6.8), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig3.patch.set_facecolor("#ffffff")

    methods = list(rules_vs_ml.keys())
    y3 = np.arange(len(methods))
    f1s = [rules_vs_ml[m]["f1_score"] for m in methods]
    aucs = [rules_vs_ml[m]["roc_auc"] for m in methods]
    b1 = ax3a.barh(y3 - 0.18, f1s, height=0.34, color="#2563eb", label="F1-Score (%)")
    b2 = ax3a.barh(y3 + 0.18, aucs, height=0.34, color="#10b981", label="ROC-AUC (%)")
    for b in b1:
        ax3a.text(b.get_width() + 0.9, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontsize=9, fontweight="bold", color="#1e40af")
    for b in b2:
        ax3a.text(b.get_width() + 0.9, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontsize=9, fontweight="bold", color="#065f46")
    ax3a.set_yticks(y3)
    ax3a.set_yticklabels(methods, fontsize=9.5, fontweight="bold")
    ax3a.set_xlim(0, 114)
    ax3a.set_xlabel("百分比 (%) — 6-Fold 跨串流無洩漏驗證 (n=1,152)", fontweight="bold")
    ax3a.set_title("(A) 傳統單一門檻規則 vs. 無洩漏機器學習模型", fontsize=12, fontweight="bold")
    ax3a.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax3a.legend(fontsize=9.5, loc="lower right")

    m_names = list(res_curr_loro.keys())
    x3 = np.arange(len(m_names))
    w3 = 0.25
    ax3b.bar(x3 - w3, [res_curr_loro[m]["f1_score"] for m in m_names], width=w3, color="#2563eb", label="當窗 t 跨影片 F1")
    ax3b.bar(x3, [res_next_loro[m]["f1_score"] for m in m_names], width=w3, color="#059669", label="預警 t+1 跨影片 F1")
    ax3b.bar(x3 + w3, [res_curr_loro[m]["roc_auc"] for m in m_names], width=w3, color="#f59e0b", label="當窗 t 跨影片 AUC")
    for i, m in enumerate(m_names):
        ax3b.text(x3[i] - w3, res_curr_loro[m]["f1_score"] + 1.0, f"{res_curr_loro[m]['f1_score']:.1f}", ha="center", fontsize=8, fontweight="bold")
        ax3b.text(x3[i], res_next_loro[m]["f1_score"] + 1.0, f"{res_next_loro[m]['f1_score']:.1f}", ha="center", fontsize=8, fontweight="bold")
        ax3b.text(x3[i] + w3, res_curr_loro[m]["roc_auc"] + 1.0, f"{res_curr_loro[m]['roc_auc']:.1f}", ha="center", fontsize=8, fontweight="bold")
    ax3b.set_xticks(x3)
    ax3b.set_xticklabels([m.split(" (")[0] for m in m_names], fontweight="bold", fontsize=9.5)
    ax3b.set_ylim(50, 108)
    ax3b.set_ylabel("百分比 (%)", fontweight="bold")
    ax3b.set_title("(B) 跨影片泛化能力 (Leave-One-Run-Out: Foreman ↔ Bus)", fontsize=12, fontweight="bold")
    ax3b.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax3b.legend(fontsize=8.5, loc="lower right")

    plt.tight_layout()
    save_chart(fig3, "qoe_cross_video_generalization.png", "4_有模型vs沒模型_凍結預警準確度對比.png")
    shutil.copy(
        os.path.join(OUTPUT_CHARTS_DIR, "qoe_cross_video_generalization.png"),
        os.path.join(PAGES_CHARTS_DIR, "split_4_prediction_accuracy.png"),
    )

    # Save full structured evaluation report JSON
    report = {
        "dataset_summary": {
            "source_csv": DATASET_CSV,
            "total_stream_windows": int(len(df)),
            "positive_freeze_windows": int(y_curr.sum()),
            "positive_freeze_rate_pct": round(float(y_curr.mean() * 100), 2),
            "runs": sorted(df["run_id"].unique().tolist()),
            "videos": sorted(df["video_source"].unique().tolist()),
            "transport_modes": ["UDP_Standard", "TCP_Fallback"],
            "num_pro_features": len(PRO_FEATURES),
            "pro_features": PRO_FEATURES,
            "leakage_free_guarantee": "Strictly excludes fps, avg_inter_frame_delay_ms, frames_decoded_delta, avg_decode_time_ms, freeze_*",
        },
        "current_window_6fold_stream_cv": res_curr_sg,
        "current_window_cross_video_loro": res_curr_loro,
        "next_window_t1_6fold_stream_cv": res_next_sg,
        "next_window_t1_cross_video_loro": res_next_loro,
        "rules_vs_ml_comparison": rules_vs_ml,
        "transport_aware_shift": {
            "mode_feature_importances_pct": mode_importances,
            "tcp_f1_loss_only_model_pct": f1_tcp_loss_only,
            "tcp_f1_transport_aware_ensemble_pct": f1_tcp_ta,
        },
        "top_15_pro_features_permutation_auc": top_features_ranked,
        "training_elapsed_sec": round(time.time() - t0, 2),
    }

    report_p1 = os.path.join(BASE_DIR, "transport_qoe_ml_evaluation_report.json")
    report_p2 = os.path.join(PAGES_DATA_DIR, "transport_qoe_ml_evaluation_report.json")
    with open(report_p1, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    shutil.copy(report_p1, report_p2)

    print("\n" + "=" * 80)
    print(f"✅ 完整無洩漏訓練、評估與圖表產出完成！耗時 {time.time() - t0:.1f} 秒")
    print(f"📁 評估報告: {report_p1}")
    print("=" * 80)
    for sec in [
        "current_window_6fold_stream_cv",
        "current_window_cross_video_loro",
        "next_window_t1_6fold_stream_cv",
        "next_window_t1_cross_video_loro",
    ]:
        print(f"\n--- {sec} ---")
        for m, v in report[sec].items():
            print(
                f"  {m:28s} | Acc={v['accuracy']:5.2f}% | P={v['precision']:5.2f}% | "
                f"R={v['recall']:5.2f}% | F1={v['f1_score']:5.2f}% | AUC={v['roc_auc']:5.2f}% | PR={v['pr_auc']:5.2f}%"
            )
    print(f"\n--- Transport-Aware TCP F1: Loss-Only={f1_tcp_loss_only}% vs Transport-Aware Ensemble={f1_tcp_ta}% ---")


if __name__ == "__main__":
    main()
