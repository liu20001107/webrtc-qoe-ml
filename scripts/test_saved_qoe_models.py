#!/usr/bin/env python3
"""
Unseen-Video Live Holdout Test for Saved WebRTC QoE `.joblib` Models

Tests the pre-trained `.joblib` models (trained ONLY on foreman_cif.y4m & bus_cif.y4m)
on a brand-new, 100% UNSEEN high-motion video stream (`football_cif.y4m`) collected live
over real mediasoup SFU + Linux kernel tc-netem (both UDP_Standard & TCP_Fallback).

Outputs:
- unseen_football_holdout_dataset.csv
- unseen_football_test_report.json
- output_charts/qoe_unseen_football_live_test.png (synced to assets/charts/ & 圖片/)
"""

import argparse
import csv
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
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = "/home/user/文件/mediasoup-sfu/tests"
PAGES_DIR = "/home/user/桌面/webrtc-qoe-github-pages"
sys.path.insert(0, BASE_DIR)

from collect_transport_qoe_metrics import (
    DEFAULT_PHASES,
    clear_tc_netem,
    run_collection_for_transport,
    set_server_transport_mode,
)
from train_enhanced_qoe_models import BASE_FEATURES, PRO_FEATURES, engineer_features

# CJK font setup
font_names = [f.name for f in fm.fontManager.ttflist]
for f in ["Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK SC", "Droid Sans Fallback", "DejaVu Sans"]:
    if f in font_names:
        plt.rcParams["font.sans-serif"] = [f] + plt.rcParams["font.sans-serif"]
        break
plt.rcParams["axes.unicode_minus"] = False

UNSEEN_VIDEO = os.path.join(BASE_DIR, "football_cif.y4m")
HOLDOUT_CSV = os.path.join(BASE_DIR, "unseen_football_holdout_dataset.csv")
TEST_REPORT_JSON = os.path.join(BASE_DIR, "unseen_football_test_report.json")
TRAIN_REPORT_JSON = os.path.join(BASE_DIR, "transport_qoe_ml_evaluation_report.json")


def collect_unseen_holdout(samples_per_phase: int = 8, warmup_s: float = 8.0):
    print("=" * 80)
    print(f"🎬 開始採集 100% 未見過的新影片實測集: {os.path.basename(UNSEEN_VIDEO)} (訓練時從未看過！)")
    print("=" * 80)
    all_rows = []
    try:
        for mode_label, srv_mode in [("UDP_Standard", "udp"), ("TCP_Fallback", "tcp")]:
            rows = run_collection_for_transport(
                run_id=99,
                video_path=UNSEEN_VIDEO,
                transport_mode=mode_label,
                server_mode=srv_mode,
                phases=DEFAULT_PHASES,
                num_users=3,
                samples_per_phase=samples_per_phase,
                sample_interval_s=1.5,
                phase_warmup_s=warmup_s,
            )
            all_rows.extend(rows)
            time.sleep(2.0)
    finally:
        clear_tc_netem()
        set_server_transport_mode("udp")

    if not all_rows:
        raise RuntimeError("未收集到實測資料，請確認 mediasoup 伺服器已啟動！")

    with open(HOLDOUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"[✓] 未見過新影片實測集已存至: {HOLDOUT_CSV} (共 {len(all_rows)} 筆)")
    return pd.read_csv(HOLDOUT_CSV)


def eval_preds(y_true, y_prob, th):
    y_pred = (y_prob >= th).astype(int)
    return {
        "threshold_used": round(float(th), 3),
        "accuracy": round(accuracy_score(y_true, y_pred) * 100, 2),
        "precision": round(precision_score(y_true, y_pred, zero_division=0) * 100, 2),
        "recall": round(recall_score(y_true, y_pred, zero_division=0) * 100, 2),
        "f1_score": round(f1_score(y_true, y_pred, zero_division=0) * 100, 2),
        "roc_auc": round(roc_auc_score(y_true, y_prob) * 100, 2) if len(np.unique(y_true)) > 1 else None,
        "pr_auc": round(average_precision_score(y_true, y_prob) * 100, 2) if len(np.unique(y_true)) > 1 else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def benchmark_latency_ms(model, X_one_row, n_runs: int = 50):
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model.predict_proba(X_one_row)
    return round((time.perf_counter() - t0) / n_runs * 1000.0, 2)


def main():
    parser = argparse.ArgumentParser(description="Live holdout test of saved QoE joblib models on unseen football_cif.y4m")
    parser.add_argument("--skip-collect", action="store_true", help="Reuse existing unseen_football_holdout_dataset.csv")
    parser.add_argument("--samples", type=int, default=8, help="Samples per phase (default: 8)")
    parser.add_argument("--warmup", type=float, default=8.0, help="Warmup seconds per phase (default: 8.0)")
    args = parser.parse_args()

    if args.skip_collect and os.path.exists(HOLDOUT_CSV):
        print(f"[*] 載入既有實測集: {HOLDOUT_CSV}")
        df_raw = pd.read_csv(HOLDOUT_CSV)
    else:
        df_raw = collect_unseen_holdout(samples_per_phase=args.samples, warmup_s=args.warmup)

    df = engineer_features(df_raw)
    X_curr = df[PRO_FEATURES]
    y_curr = df["playback_freeze_label"].astype(int).values
    X_base = df[BASE_FEATURES].fillna(0.0).values

    df_next = df.dropna(subset=["next_freeze_label"]).reset_index(drop=True)
    X_next = df_next[PRO_FEATURES]
    y_next = df_next["next_freeze_label"].astype(int).values

    # Load calibrated thresholds strictly from training CV report (ZERO peeking at test labels!)
    with open(TRAIN_REPORT_JSON, "r", encoding="utf-8") as f:
        train_rep = json.load(f)

    th_curr = {
        "Ensemble-Pro": train_rep["current_window_cross_video_loro"]["Ensemble-Pro (RF+ET+GBDT)"]["mean_calibrated_threshold"],
        "HistGBDT-Pro": train_rep["current_window_cross_video_loro"]["HistGBDT-Pro"]["mean_calibrated_threshold"],
        "RF-Pro": train_rep["current_window_cross_video_loro"]["RF-Pro (RF+ET)"]["mean_calibrated_threshold"],
        "MLP-Pro": train_rep["current_window_cross_video_loro"]["MLP-Pro (Deep NN)"]["mean_calibrated_threshold"],
        "RF-Base (10 feat)": 0.50,
    }
    th_next_ens = train_rep["next_window_t1_cross_video_loro"]["Ensemble-Pro (RF+ET+GBDT)"]["mean_calibrated_threshold"]

    models_curr = {
        "Ensemble-Pro": (joblib.load(os.path.join(BASE_DIR, "ensemble_pro_qoe_model.joblib")), X_curr),
        "HistGBDT-Pro": (joblib.load(os.path.join(BASE_DIR, "gbdt_pro_qoe_model.joblib")), X_curr),
        "RF-Pro": (joblib.load(os.path.join(BASE_DIR, "rf_pro_qoe_model.joblib")), X_curr),
        "MLP-Pro": (joblib.load(os.path.join(BASE_DIR, "mlp_pro_qoe_model.joblib")), X_curr),
        "RF-Base (10 feat)": (joblib.load(os.path.join(BASE_DIR, "rf_qoe_model.joblib")), X_base),
    }
    model_next = joblib.load(os.path.join(BASE_DIR, "ensemble_next_window_qoe_model.joblib"))

    results_curr = {}
    probs_curr = {}
    latencies = {}
    for name, (mdl, X_in) in models_curr.items():
        p = mdl.predict_proba(X_in)[:, 1]
        probs_curr[name] = p
        results_curr[name] = eval_preds(y_curr, p, th_curr[name])
        X_one = X_in.iloc[[0]] if isinstance(X_in, pd.DataFrame) else X_in[:1]
        latencies[name] = benchmark_latency_ms(mdl, X_one, n_runs=30)

    # Also test traditional threshold rules on this exact same unseen holdout
    rules = {
        "傳統規則: Loss > 2%": (np.clip(df["packet_loss_rate_pct"].values / 20.0, 0, 1), 0.10),
        "傳統規則: RTT > 400ms": (np.clip(df["rtt_ms"].values / 2000.0, 0, 1), 0.20),
        "傳統規則: Jitter > 40ms": (np.clip(df["jitter_ms"].values / 150.0, 0, 1), 40.0 / 150.0),
    }
    results_rules = {k: eval_preds(y_curr, pr, th) for k, (pr, th) in rules.items()}

    # Per-protocol breakdown for Ensemble-Pro
    per_proto = {}
    for mode in ["UDP_Standard", "TCP_Fallback"]:
        mask = (df["transport_mode"] == mode).values
        per_proto[mode] = eval_preds(y_curr[mask], probs_curr["Ensemble-Pro"][mask], th_curr["Ensemble-Pro"])
        per_proto[mode]["n_samples"] = int(mask.sum())
        per_proto[mode]["actual_freeze_rate_pct"] = round(float(y_curr[mask].mean() * 100), 2)

    # Next-window proactive forecast evaluation
    p_next = model_next.predict_proba(X_next)[:, 1]
    result_next = eval_preds(y_next, p_next, th_next_ens)
    latencies["Ensemble-Next (t+1)"] = benchmark_latency_ms(model_next, X_next.iloc[[0]], n_runs=30)

    # Plot unseen live holdout verification chart (2 panels)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.35]})
    fig.patch.set_facecolor("#ffffff")

    # Left panel: Rules vs Saved Models on unseen football_cif.y4m
    labels = list(results_rules.keys()) + list(results_curr.keys()) + ["Ensemble-Next (t+1 預警)"]
    all_res = {**results_rules, **results_curr, "Ensemble-Next (t+1 預警)": result_next}
    y_pos = np.arange(len(labels))
    f1s = [all_res[k]["f1_score"] for k in labels]
    aucs = [all_res[k]["roc_auc"] or 0.0 for k in labels]
    b1 = ax1.barh(y_pos - 0.18, f1s, height=0.34, color="#2563eb", label="F1-Score (%)")
    b2 = ax1.barh(y_pos + 0.18, aucs, height=0.34, color="#10b981", label="ROC-AUC (%)")
    for b in b1:
        ax1.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontsize=8.5, fontweight="bold", color="#1e40af")
    for b in b2:
        ax1.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontsize=8.5, fontweight="bold", color="#065f46")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("百分比 (%) — 未見過新影片 football_cif.y4m 實測集", fontweight="bold")
    ax1.set_title(f"(A) 已存檔 .joblib 模型於全新影片盲測效能 (n={len(df)})", fontsize=12, fontweight="bold")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=9, loc="lower right")

    # Right panel: Predicted freeze probability vs actual freeze rate across the 4 phases (UDP vs TCP)
    phase_order = ["good_wan", "moderate_loss_jitter", "congested_bottleneck", "severe_impairment"]
    phase_zh = ["良好網路\n(good_wan)", "中度掉包\n(moderate)", "擁塞瓶頸\n(congested)", "重度損傷\n(severe)"]
    df["ens_prob"] = probs_curr["Ensemble-Pro"]
    x_p = np.arange(len(phase_order))
    w = 0.2

    udp_act = [df[(df["transport_mode"] == "UDP_Standard") & (df["network_phase"] == ph)]["playback_freeze_label"].mean() * 100 for ph in phase_order]
    udp_prd = [df[(df["transport_mode"] == "UDP_Standard") & (df["network_phase"] == ph)]["ens_prob"].mean() * 100 for ph in phase_order]
    tcp_act = [df[(df["transport_mode"] == "TCP_Fallback") & (df["network_phase"] == ph)]["playback_freeze_label"].mean() * 100 for ph in phase_order]
    tcp_prd = [df[(df["transport_mode"] == "TCP_Fallback") & (df["network_phase"] == ph)]["ens_prob"].mean() * 100 for ph in phase_order]

    ax2.bar(x_p - 1.5 * w, udp_act, width=w, color="#1d4ed8", label="UDP 實際凍結率 (%)")
    ax2.bar(x_p - 0.5 * w, udp_prd, width=w, color="#93c5fd", edgecolor="#1d4ed8", hatch="//", label="UDP 模型預測風險 (%)")
    ax2.bar(x_p + 0.5 * w, tcp_act, width=w, color="#dc2626", label="TCP 實際凍結率 (%)")
    ax2.bar(x_p + 1.5 * w, tcp_prd, width=w, color="#fca5a5", edgecolor="#dc2626", hatch="//", label="TCP 模型預測風險 (%)")
    ax2.set_xticks(x_p)
    ax2.set_xticklabels(phase_zh, fontweight="bold", fontsize=9.5)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("凍結率 / 預測凍結機率 (%)", fontweight="bold")
    ax2.set_title("(B) 全新影片實測：模型預測風險 vs. 實際凍結率（UDP / TCP 四階段）", fontsize=12, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    chart_out = os.path.join(BASE_DIR, "output_charts/qoe_unseen_football_live_test.png")
    fig.savefig(chart_out, dpi=300, bbox_inches="tight")
    shutil.copy(chart_out, os.path.join(PAGES_DIR, "assets/charts/qoe_unseen_football_live_test.png"))
    shutil.copy(chart_out, "/home/user/圖片/qoe_unseen_football_live_test.png")
    plt.close(fig)

    report = {
        "unseen_video": os.path.basename(UNSEEN_VIDEO),
        "total_stream_windows": int(len(df)),
        "actual_freeze_windows": int(y_curr.sum()),
        "actual_freeze_rate_pct": round(float(y_curr.mean() * 100), 2),
        "protocol_purity": pd.crosstab(df["transport_mode"], df["candidate_protocol"]).to_dict(),
        "current_window_models": results_curr,
        "next_window_t1_ensemble": result_next,
        "traditional_rules": results_rules,
        "ensemble_pro_per_protocol": per_proto,
        "single_window_inference_latency_ms": latencies,
    }
    with open(TEST_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    shutil.copy(TEST_REPORT_JSON, os.path.join(PAGES_DIR, "assets/data/unseen_football_test_report.json"))
    shutil.copy(HOLDOUT_CSV, os.path.join(PAGES_DIR, "assets/data/unseen_football_holdout_dataset.csv"))

    print("\n" + "=" * 80)
    print(f"✅ 全新未見過影片 ({os.path.basename(UNSEEN_VIDEO)}) 盲測完成！共 {len(df)} 筆 (凍結率 {y_curr.mean()*100:.2f}%)")
    print("=" * 80)
    print("\n--- Current-Window Saved Models vs Rules ---")
    for k, v in {**results_rules, **results_curr}.items():
        lat = f" | {latencies[k]:5.2f} ms/win" if k in latencies else ""
        print(f"  {k:24s} | Acc={v['accuracy']:5.2f}% | P={v['precision']:5.2f}% | R={v['recall']:5.2f}% | F1={v['f1_score']:5.2f}% | AUC={v['roc_auc']:5.2f}%{lat}")
    print("\n--- Next-Window Proactive Early Warning (t -> t+1) ---")
    v = result_next
    print(f"  {'Ensemble-Next (t+1)':24s} | Acc={v['accuracy']:5.2f}% | P={v['precision']:5.2f}% | R={v['recall']:5.2f}% | F1={v['f1_score']:5.2f}% | AUC={v['roc_auc']:5.2f}% | {latencies['Ensemble-Next (t+1)']:5.2f} ms/win")
    print("\n--- Per-Protocol Breakdown (Ensemble-Pro) ---")
    for m, v in per_proto.items():
        print(f"  {m:16s} (n={v['n_samples']}, freeze={v['actual_freeze_rate_pct']}%) | Acc={v['accuracy']:5.2f}% | F1={v['f1_score']:5.2f}% | AUC={v['roc_auc']:5.2f}%")


if __name__ == "__main__":
    main()
