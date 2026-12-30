#!/usr/bin/env python3
"""
Zero-Shot Cross-Resolution Generalization Test (Trained on 352x288 CIF -> Tested on 1280x720 HD!)

1. Synthesizes a realistic 1280x720 @ 30fps Y4M video (`hd720p_motion_test.y4m`) by combining
   high-motion Football + Foreman CIF frames tiled/upscaled with moving high-frequency textures
   and crisp frame counters (so WebRTC VP8 generates realistic multi-Mbps 720p HD bitrates).
2. Streams it live over mediasoup SFU + Linux tc-netem (real UDP_Standard & TCP_Fallback across
   4 HD-calibrated network regimes) using our per-SSRC collector.
3. Evaluates our CIF-trained `.joblib` models directly with ZERO retraining and frozen threshold!
"""

import csv
import json
import os
import shutil
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BASE_DIR = "/home/user/文件/mediasoup-sfu/tests"
GH_DATA_DIR = "/home/user/桌面/webrtc-qoe-github-pages/assets/data"
sys.path.insert(0, BASE_DIR)

from collect_transport_qoe_metrics import (
    clear_tc_netem,
    run_collection_for_transport,
    set_server_transport_mode,
)
from train_enhanced_qoe_models import PRO_FEATURES, engineer_features

HD_Y4M = os.path.join(BASE_DIR, "hd720p_motion_test.y4m")
HD_CSV = os.path.join(BASE_DIR, "unseen_720p_hd_holdout_dataset.csv")
HD_JSON = os.path.join(BASE_DIR, "unseen_720p_hd_test_report.json")
TRAIN_JSON = os.path.join(BASE_DIR, "transport_qoe_ml_evaluation_report.json")

W_HD, H_HD = 1280, 720


def load_cif_y4m_frames(path: str, max_frames: int = 120):
    frames = []
    w, h = 352, 288
    ys = w * h
    uvs = (w // 2) * (h // 2)
    with open(path, "rb") as f:
        f.readline()
        while len(frames) < max_frames:
            if not f.readline():
                break
            raw = f.read(ys + 2 * uvs)
            if len(raw) < ys + 2 * uvs:
                break
            y = np.frombuffer(raw[:ys], dtype=np.uint8).reshape(h, w)
            u = np.frombuffer(raw[ys : ys + uvs], dtype=np.uint8).reshape(h // 2, w // 2)
            v = np.frombuffer(raw[ys + uvs :], dtype=np.uint8).reshape(h // 2, w // 2)
            u_up = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1).astype(np.float32) - 128.0
            v_up = np.repeat(np.repeat(v, 2, axis=0), 2, axis=1).astype(np.float32) - 128.0
            c = (y.astype(np.float32) - 16.0) * 1.16438356
            rgb = np.clip(
                np.stack([c + 1.59602678 * v_up, c - 0.39176229 * u_up - 0.81296765 * v_up, c + 2.01723214 * u_up], axis=-1),
                0, 255,
            ).astype(np.uint8)
            frames.append(rgb)
    return frames


def generate_hd720p_y4m(num_frames: int = 120):
    if os.path.exists(HD_Y4M) and os.path.getsize(HD_Y4M) > 100_000_000:
        print(f"[*] Reusing existing 720p HD test video: {HD_Y4M}")
        return
    print(f"[*] Building realistic 1280x720 @ 30fps HD Y4M ({num_frames} frames)...")
    fb = load_cif_y4m_frames(os.path.join(BASE_DIR, "football_cif.y4m"), num_frames)
    fm = load_cif_y4m_frames(os.path.join(BASE_DIR, "foreman_cif.y4m"), num_frames)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
    except Exception:
        font = ImageFont.load_default()

    with open(HD_Y4M, "wb") as fout:
        fout.write(b"YUV4MPEG2 W1280 H720 F30:1 Ip A1:1\n")
        for i in range(num_frames):
            # 2x2 conference-style HD mosaic combining high-motion sports + talking head (true 720p detail!)
            f1 = Image.fromarray(fb[i % len(fb)]).resize((640, 360), Image.BICUBIC)
            f2 = Image.fromarray(fm[i % len(fm)]).resize((640, 360), Image.BICUBIC)
            f3 = Image.fromarray(fb[(i + 40) % len(fb)]).resize((640, 360), Image.BICUBIC)
            f4 = Image.fromarray(fm[(i + 60) % len(fm)]).resize((640, 360), Image.BICUBIC)

            canvas = Image.new("RGB", (W_HD, H_HD))
            canvas.paste(f1, (0, 0))
            canvas.paste(f2, (640, 0))
            canvas.paste(f3, (0, 360))
            canvas.paste(f4, (640, 360))

            draw = ImageDraw.Draw(canvas)
            # Moving high-frequency bar + HD frame counter so encoder experiences real 720p motion
            bx = int((i * 17) % (W_HD - 160))
            draw.rectangle([0, 0, W_HD, 54], fill=(12, 12, 16))
            draw.text((20, 6), f"HD 720p  #{i+1:03d}/120  |  Sec {(i//30)+1:02d}", fill=(255, 255, 0), font=font)
            draw.rectangle([bx, 688, bx + 140, 718], fill=(240, 240, 240), outline=(20, 20, 20), width=3)

            rgb = np.asarray(canvas, dtype=np.uint8)
            rf, gf, bf = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
            y = np.clip(16.0 + (65.481 * rf + 128.553 * gf + 24.966 * bf) / 255.0, 16, 235).astype(np.uint8)
            u_f = 128.0 + (-37.797 * rf - 74.203 * gf + 112.0 * bf) / 255.0
            v_f = 128.0 + (112.0 * rf - 93.786 * gf - 18.214 * bf) / 255.0
            u = np.clip(u_f.reshape(H_HD // 2, 2, W_HD // 2, 2).mean(axis=(1, 3)), 16, 240).astype(np.uint8)
            v = np.clip(v_f.reshape(H_HD // 2, 2, W_HD // 2, 2).mean(axis=(1, 3)), 16, 240).astype(np.uint8)

            fout.write(b"FRAME\n")
            fout.write(y.tobytes())
            fout.write(u.tobytes())
            fout.write(v.tobytes())
    print(f"[✓] Generated {HD_Y4M} ({os.path.getsize(HD_Y4M)/1e6:.1f} MB)")


def main():
    generate_hd720p_y4m(120)

    # HD-calibrated 4 regimes (for 3 users = 9 HD streams sharing lo)
    hd_phases = [
        ("good_wan", 10, 2, 0.0, 35000),
        ("moderate_loss_jitter", 25, 8, 2.0, 10000),
        ("congested_bottleneck", 45, 16, 5.0, 4200),
        ("severe_impairment", 75, 28, 9.0, 1800),
    ]

    all_rows = []
    try:
        for mode_lbl, srv_mode in [("UDP_Standard", "udp"), ("TCP_Fallback", "tcp")]:
            rows = run_collection_for_transport(
                run_id=720,
                video_path=HD_Y4M,
                transport_mode=mode_lbl,
                server_mode=srv_mode,
                phases=hd_phases,
                num_users=3,
                samples_per_phase=6,
                sample_interval_s=1.5,
                phase_warmup_s=7.0,
            )
            all_rows.extend(rows)
            time.sleep(2.0)
    finally:
        clear_tc_netem()
        set_server_transport_mode("udp")

    with open(HD_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    shutil.copy(HD_CSV, os.path.join(GH_DATA_DIR, "unseen_720p_hd_holdout_dataset.csv"))

    df_raw = pd.read_csv(HD_CSV)
    df = engineer_features(df_raw)
    X = df[PRO_FEATURES]
    y = df["playback_freeze_label"].astype(int).values
    df_n = df.dropna(subset=["next_freeze_label"]).reset_index(drop=True)
    X_n, y_n = df_n[PRO_FEATURES], df_n["next_freeze_label"].astype(int).values

    with open(TRAIN_JSON, "r", encoding="utf-8") as f:
        tr = json.load(f)

    models = {
        "Ensemble-Pro (CIF->720p)": (
            joblib.load(os.path.join(BASE_DIR, "ensemble_pro_qoe_model.joblib")),
            tr["current_window_cross_video_loro"]["Ensemble-Pro (RF+ET+GBDT)"]["mean_calibrated_threshold"],
            X, y,
        ),
        "RF-Pro (CIF->720p)": (
            joblib.load(os.path.join(BASE_DIR, "rf_pro_qoe_model.joblib")),
            tr["current_window_cross_video_loro"]["RF-Pro (RF+ET)"]["mean_calibrated_threshold"],
            X, y,
        ),
        "HistGBDT-Pro (CIF->720p)": (
            joblib.load(os.path.join(BASE_DIR, "gbdt_pro_qoe_model.joblib")),
            tr["current_window_cross_video_loro"]["HistGBDT-Pro"]["mean_calibrated_threshold"],
            X, y,
        ),
        "MLP-Pro (CIF->720p)": (
            joblib.load(os.path.join(BASE_DIR, "mlp_pro_qoe_model.joblib")),
            tr["current_window_cross_video_loro"]["MLP-Pro (Deep NN)"]["mean_calibrated_threshold"],
            X, y,
        ),
        "Ensemble-Next t+1 (CIF->720p)": (
            joblib.load(os.path.join(BASE_DIR, "ensemble_next_window_qoe_model.joblib")),
            tr["next_window_t1_cross_video_loro"]["Ensemble-Pro (RF+ET+GBDT)"]["mean_calibrated_threshold"],
            X_n, y_n,
        ),
    }

    res = {}
    for name, (mdl, th, Xin, yin) in models.items():
        p = mdl.predict_proba(Xin)[:, 1]
        pred = (p >= th).astype(int)
        res[name] = {
            "threshold": round(float(th), 3),
            "accuracy": round(accuracy_score(yin, pred) * 100, 2),
            "precision": round(precision_score(yin, pred, zero_division=0) * 100, 2),
            "recall": round(recall_score(yin, pred, zero_division=0) * 100, 2),
            "f1_score": round(f1_score(yin, pred, zero_division=0) * 100, 2),
            "roc_auc": round(roc_auc_score(yin, p) * 100, 2),
            "pr_auc": round(average_precision_score(yin, p) * 100, 2),
        }

    # Check hard regimes only on 720p
    hard = df["network_phase"].isin(["congested_bottleneck", "severe_impairment"]).values
    p_ens = models["Ensemble-Pro (CIF->720p)"][0].predict_proba(X)[:, 1]
    th_ens = models["Ensemble-Pro (CIF->720p)"][1]
    hard_res = {
        "n_hard": int(hard.sum()),
        "freeze_rate_pct": round(float(y[hard].mean() * 100), 2),
        "accuracy": round(accuracy_score(y[hard], (p_ens[hard] >= th_ens).astype(int)) * 100, 2),
        "f1_score": round(f1_score(y[hard], (p_ens[hard] >= th_ens).astype(int), zero_division=0) * 100, 2),
        "roc_auc": round(roc_auc_score(y[hard], p_ens[hard]) * 100, 2) if len(np.unique(y[hard])) > 1 else None,
    }

    report = {
        "resolution": "1280x720 (HD 720p, Zero-Shot from 352x288 CIF-Trained Models)",
        "total_windows": int(len(df)),
        "good_wan_mean_bitrate_kbps": round(float(df[df["network_phase"] == "good_wan"]["rx_bitrate_kbps"].mean()), 1),
        "good_wan_mean_fps": round(float(df[df["network_phase"] == "good_wan"]["fps"].mean()), 2),
        "actual_freeze_rate_pct": round(float(y.mean() * 100), 2),
        "models": res,
        "hard_regimes_only_ensemble": hard_res,
    }
    with open(HD_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    shutil.copy(HD_JSON, os.path.join(GH_DATA_DIR, "unseen_720p_hd_test_report.json"))

    print("\n" + "=" * 80)
    print(f"✅ Zero-Shot 720p HD 跨解析度盲測完成！n={len(df)} (Good WAN 碼率={report['good_wan_mean_bitrate_kbps']} kbps, 凍結率={report['actual_freeze_rate_pct']}%)")
    print("=" * 80)
    for k, v in res.items():
        print(f"  {k:32s} | Acc={v['accuracy']:5.2f}% | P={v['precision']:5.2f}% | R={v['recall']:5.2f}% | F1={v['f1_score']:5.2f}% | AUC={v['roc_auc']:5.2f}%")
    print("  Hard-Regimes-Only (720p):", hard_res)


if __name__ == "__main__":
    main()
