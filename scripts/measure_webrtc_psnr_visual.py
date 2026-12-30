#!/usr/bin/env python3
"""
Real-Time WebRTC Frame-Aligned Visual PSNR & SSIM Evaluation Suite

Streams the numbered + binary-barcode video (`foreman_numbered_cif.y4m`) through real
mediasoup SFU + Linux kernel tc-netem (both UDP_Standard & TCP_Fallback across 4 regimes),
captures lossless PNG snapshots directly from the receiver's rendered <video> element,
decodes the 16-bit binary frame ID for 100% exact frame alignment, and computes:
  1. Exact Full-Reference PSNR (dB) on pure video ROI (excluding text banner & barcode)
  2. Exact Full-Reference SSIM (Wang et al. 2004 Gaussian-windowed) on pure video ROI
  3. Visually verified frame progression, frozen repeated frames, and skipped frames

Outputs (to `/home/user/桌面/論文數據與圖表/` & synced to GitHub Pages + `圖片/`):
  - webrtc_psnr_ssim_dataset.csv
  - webrtc_psnr_ssim_summary.json
  - Fig7_Visual_PSNR_Comparison.png   (Real received frame grid + 5-frame freeze filmstrip)
  - Fig8_PSNR_SSIM_TimeSeries_Curves.png (IEEE PSNR, SSIM & Frame-ID progression curves)
"""

import base64
import csv
import io
import json
import os
import shutil
import signal
import ssl
import subprocess
import sys
import time
import urllib.request
import warnings

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

BASE_DIR = "/home/user/文件/mediasoup-sfu/tests"
OUT_PAPER_DIR = "/home/user/桌面/論文數據與圖表"
GH_CHART_DIR = "/home/user/桌面/webrtc-qoe-github-pages/assets/charts"
GH_DATA_DIR = "/home/user/桌面/webrtc-qoe-github-pages/assets/data"
PICTURES_DIR = "/home/user/圖片"

sys.path.insert(0, BASE_DIR)
from generate_numbered_y4m import H, ROI_SLICE, W, decode_frame_bits_from_rgb

CHROME_BIN = os.path.join(BASE_DIR, "chrome/chrome-linux64/chrome")
DRIVER_BIN = os.path.join(BASE_DIR, "chrome/chromedriver-linux64/chromedriver")
TC_SCRIPT = os.path.join(BASE_DIR, "tc_netem_ctl.sh")
TARGET_URL = "https://140.118.107.178:3000"

NUMBERED_Y4M = os.path.join(BASE_DIR, "foreman_numbered_cif.y4m")
REF_NPY = os.path.join(BASE_DIR, "foreman_numbered_ref_rgb.npy")
OUT_CSV = os.path.join(BASE_DIR, "webrtc_psnr_ssim_dataset.csv")
OUT_JSON = os.path.join(BASE_DIR, "webrtc_psnr_ssim_summary.json")

# Calibrated 4 phases for 1-sender -> SFU -> 1-receiver (2 media legs sharing lo qdisc)
PHASES = [
    ("good_wan", 10, 2, 0.0, 10000),
    ("moderate_loss_jitter", 25, 8, 2.5, 1600),
    ("congested_bottleneck", 45, 16, 5.5, 650),
    ("severe_impairment", 75, 28, 10.0, 260),
]

PHASE_ORDER = [p[0] for p in PHASES]
PHASE_TITLES = {
    "good_wan": "Good WAN\n(0% loss)",
    "moderate_loss_jitter": "Moderate\n(2.5% loss)",
    "congested_bottleneck": "Congested\n(5.5% loss)",
    "severe_impairment": "Severe\n(10% loss)",
}
PHASE_SHADES = [("#edf7ed", "Good WAN"), ("#fff8e1", "Moderate"), ("#fff0e0", "Congested"), ("#fdecea", "Severe")]

# IEEE Academic styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
    "font.size": 10.0,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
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

drivers = []
ssl_ctx = ssl._create_unverified_context()


def clear_tc():
    subprocess.run(["sudo", "-n", TC_SCRIPT, "clear"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def apply_tc(delay_ms: int, jitter_ms: int, loss_pct: float, rate_kbit: int):
    subprocess.run(
        ["sudo", "-n", TC_SCRIPT, "set", str(delay_ms), str(jitter_ms), str(loss_pct), str(rate_kbit)],
        check=True,
    )


def set_server_mode(mode: str):
    url = f"{TARGET_URL}/api/transport-mode?mode={mode}"
    with urllib.request.urlopen(url, context=ssl_ctx, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def cleanup(sig=None, frame=None):
    clear_tc()
    for d in drivers:
        try:
            d.quit()
        except Exception:
            pass
    drivers.clear()
    if sig:
        sys.exit(0)


signal.signal(signal.SIGINT, cleanup)
signal.signal(signal.SIGTERM, cleanup)


def compute_psnr_ssim(ref_rgb: np.ndarray, recv_rgb: np.ndarray):
    """Compute exact Full-Reference RGB PSNR (dB) and Y-Luma SSIM (Wang et al. 2004) on pure ROI."""
    r1 = ref_rgb[ROI_SLICE].astype(np.float64)
    r2 = recv_rgb[ROI_SLICE].astype(np.float64)

    mse = float(np.mean((r1 - r2) ** 2))
    psnr = 50.0 if mse < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / mse))

    # Y-luma SSIM with sigma=1.5 Gaussian window
    y1 = 0.299 * r1[:, :, 0] + 0.587 * r1[:, :, 1] + 0.114 * r1[:, :, 2]
    y2 = 0.299 * r2[:, :, 0] + 0.587 * r2[:, :, 1] + 0.114 * r2[:, :, 2]
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = gaussian_filter(y1, sigma=1.5)
    mu2 = gaussian_filter(y2, sigma=1.5)
    s1_sq = np.maximum(0.0, gaussian_filter(y1 * y1, sigma=1.5) - mu1 * mu1)
    s2_sq = np.maximum(0.0, gaussian_filter(y2 * y2, sigma=1.5) - mu2 * mu2)
    s12 = gaussian_filter(y1 * y2, sigma=1.5) - mu1 * mu2
    ssim_map = ((2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1_sq + s2_sq + c2))
    ssim = float(np.clip(ssim_map.mean(), 0.0, 1.0))
    return round(psnr, 2), round(ssim, 4)


def launch_peer(name: str, room_id: str, enable_cam: bool):
    options = webdriver.ChromeOptions()
    if os.path.exists(CHROME_BIN):
        options.binary_location = CHROME_BIN
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--disable-software-rasterizer")
    options.add_argument("--disable-extensions")
    options.add_argument("--autoplay-policy=no-user-gesture-required")
    options.add_argument("--use-fake-ui-for-media-stream")
    options.add_argument("--use-fake-device-for-media-stream")
    if enable_cam:
        options.add_argument(f"--use-file-for-fake-video-capture={NUMBERED_Y4M}")
    options.add_argument("--allow-insecure-localhost")
    options.add_argument("--ignore-certificate-errors")
    options.add_argument("--disable-quic")

    service = Service(executable_path=DRIVER_BIN) if os.path.exists(DRIVER_BIN) else None
    driver = webdriver.Chrome(service=service, options=options) if service else webdriver.Chrome(options=options)

    driver.get(TARGET_URL)
    wait = WebDriverWait(driver, 15)

    room_in = wait.until(EC.presence_of_element_located((By.ID, "roomInput")))
    room_in.clear()
    room_in.send_keys(room_id)

    name_in = wait.until(EC.presence_of_element_located((By.ID, "nameInput")))
    name_in.clear()
    name_in.send_keys(name)

    cam_cb = wait.until(EC.presence_of_element_located((By.ID, "checkCam")))
    if enable_cam and not cam_cb.is_selected():
        driver.execute_script("arguments[0].click();", cam_cb)
    elif not enable_cam and cam_cb.is_selected():
        driver.execute_script("arguments[0].click();", cam_cb)

    wait.until(EC.element_to_be_clickable((By.ID, "btnJoin"))).click()
    return driver


def disable_adaptive(driver):
    try:
        driver.execute_script("""
            const btnAdap = document.getElementById('btnToggleAdaptive');
            if (btnAdap && btnAdap.innerText.includes('開啟')) btnAdap.click();
            const btnBot = document.getElementById('btnToggleBottleneck');
            if (btnBot && btnBot.innerText.includes('惡劣擁塞')) btnBot.click();
        """)
    except Exception:
        pass


def capture_remote_frame(driver):
    """Capture lossless PNG frame from the remote <video> element scaled to 352x288."""
    js = f"""
    const vid = document.querySelector('.video-box:not(#box-local) video');
    if (!vid || vid.readyState < 2 || vid.videoWidth === 0) return null;
    if (!window.__psnrCanvas) {{
        window.__psnrCanvas = document.createElement('canvas');
        window.__psnrCanvas.width = {W};
        window.__psnrCanvas.height = {H};
    }}
    const ctx = window.__psnrCanvas.getContext('2d');
    ctx.drawImage(vid, 0, 0, {W}, {H});
    return {{
        png: window.__psnrCanvas.toDataURL('image/png'),
        vw: vid.videoWidth,
        vh: vid.videoHeight
    }};
    """
    res = driver.execute_script(js)
    if not res or not res.get("png"):
        return None, 0, 0
    b64 = res["png"].split(",", 1)[1]
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return np.asarray(img, dtype=np.uint8), int(res["vw"]), int(res["vh"])


def run_mode(transport_mode: str, server_mode: str, ref_frames: np.ndarray, captures_per_phase: int = 24):
    global drivers
    drivers = []
    rows = []
    saved_frames = {}  # (mode, phase) -> list of (rgb, frame_id, psnr, ssim, vw, vh)

    print(f"\n{'='*76}\n🎥 開始即時 PSNR/SSIM 視覺實測: 【{transport_mode}】\n{'='*76}")
    clear_tc()
    set_server_mode(server_mode)
    room_id = f"psnr_{server_mode}_{int(time.time())}"

    sender = launch_peer("PSNR_Sender", room_id, enable_cam=True)
    drivers.append(sender)
    time.sleep(1.5)
    receiver = launch_peer("PSNR_Receiver", room_id, enable_cam=False)
    drivers.append(receiver)

    print("  [~] 等待 WebRTC 視訊軌道建立並開始渲染 (6 秒)...")
    time.sleep(6.0)
    disable_adaptive(sender)
    time.sleep(1.0)

    # Ensure remote video is actively playing in headless mode
    receiver.execute_script("""
        const v = document.querySelector('.video-box:not(#box-local) video');
        if (v) { v.muted = true; v.play().catch(()=>{}); }
    """)

    step_global = 0
    for phase_name, delay_ms, jitter_ms, loss_pct, rate_kbit in PHASES:
        print(f"  [*] 切換網路階段 [{phase_name}] (delay={delay_ms}±{jitter_ms}ms, loss={loss_pct}%, rate={rate_kbit}kbit)")
        apply_tc(delay_ms, jitter_ms, loss_pct, rate_kbit)
        time.sleep(5.5)  # Warm-up inside new network regime

        prev_fid = None
        phase_snaps = []
        aligned_cnt = 0
        for s in range(captures_per_phase):
            t_start = time.time()
            rgb, vw, vh = capture_remote_frame(receiver)
            if rgb is None:
                time.sleep(0.25)
                continue

            fid = decode_frame_bits_from_rgb(rgb)
            if fid is not None:
                psnr, ssim = compute_psnr_ssim(ref_frames[fid], rgb)
                aligned_cnt += 1
                is_visual_freeze = 1 if (prev_fid is not None and fid == prev_fid) else 0
                frame_advance = ((fid - prev_fid) % 300) if prev_fid is not None else None
                prev_fid = fid
                phase_snaps.append((rgb.copy(), fid, psnr, ssim, vw, vh))
            else:
                psnr, ssim, is_visual_freeze, frame_advance = None, None, None, None

            rows.append({
                "transport_mode": transport_mode,
                "network_phase": phase_name,
                "global_step": step_global,
                "elapsed_s": round(step_global * 0.25, 2),
                "step_in_phase": s,
                "aligned_frame_id": (fid + 1) if fid is not None else "",
                "frame_advance": frame_advance if frame_advance is not None else "",
                "is_visual_freeze": is_visual_freeze if is_visual_freeze is not None else "",
                "psnr_db": psnr if psnr is not None else "",
                "ssim": ssim if ssim is not None else "",
                "video_width": vw,
                "video_height": vh,
            })
            step_global += 1

            elapsed = time.time() - t_start
            if elapsed < 0.25:
                time.sleep(0.25 - elapsed)

        saved_frames[(transport_mode, phase_name)] = phase_snaps
        psnrs = [x[2] for x in phase_snaps]
        ssims = [x[3] for x in phase_snaps]
        frz_r = np.mean([1 if (i > 0 and phase_snaps[i][1] == phase_snaps[i - 1][1]) else 0 for i in range(1, len(phase_snaps))]) * 100 if len(phase_snaps) > 1 else 0.0
        print(
            f"      -> 對齊成功 {aligned_cnt}/{captures_per_phase} 幀 | "
            f"平均 PSNR={np.mean(psnrs):.2f} dB | SSIM={np.mean(ssims):.4f} | "
            f"視覺凍結比例={frz_r:.1f}% | 解析度={phase_snaps[-1][4]}x{phase_snaps[-1][5] if phase_snaps else 0}"
        )

    cleanup()
    return rows, saved_frames


def save_fig_all(fig, fname: str):
    for d in [OUT_PAPER_DIR, GH_CHART_DIR, PICTURES_DIR]:
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, fname), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[✓] Saved 300 DPI: {os.path.join(OUT_PAPER_DIR, fname)}")


def plot_visual_comparison(ref_frames: np.ndarray, all_snaps: dict):
    """
    Fig. 7:
      Top 3x4 Grid: Original Ref / UDP_Standard / TCP_Fallback across the 4 network regimes
      Bottom 2x5 Filmstrip: 5 consecutive 0.25s snapshots in Good WAN (smooth # progression)
                            vs Severe (visibly frozen repeated frame numbers & heavy blur)
    """
    fig = plt.figure(figsize=(13.2, 11.4))
    gs = fig.add_gridspec(5, 1, height_ratios=[1.0, 1.0, 1.0, 0.14, 1.85], hspace=0.28)

    # Top 3 rows x 4 cols: Quality Matrix
    top_gs = gs[0:3].subgridspec(3, 4, wspace=0.08, hspace=0.26)
    row_labels = ["Original Ref.\n(Source Frame)", "UDP_Standard\n(Received)", "TCP_Fallback\n(Received)"]

    for col_i, ph in enumerate(PHASE_ORDER):
        udp_list = all_snaps.get(("UDP_Standard", ph), [])
        tcp_list = all_snaps.get(("TCP_Fallback", ph), [])

        # Pick median-PSNR representative frame for UDP & TCP in each phase
        u_rep = sorted(udp_list, key=lambda x: x[2])[len(udp_list) // 2] if udp_list else None
        t_rep = sorted(tcp_list, key=lambda x: x[2])[len(tcp_list) // 2] if tcp_list else None
        ref_fid = u_rep[1] if u_rep else 0

        # Row 0: Original Reference matching UDP frame
        ax0 = fig.add_subplot(top_gs[0, col_i])
        ax0.imshow(ref_frames[ref_fid])
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_title(f"{PHASE_TITLES[ph]}\nRef #{ref_fid + 1:03d} (352×288)", fontsize=9.2, fontweight="bold")
        if col_i == 0:
            ax0.set_ylabel(row_labels[0], fontsize=9.5, fontweight="bold")

        # Row 1: UDP Received
        ax1 = fig.add_subplot(top_gs[1, col_i])
        if u_rep:
            ax1.imshow(u_rep[0])
            ax1.set_title(f"Frame #{u_rep[1] + 1:03d} | {u_rep[4]}×{u_rep[5]}\nPSNR: {u_rep[2]:.2f} dB | SSIM: {u_rep[3]:.3f}", fontsize=8.6, color=C_BLUE, fontweight="bold")
        ax1.set_xticks([]); ax1.set_yticks([])
        if col_i == 0:
            ax1.set_ylabel(row_labels[1], fontsize=9.5, fontweight="bold", color=C_BLUE)

        # Row 2: TCP Received
        ax2 = fig.add_subplot(top_gs[2, col_i])
        if t_rep:
            ax2.imshow(t_rep[0])
            ax2.set_title(f"Frame #{t_rep[1] + 1:03d} | {t_rep[4]}×{t_rep[5]}\nPSNR: {t_rep[2]:.2f} dB | SSIM: {t_rep[3]:.3f}", fontsize=8.6, color=C_RED, fontweight="bold")
        ax2.set_xticks([]); ax2.set_yticks([])
        if col_i == 0:
            ax2.set_ylabel(row_labels[2], fontsize=9.5, fontweight="bold", color=C_RED)

    # Bottom 2x5 Filmstrip: 5 consecutive 0.25s frames (Good WAN vs Severe)
    bot_gs = gs[4].subgridspec(2, 5, wspace=0.06, hspace=0.32)

    good_seq = all_snaps.get(("UDP_Standard", "good_wan"), [])[:5]
    # Find the clearest frozen run in Severe (prefer TCP or UDP whichever has the longest repeated-frame stretch)
    best_sev_seq = []
    best_sev_label = "Severe (TCP)"
    best_repeats = -1
    for mode_k, m_lbl in [("TCP_Fallback", "Severe (TCP)"), ("UDP_Standard", "Severe (UDP)")]:
        seq = all_snaps.get((mode_k, "severe_impairment"), [])
        for start in range(max(0, len(seq) - 5)):
            win = seq[start : start + 5]
            reps = sum(1 for k in range(1, len(win)) if win[k][1] == win[k - 1][1])
            if reps > best_repeats:
                best_repeats = reps
                best_sev_seq = win
                best_sev_label = m_lbl

    for j in range(5):
        # Row A: Smooth progression in Good WAN
        ax_g = fig.add_subplot(bot_gs[0, j])
        if j < len(good_seq):
            snap = good_seq[j]
            ax_g.imshow(snap[0])
            ax_g.set_title(f"t+{j*0.25:.2f}s → #{snap[1]+1:03d} ({snap[2]:.1f} dB)", fontsize=8.4, color=C_GREEN, fontweight="bold")
        ax_g.set_xticks([]); ax_g.set_yticks([])
        if j == 0:
            ax_g.set_ylabel("Good WAN\n(Smooth)", fontsize=9.0, fontweight="bold", color=C_GREEN)

        # Row B: Frozen/Degraded progression in Severe
        ax_s = fig.add_subplot(bot_gs[1, j])
        if j < len(best_sev_seq):
            snap = best_sev_seq[j]
            is_rep = (j > 0 and snap[1] == best_sev_seq[j - 1][1])
            tag = " [FROZEN]" if is_rep else ""
            ax_s.imshow(snap[0])
            ax_s.set_title(f"t+{j*0.25:.2f}s → #{snap[1]+1:03d}{tag}\n({snap[2]:.1f} dB)", fontsize=8.3, color=C_RED, fontweight="bold")
            if is_rep:
                for sp in ax_s.spines.values():
                    sp.set_edgecolor(C_RED)
                    sp.set_linewidth(2.2)
        ax_s.set_xticks([]); ax_s.set_yticks([])
        if j == 0:
            ax_s.set_ylabel(f"{best_sev_label}\n(Freeze/Blur)", fontsize=9.0, fontweight="bold", color=C_RED)

    fig.suptitle(
        "Fig. 7. Visual Quality & Frame-Number Verification Across Network Regimes (Frame-Aligned PSNR / SSIM)",
        fontsize=12.0,
        fontweight="bold",
        y=0.995,
    )
    save_fig_all(fig, "Fig7_Visual_PSNR_Comparison.png")


def plot_psnr_ssim_curves(df: pd.DataFrame):
    """Fig. 8: IEEE 3-Panel Curve Plot — PSNR (dB), SSIM, and Visible Frame-Number Progression."""
    fig, axs = plt.subplots(3, 1, figsize=(9.2, 7.8), sharex=True)

    seg_s = 24 * 0.25  # 6.0s per phase
    for ax in axs:
        for i, (col, lbl) in enumerate(PHASE_SHADES):
            ax.axvspan(i * seg_s - 0.12, (i + 1) * seg_s - 0.12, color=col, alpha=0.55, zorder=0)
            if ax == axs[0]:
                ax.text(
                    (i + 0.5) * seg_s - 0.12,
                    1.03,
                    lbl,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=9.2,
                    fontweight="bold",
                )
        for i in range(1, 4):
            ax.axvline(i * seg_s - 0.12, color="#777777", linestyle=":", linewidth=0.9, zorder=1)
        ax.grid(True, alpha=0.5, zorder=1)

    udp = df[df["transport_mode"] == "UDP_Standard"].dropna(subset=["psnr_db"])
    tcp = df[df["transport_mode"] == "TCP_Fallback"].dropna(subset=["psnr_db"])

    # (a) PSNR (dB)
    axs[0].plot(udp["elapsed_s"], udp["psnr_db"], color=C_BLUE, marker="o", markersize=3.0, linewidth=1.6, label="UDP_Standard PSNR (dB)")
    axs[0].plot(tcp["elapsed_s"], tcp["psnr_db"], color=C_RED, linestyle="--", marker="s", markersize=3.0, linewidth=1.6, label="TCP_Fallback PSNR (dB)")
    axs[0].set_ylabel("PSNR (dB)")
    axs[0].set_ylim(18, 45)
    axs[0].legend(loc="lower left", frameon=True, framealpha=0.92)
    axs[0].text(0.01, 0.87, "(a)", transform=axs[0].transAxes, fontweight="bold")

    # (b) SSIM
    axs[1].plot(udp["elapsed_s"], udp["ssim"], color=C_BLUE, marker="o", markersize=3.0, linewidth=1.6, label="UDP_Standard SSIM")
    axs[1].plot(tcp["elapsed_s"], tcp["ssim"], color=C_RED, linestyle="--", marker="s", markersize=3.0, linewidth=1.6, label="TCP_Fallback SSIM")
    axs[1].set_ylabel("SSIM (0–1)")
    axs[1].set_ylim(0.55, 1.01)
    axs[1].legend(loc="lower left", frameon=True, framealpha=0.92)
    axs[1].text(0.01, 0.87, "(b)", transform=axs[1].transAxes, fontweight="bold")

    # (c) Visible Frame Number Progression (#1..#300) — flat steps = visual freeze!
    axs[2].step(udp["elapsed_s"], udp["aligned_frame_id"], where="post", color=C_BLUE, linewidth=1.6, label="UDP Rendered Frame # (flat = freeze)")
    axs[2].step(tcp["elapsed_s"], tcp["aligned_frame_id"], where="post", color=C_RED, linestyle="--", linewidth=1.6, label="TCP Rendered Frame # (flat = freeze)")
    axs[2].set_ylabel("Rendered Frame #")
    axs[2].set_ylim(0, 315)
    axs[2].set_xlabel("Active Sampling Timeline Across Network Regimes (s) — 4 Hz Lossless Receiver Capture")
    axs[2].legend(loc="upper right", frameon=True, framealpha=0.92)
    axs[2].text(0.01, 0.87, "(c)", transform=axs[2].transAxes, fontweight="bold")

    fig.suptitle(
        "Fig. 8. Frame-Aligned Full-Reference PSNR, SSIM, and Visible Frame-Number Progression (UDP vs. TCP)",
        fontsize=11.2,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    save_fig_all(fig, "Fig8_PSNR_SSIM_TimeSeries_Curves.png")


def main():
    ref_frames = np.load(REF_NPY)
    all_rows = []
    all_snaps = {}

    try:
        for mode_lbl, srv_mode in [("UDP_Standard", "udp"), ("TCP_Fallback", "tcp")]:
            rows, snaps = run_mode(mode_lbl, srv_mode, ref_frames, captures_per_phase=24)
            all_rows.extend(rows)
            all_snaps.update(snaps)
            time.sleep(2.0)
    finally:
        clear_tc()
        set_server_mode("udp")

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_CSV, index=False)
    shutil.copy(OUT_CSV, os.path.join(GH_DATA_DIR, "webrtc_psnr_ssim_dataset.csv"))
    shutil.copy(OUT_CSV, os.path.join(OUT_PAPER_DIR, "Table3_PSNR_SSIM_Raw.csv"))

    # Convert numeric cols for summary & plotting
    for c in ["aligned_frame_id", "psnr_db", "ssim", "is_visual_freeze", "video_width", "video_height"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    summary = {}
    for mode in ["UDP_Standard", "TCP_Fallback"]:
        summary[mode] = {}
        for ph in PHASE_ORDER:
            sub = df[(df["transport_mode"] == mode) & (df["network_phase"] == ph)]
            valid = sub.dropna(subset=["psnr_db"])
            summary[mode][ph] = {
                "aligned_frames": int(len(valid)),
                "total_captures": int(len(sub)),
                "alignment_rate_pct": round(len(valid) / max(1, len(sub)) * 100, 1),
                "psnr_mean_db": round(float(valid["psnr_db"].mean()), 2) if len(valid) else None,
                "psnr_min_db": round(float(valid["psnr_db"].min()), 2) if len(valid) else None,
                "ssim_mean": round(float(valid["ssim"].mean()), 4) if len(valid) else None,
                "visual_freeze_rate_pct": round(float(valid["is_visual_freeze"].mean() * 100), 1) if len(valid) else None,
                "resolution_mode": f"{int(valid['video_width'].mode().iloc[0])}x{int(valid['video_height'].mode().iloc[0])}" if len(valid) else "N/A",
            }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    shutil.copy(OUT_JSON, os.path.join(GH_DATA_DIR, "webrtc_psnr_ssim_summary.json"))

    plot_visual_comparison(ref_frames, all_snaps)
    plot_psnr_ssim_curves(df)

    print("\n" + "=" * 78)
    print("✅ 即時 WebRTC 幀對齊 PSNR / SSIM 視覺實驗完成！")
    print("=" * 78)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
