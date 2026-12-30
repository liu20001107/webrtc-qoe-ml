#!/usr/bin/env python3
"""
Transport-Aware QoE Telemetry Collector for WebRTC (Real Linux Kernel tc-netem Edition - Calibrated Per-Stream v2)

Key fixes over v1:
1. Tests only real WebRTC transport protocols supported by mediasoup SFU: UDP_Standard vs TCP_Fallback
   (removed fake QUIC_Enabled which actually ran over UDP).
2. Records per-SSRC active inbound video streams independently (no multi-stream SUM/AVG mismatch,
   no 0-fps inactive stream dilution of FPS/jitter, no cross-stream jitter-buffer distortion).
3. Resolves candidate_protocol from transport.selectedCandidatePairId -> local-candidate.protocol,
   defaulting to 'unknown' rather than silently falling back to 'udp' on TCP congestion.
4. Calibrates tc-netem parameters for dual-pass loopback (sport+dport) and multi-stream sharing
   so every phase stays physically realistic without 8s bufferbloat deadlock.
5. Adds phase-transition warm-up + baseline prev_state reset so phases have equal sample counts
   and zero boundary contamination.
6. Emits NaN (empty cell) instead of artificial 0.0 / 1000.0 when no frames are decoded in a window;
   uses native WebRTC freeze counters consistently; removes constant-zero FIR columns.
7. Supports multiple independent runs (run_id) across different Y4M test videos for proper GroupKFold validation.
"""

import argparse
import csv
import json
import os
import signal
import ssl
import subprocess
import sys
import time
import urllib.request
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

BASE_DIR = "/home/user/文件/mediasoup-sfu/tests"
CHROME_BIN = os.path.join(BASE_DIR, "chrome/chrome-linux64/chrome")
DRIVER_BIN = os.path.join(BASE_DIR, "chrome/chromedriver-linux64/chromedriver")
TC_SCRIPT = os.path.join(BASE_DIR, "tc_netem_ctl.sh")
TARGET_URL = "https://140.118.107.178:3000"

OUTPUT_CSV = os.path.join(BASE_DIR, "transport_qoe_dataset.csv")
OUTPUT_SUMMARY_JSON = os.path.join(BASE_DIR, "transport_qoe_summary.json")

RUN_VIDEOS = [
    os.path.join(BASE_DIR, "foreman_cif.y4m"),
    os.path.join(BASE_DIR, "bus_cif.y4m"),
    os.path.join(BASE_DIR, "football_cif.y4m"),
]

# Calibrated Linux kernel tc-netem network regimes for 3 users (9 media streams sharing lo qdisc,
# with dual-pass sport+dport traversal) — monotonically progressive without permanent deadlock:
# (phase_name, tc_delay_ms, tc_jitter_ms, tc_loss_pct, tc_rate_kbit)
DEFAULT_PHASES = [
    ("good_wan", 10, 2, 0.0, 25000),
    ("moderate_loss_jitter", 25, 8, 2.0, 8500),
    ("congested_bottleneck", 45, 16, 5.0, 3200),
    ("severe_impairment", 75, 28, 9.0, 1400),
]

drivers = []
ssl_ctx = ssl._create_unverified_context()


def clear_tc_netem():
    try:
        subprocess.run(
            ["sudo", "-n", TC_SCRIPT, "clear"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def apply_tc_netem(delay_ms: int, jitter_ms: int, loss_pct: float, rate_kbit: int):
    try:
        subprocess.run(
            ["sudo", "-n", TC_SCRIPT, "set", str(delay_ms), str(jitter_ms), str(loss_pct), str(rate_kbit)],
            check=True,
        )
    except Exception as e:
        print(f"[-] 套用 tc netem 失敗: {e}")


def cleanup(sig=None, frame=None):
    clear_tc_netem()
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


def set_server_transport_mode(mode: str):
    url = f"{TARGET_URL}/api/transport-mode?mode={mode}"
    try:
        with urllib.request.urlopen(url, context=ssl_ctx, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"[-] 設定伺服器傳輸模式失敗: {e}")
        return None


def create_virtual_user(user_idx: int, room_id: str, video_path: str):
    options = webdriver.ChromeOptions()
    if os.path.exists(CHROME_BIN):
        options.binary_location = CHROME_BIN
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--disable-software-rasterizer")
    options.add_argument("--disable-extensions")
    options.add_argument("--disable-background-networking")
    options.add_argument("--use-fake-ui-for-media-stream")
    options.add_argument("--use-fake-device-for-media-stream")
    if video_path and os.path.exists(video_path):
        options.add_argument(f"--use-file-for-fake-video-capture={video_path}")
    options.add_argument("--allow-insecure-localhost")
    options.add_argument("--ignore-certificate-errors")
    options.add_argument("--blink-settings=imagesEnabled=false")
    options.add_argument("--disable-quic")

    if os.path.exists(DRIVER_BIN):
        service = Service(executable_path=DRIVER_BIN)
        driver = webdriver.Chrome(service=service, options=options)
    else:
        driver = webdriver.Chrome(options=options)

    driver.get(TARGET_URL)
    wait = WebDriverWait(driver, 15)

    room_input = wait.until(EC.presence_of_element_located((By.ID, "roomInput")))
    room_input.clear()
    room_input.send_keys(room_id)

    name_input = wait.until(EC.presence_of_element_located((By.ID, "nameInput")))
    name_input.clear()
    name_input.send_keys(f"QoEUser_{user_idx}")

    cam_checkbox = wait.until(EC.presence_of_element_located((By.ID, "checkCam")))
    if not cam_checkbox.is_selected():
        driver.execute_script("arguments[0].click();", cam_checkbox)

    join_btn = wait.until(EC.element_to_be_clickable((By.ID, "btnJoin")))
    join_btn.click()
    return driver


def disable_server_fake_bottleneck(driver):
    """Ensure server-side adaptive SFU and synthetic bottleneck simulation are OFF."""
    try:
        js = """
        const btnAdap = document.getElementById('btnToggleAdaptive');
        if (btnAdap && btnAdap.innerText.includes('開啟')) {
            btnAdap.click();
        }
        const btnBot = document.getElementById('btnToggleBottleneck');
        if (btnBot && btnBot.innerText.includes('惡劣擁塞')) {
            btnBot.click();
        }
        """
        driver.execute_script(js)
    except Exception:
        pass


def sample_per_stream_webrtc_stats(driver):
    stats_js = """
    return (async () => {
        const result = {
            candidateProtocol: 'unknown',
            rttMs: null,
            streams: []
        };

        const rttCandidates = [];

        async function extractTransportInfo(pc) {
            if (!pc) return { protocol: null, rttMs: null };
            const stats = await pc.getStats();
            const byId = new Map();
            stats.forEach(r => byId.set(r.id, r));

            let selectedPair = null;
            stats.forEach(r => {
                if (r.type === 'transport' && r.selectedCandidatePairId) {
                    const p = byId.get(r.selectedCandidatePairId);
                    if (p) selectedPair = p;
                }
            });

            if (!selectedPair) {
                stats.forEach(r => {
                    if (r.type === 'candidate-pair' && (r.nominated || r.state === 'succeeded')) {
                        if (!selectedPair || (r.bytesReceived || 0) > (selectedPair.bytesReceived || 0)) {
                            selectedPair = r;
                        }
                    }
                });
            }

            let protocol = null;
            let rttMs = null;
            if (selectedPair) {
                if (selectedPair.currentRoundTripTime !== undefined && selectedPair.currentRoundTripTime > 0) {
                    rttMs = selectedPair.currentRoundTripTime * 1000.0;
                }
                if (selectedPair.localCandidateId) {
                    const lc = byId.get(selectedPair.localCandidateId);
                    if (lc && lc.protocol) protocol = lc.protocol.toLowerCase();
                }
                if (!protocol && selectedPair.remoteCandidateId) {
                    const rc = byId.get(selectedPair.remoteCandidateId);
                    if (rc && rc.protocol) protocol = rc.protocol.toLowerCase();
                }
            }

            stats.forEach(r => {
                if (r.type === 'remote-inbound-rtp' && r.kind === 'video') {
                    if (r.roundTripTime !== undefined && r.roundTripTime > 0) {
                        rttCandidates.push(r.roundTripTime * 1000.0);
                    }
                }
            });

            return { protocol, rttMs, stats };
        }

        try {
            const sendInfo = await extractTransportInfo(window.peerConnection);
            if (sendInfo.rttMs !== null) rttCandidates.push(sendInfo.rttMs);
        } catch (e) {}

        try {
            const recvInfo = await extractTransportInfo(window.recvPeerConnection);
            if (recvInfo.protocol) result.candidateProtocol = recvInfo.protocol;
            if (recvInfo.rttMs !== null) rttCandidates.push(recvInfo.rttMs);

            if (recvInfo.stats) {
                recvInfo.stats.forEach(r => {
                    if (r.type === 'inbound-rtp' && r.kind === 'video') {
                        const pkts = r.packetsReceived || 0;
                        const frms = r.framesReceived || 0;
                        // Filter out mediasoup probator (ssrc=1234) and inactive/padding-only entries
                        if (Number(r.ssrc) === 1234 || frms === 0) return;

                        result.streams.push({
                            ssrc: String(r.ssrc || r.id),
                            packetsReceived: pkts,
                            packetsLost: Math.max(0, r.packetsLost || 0),
                            bytesReceived: r.bytesReceived || 0,
                            retransmittedPacketsReceived: r.retransmittedPacketsReceived || 0,
                            jitterMs: (r.jitter || 0) * 1000.0,
                            jitterBufferDelayS: r.jitterBufferDelay || 0.0,
                            jitterBufferTargetDelayS: r.jitterBufferTargetDelay || 0.0,
                            jitterBufferMinimumDelayS: r.jitterBufferMinimumDelay || 0.0,
                            jitterBufferEmittedCount: r.jitterBufferEmittedCount || 0,
                            fps: (r.framesPerSecond !== undefined && r.framesPerSecond !== null) ? r.framesPerSecond : null,
                            framesReceived: frms,
                            framesDecoded: r.framesDecoded || 0,
                            framesDropped: r.framesDropped || 0,
                            keyFramesDecoded: r.keyFramesDecoded || 0,
                            totalDecodeTimeS: r.totalDecodeTime || 0.0,
                            totalInterFrameDelayS: r.totalInterFrameDelay || 0.0,
                            nackCount: r.nackCount || 0,
                            pliCount: r.pliCount || 0,
                            qpSum: r.qpSum || 0,
                            freezeCount: r.freezeCount || 0,
                            totalFreezesDurationS: r.totalFreezesDuration || 0.0,
                        });
                    }
                });
            }
        } catch (e) {}

        if (rttCandidates.length > 0) {
            result.rttMs = rttCandidates.reduce((a, b) => a + b, 0) / rttCandidates.length;
        }

        return result;
    })();
    """
    try:
        return driver.execute_script(stats_js)
    except Exception:
        return None


def run_collection_for_transport(
    run_id: int,
    video_path: str,
    transport_mode: str,
    server_mode: str,
    phases: list,
    num_users: int = 3,
    samples_per_phase: int = 12,
    sample_interval_s: float = 1.5,
    phase_warmup_s: float = 4.0,
):
    global drivers
    drivers = []
    rows = []
    video_name = os.path.basename(video_path)

    print("\n" + "=" * 80)
    print(
        f"🚀 [Run {run_id} | {video_name}] 開始採集: 【{transport_mode}】 "
        f"(Server: {server_mode.upper()}, 用戶數: {num_users}, 每階段樣本: {samples_per_phase})"
    )
    print("=" * 80)

    clear_tc_netem()
    set_server_transport_mode(server_mode)
    room_id = f"qoe_r{run_id}_{server_mode}_{int(time.time())}"

    for i in range(1, num_users + 1):
        d = create_virtual_user(i, room_id=room_id, video_path=video_path)
        drivers.append(d)
        print(f"  [+] QoEUser_{i} 已連線")
        time.sleep(1.0)

    print("  [~] 等待 WebRTC 媒體通道建立與穩定 (6 秒)...")
    time.sleep(6.0)
    if drivers:
        disable_server_fake_bottleneck(drivers[0])
        time.sleep(1.0)

    for phase_name, delay_ms, jitter_ms, loss_pct, rate_kbit in phases:
        print(
            f"  [*] 切換網路階段 [{phase_name}] "
            f"(tc: delay={delay_ms}ms±{jitter_ms}ms, loss={loss_pct}%, rate={rate_kbit}kbit)"
        )
        apply_tc_netem(delay_ms=delay_ms, jitter_ms=jitter_ms, loss_pct=loss_pct, rate_kbit=rate_kbit)

        # Warm-up inside the new network regime so GCC/TCP converges before recording
        time.sleep(phase_warmup_s)

        # Reset prev_state at the start of every phase so there is ZERO cross-phase contamination
        prev_state = {}
        base_t = time.time()
        for idx, d in enumerate(drivers):
            snap = sample_per_stream_webrtc_stats(d)
            if snap:
                for st in snap.get("streams", []):
                    prev_state[(idx, st["ssrc"])] = (base_t, st)

        phase_rows = 0
        for step in range(samples_per_phase):
            time.sleep(sample_interval_s)
            now = time.time()
            ts_str = time.strftime("%Y-%m-%d %H:%M:%S")

            for idx, d in enumerate(drivers):
                snap = sample_per_stream_webrtc_stats(d)
                if not snap:
                    continue

                proto = snap.get("candidateProtocol", "unknown")
                rtt_ms = snap.get("rttMs")

                for st in snap.get("streams", []):
                    key = (idx, st["ssrc"])
                    prev = prev_state.get(key)
                    prev_state[key] = (now, st)
                    if not prev:
                        continue

                    prev_t, prev_st = prev
                    dt = max(0.1, now - prev_t)

                    d_bytes_rx = max(0, st["bytesReceived"] - prev_st["bytesReceived"])
                    d_pkts_rx = max(0, st["packetsReceived"] - prev_st["packetsReceived"])
                    d_pkts_lost = max(0, st["packetsLost"] - prev_st["packetsLost"])
                    d_retx_rx = max(0, st["retransmittedPacketsReceived"] - prev_st["retransmittedPacketsReceived"])

                    d_jb_delay_s = max(0.0, st["jitterBufferDelayS"] - prev_st["jitterBufferDelayS"])
                    d_jb_target_s = max(0.0, st["jitterBufferTargetDelayS"] - prev_st["jitterBufferTargetDelayS"])
                    d_jb_min_s = max(0.0, st["jitterBufferMinimumDelayS"] - prev_st["jitterBufferMinimumDelayS"])
                    d_jb_emitted = max(0, st["jitterBufferEmittedCount"] - prev_st["jitterBufferEmittedCount"])

                    d_frames_rx = max(0, st["framesReceived"] - prev_st["framesReceived"])
                    d_frames_dec = max(0, st["framesDecoded"] - prev_st["framesDecoded"])
                    d_frames_drop = max(0, st["framesDropped"] - prev_st["framesDropped"])
                    d_keyframes = max(0, st["keyFramesDecoded"] - prev_st["keyFramesDecoded"])
                    d_decode_time_s = max(0.0, st["totalDecodeTimeS"] - prev_st["totalDecodeTimeS"])
                    d_inter_frame_s = max(0.0, st["totalInterFrameDelayS"] - prev_st["totalInterFrameDelayS"])
                    d_qp_sum = max(0, st["qpSum"] - prev_st["qpSum"])

                    d_nack = max(0, st["nackCount"] - prev_st["nackCount"])
                    d_pli = max(0, st["pliCount"] - prev_st["pliCount"])

                    d_freeze_cnt = max(0, st["freezeCount"] - prev_st["freezeCount"])
                    d_freeze_dur_ms = max(0.0, (st["totalFreezesDurationS"] - prev_st["totalFreezesDurationS"]) * 1000.0)

                    rx_bitrate_kbps = (d_bytes_rx * 8.0) / (dt * 1000.0)
                    total_expected_pkts = d_pkts_rx + d_pkts_lost
                    pkt_loss_rate_pct = (d_pkts_lost / total_expected_pkts * 100.0) if total_expected_pkts > 0 else 0.0
                    retx_ratio_pct = (d_retx_rx / d_pkts_rx * 100.0) if d_pkts_rx > 0 else 0.0

                    if d_jb_emitted > 0:
                        jb_delay_ms = round(d_jb_delay_s / d_jb_emitted * 1000.0, 3)
                        jb_target_delay_ms = round(d_jb_target_s / d_jb_emitted * 1000.0, 3)
                        jb_min_delay_ms = round(d_jb_min_s / d_jb_emitted * 1000.0, 3)
                        jb_headroom_ms = round(jb_delay_ms - jb_min_delay_ms, 3)
                    else:
                        jb_delay_ms = ""
                        jb_target_delay_ms = ""
                        jb_min_delay_ms = ""
                        jb_headroom_ms = ""

                    if d_frames_dec > 0:
                        avg_decode_ms = round(d_decode_time_s / d_frames_dec * 1000.0, 3)
                        avg_inter_frame_ms = round(d_inter_frame_s / d_frames_dec * 1000.0, 3)
                        avg_qp = round(d_qp_sum / d_frames_dec, 2)
                    else:
                        avg_decode_ms = ""
                        avg_inter_frame_ms = ""
                        avg_qp = ""

                    # Single-stream FPS: prefer native WebRTC framesPerSecond; fall back to single-stream decoded/dt
                    if st["fps"] is not None:
                        fps = round(float(st["fps"]), 2)
                    else:
                        fps = round(d_frames_dec / dt, 2)

                    # Physically consistent freeze label:
                    # 1 if native WebRTC freeze occurred, OR 0 frames decoded in window (total stall),
                    # OR severe stall (fps < 5 or avg_inter_frame_delay > 200ms)
                    is_freeze = 1 if (
                        d_freeze_cnt > 0
                        or d_freeze_dur_ms > 0.0
                        or d_frames_dec == 0
                        or fps < 5.0
                        or (isinstance(avg_inter_frame_ms, float) and avg_inter_frame_ms > 200.0)
                    ) else 0

                    row = {
                        "run_id": run_id,
                        "video_source": video_name,
                        "timestamp": ts_str,
                        "dt_sec": round(dt, 3),
                        "transport_mode": transport_mode,
                        "candidate_protocol": proto,
                        "network_phase": phase_name,
                        "user_id": f"QoEUser_{idx + 1}",
                        "stream_ssrc": st["ssrc"],
                        "rtt_ms": round(rtt_ms, 2) if rtt_ms is not None else "",
                        "rx_bitrate_kbps": round(rx_bitrate_kbps, 2),
                        "packets_received_delta": d_pkts_rx,
                        "packets_lost_delta": d_pkts_lost,
                        "packet_loss_rate_pct": round(pkt_loss_rate_pct, 3),
                        "retransmitted_packets_delta": d_retx_rx,
                        "retransmission_ratio_pct": round(retx_ratio_pct, 3),
                        "jitter_ms": round(st["jitterMs"], 3),
                        "jitter_buffer_delay_ms": jb_delay_ms,
                        "jitter_buffer_target_delay_ms": jb_target_delay_ms,
                        "jitter_buffer_min_delay_ms": jb_min_delay_ms,
                        "jitter_buffer_headroom_ms": jb_headroom_ms,
                        "fps": fps,
                        "frames_received_delta": d_frames_rx,
                        "frames_decoded_delta": d_frames_dec,
                        "frames_dropped_delta": d_frames_drop,
                        "key_frames_decoded_delta": d_keyframes,
                        "avg_decode_time_ms": avg_decode_ms,
                        "avg_inter_frame_delay_ms": avg_inter_frame_ms,
                        "avg_qp": avg_qp,
                        "nack_count_Total": st["nackCount"],
                        "nack_delta": d_nack,
                        "pli_count_Total": st["pliCount"],
                        "pli_delta": d_pli,
                        "freeze_count_total": st["freezeCount"],
                        "freeze_count_delta": d_freeze_cnt,
                        "freeze_duration_delta_ms": round(d_freeze_dur_ms, 2),
                        "playback_freeze_label": is_freeze,
                    }
                    rows.append(row)
                    phase_rows += 1

        print(f"      -> 階段 [{phase_name}] 完成，收集 {phase_rows} 筆單流視窗樣本")

    clear_tc_netem()
    cleanup()
    print(f"  [✓] [Run {run_id}] 【{transport_mode}】 完成，共收集 {len(rows)} 筆樣本。")
    return rows


def safe_mean(vals):
    nums = [v for v in vals if isinstance(v, (int, float))]
    return round(sum(nums) / len(nums), 2) if nums else None


def main():
    parser = argparse.ArgumentParser(description="Calibrated Per-Stream WebRTC Transport QoE Collector")
    parser.add_argument("--runs", type=int, default=2, help="Number of independent runs (default: 2)")
    parser.add_argument("--samples", type=int, default=12, help="Samples per phase per run (default: 12)")
    parser.add_argument("--interval", type=float, default=1.5, help="Sampling interval in seconds (default: 1.5)")
    parser.add_argument("--warmup", type=float, default=10.0, help="Warm-up seconds after each phase switch (default: 10.0)")
    parser.add_argument("--users", type=int, default=3, help="Number of virtual users per room (default: 3)")
    parser.add_argument("--output-csv", type=str, default=OUTPUT_CSV, help="Output CSV path")
    parser.add_argument("--output-json", type=str, default=OUTPUT_SUMMARY_JSON, help="Output summary JSON path")
    args = parser.parse_args()

    print("=" * 80)
    print("  📊 Transport-Aware WebRTC QoE 指標採集系統 (校正版 v2 - Per-SSRC / Real UDP vs TCP)")
    print("=" * 80)

    configs = [
        ("UDP_Standard", "udp"),
        ("TCP_Fallback", "tcp"),
    ]

    all_rows = []
    try:
        for run_id in range(1, args.runs + 1):
            video_path = RUN_VIDEOS[(run_id - 1) % len(RUN_VIDEOS)]
            for transport_label, srv_mode in configs:
                rows = run_collection_for_transport(
                    run_id=run_id,
                    video_path=video_path,
                    transport_mode=transport_label,
                    server_mode=srv_mode,
                    phases=DEFAULT_PHASES,
                    num_users=args.users,
                    samples_per_phase=args.samples,
                    sample_interval_s=args.interval,
                    phase_warmup_s=args.warmup,
                )
                all_rows.extend(rows)
                time.sleep(2.0)
    finally:
        clear_tc_netem()
        set_server_transport_mode("udp")

    if not all_rows:
        print("[-] 未收集到任何數據，請確認伺服器狀態。")
        sys.exit(1)

    fieldnames = list(all_rows[0].keys())
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {}
    for mode, _ in configs:
        m_rows = [r for r in all_rows if r["transport_mode"] == mode]
        if not m_rows:
            continue
        freeze_samples = sum(r["playback_freeze_label"] for r in m_rows)
        protos = sorted(set(r["candidate_protocol"] for r in m_rows))
        summary[mode] = {
            "total_stream_windows": len(m_rows),
            "candidate_protocols_observed": protos,
            "freeze_windows": freeze_samples,
            "freeze_incidence_pct": round(freeze_samples / len(m_rows) * 100.0, 2),
            "avg_fps": safe_mean([r["fps"] for r in m_rows]),
            "avg_rtt_ms": safe_mean([r["rtt_ms"] for r in m_rows]),
            "avg_jitter_ms": safe_mean([r["jitter_ms"] for r in m_rows]),
            "avg_jitter_buffer_delay_ms": safe_mean([r["jitter_buffer_delay_ms"] for r in m_rows]),
            "avg_inter_frame_delay_ms": safe_mean([r["avg_inter_frame_delay_ms"] for r in m_rows]),
            "avg_rx_bitrate_kbps": safe_mean([r["rx_bitrate_kbps"] for r in m_rows]),
            "total_packets_lost": sum(r["packets_lost_delta"] for r in m_rows),
            "total_retransmitted_packets": sum(r["retransmitted_packets_delta"] for r in m_rows),
            "total_frames_dropped": sum(r["frames_dropped_delta"] for r in m_rows),
            "total_nack_events": sum(r["nack_delta"] for r in m_rows),
            "total_pli_events": sum(r["pli_delta"] for r in m_rows),
        }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(f"✅ 採集完成！總樣本數: {len(all_rows)} 筆")
    print(f"📁 CSV: {args.output_csv}")
    print(f"📁 JSON: {args.output_json}")
    print("=" * 80)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
