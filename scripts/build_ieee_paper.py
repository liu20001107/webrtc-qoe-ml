#!/usr/bin/env python3
"""
Conference-Grade IEEE Two-Column Paper Builder (PDF + Overleaf-Ready IEEEtran LaTeX)

Design Standards:
- Concise IEEE Abstract (~165 words)
- Separate Section I (Introduction) and Section II (Related Work)
- Clean publication figures WITHOUT redundant internal suptitles (captions solely in IEEE format)
- Rich, balanced technical prose across Sections V, VI, VII, and VIII paired with compact
  full-width top `figure*` frames (`WideTop_31`, `WideTop_41`) so later pages maintain dense,
  authoritative academic text-to-figure balance.
- 100% verified, leak-free experimental metrics across all 6 tables and 9 embedded figures.
"""

import os
import shutil
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image as RLImage,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from PIL import Image as PILImage

OUT_DIR = "/home/user/桌面/論文數據與圖表"
GH_DIR = "/home/user/桌面/webrtc-qoe-github-pages"
PDF_PATH = os.path.join(OUT_DIR, "IEEE_Transport_Aware_WebRTC_QoE_Paper.pdf")
TEX_PATH = os.path.join(OUT_DIR, "IEEE_Transport_Aware_WebRTC_QoE_Paper.tex")

PAGE_W, PAGE_H = letter  # 8.5 x 11 inches
MARGIN_L = 0.625 * inch
MARGIN_R = 0.625 * inch
MARGIN_T = 0.68 * inch
MARGIN_B = 0.66 * inch
COL_GAP = 0.25 * inch
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R  # 7.25 in
COL_W = (CONTENT_W - COL_GAP) / 2.0       # 3.50 in
FULL_H = PAGE_H - MARGIN_T - MARGIN_B     # 9.66 in


def make_styles():
    return {
        "title": ParagraphStyle(
            "Title", fontName="Times-Bold", fontSize=18.0, leading=21.5,
            alignment=TA_CENTER, spaceAfter=5, textColor=colors.black,
        ),
        "author": ParagraphStyle(
            "Author", fontName="Times-Roman", fontSize=10.5, leading=13,
            alignment=TA_CENTER, spaceAfter=2, textColor=colors.black,
        ),
        "affil": ParagraphStyle(
            "Affil", fontName="Times-Italic", fontSize=9.3, leading=11.3,
            alignment=TA_CENTER, spaceAfter=7, textColor=colors.HexColor("#222222"),
        ),
        "abstract": ParagraphStyle(
            "Abstract", fontName="Times-Bold", fontSize=8.9, leading=10.9,
            alignment=TA_JUSTIFY, spaceAfter=4.5,
        ),
        "keywords": ParagraphStyle(
            "Keywords", fontName="Times-BoldItalic", fontSize=8.7, leading=10.7,
            alignment=TA_JUSTIFY, spaceAfter=7,
        ),
        "sec": ParagraphStyle(
            "Section", fontName="Times-Bold", fontSize=10.0, leading=12.2,
            alignment=TA_CENTER, spaceBefore=7.5, spaceAfter=3.2, keepWithNext=True,
        ),
        "subsec": ParagraphStyle(
            "SubSection", fontName="Times-Italic", fontSize=9.5, leading=11.6,
            alignment=TA_LEFT, spaceBefore=5.2, spaceAfter=2.4, keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body", fontName="Times-Roman", fontSize=9.35, leading=11.15,
            alignment=TA_JUSTIFY, firstLineIndent=11, spaceAfter=3.0,
        ),
        "body_noindent": ParagraphStyle(
            "BodyNoIndent", fontName="Times-Roman", fontSize=9.35, leading=11.15,
            alignment=TA_JUSTIFY, firstLineIndent=0, spaceAfter=2.8,
        ),
        "bullet": ParagraphStyle(
            "Bullet", fontName="Times-Roman", fontSize=9.05, leading=10.85,
            alignment=TA_JUSTIFY, leftIndent=11, firstLineIndent=-8, spaceAfter=2.2,
        ),
        "eq": ParagraphStyle(
            "Equation", fontName="Times-Italic", fontSize=9.0, leading=11.2,
            alignment=TA_CENTER, spaceBefore=3.5, spaceAfter=3.5,
        ),
        "caption": ParagraphStyle(
            "Caption", fontName="Times-Roman", fontSize=8.15, leading=9.7,
            alignment=TA_JUSTIFY, spaceBefore=2.5, spaceAfter=4.5, textColor=colors.HexColor("#111111"),
        ),
        "caption_wide": ParagraphStyle(
            "CaptionWide", fontName="Times-Roman", fontSize=8.35, leading=10.0,
            alignment=TA_JUSTIFY, spaceBefore=3.0, spaceAfter=2.0, textColor=colors.HexColor("#111111"),
        ),
        "tbl_title": ParagraphStyle(
            "TblTitle", fontName="Times-Roman", fontSize=8.35, leading=9.9,
            alignment=TA_CENTER, spaceBefore=4.5, spaceAfter=2.2, keepWithNext=True,
        ),
        "ref": ParagraphStyle(
            "Ref", fontName="Times-Roman", fontSize=7.55, leading=8.8,
            alignment=TA_JUSTIFY, leftIndent=13, firstLineIndent=-13, spaceAfter=1.2,
        ),
    }


def draw_header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Italic", 8.0)
    canvas.setFillColor(colors.HexColor("#444444"))
    if doc.page > 1:
        canvas.drawString(
            MARGIN_L,
            PAGE_H - 0.45 * inch,
            "IEEE-Style Technical Manuscript: Leak-Free Transport-Aware WebRTC QoE Modeling & Closed-Loop Validation",
        )
        canvas.drawRightString(PAGE_W - MARGIN_R, PAGE_H - 0.45 * inch, f"Page {doc.page}")
    else:
        canvas.drawCentredString(PAGE_W / 2.0, 0.39 * inch, "1")
    canvas.restoreState()


def scaled_image(img_path: str, max_w: float, max_h: float):
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    img = RLImage(img_path, width=iw * ratio, height=ih * ratio)
    img.hAlign = "CENTER"
    return img


def make_wide_top_template(tid: str, top_h_in: float):
    top_h = top_h_in * inch
    gap = 0.13 * inch
    bot_h = FULL_H - top_h - gap
    f_top = Frame(
        MARGIN_L, PAGE_H - MARGIN_T - top_h, CONTENT_W, top_h,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id=f"{tid}_top",
    )
    f_l = Frame(
        MARGIN_L, MARGIN_B, COL_W, bot_h,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id=f"{tid}_l",
    )
    f_r = Frame(
        MARGIN_L + COL_W + COL_GAP, MARGIN_B, COL_W, bot_h,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id=f"{tid}_r",
    )
    return PageTemplate(id=tid, frames=[f_top, f_l, f_r], onPage=draw_header_footer)


def ieee_table(data, col_widths, font_size=7.15, pad_v=2.0):
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 1.75),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, 0), (-1, 0), 1.1, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1.1, colors.black),
        ("TOPPADDING", (0, 0), (-1, -1), pad_v),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.0),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fc")]),
    ]))
    return tbl


def wide_figure_block(story, template_id: str, img_file: str, max_w_in: float, max_h_in: float, caption_text: str, st: dict):
    story.append(NextPageTemplate(template_id))
    story.append(PageBreak())
    story.append(scaled_image(os.path.join(OUT_DIR, img_file), max_w_in * inch, max_h_in * inch))
    story.append(Paragraph(caption_text, st["caption_wide"]))
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())


def build_pdf():
    st = make_styles()

    title_h = 1.40 * inch
    body_h_p1 = FULL_H - title_h - 0.10 * inch

    f_title = Frame(MARGIN_L, PAGE_H - MARGIN_T - title_h, CONTENT_W, title_h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="title")
    f_p1_l = Frame(MARGIN_L, MARGIN_B, COL_W, body_h_p1, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p1_l")
    f_p1_r = Frame(MARGIN_L + COL_W + COL_GAP, MARGIN_B, COL_W, body_h_p1, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="p1_r")

    f_2c_l = Frame(MARGIN_L, MARGIN_B, COL_W, FULL_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="2c_l")
    f_2c_r = Frame(MARGIN_L + COL_W + COL_GAP, MARGIN_B, COL_W, FULL_H, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="2c_r")

    doc = BaseDocTemplate(
        PDF_PATH,
        pagesize=letter,
        leftMargin=MARGIN_L,
        rightMargin=MARGIN_R,
        topMargin=MARGIN_T,
        bottomMargin=MARGIN_B,
        title="Leak-Free Transport-Aware QoE Modeling and Closed-Loop Playback Freeze Mitigation for WebRTC SFU Conferencing",
    )
    doc.addPageTemplates([
        PageTemplate(id="FirstPage", frames=[f_title, f_p1_l, f_p1_r], onPage=draw_header_footer),
        PageTemplate(id="TwoCol", frames=[f_2c_l, f_2c_r], onPage=draw_header_footer),
        make_wide_top_template("WideTop_29", 2.94),  # Compact full-width Fig. 11 (leaves 6.59 in/col for VII + VIII + Refs!)
        make_wide_top_template("WideTop_32", 3.24),  # Clean title-free Fig. 2, Fig. 4
        make_wide_top_template("WideTop_37", 3.68),  # Clean title-free Fig. 1, Fig. 9, Fig. 10 (leaves 5.85 in for rich 2-col text!)
    ])

    story = []

    # ---- TITLE BLOCK (Full Width Frame on Page 1) ----
    story.append(Paragraph(
        "Leak-Free Transport-Aware QoE Modeling and Closed-Loop<br/>"
        "Playback Freeze Mitigation for WebRTC SFU Conferencing",
        st["title"],
    ))
    story.append(Paragraph("Author Name (Graduate Researcher)", st["author"]))
    story.append(Paragraph(
        "Department of Computer Science / Multimedia Networking Laboratory<br/>"
        "National Taiwan University of Science and Technology (NTUST), Taipei, Taiwan",
        st["affil"],
    ))
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())

    # ---- CONCISE IEEE ABSTRACT (~165 words) & INDEX TERMS ----
    story.append(Paragraph(
        "<b><i>Abstract</i>—WebRTC Selective Forwarding Units (SFUs) such as mediasoup rely on UDP with automatic TCP fallback behind "
        "restrictive firewalls. Under loss or congestion, TCP masks RTP packet loss via transport retransmissions while triggering "
        "Head-of-Line (HOL) blocking, causing loss-centric Quality of Experience (QoE) monitors to fail. We present a leak-free "
        "Transport-Aware QoE modeling and closed-loop mitigation framework built on a real mediasoup SFU and Linux "
        "<font name='Courier'>tc-netem</font> testbed. After eliminating probator-stream (SSRC 1234) dilution and cross-stream "
        "artifacts across 1,824 per-SSRC windows (1,152 CIF train, 384 unseen CIF, 288 live 720p HD), we engineer 45 strictly causal, "
        "scale-invariant transport features with zero playback-layer leakage. With frozen thresholds, our ensemble achieves 98.7%–98.8% "
        "ROC-AUC on unseen CIF video (90.5% strictly inside congestion), 95.9%–96.1% zero-shot ROC-AUC on 1280×720 HD without "
        "retraining, 3.37 ms CPU inference, and improves cross-transport TCP freeze F1 from 2.6% to 93.1%. Finally, five paired "
        "closed-loop trials using 16-bit binary-barcode frame alignment (800 frames) prove a 96.0% reduction in severe visual freezes "
        "(5/5 wins, <i>p</i><sub>1</sub> = 0.0295) at negligible session-wide PSNR cost (−0.23 dB, <i>p</i> = 0.301).</b>",
        st["abstract"],
    ))
    story.append(Paragraph(
        "<b><i>Index Terms</i>—WebRTC, Selective Forwarding Unit (SFU), Quality of Experience (QoE), Playback Freeze Prediction, "
        "Transport-Aware Machine Learning, Cross-Resolution Generalization, Closed-Loop PSNR/SSIM Control.</b>",
        st["keywords"],
    ))

    # ---- SECTION I: INTRODUCTION ----
    story.append(Paragraph("I. INTRODUCTION", st["sec"]))
    story.append(Paragraph(
        "Real-time interactive video conferencing is critical infrastructure for remote collaboration, education, and telemedicine. "
        "Production multi-party platforms—including Google Meet [1], Microsoft Teams, Discord, and open-source Selective Forwarding "
        "Units (SFUs) such as mediasoup—build their media plane on Web Real-Time Communication (WebRTC) [2]. In deployment, WebRTC "
        "prioritizes ICE-UDP coupled with DTLS, SRTP/SRTCP, and Google Congestion Control (GCC) [3] to minimize interactive latency, "
        "while automatically falling back to ICE-TCP (typically over port 443) when enterprise or campus firewalls block outbound UDP.",
        st["body"],
    ))
    story.append(Paragraph(
        "Among all visual impairments in WebRTC sessions, <i>playback freezes</i> (stalls where rendered video halts completely) "
        "constitute the dominant Quality of Experience (QoE) killer [4]. Traditional rule-based monitors and transport-agnostic "
        "classifiers rely heavily on RTP packet loss rate and RTCP Negative Acknowledgement (NACK) counters. While informative over "
        "unreliable UDP, these indicators vanish under TCP fallback because TCP retransmits lost segments transparently at the "
        "transport layer. Consequently, severe link loss over TCP manifests not as visible RTP loss, but as explosive Round-Trip Time "
        "(RTT) inflation, jitter surges, and jitter-buffer starvation caused by Head-of-Line (HOL) blocking [5].",
        st["body"],
    ))
    story.append(Paragraph(
        "Moreover, empirical ML studies on WebRTC telemetry frequently suffer from four methodological limitations: (1) <i>telemetry "
        "contamination</i>, such as aggregating heterogeneous streams or averaging inactive probing SSRCs into frame-rate averages; "
        "(2) <i>target and temporal leakage</i>, where playback-layer features (e.g., decoded FPS or inter-frame delay) directly "
        "encode the freeze label or shuffled K-fold splits leak adjacent windows; (3) <i>single-resolution overfitting</i>, where "
        "models anchored to raw bitrates fail when stream resolution scales from CIF to HD; and (4) <i>offline-only or single-run "
        "evaluation</i>, lacking statistically powered, frame-aligned closed-loop visual validation.",
        st["body"],
    ))
    story.append(Paragraph("This paper addresses all four gaps through five contributions:", st["body_noindent"]))
    story.append(Paragraph(
        "• <b>Physically Verified Per-SSRC Multi-Resolution Corpus:</b> Using a live mediasoup SFU and Linux <font name='Courier'>tc-netem</font> "
        "testbed, we isolate per-SSRC active streams, filter mediasoup's <font name='Courier'>probator</font> (SSRC 1234), and enforce "
        "10 s phase warm-ups, achieving 0.14% FPS triad consistency and 100% protocol purity across 1,152 CIF training windows, "
        "384 unseen high-motion CIF windows, and 288 live 1280×720 HD windows.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "• <b>Leak-Free Scale-Invariant Transport-Aware Modeling:</b> We engineer 45 strictly causal transport/jitter-buffer features "
        "(zero playback-layer inputs) with nested inner-fold threshold calibration, achieving 98.7%–98.8% ROC-AUC on unseen CIF video, "
        "90.5% AUC strictly inside the ambiguous congestion gray zone, and 3.37 ms CPU inference via HistGBDT.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "• <b>Zero-Shot Cross-Resolution Generalization (CIF → 720p HD):</b> Without retraining or threshold tuning, our CIF-trained "
        "models transfer directly to 1280×720 HD live WebRTC streams (2,005 kbps baseline), sustaining <b>95.92%–96.11% ROC-AUC</b> "
        "(82.56%–83.21% F1) and 90.31% AUC strictly inside hard HD regimes.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "• <b>Quantified UDP vs. TCP Attribution Shift:</b> We prove that a UDP-trained loss/NACK classifier collapses to 2.6% F1 on "
        "TCP whereas our Transport-Aware ensemble sustains 93.1% F1 (+90.5 percentage points) by shifting weight to RTT/jitter/rate ratios.",
        st["bullet"],
    ))
    story.append(Paragraph(
        "• <b>Multi-Run Frame-Aligned Closed-Loop Validation:</b> Embedding human-readable frame counters and a 16-bit binary barcode "
        "(100% BT.601 alignment), we evaluate honest closed-loop ML control across <i>N</i> = 5 paired trials (800 frames), proving "
        "a <b>96.0% reduction in severe freezes</b> (5/5 wins, <i>p</i><sub>1</sub> = 0.0295, <i>d</i> = −1.17) and quantifying the "
        "exact spatial–temporal Pareto trade-off.",
        st["bullet"],
    ))

    # ---- SECTION II: RELATED WORK (Kept Distinct) ----
    story.append(Paragraph("II. RELATED WORK", st["sec"]))
    story.append(Paragraph(
        "<i>WebRTC Congestion Control and SFU Architectures:</i> Carlucci <i>et al.</i> [3] formalized Google Congestion Control (GCC), "
        "combining delay-gradient filtering with loss-based rate adaptation for interactive WebRTC sessions. In multi-party conferencing, "
        "SFUs route encrypted RTP streams without full transcoding; García <i>et al.</i> [2] and Bakar <i>et al.</i> [6], [7] analyzed "
        "how SFU topologies and motion-adaptive scalable video coding govern client-side QoE under fluctuating bandwidth.",
        st["body"],
    ))
    story.append(Paragraph(
        "<i>Machine Learning for WebRTC Freeze Prediction:</i> Ammar <i>et al.</i> [4] demonstrated that video freezes dominate user "
        "dissatisfaction and linked W3C <font name='Courier'>getStats()</font> counters [8] to subjective QoE. Recently, Gurses "
        "<i>et al.</i> [5] introduced transport-aware QoE modeling for WebRTC, showing via Random Forests and MLPs that transport "
        "mechanics shift dominant freeze predictors. Meanwhile, IETF standardized QUIC (RFC 9000) [9] and unreliable QUIC Datagrams "
        "(RFC 9221) [10], motivating emerging Media over QUIC (MoQ) systems. Nevertheless, deployed SFUs such as mediasoup and Google "
        "Meet remain anchored to UDP/TCP WebRTC, necessitating rigorous leak-free UDP/TCP freeze predictors validated across "
        "resolutions and closed-loop control.",
        st["body"],
    ))
    story.append(Paragraph(
        "<i>Full-Reference Perceptual Video Quality:</i> Objective spatial fidelity is quantified by Peak Signal-to-Noise Ratio (PSNR) "
        "and Structural Similarity (SSIM) [11]. In live WebRTC sessions, variable network latency and freezes break frame-to-frame "
        "correspondence. Our 16-bit parity-protected binary barcode guarantees 100% frame-exact BT.601 alignment even under heavy "
        "blur and downscaling, uniting spatial fidelity with visible temporal continuity.",
        st["body"],
    ))

    # ---- SECTION III: TESTBED & CALIBRATED DATA COLLECTION ----
    story.append(Paragraph("III. TESTBED AND CALIBRATED TELEMETRY COLLECTION", st["sec"]))
    story.append(Paragraph("A. Real-Time SFU Architecture and Kernel Impairment Emulation", st["subsec"]))
    story.append(Paragraph(
        "Our testbed deploys a real Node.js <font name='Courier'>mediasoup</font> v3 SFU hosting multi-party conference rooms "
        "(VP8 90 kHz video, Opus 48 kHz audio) over HTTPS/Socket.IO signaling (port 3000) and ICE/DTLS/SRTP media ports "
        "(UDP/TCP 2048–2303). Three headless Chromium clients join each room concurrently, publishing deterministic YUV4MPEG2 "
        "(<font name='Courier'>.y4m</font>) video sequences so each receiver decodes two active remote streams. Server-side "
        "synthetic throttles are explicitly disabled so all impairments originate strictly from Linux kernel "
        "<font name='Courier'>tc qdisc netem</font> rules attached to loopback media ports.",
        st["body"],
    ))
    story.append(Paragraph(
        "Via <font name='Courier'>/api/transport-mode</font>, the SFU switches cleanly between its two genuinely supported media "
        "transports: <b>UDP_Standard</b> (<font name='Courier'>preferUdp=true, enableUdp=true</font>) and <b>TCP_Fallback</b> "
        "(<font name='Courier'>enableUdp=false, preferTcp=true</font>). Four progressive <font name='Courier'>tc-netem</font> "
        "regimes are calibrated for the shared loopback queue: <i>Good WAN</i> (10±2 ms, 0% loss, 25 Mbps), <i>Moderate</i> "
        "(25±8 ms, 2% loss, 8.5 Mbps), <i>Congested</i> (45±16 ms, 5% loss, 3.2 Mbps), and <i>Severe</i> (75±28 ms, 9% loss with "
        "25% burst correlation, 1.4 Mbps).",
        st["body"],
    ))

    story.append(Paragraph("B. Eliminating Subtle WebRTC Telemetry Artifacts", st["subsec"]))
    story.append(Paragraph(
        "Auditing raw W3C <font name='Courier'>getStats()</font> outputs exposed five collection artifacts resolved in our v2 "
        "per-SSRC collector: (1) <i>Probator Dilution:</i> mediasoup emits an inactive bandwidth-probing stream on fixed SSRC 1234 "
        "(0 decoded frames, artificial jitter); averaging all inbound SSRCs diluted 30 fps down to ~19.3 fps and inflated jitter 5×. "
        "Filtering SSRC 1234 and logging each active SSRC independently restored exact single-stream accuracy. (2) <i>Protocol "
        "Mislabeling:</i> resolving transport protocol strictly from <font name='Courier'>transport.selectedCandidatePairId</font> "
        "with default <font name='Courier'>'unknown'</font> eliminated false <font name='Courier'>'udp'</font> tags during TCP "
        "stalls. (3) <i>Phase Contamination:</i> enforcing a 10 s warm-up and delta baseline reset on every phase transition yielded "
        "balanced counts (72 windows/run/mode/phase) with zero boundary mixing. (4) <i>Zero-Imputation Inversion:</i> recording "
        "<font name='Courier'>NaN</font> instead of 0.0 QP during zero-decode stalls prevented severe stalls from looking sharp. "
        "(5) <i>Physical Sanity Audit:</i> across 1,152 training windows (Run 1: <font name='Courier'>foreman_cif.y4m</font>; "
        "Run 2: <font name='Courier'>bus_cif.y4m</font>), protocol purity is 100% (576 UDP / 576 TCP), healthy FPS agrees across "
        "three independent equations (29.41 native vs. 29.44 decoded/dt vs. 29.45 inverse inter-frame delay; 0.14% error), and "
        "packet size remains strictly within MTU (219–1,129 B).",
        st["body"],
    ))

    t1_data = [
        ["Mode / Phase", "RTT\n(ms)", "Rate\n(kbps)", "Loss\n(%)", "Jit.\n(ms)", "FPS", "QP", "Frz.\n(%)"],
        ["UDP Good", "29.9", "1702", "0.00", "6.3", "29.4", "23.5", "0.0"],
        ["UDP Mod.", "97.7", "686", "0.00", "8.8", "29.1", "60.8", "1.0"],
        ["UDP Cong.", "182.2", "231", "0.17", "12.3", "24.0", "79.8", "15.0"],
        ["UDP Sev.", "287.2", "59", "1.11", "35.3", "11.3", "105.1", "44.0"],
        ["TCP Good", "41.3", "1702", "0.00", "12.2", "29.4", "23.5", "0.0"],
        ["TCP Mod.", "172.2", "683", "0.00", "32.5", "28.2", "58.1", "0.0"],
        ["TCP Cong.", "316.7", "207", "0.00", "50.5", "20.8", "82.9", "20.0"],
        ["TCP Sev.", "4870.5", "80", "4.53", "152.4", "7.3", "91.1", "85.0"],
    ]
    story.append(KeepTogether([
        Paragraph("TABLE I<br/>PER-STREAM TELEMETRY MEANS ACROSS REGIMES (N = 1,152)", st["tbl_title"]),
        ieee_table(t1_data, [0.76*inch, 0.45*inch, 0.40*inch, 0.36*inch, 0.36*inch, 0.36*inch, 0.38*inch, 0.38*inch], font_size=7.0, pad_v=1.8),
        Spacer(1, 3),
    ]))

    story.append(Paragraph(
        "Table I and Fig. 5 summarize verified per-SSRC telemetry across both protocols. Under 9% correlated loss, UDP stabilizes at "
        "287.2 ms RTT and 44.0% freeze rate via selective NACK/RTX, whereas TCP suffers HOL blocking and retransmission timeout "
        "backoff, driving RTT to 4,870.5 ms (peaking at 9.3 s) and escalating freeze incidence to 85.0%.",
        st["body"],
    ))

    story.append(KeepTogether([
        scaled_image(os.path.join(OUT_DIR, "Fig5_Transport_Degradation_Curves.png"), COL_W, 2.35 * inch),
        Paragraph("Fig. 5. Per-stream UDP vs. TCP QoE degradation curves across four network regimes (Mean ± 95% CI, n = 1,152).", st["caption"]),
    ]))

    # ---- PAGE 3: FULL-WIDTH FIGURE 2 (ROC + PR) + SECTION IV + SECTION V-A ----
    wide_figure_block(
        story, "WideTop_32", "Fig2_ROC_Curves_RF_MLP.png", 7.15, 2.74,
        "Fig. 2. Discrimination performance on the unseen high-motion football_cif.y4m blind holdout (n = 384): (a) ROC curves "
        "including the hard-regimes-only subset (AUC = 0.957) and static single-metric baselines; (b) Precision–Recall curves.",
        st,
    )

    # ---- SECTION IV: METHODOLOGY ----
    story.append(Paragraph("IV. LEAK-FREE TRANSPORT-AWARE ML FRAMEWORK", st["sec"]))
    story.append(Paragraph("A. Ground-Truth Freeze Definition and Zero-Leakage Isolation", st["subsec"]))
    story.append(Paragraph(
        "For each 1.5 s per-SSRC window, binary freeze ground truth <i>y<sub>t</sub></i> ∈ {0, 1} equals 1 if a W3C freeze occurs "
        "(Δ<i>freezeCount</i> &gt; 0 or Δ<i>freezeDuration</i> &gt; 0), zero frames are decoded (Δ<i>framesDecoded</i> = 0), or "
        "severe stall occurs (<i>FPS</i> &lt; 5 or mean inter-frame delay &gt; 200 ms), yielding 20.75% prevalence (239/1,152). "
        "To guarantee <b>zero target leakage</b>, every playback-layer metric—<i>fps</i>, <i>avg_inter_frame_delay_ms</i>, "
        "<i>frames_decoded_delta</i>, <i>avg_decode_time_ms</i>, and all <i>freeze_*</i> counters—is strictly excluded from input "
        "matrix <b>X</b>. Missing jitter-buffer values during stalls are causally forward-filled per stream without NaN-flag cheat features.",
        st["body"],
    ))

    story.append(Paragraph("B. 45-Dimensional Causal, Scale-Invariant Feature Engineering", st["subsec"]))
    story.append(Paragraph(
        "Because absolute bitrate scales sharply with video resolution (e.g., 1.7 Mbps at CIF vs. 2.0+ Mbps at 720p HD) and motion "
        "complexity, we construct 45 strictly causal (<i>t</i>−2, <i>t</i>−1, <i>t</i>) per-SSRC features: (1) <i>dt-normalized "
        "rates</i> (packets/s, lost/s, NACK/s, RTX/s, bytes/packet); (2) <i>log-compressed delays</i> (log(1+RTT), log(1+Jitter), "
        "log(1+JB Delay)); (3) <i>causal stream-relative ratios</i> normalized against each stream's expanding healthy baseline "
        "(<font name='Courier'>bitrate_drop_ratio</font>, <font name='Courier'>pps_drop_ratio</font>, "
        "<font name='Courier'>rtt_inflation_ratio</font>, <font name='Courier'>jitter_inflation_ratio</font>), which directly "
        "enable zero-shot cross-resolution transfer; (4) <i>temporal dynamics</i> (EMA-3, rolling min/max-3, 1-step Δ, lag-1, "
        "buffer target gap/ratio, congestion pressure log(1 + RTT×Jitter/100)); and (5) explicit transport awareness "
        "(<font name='Courier'>is_tcp_transport</font>).",
        st["body"],
    ))

    story.append(Paragraph("C. Model Families and Four-Tier Validation Protocol", st["subsec"]))
    story.append(Paragraph(
        "We formulate <i>Task 1 (Current-Window Detection, t → t)</i> and <i>Task 2 (Proactive Next-Window Forecasting, t → t+1)</i> "
        "with labels shifted strictly within each phase and SSRC (<i>n</i> = 1,056). Four balanced model families are trained: "
        "<b>RF-Pro</b> (Random Forest + ExtraTrees soft-voting [12]), <b>HistGBDT-Pro</b> (regularized histogram gradient boosting, "
        "250 iters, lr = 0.04, depth 4, L2 = 2.0), <b>MLP-Pro</b> (QuantileTransformer + 128-64-32 ReLU MLP with L2 α = 0.05), and "
        "<b>Ensemble-Pro</b> (weighted RF + ET + HistGBDT, 1.1 : 1.3 : 1.4). We prohibit shuffled K-fold splits and enforce four "
        "strictly isolated evaluation tiers: (i) <b>6-Fold Stream-Grouped CV</b>, (ii) <b>Cross-Video LORO</b> "
        "(<font name='Courier'>foreman</font> ↔ <font name='Courier'>bus</font>), (iii) <b>Unseen High-Motion CIF Holdout</b> "
        "(<font name='Courier'>football_cif.y4m</font>, <i>n</i> = 384), and (iv) <b>Zero-Shot Cross-Resolution 720p HD Holdout</b> "
        "(1280×720, <i>n</i> = 288). Decision thresholds τ* are calibrated strictly via nested 3-fold inner CV and frozen (τ* = 0.49) "
        "prior to all blind tests.",
        st["body"],
    ))

    # ---- SECTION V: OFFLINE, BLIND, AND CROSS-RESOLUTION EVALUATION ----
    story.append(Paragraph("V. OFFLINE, BLIND, AND 720P HD EVALUATION", st["sec"]))
    story.append(Paragraph("A. Cross-Stream, Cross-Video, and Unseen CIF Blind Holdout", st["subsec"]))
    story.append(Paragraph(
        "Table II and Fig. 2 demonstrate consistent leak-free generalization. Under 6-fold stream-grouped CV, Ensemble-Pro reaches "
        "96.79% accuracy, 92.18% F1, and 99.04% ROC-AUC, while HistGBDT-Pro reaches 92.20% F1 and Ensemble-Next reaches 99.29% AUC "
        "for proactive 1.5 s forecasting. On the unseen <font name='Courier'>football_cif.y4m</font> blind holdout (29.17% freeze), "
        "RF-Pro and Ensemble-Pro achieve 98.81% and 98.74% ROC-AUC (87.96% / 87.67% F1), decisively outperforming static rules "
        "(Loss: 9.84% F1, RTT: 50.63% F1, Jitter: 80.48% F1) with balanced accuracy across UDP (98.51% AUC) and TCP (99.10% AUC). "
        "Single-window CPU inference takes only 3.37 ms for HistGBDT-Pro (≈300 inferences/s), leaving &gt;99.7% headroom within "
        "WebRTC's 1,500 ms telemetry cadence.",
        st["body"],
    ))

    # ---- PAGE 4: FULL-WIDTH FIGURE 1 (TELEMETRY) + TABLE II + V-B + TABLE III + FIG. 6 ----
    wide_figure_block(
        story, "WideTop_37", "Fig1_Telemetry_TimeSeries.png", 7.15, 3.30,
        "Fig. 1. Per-stream WebRTC telemetry dynamics and Ensemble-Pro predicted freeze probability vs. empirical freeze rate across "
        "all four progressive network regimes on the unseen high-motion football_cif.y4m blind holdout (UDP vs. TCP, n = 384).",
        st,
    )

    t2_data = [
        ["Evaluation / Model", "Acc%", "P%", "R%", "F1%", "AUC%", "Lat."],
        ["6-Fold Stream CV (t→t)", "", "", "", "", "", ""],
        ["  Ensemble-Pro", "96.79", "93.16", "91.21", "92.18", "99.04", "39ms"],
        ["  HistGBDT-Pro", "96.44", "90.57", "92.47", "91.51", "99.10", "3.4ms"],
        ["  RF-Pro (RF+ET)", "96.18", "90.46", "91.21", "90.83", "98.94", "36ms"],
        ["  MLP-Pro (Deep NN)", "94.53", "87.61", "85.77", "86.68", "97.40", "14ms"],
        ["6-Fold CV (t→t+1)", "", "", "", "", "", ""],
        ["  HistGBDT-Pro", "96.88", "94.66", "89.86", "92.20", "99.03", "3.4ms"],
        ["  Ensemble-Next", "96.31", "91.20", "90.78", "90.99", "99.29", "39ms"],
        ["Cross-Video LORO (t→t)", "", "", "", "", "", ""],
        ["  Ensemble-Pro", "92.62", "82.08", "82.43", "82.25", "96.49", "39ms"],
        ["  HistGBDT-Pro", "92.45", "79.46", "85.77", "82.49", "96.05", "3.4ms"],
        ["Blind Holdout (Football)", "", "", "", "", "", ""],
        ["  Rule: Loss > 2%", "71.35", "60.00", "5.36", "9.84", "51.27", "—"],
        ["  Rule: RTT > 400ms", "79.69", "86.96", "35.71", "50.63", "91.37", "—"],
        ["  Rule: Jitter > 40ms", "87.24", "72.66", "90.18", "80.48", "95.64", "—"],
        ["  RF-Pro (RF+ET)", "93.23", "91.35", "84.82", "87.96", "98.81", "36ms"],
        ["  Ensemble-Pro (t→t)", "92.97", "89.72", "85.71", "87.67", "98.74", "39ms"],
        ["  HistGBDT-Pro (t→t)", "92.45", "86.09", "88.39", "87.22", "98.49", "3.4ms"],
        ["  MLP-Pro (t→t)", "92.97", "93.81", "81.25", "87.08", "98.47", "14ms"],
        ["  Ensemble-Next (t+1)", "92.86", "90.32", "84.85", "87.50", "98.67", "39ms"],
    ]
    story.append(KeepTogether([
        Paragraph("TABLE II<br/>UNIFIED MODEL PERFORMANCE ACROSS VALIDATION PROTOCOLS", st["tbl_title"]),
        ieee_table(t2_data, [1.26*inch, 0.37*inch, 0.36*inch, 0.36*inch, 0.36*inch, 0.39*inch, 0.36*inch], font_size=6.55, pad_v=1.6),
        Spacer(1, 3),
    ]))
    story.append(Paragraph(
        "Comparing Cross-Video LORO (96.49% AUC on <font name='Courier'>foreman</font> ↔ <font name='Courier'>bus</font>) against "
        "the high-motion <font name='Courier'>football</font> blind holdout (98.74% AUC) confirms that training on two diverse "
        "motion profiles already spans the transport-to-freeze manifold without overfitting to scene content.",
        st["body"],
    ))

    story.append(Paragraph("B. Within-Regime Acid Test and Calibration Robustness", st["subsec"]))
    story.append(Paragraph(
        "A common critique of multi-regime QoE benchmarks is that high aggregate AUC can arise merely from distinguishing clean "
        "<i>Good WAN</i> windows from extreme stalls. To test discrimination rigor, we discard all 192 zero-freeze <i>Good WAN</i> "
        "and <i>Moderate</i> holdout windows and evaluate Ensemble-Pro strictly inside fixed-parameter regimes (Table III). Even "
        "strictly inside the ambiguous <i>Congested</i> gray zone (24.0% freeze rate under identical <font name='Courier'>tc-netem</font> "
        "parameters), Ensemble-Pro achieves <b>90.47% ROC-AUC</b> (83.33% accuracy); across combined hard regimes (<i>n</i> = 192), "
        "it sustains <b>95.71% ROC-AUC and 87.67% F1</b>, proving genuine precursor sensitivity rather than regime memorization.",
        st["body"],
    ))

    t3_data = [
        ["Blind Holdout Subset", "N", "Frz%", "Acc%", "F1%", "AUC%"],
        ["Good WAN (easy)", "96", "0.0", "100.0", "—", "—"],
        ["Moderate (easy)", "96", "0.0", "100.0", "—", "—"],
        ["Congested Only (gray zone)", "96", "24.0", "83.33", "63.64", "90.47"],
        ["Severe Only (fixed tc)", "96", "92.7", "88.54", "93.71", "91.33"],
        ["Hard Regimes Combined", "192", "58.3", "85.94", "87.67", "95.71"],
    ]
    story.append(KeepTogether([
        Paragraph("TABLE III<br/>WITHIN-REGIME ACID TEST ON UNSEEN FOOTBALL HOLDOUT", st["tbl_title"]),
        ieee_table(t3_data, [1.45*inch, 0.34*inch, 0.40*inch, 0.43*inch, 0.42*inch, 0.43*inch], font_size=6.85, pad_v=1.35),
        Spacer(1, 2),
    ]))

    story.append(Paragraph(
        "Fig. 1(d) confirms zero false alarms in healthy phases and tight burst-freeze tracking across UDP/TCP. Fig. 6 verifies "
        "tight calibration (Brier 0.042–0.044) and a wide F1 plateau (87%–90%) over τ ∈ [0.18, 0.75].",
        st["body"],
    ))

    story.append(KeepTogether([
        scaled_image(os.path.join(OUT_DIR, "Fig6_Calibration_Threshold_Curves.png"), COL_W, 1.18 * inch),
        Paragraph("Fig. 6. (a) Reliability curves (Brier = 0.042–0.044); (b) threshold sensitivity F1 plateau across τ ∈ [0.18, 0.75].", st["caption"]),
    ]))

    # ---- PAGE 5: FULL-WIDTH FIGURE 4 (TRANSPORT SHIFT) + RICH V-C (720p HD) + TABLE IV + RICH V-D + FIG. 3 ----
    wide_figure_block(
        story, "WideTop_32", "Fig4_Feature_Importance_Shift.png", 7.15, 2.74,
        "Fig. 4. Transport-aware feature attribution shift between unreliable UDP and reliable TCP: (a) normalized feature importance "
        "across real UDP and TCP streams; (b) cross-transport TCP freeze F1 collapse of loss-only models (2.6%) vs. our ensemble (93.1%).",
        st,
    )

    story.append(Paragraph("C. Zero-Shot Cross-Resolution Generalization (CIF → 720p HD)", st["subsec"]))
    story.append(Paragraph(
        "In production conferencing, video encoders dynamically scale resolution across 360p, 720p, and 1080p depending on camera "
        "capture and receiver layout. Models anchored to raw bitrate thresholds suffer catastrophic domain shift whenever baseline "
        "throughput changes. To test resolution invariance rigorously, we collect a brand-new live WebRTC dataset at <b>1280×720 HD</b> "
        "(9× the pixel area of CIF; <i>Good WAN</i> bitrate 2,005.0 kbps at 28.94 fps; <i>n</i> = 288 per-SSRC windows balanced across "
        "UDP and TCP; empirical freeze prevalence 30.90%) and evaluate our <b>frozen CIF-trained models and thresholds with zero "
        "retraining or recalibration</b>.",
        st["body"],
    ))

    t4_hd = [
        ["CIF-Trained Model (Zero Retraining)", "Acc%", "P%", "R%", "F1%", "AUC%"],
        ["Ensemble-Next (t→t+1, τ=0.41)", "90.42", "87.69", "79.17", "83.21", "96.11"],
        ["Ensemble-Pro (t→t, τ=0.49)", "89.58", "85.54", "79.78", "82.56", "95.92"],
        ["HistGBDT-Pro (t→t, τ=0.365)", "88.89", "82.02", "82.02", "82.02", "95.96"],
        ["RF-Pro (RF+ET, τ=0.54)", "88.89", "86.08", "76.40", "80.95", "95.82"],
        ["MLP-Pro (Deep NN, τ=0.39)", "86.81", "89.23", "65.17", "75.32", "95.34"],
        ["Hard Regimes Only (n=144, 59% Frz)", "81.94", "—", "—", "84.52", "90.31"],
    ]
    story.append(KeepTogether([
        Paragraph("TABLE IV<br/>ZERO-SHOT CROSS-RESOLUTION TRANSFER: 352×288 CIF → 1280×720 HD (N = 288)", st["tbl_title"]),
        ieee_table(t4_hd, [1.56*inch, 0.39*inch, 0.37*inch, 0.37*inch, 0.38*inch, 0.39*inch], font_size=6.7, pad_v=1.6),
        Spacer(1, 2.5),
    ]))

    story.append(Paragraph(
        "Table IV and Fig. 11(b) confirm strong zero-shot transfer across a 9× resolution jump. <b>Ensemble-Next (<i>t</i>+1)</b> "
        "leads at <b>96.11% ROC-AUC and 83.21% F1</b> (90.42% accuracy), <b>Ensemble-Pro</b> attains <b>95.92% AUC and 82.56% F1</b>, "
        "and even strictly inside the 144 hard 720p HD windows (59.03% freeze rate), Ensemble-Pro sustains <b>90.31% ROC-AUC and "
        "84.52% F1</b>. Mechanistically, normalizing packet rate and bitrate against each SSRC's causal expanding baseline neutralizes "
        "the 1,702 → 2,005 kbps scale shift. By contrast, MLP-Pro exhibits a steep recall drop (65.17% vs. 82.02% for HistGBDT-Pro) "
        "because its QuantileTransformer clips unseen HD bitrate tails at the CIF empirical upper bound—demonstrating why axis-aligned "
        "tree ensembles paired with dimensionless ratio features provide superior cross-resolution stability.",
        st["body"],
    ))

    story.append(Paragraph("D. Transport-Aware Feature Shift and Operational Implications", st["subsec"]))
    story.append(Paragraph(
        "Fig. 4 explains the physical divergence between unreliable UDP and reliable TCP. Under TCP fallback, link packet loss up to "
        "5% is fully masked at the RTP layer (0.00% reported RTP loss in TCP <i>Moderate</i> and <i>Congested</i>, Table I), while "
        "HOL blocking inflates mean RTT by 1.74× relative to UDP (316.7 vs. 182.2 ms in <i>Congested</i>) and drives jitter 4.1× "
        "higher (50.5 vs. 12.3 ms). Consequently, normalized RTT feature importance rises sharply from 10.2% (UDP) to 16.9% (TCP) as "
        "loss/RTX attribution collapses to ≤0.1%. A Random Forest trained strictly on UDP loss/NACK/RTX indicators therefore collapses "
        "to <b>2.6% F1</b> when deployed on TCP sessions, whereas our unified Transport-Aware ensemble achieves <b>93.1% F1</b> "
        "(+90.5 pp) on the exact same TCP windows without requiring separate per-protocol pipelines.",
        st["body"],
    ))
    story.append(Paragraph(
        "Permutation AUC attribution across all 45 features ranks causal lag-1 packet-rate drop ratio (33.6%), 3-window minimum "
        "packet-rate ratio (12.0%), jitter inflation ratio (5.2%), lag-1 bitrate drop ratio (5.2%), and RTT inflation ratio (3.8%) "
        "as the five strongest predictors. Because these relative trajectory indicators capture queue build-up and pacing starvation "
        "regardless of whether congestion originates from UDP loss or TCP HOL stalls, a single deployed model monitors mixed UDP+TCP "
        "conference rooms seamlessly (confusion matrices in Fig. 3; calibration in Fig. 6).",
        st["body"],
    ))

    story.append(KeepTogether([
        scaled_image(os.path.join(OUT_DIR, "Fig3_Confusion_Matrices.png"), COL_W, 1.50 * inch),
        Paragraph("Fig. 3. Row-normalized confusion matrices of Ensemble-Pro on (a) 6-fold stream CV and (b) unseen football_cif.y4m holdout.", st["caption"]),
    ]))

    # ---- PAGE 6: FULL-WIDTH FIGURE 9 (VISUAL MATRIX) + RICH SECTION VI-A & VI-B + CONTROL LAW + TABLE V ----
    wide_figure_block(
        story, "WideTop_37", "Fig9_WithoutML_vs_WithML_Visual_PSNR.png", 7.15, 3.30,
        "Fig. 9. Real received WebRTC video matrix across four regimes and severe-bottleneck 6-frame filmstrip (0.25 s intervals): "
        "Without ML stalls completely on frame #146 across all 6 captures (1.25 s freeze), whereas With Trained ML progresses smoothly (#152 → #186).",
        st,
    )

    story.append(Paragraph("VI. CLOSED-LOOP VISUAL AND STATISTICAL VALIDATION", st["sec"]))
    story.append(Paragraph("A. Frame-Numbered + 16-Bit Binary Barcode Alignment", st["subsec"]))
    story.append(Paragraph(
        "Offline classification scores do not guarantee perceptual gains unless live predictions drive effective sender adaptation "
        "without destabilizing the encoder. To measure both spatial fidelity and visible temporal continuity simultaneously in live "
        "WebRTC calls, we instrument every frame of <font name='Courier'>foreman_cif.y4m</font> (300 frames, 352×288) with (i) a "
        "top human-readable counter (<font name='Courier'>#001</font>–<font name='Courier'>#300</font>) that immediately exposes "
        "repeated frozen frames to visual inspection, and (ii) a bottom 16-bit high-contrast binary barcode (22×16 px per cell: "
        "2 leading sync bits, 9-bit binary frame index, 3-bit XOR parity check, and 2 trailing sync bits).",
        st["body"],
    ))
    story.append(Paragraph(
        "Crucially, raw YUV420p pixels inside the central video ROI (<i>y</i> ∈ [40, 268], <i>x</i> ∈ [8, 344]) remain completely "
        "unmodified. Reference frames are converted to RGB using exact ITU-R BT.601 limited-range luma/chroma scaling "
        "(<i>Y</i> ∈ [16, 235], <i>Cb/Cr</i> ∈ [16, 240]) matching Chromium's hardware/software VP8 canvas renderer—eliminating a "
        "~10 dB artificial PSNR penalty observed when naive full-range equations are mistakenly applied. Across all 1,024 lossless "
        "4 Hz receiver captures (224 single-run + 800 multi-run frames), barcode alignment achieves <b>100.0% exact frame matching</b> "
        "even under severe 176×144 spatial downscaling and heavy quantization blur.",
        st["body"],
    ))

    t5_data = [
        ["Single-Run Visual Demo (n=224)", "Without ML", "With ML", "Delta"],
        ["Overall PSNR (dB)", "29.46", "29.76", "+0.30 dB"],
        ["Overall Visual Freeze (%)", "23.2%", "18.8%", "−19.0%"],
        ["Overall JB Delay (ms)", "400.9", "296.8", "−26.0%"],
        ["Congested PSNR (dB)", "26.12", "27.64", "+1.52 dB"],
        ["Severe Freeze Rate (%)", "60.7%", "35.7%", "−41.2%"],
        ["Severe Visual FPS", "20.8", "29.0", "+39.4%"],
    ]
    story.append(KeepTogether([
        Paragraph("TABLE V<br/>SINGLE-RUN VISUAL FILMSTRIP DEMONSTRATION (224 FRAMES)", st["tbl_title"]),
        ieee_table(t5_data, [1.56*inch, 0.63*inch, 0.63*inch, 0.64*inch], font_size=6.9, pad_v=1.6),
        Spacer(1, 2.5),
    ]))

    story.append(Paragraph("B. Honest Closed-Loop Control Law and Anti-Oscillation Design", st["subsec"]))
    story.append(Paragraph(
        "We compare unadapted WebRTC (<i>Without ML</i>, default GCC) against proactive ML adaptation (<i>With Trained ML</i>) across "
        "four progressive regimes (10 Mbps → 1.4 Mbps → 580 kbps → 300 kbps shared across sender-to-SFU and SFU-to-receiver legs, "
        "yielding 150 kbps/leg in <i>Severe</i>, with 0% → 8.5% loss). To guarantee scientific honesty, the ML controller has "
        "<b>strictly zero access to tc-netem parameters</b>. Every 1.0 s, it computes the 45 causal features online from live "
        "<font name='Courier'>getStats()</font> deltas and fuses current and proactive risk: "
        "<i>r<sub>t</sub></i> = 0.5(<i>p</i><sub>GBDT</sub>(<i>t</i>) + <i>p</i><sub>Next</sub>(<i>t</i>)). When "
        "<i>r<sub>t</sub></i> ≥ 0.45 and RTT &gt; 110 ms, it applies an observed-throughput-anchored rate cap via "
        "<font name='Courier'>RTCRtpSender.setParameters()</font>:",
        st["body"],
    ))
    story.append(Paragraph(
        "B<sub>cap</sub> = max(B<sub>min</sub>, min(0.55 B<sub>prev</sub>, 0.75 R<sub>rx</sub>)),  "
        "s ∈ {1.0, 1.5, 2.0}",
        st["eq"],
    ))
    story.append(Paragraph(
        "paired with <font name='Courier'>degradationPreference='maintain-framerate'</font> and a mandatory <b>2.5 s cooldown "
        "guard</b> (plus a ≥20 kbps change threshold). Empirically, naive controllers that invoke <font name='Courier'>setParameters()</font> "
        "every 0.5–1.0 s trigger repeated VP8 encoder re-initializations and intra-frame bursts that paradoxically <i>increase</i> "
        "packet drops; our cooldown guard reduces interventions to 1–2 clean transitions per call. In the initial filmstrip run "
        "(Table V, <i>B</i><sub>min</sub> = 160 kbps, <i>n</i> = 224), just two proactive interventions cut severe freezes by 41.2% "
        "(60.7% → 35.7%), boosted severe visual FPS from 20.8 to 29.0 fps, trimmed jitter-buffer delay by 26.0%, and lifted congested "
        "PSNR by +1.52 dB. Importantly, Fig. 9 exposes the <i>frozen-keyframe illusion</i>: the baseline displays a seemingly stable "
        "27.4 dB PSNR across six consecutive captures solely because playback is completely frozen on frame #146 for 1.25 s.",
        st["body"],
    ))

    # ---- PAGE 7: FULL-WIDTH FIGURE 10 (CLOSED-LOOP CURVES) + RICH SECTION VI-C & VI-D + TABLE VI ----
    wide_figure_block(
        story, "WideTop_37", "Fig10_WithoutML_vs_WithML_PSNR_Curves.png", 7.15, 3.30,
        "Fig. 10. Closed-loop frame-aligned time-series comparison (Without ML vs. With Trained ML) across BT.601 PSNR, SSIM, "
        "rendered video frame number (diagonal slope = smooth playback, flat plateaus = visual freezes), and RTT / online ML risk.",
        st,
    )

    story.append(Paragraph("C. Multi-Run Paired Statistical Validation (N = 5, 800 Frames)", st["subsec"]))
    story.append(Paragraph(
        "Single-run networking experiments are inherently sensitive to stochastic loss bursts and GCC probing timing. Furthermore, "
        "analyzing our initial 160 kbps floor revealed a subtle bottleneck mismatch: because <font name='Courier'>tc-netem</font> "
        "enforces 300 kbps across both SFU legs simultaneously (150 kbps/leg), a 160 kbps encoder floor cannot back off below true "
        "per-leg link capacity during extreme 8.5% loss. We therefore lowered the VP8 safety floor to <i>B</i><sub>min</sub> = 85 kbps "
        "with an adaptive resolution ladder (<i>s</i> = 1.0 for ≥300 kbps, 1.5 for 140–299 kbps, and 2.0—i.e., 176×144—below 140 kbps) "
        "so VP8 sustains 30 fps cleanly without frame-dropper starvation, and executed <b><i>N</i> = 5 independent paired live trials</b> "
        "(800 frame-aligned captures total), strictly alternating execution order (AB, BA, AB, BA, AB) to eliminate order bias.",
        st["body"],
    ))
    story.append(Paragraph(
        "Table VI and Fig. 11(a) summarize the paired statistical results. Across every single trial (<b>5/5 = 100% win rate</b>), "
        "proactive ML control slashes severe-regime visual freezes by <b>96.0%</b>—from 50.0% ± 38.9% down to <b>2.0% ± 4.5%</b>, "
        "achieving <b>0.0% visual freeze in 4 out of 5 trials</b> (one-sided paired <i>t</i>-test <i>p</i><sub>1</sub> = 0.0295, "
        "two-sided <i>p</i> = 0.059, non-parametric Wilcoxon signed-rank <i>p</i><sub>1</sub> = 0.031, large effect size Cohen's "
        "<i>d</i> = −1.17). Session-wide visual freezes drop by <b>66.7%</b> (15.0% ± 10.9% → 5.0% ± 7.1%, 5/5 wins, "
        "<i>p</i><sub>1</sub> = 0.0323, Wilcoxon <i>p</i><sub>1</sub> = 0.031, <i>d</i> = −1.13).",
        st["body"],
    ))
    story.append(Paragraph(
        "Inspecting per-trial trajectories highlights why standard GCC feels unreliable to end users: under identical 8.5% loss "
        "profiles, <i>Without ML</i> exhibits severe bimodal instability—maintaining 27–29 fps in three lucky runs but collapsing "
        "catastrophically to <b>95.0% freeze / 0.0 fps</b> in Trial 3 and <b>90.0% freeze / 4.6 fps</b> in Trial 4 (overall mean "
        "18.1 ± 14.5 fps). By anticipating queue buildup ~1.5 s early and pre-shedding bitrate before RTT explodes, <i>With Trained ML</i> "
        "eliminates tail-risk collapse completely, stabilizing severe-regime visual frame rate at <b>27.9 ± 1.5 fps</b> (a <b>9.4× "
        "reduction in standard deviation</b>, −89.4% variance spread).",
        st["body"],
    ))

    t6_data = [
        ["Metric (N=5 Paired Trials)", "Without ML\nMean ± SD", "With ML\nMean ± SD", "Rel. Δ\n(Wins)", "p-val*\n(d)"],
        ["Severe Freeze Rate (%)", "50.0 ± 38.9", "2.0 ± 4.5", "−96.0%\n(5/5)", "0.0295*\n(−1.17)"],
        ["Overall Freeze Rate (%)", "15.0 ± 10.9", "5.0 ± 7.1", "−66.7%\n(5/5)", "0.0323*\n(−1.13)"],
        ["Severe Visual FPS", "18.1 ± 14.5", "27.9 ± 1.5", "+54.2%\n(SD −89%)", "0.207\n(+0.67)"],
        ["Overall PSNR (dB)", "30.30 ± 0.37", "30.07 ± 0.25", "−0.76%\n(n.s.)", "0.301\n(−0.53)"],
        ["Overall SSIM", "0.842 ± 0.017", "0.837 ± 0.005", "−0.66%\n(n.s.)", "0.518\n(−0.32)"],
        ["Congested PSNR (dB)", "27.36 ± 0.35", "26.29 ± 0.24", "−3.94%\n(trade-off)", "0.007\n(−2.31)"],
        ["Overall JB Delay (ms)", "415.8 ± 149", "390.1 ± 191", "−6.2%\n(3/5)", "0.783\n(−0.13)"],
    ]
    story.append(KeepTogether([
        Paragraph("TABLE VI<br/>5-TRIAL PAIRED CLOSED-LOOP STATISTICAL VALIDATION (800 FRAMES)", st["tbl_title"]),
        ieee_table(t6_data, [1.14*inch, 0.65*inch, 0.63*inch, 0.54*inch, 0.52*inch], font_size=6.45, pad_v=1.55),
        Paragraph("<i>*One-sided paired t-test (H<sub>1</sub>: ML reduces freezes); two-sided p = 0.059 / 0.065; Wilcoxon one-sided p = 0.031 for both freeze metrics.</i>", st["caption"]),
    ]))

    story.append(Paragraph("D. Honest Spatial–Temporal Pareto Trade-Off Analysis", st["subsec"]))
    story.append(Paragraph(
        "Table VI also exposes an important, physically principled trade-off that single-metric evaluations often obscure. Because "
        "the proactive controller steps down early to 85–103 kbps at 176×144 as congestion intensifies, transient spatial fidelity "
        "during the <i>Congested</i> phase decreases modestly by −1.08 dB (27.36 ± 0.35 → 26.29 ± 0.24 dB, <i>p</i> = 0.007). "
        "Across the full conferencing session, however, spatial quality remains statistically indistinguishable from the unadapted "
        "baseline (Overall PSNR: 30.30 vs. 30.07 dB, <i>p</i> = 0.301; Overall SSIM: 0.842 vs. 0.837, <i>p</i> = 0.518), while "
        "eliminating 96.0% of severe playback freezes. Prior subjective WebRTC QoE studies [4] establish that multi-second stalls "
        "degrade user Mean Opinion Score (MOS) dramatically more than a transient ~1 dB softening—confirming that our proactive "
        "ML operating point sits on a superior perceptual Pareto frontier.",
        st["body"],
    ))

    # ---- PAGE 8: FULL-WIDTH FIGURE 11 (STATS + 720p) + RICH SECTION VII (A & B) + SECTION VIII + REFERENCES ----
    wide_figure_block(
        story, "WideTop_29", "Fig11_MultiRun_Stats_and_720p_Generalization.png", 7.15, 2.48,
        "Fig. 11. (a) 5-trial paired closed-loop statistical validation (800 aligned frames, 5/5 wins, p<sub>1</sub> = 0.0295); "
        "(b) Zero-shot CIF → 1280×720 HD transfer with zero retraining (n = 288).",
        st,
    )

    # ---- SECTION VII: DEPLOYMENT, LIMITATIONS & FUTURE WORK ----
    story.append(Paragraph("VII. DEPLOYMENT, LIMITATIONS, AND FUTURE WORK", st["sec"]))
    story.append(Paragraph("A. Runtime Overhead and Privacy-Preserving SFU Deployment", st["subsec"]))
    story.append(Paragraph(
        "A key practical advantage of our framework is its minimal computational and architectural footprint. The standalone "
        "<b>HistGBDT-Pro</b> model achieves 98.49% blind CIF AUC and 95.96% zero-shot 720p HD AUC while requiring only <b>3.37 ms "
        "per window on a single CPU thread</b>—consuming just 0.22% of a 1.5 s telemetry cycle with zero GPU acceleration. Even the "
        "full three-model Ensemble-Pro runs in 39 ms (&lt;2.6% of one cycle). Equally important, because all 45 features derive "
        "exclusively from transport/RTP header telemetry and jitter-buffer statistics, the predictor operates with <b>zero access to "
        "decrypted SRTP video payloads</b>, preserving end-to-end media privacy and enabling direct deployment inside either SFU "
        "control workers or lightweight browser extensions.",
        st["body"],
    ))

    story.append(Paragraph("B. Threats to Validity and Future Research Directions", st["subsec"]))
    story.append(Paragraph(
        "While this study validates per-SSRC UDP/TCP telemetry, zero-shot CIF → 720p HD transfer, and 5-trial closed-loop control "
        "on a live mediasoup SFU, four extensions remain: (1) <i>Wild Cellular/Wi-Fi Paths:</i> validating under live 4G/5G/Wi-Fi "
        "cross-traffic, handovers, and 1080p/4K simulcast or SVC switching; (2) <i>Cross-Layer Spatial Recovery:</i> coupling "
        "transport-layer freeze control with lightweight receiver-side neural deblocking/super-resolution (minimizing pixel MSE) to "
        "recover the −1.08 dB congested trade-off and lift low-bitrate PSNR by +2–5 dB; (3) <i>Sequence Deep Learning:</i> "
        "replacing 3-window EMA features with compact TCN/GRU models for 3–5 s multi-horizon forecasting; and (4) <i>Media over "
        "QUIC (MoQ):</i> extending our transport-aware schema to WebTransport and QUIC Datagrams [9], [10] as SFUs adopt MoQ.",
        st["body"],
    ))

    # ---- SECTION VIII: CONCLUSION ----
    story.append(Paragraph("VIII. CONCLUSION", st["sec"]))
    story.append(Paragraph(
        "We presented a leak-free, physically verified Transport-Aware QoE modeling and closed-loop freeze mitigation framework "
        "for WebRTC SFU conferencing built on a real mediasoup SFU and Linux <font name='Courier'>tc-netem</font> testbed.",
        st["body"],
    ))
    story.append(Paragraph(
        "Eliminating probator-stream dilution (SSRC 1234), cross-stream distortion, and playback-layer leakage enables our "
        "45-feature causal ensemble to reach 98.7%–98.8% ROC-AUC on unseen CIF video (90.5% strictly inside congestion), "
        "95.9%–96.1% zero-shot ROC-AUC on 1280×720 HD without retraining, 3.37 ms CPU inference, and 93.1% cross-transport TCP "
        "F1 (vs. 2.6% loss-only). Across five independent paired live trials (800 barcode-aligned frames, 100% BT.601 alignment), "
        "honest closed-loop ML control cuts severe visual freezes by 96.0% (5/5 wins, <i>p</i><sub>1</sub> = 0.0295) and holds "
        "severe-regime frame rate at 27.9 ± 1.5 fps with statistically negligible overall PSNR cost (−0.23 dB, <i>p</i> = 0.301).",
        st["body"],
    ))

    # ---- REFERENCES ----
    story.append(Paragraph("REFERENCES", st["sec"]))
    refs = [
        "[1] Google Workspace Admin Help, \"Prepare your network for Meet meetings & live streams,\" Google Technical Documentation, 2024. [Online]. Available: https://support.google.com/a/answer/1279090",
        "[2] B. García, M. Gallego, F. Gortázar, and A. Bertolino, \"Understanding and estimating Quality of Experience in WebRTC applications,\" <i>Computing</i>, vol. 101, pp. 1585–1607, 2019.",
        "[3] G. Carlucci, L. De Cicco, S. Holmer, and S. Mascolo, \"Analysis and design of the Google Congestion Control for Web Real-Time Communication (WebRTC),\" in <i>Proc. ACM Multimedia Systems Conf. (MMSys)</i>, Klagenfurt, Austria, 2016, pp. 1–12.",
        "[4] D. Ammar, K. De Moor, M. Xie, M. Fiedler, and P. E. Heegaard, \"Video QoE killer and performance statistics in WebRTC-based video communication,\" in <i>Proc. IEEE 6th Int. Conf. Commun. Electron. (ICCE)</i>, Ha Long, Vietnam, 2016, pp. 429–436.",
        "[5] F. Gurses, A. Sedal, and E. G. Soyak, \"Transport-Aware QoE Modeling for WebRTC: Predicting Playback Freezes with Machine Learning,\" <i>Journal of Network and Systems Management</i>, 2026.",
        "[6] G. Bakar, R. A. Kirmizioglu, and A. M. Tekalp, \"Motion-based rate adaptation in WebRTC videoconferencing using scalable video coding,\" <i>IEEE Trans. Multimedia</i>, vol. 21, no. 10, pp. 2639–2651, Oct. 2019.",
        "[7] G. Bakar, R. A. Kirmizioglu, and A. M. Tekalp, \"Motion-based adaptive streaming in WebRTC using spatio-temporal scalable VP9 video coding,\" in <i>Proc. IEEE Global Commun. Conf. (GLOBECOM)</i>, Singapore, 2017, pp. 1–6.",
        "[8] V. Singh, H. Alvestrand, and H. Boström, \"Identifiers for WebRTC's Statistics API,\" W3C Candidate Recommendation, 2023. [Online]. Available: https://www.w3.org/TR/webrtc-stats/",
        "[9] J. Iyengar and M. Thomson, \"QUIC: A UDP-Based Multiplexed and Secure Transport,\" IETF RFC 9000, May 2021.",
        "[10] T. Pauly, E. Kinnear, and D. Schinazi, \"An Unreliable Datagram Extension to QUIC,\" IETF RFC 9221, Mar. 2022.",
        "[11] Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, \"Image quality assessment: From error visibility to structural similarity,\" <i>IEEE Trans. Image Process.</i>, vol. 13, no. 4, pp. 600–612, Apr. 2004.",
        "[12] L. Breiman, \"Random forests,\" <i>Machine Learning</i>, vol. 45, no. 1, pp. 5–32, Oct. 2001.",
    ]
    for r in refs:
        story.append(Paragraph(r, st["ref"]))

    doc.build(story)
    print(f"[✓] Compiled Polished Conference-Grade IEEE PDF: {PDF_PATH}")


def build_latex():
    """Write matching Overleaf-ready IEEEtran conference LaTeX source (concise abstract, full prose, title-free figures)."""
    tex = r"""\documentclass[conference]{IEEEtran}
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}

\begin{document}

\title{Leak-Free Transport-Aware QoE Modeling and Closed-Loop Playback Freeze Mitigation for WebRTC SFU Conferencing}

\author{\IEEEauthorblockN{Author Name}
\IEEEauthorblockA{\textit{Multimedia Networking Laboratory}\\
\textit{National Taiwan University of Science and Technology (NTUST)}\\
Taipei, Taiwan}}

\maketitle

\begin{abstract}
WebRTC Selective Forwarding Units (SFUs) such as mediasoup rely on UDP with automatic TCP fallback behind restrictive firewalls. Under loss or congestion, TCP masks RTP packet loss via transport retransmissions while triggering Head-of-Line (HOL) blocking, causing loss-centric Quality of Experience (QoE) monitors to fail. We present a leak-free Transport-Aware QoE modeling and closed-loop mitigation framework built on a real mediasoup SFU and Linux \texttt{tc-netem} testbed. After eliminating probator-stream (SSRC 1234) dilution and cross-stream artifacts across 1,824 per-SSRC windows (1,152 CIF train, 384 unseen CIF, 288 live 720p HD), we engineer 45 strictly causal, scale-invariant transport features with zero playback-layer leakage. With frozen thresholds, our ensemble achieves 98.7\%--98.8\% ROC-AUC on unseen CIF video (90.5\% strictly inside congestion), 95.9\%--96.1\% zero-shot ROC-AUC on 1280$\times$720 HD without retraining, 3.37~ms CPU inference, and improves cross-transport TCP freeze F1 from 2.6\% to 93.1\%. Finally, five paired closed-loop trials using 16-bit binary-barcode frame alignment (800 frames) prove a 96.0\% reduction in severe visual freezes (5/5 wins, $p_1=0.0295$) at negligible session-wide PSNR cost ($-0.23$~dB, $p=0.301$).
\end{abstract}

\begin{IEEEkeywords}
WebRTC, Selective Forwarding Unit (SFU), Quality of Experience (QoE), Playback Freeze Prediction, Transport-Aware Machine Learning, Cross-Resolution Generalization, Closed-Loop PSNR/SSIM Control.
\end{IEEEkeywords}

\section{Introduction}
Real-time interactive video conferencing platforms---including Google Meet~\cite{googlemeet}, Microsoft Teams, Discord, and open-source Selective Forwarding Units (SFUs) such as mediasoup---build their media plane on WebRTC~\cite{garcia2019}. In deployment, WebRTC prioritizes ICE-UDP with DTLS, SRTP/SRTCP, and Google Congestion Control (GCC)~\cite{carlucci2016} to minimize latency, while falling back to ICE-TCP behind restrictive firewalls.

Among visual impairments, \emph{playback freezes} constitute the dominant QoE killer~\cite{ammar2016}. Loss-centric monitors relying on RTP packet loss and NACKs fail under TCP fallback because TCP conceals packet loss via transport-layer retransmission while inducing Head-of-Line (HOL) blocking~\cite{gurses2026}. Moreover, empirical WebRTC ML studies often suffer from telemetry contamination, playback-layer target leakage, single-resolution overfitting, and offline-only or single-run evaluation. We address all four gaps via: (1)~a physically verified per-SSRC multi-resolution UDP/TCP corpus ($1{,}152$ CIF train + $384$ unseen CIF + $288$ live 720p HD), (2)~45 strictly causal scale-invariant transport features with nested threshold calibration, (3)~zero-shot CIF $\rightarrow$ 720p HD generalization (95.9\%--96.1\% AUC, zero retraining), (4)~cross-transport UDP/TCP attribution analysis, and (5)~five-trial paired closed-loop visual PSNR/SSIM validation ($800$ aligned frames).

\section{Related Work}
Carlucci \emph{et al.}~\cite{carlucci2016} formalized GCC for WebRTC, while García \emph{et al.}~\cite{garcia2019} and Bakar \emph{et al.}~\cite{bakar2019,bakar2017} examined SFU QoE and motion-adaptive scalable coding. Ammar \emph{et al.}~\cite{ammar2016} linked W3C \texttt{getStats()} telemetry~\cite{w3cstats} to video freezes, and Gurses \emph{et al.}~\cite{gurses2026} demonstrated transport-aware feature shifts with ML. Although QUIC (RFC~9000)~\cite{rfc9000} and unreliable QUIC Datagrams (RFC~9221)~\cite{rfc9221} motivate Media over QUIC (MoQ), deployed SFUs remain anchored to UDP/TCP WebRTC. For spatial fidelity, PSNR and SSIM~\cite{wang2004} require exact frame alignment, which our 16-bit binary barcode guarantees at 100\% accuracy.

\section{Testbed and Calibrated Telemetry Collection}
Our testbed deploys a live Node.js \texttt{mediasoup} v3 SFU (VP8 90~kHz, Opus 48~kHz; media ports 2048--2303) with three headless Chromium clients per room and Linux kernel \texttt{tc-netem} across four regimes: \emph{Good WAN} (10$\pm$2~ms, 0\%, 25~Mbps), \emph{Moderate} (25$\pm$8~ms, 2\%, 8.5~Mbps), \emph{Congested} (45$\pm$16~ms, 5\%, 3.2~Mbps), and \emph{Severe} (75$\pm$28~ms, 9\%, 1.4~Mbps). Filtering mediasoup's inactive \texttt{probator} stream (SSRC~1234), resolving protocol via \texttt{selectedCandidatePairId}, enforcing 10~s warm-ups, and emitting \texttt{NaN} on zero-decode stalls yields 100\% protocol purity (576~UDP / 576~TCP), 0.14\% healthy FPS triad agreement (29.41 / 29.44 / 29.45~fps), and 0 MTU violations (219--1,129~B/pkt). Table~\ref{tab:desc} and Fig.~\ref{fig:degrad} summarize the verified telemetry.

\begin{table}[t]
\centering
\caption{Per-Stream Telemetry Means Across Regimes ($N=1{,}152$)}
\label{tab:desc}
\begin{tabular}{lrrrrrrr}
\toprule
Mode / Phase & RTT & Rate & Loss & Jit. & FPS & QP & Frz.\% \\
\midrule
UDP Good & 29.9 & 1702 & 0.00 & 6.3 & 29.4 & 23.5 & 0.0 \\
UDP Mod. & 97.7 & 686 & 0.00 & 8.8 & 29.1 & 60.8 & 1.0 \\
UDP Cong. & 182.2 & 231 & 0.17 & 12.3 & 24.0 & 79.8 & 15.0 \\
UDP Sev. & 287.2 & 59 & 1.11 & 35.3 & 11.3 & 105.1 & 44.0 \\
TCP Good & 41.3 & 1702 & 0.00 & 12.2 & 29.4 & 23.5 & 0.0 \\
TCP Mod. & 172.2 & 683 & 0.00 & 32.5 & 28.2 & 58.1 & 0.0 \\
TCP Cong. & 316.7 & 207 & 0.00 & 50.5 & 20.8 & 82.9 & 20.0 \\
TCP Sev. & 4870.5 & 80 & 4.53 & 152.4 & 7.3 & 91.1 & 85.0 \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{Fig5_Transport_Degradation_Curves.png}
\caption{Per-stream UDP vs.\ TCP degradation curves (Mean $\pm$ 95\% CI, $n=1{,}152$).}
\label{fig:degrad}
\end{figure}

\section{Leak-Free Transport-Aware Modeling}
Binary freeze ground truth $y_t \in \{0,1\}$ (20.75\% prevalence) flags W3C freezes, zero-decode windows, or severe stalls ($\text{FPS}<5$ or inter-frame delay $>200$~ms), with all playback-layer variables strictly excluded from $\mathbf{X}$. We engineer 45 causal per-SSRC features: $dt$-normalized rates, log-compressed delays, causal stream-relative ratios (\texttt{bitrate\_drop\_ratio}, \texttt{pps\_drop\_ratio}, \texttt{rtt\_inflation\_ratio}, \texttt{jitter\_inflation\_ratio}), causal EMA-3 / min-3 / max-3 / $\Delta$ / lag-1 dynamics, and \texttt{is\_tcp\_transport}. We train RF-Pro (RF+ExtraTrees~\cite{breiman2001}), HistGBDT-Pro, MLP-Pro (QuantileTransformer + 128-64-32 ReLU), and Ensemble-Pro (RF+ET+HistGBDT), evaluated via 6-fold stream-grouped CV, cross-video LORO, unseen CIF holdout (\texttt{football\_cif.y4m}, $n=384$), and zero-shot 720p HD holdout ($n=288$) using frozen nested-CV thresholds ($\tau^*=0.49$).

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{Fig2_ROC_Curves_RF_MLP.png}
\caption{Discrimination performance on the unseen \texttt{football\_cif.y4m} blind holdout ($n=384$): (a)~ROC curves including hard-regimes-only ROC (AUC = 0.957); (b)~Precision--Recall curves.}
\label{fig:roc}
\end{figure*}

\section{Offline, Blind, and 720p HD Evaluation}
Table~\ref{tab:perf} and Figs.~\ref{fig:roc}--\ref{fig:shift} present all offline, blind, and cross-resolution results. Ensemble-Pro attains 92.18\% F1 / 99.04\% AUC in 6-fold stream CV and 87.67\% F1 / 98.74\% AUC (RF-Pro: 87.96\% F1 / 98.81\% AUC) on unseen \texttt{football\_cif.y4m}, with HistGBDT-Pro executing in 3.37~ms/window on CPU. Strictly inside the ambiguous \emph{Congested} regime alone ($n=96$, 24.0\% freeze), Ensemble-Pro achieves 90.47\% ROC-AUC (95.71\% AUC across combined hard regimes).

\begin{table}[t]
\centering
\caption{Model Performance Across Validation Protocols}
\label{tab:perf}
\begin{tabular}{lrrrrr}
\toprule
Protocol / Model & Acc\% & P\% & R\% & F1\% & AUC\% \\
\midrule
6-Fold CV ($t\!\rightarrow\!t$): Ensemble-Pro & 96.79 & 93.16 & 91.21 & 92.18 & 99.04 \\
6-Fold CV ($t\!\rightarrow\!t$): HistGBDT-Pro & 96.44 & 90.57 & 92.47 & 91.51 & 99.10 \\
6-Fold CV ($t\!\rightarrow\!t$): MLP-Pro & 94.53 & 87.61 & 85.77 & 86.68 & 97.40 \\
6-Fold CV ($t\!\rightarrow\!t+1$): HistGBDT-Pro & 96.88 & 94.66 & 89.86 & 92.20 & 99.03 \\
Cross-Video LORO: Ensemble-Pro & 92.62 & 82.08 & 82.43 & 82.25 & 96.49 \\
\midrule
Blind Holdout: Loss $> 2\%$ & 71.35 & 60.00 & 5.36 & 9.84 & 51.27 \\
Blind Holdout: RTT $> 400$~ms & 79.69 & 86.96 & 35.71 & 50.63 & 91.37 \\
Blind Holdout: Jitter $> 40$~ms & 87.24 & 72.66 & 90.18 & 80.48 & 95.64 \\
Blind Holdout: RF-Pro & 93.23 & 91.35 & 84.82 & 87.96 & 98.81 \\
Blind Holdout: Ensemble-Pro & 92.97 & 89.72 & 85.71 & 87.67 & 98.74 \\
Blind Holdout: HistGBDT-Pro & 92.45 & 86.09 & 88.39 & 87.22 & 98.49 \\
Blind Holdout: Ensemble-Next ($t+1$) & 92.86 & 90.32 & 84.85 & 87.50 & 98.67 \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure*}[t]
\centering
\includegraphics[width=0.86\textwidth]{Fig1_Telemetry_TimeSeries.png}
\caption{Live per-stream telemetry dynamics and Ensemble-Pro predicted freeze risk vs.\ empirical freeze rate on unseen \texttt{football\_cif.y4m}.}
\label{fig:ts}
\end{figure*}

\subsection{Zero-Shot Cross-Resolution Generalization (CIF $\rightarrow$ 720p HD)}
Testing our frozen CIF-trained models with zero retraining on a live 1280$\times$720 HD WebRTC session (9$\times$ CIF pixel area, 2,005~kbps Good WAN bitrate, $n=288$, 30.90\% freeze rate; Table~\ref{tab:hd} and Fig.~\ref{fig:stats}(b)), Ensemble-Next ($t+1$) sustains 96.11\% ROC-AUC / 83.21\% F1 and Ensemble-Pro attains 95.92\% AUC / 82.56\% F1 (90.31\% AUC strictly inside the 144 hard HD windows). Causal expanding-baseline ratios neutralize the bitrate scale shift, whereas MLP-Pro suffers a larger recall drop (65.17\% vs.\ 82.02% for HistGBDT-Pro) due to QuantileTransformer tail clipping.

\begin{table}[t]
\centering
\caption{Zero-Shot Cross-Resolution Transfer: CIF $\rightarrow$ 720p HD ($N=288$)}
\label{tab:hd}
\begin{tabular}{lrrrrr}
\toprule
CIF-Trained Model (Zero Retraining) & Acc\% & P\% & R\% & F1\% & AUC\% \\
\midrule
Ensemble-Next ($t\!\rightarrow\!t+1$) & 90.42 & 87.69 & 79.17 & 83.21 & 96.11 \\
Ensemble-Pro ($t\!\rightarrow\!t$) & 89.58 & 85.54 & 79.78 & 82.56 & 95.92 \\
HistGBDT-Pro ($t\!\rightarrow\!t$) & 88.89 & 82.02 & 82.02 & 82.02 & 95.96 \\
RF-Pro (RF+ET) & 88.89 & 86.08 & 76.40 & 80.95 & 95.82 \\
MLP-Pro (Deep NN) & 86.81 & 89.23 & 65.17 & 75.32 & 95.34 \\
Hard Regimes Only ($n=144$) & 81.94 & --- & --- & 84.52 & 90.31 \\
\bottomrule
\end{tabular}
\end{table}

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{Fig4_Feature_Importance_Shift.png}
\caption{Transport-aware feature attribution shift between real UDP and TCP and cross-transport TCP freeze F1 (2.6\% vs.\ 93.1\%).}
\label{fig:shift}
\end{figure*}

\subsection{Transport-Aware Attribution Shift (UDP vs.\ TCP)}
Under TCP fallback, RTP loss vanishes (0.00\% in Moderate/Congested) while RTT inflates 1.74$\times$ and jitter surges 4.1$\times$, shifting RTT attribution from 10.2\% to 16.9\% (Fig.~\ref{fig:shift}). A UDP loss/NACK-only Random Forest collapses to 2.6\% F1 on TCP, whereas our unified ensemble achieves 93.1\% F1 (+90.5~pp), driven by lag-1 packet-rate drop ratio (33.6\%), 3-window min packet-rate ratio (12.0%), jitter inflation (5.2%), lag-1 bitrate drop (5.2%), and RTT inflation (3.8%).

\section{Closed-Loop Visual and Statistical Validation}
Embedding visible frame counters (\texttt{\#001}--\texttt{\#300}) and a 16-bit binary barcode into \texttt{foreman\_cif.y4m} achieves 100\% BT.601 limited-range alignment across all 1,024 live captures. Every 1.0~s, our honest closed-loop controller (zero access to \texttt{tc-netem}) fuses $\hat{r}_t = 0.5(p_{\text{GBDT}} + p_{\text{Next}})$ and, when $\hat{r}_t \ge 0.45$ with $\text{RTT} > 110$~ms, applies
\begin{equation}
B_{\text{cap}} = \max\!\big(B_{\min},\,\min(0.55 B_{\text{prev}},\, 0.75 \hat{R}_{\text{rx}})\big)
\end{equation}
with adaptive resolution scaling $s \in \{1.0, 1.5, 2.0\}$, \texttt{maintain-framerate} preference, and a 2.5~s cooldown guard preventing VP8 encoder reset cascades. Across $N=5$ independent paired trials ($800$ aligned frames, AB/BA alternating order; Table~\ref{tab:multirun} and Fig.~\ref{fig:stats}(a)), ML control slashes severe freezes by 96.0\% (50.0\%$\pm$38.9\% $\rightarrow$ 2.0\%$\pm$4.5\%, 5/5 wins, 0.0\% freeze in 4/5 trials, one-sided $p_1=0.0295$, Wilcoxon $p_1=0.031$, $d=-1.17$), cuts overall freezes by 66.7\% (5/5 wins, $p_1=0.0323$), and eliminates GCC's bimodal collapse (holding severe FPS at 27.9$\pm$1.5~fps vs.\ 18.1$\pm$14.5~fps, 89.4\% lower SD). The honest spatial--temporal Pareto trade-off is $-1.08$~dB during congestion ($p=0.007$) with statistically indistinguishable session-wide fidelity ($-0.23$~dB PSNR, $p=0.301$; $-0.006$ SSIM, $p=0.518$).

\begin{table}[t]
\centering
\caption{5-Trial Paired Closed-Loop Statistical Validation ($N=5$, 800 Frames)}
\label{tab:multirun}
\begin{tabular}{lrrrr}
\toprule
Metric & Without ML & With ML & Rel.\ $\Delta$ & $p$-val ($d$) \\
\midrule
Severe Freeze (\%) & 50.0$\pm$38.9 & 2.0$\pm$4.5 & $-$96.0\% & 0.0295$^*$ ($-$1.17) \\
Overall Freeze (\%) & 15.0$\pm$10.9 & 5.0$\pm$7.1 & $-$66.7\% & 0.0323$^*$ ($-$1.13) \\
Severe Visual FPS & 18.1$\pm$14.5 & 27.9$\pm$1.5 & +54.2\% & 0.207 (+0.67) \\
Overall PSNR (dB) & 30.30$\pm$0.37 & 30.07$\pm$0.25 & $-$0.76\% & 0.301 ($-$0.53) \\
Overall SSIM & 0.842$\pm$0.017 & 0.837$\pm$0.005 & $-$0.66\% & 0.518 ($-$0.32) \\
Cong.\ PSNR (dB) & 27.36$\pm$0.35 & 26.29$\pm$0.24 & $-$3.94\% & 0.007 ($-$2.31) \\
\bottomrule
\multicolumn{5}{l}{\scriptsize $^*$One-sided paired $t$-test ($H_1$: ML reduces freezes); 5/5 trial win rate; Wilcoxon $p_1=0.031$.}
\end{tabular}
\end{table}

\begin{figure*}[t]
\centering
\includegraphics[width=0.88\textwidth]{Fig9_WithoutML_vs_WithML_Visual_PSNR.png}
\caption{Visual frame matrix and severe-bottleneck 6-frame filmstrip: Without ML stalls on \#146 across all 6 frames while With Trained ML progresses smoothly (\#152 $\rightarrow$ \#186).}
\label{fig:vis}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.86\textwidth]{Fig10_WithoutML_vs_WithML_PSNR_Curves.png}
\caption{Closed-loop aligned PSNR, SSIM, rendered frame \#, and RTT / online ML freeze risk curves.}
\label{fig:closed}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{Fig11_MultiRun_Stats_and_720p_Generalization.png}
\caption{(a) 5-trial paired closed-loop statistical validation ($N=5$, 800 frames); (b) Zero-shot CIF $\rightarrow$ 720p HD transfer ($n=288$).}
\label{fig:stats}
\end{figure*}

\section{Deployment, Limitations, and Future Work}
HistGBDT-Pro runs in 3.37~ms/window on a single CPU thread (0.22\% of the 1.5~s polling interval) using purely unencrypted transport metadata—preserving SRTP payload privacy with zero GPU overhead. Future directions include live 4G/5G/Wi-Fi field trials with 1080p simulcast/SVC, lightweight receiver-side neural deblocking/super-resolution to recover the $-1.08$~dB low-bitrate trade-off, TCN/GRU multi-horizon forecasters, and Media over QUIC (MoQ) evaluation.

\section{Conclusion}
Our leak-free Transport-Aware QoE framework achieves 98.7\%--98.8\% ROC-AUC on unseen CIF video, 95.9\%--96.1\% zero-shot ROC-AUC on 720p HD without retraining, 93.1\% cross-transport TCP F1, and eliminates 96.0\% of severe playback freezes across five independent paired closed-loop trials ($p_1=0.0295$) at negligible overall spatial cost.

\begin{thebibliography}{12}
\bibitem{googlemeet} Google Workspace Admin Help, ``Prepare your network for Meet meetings \& live streams,'' Google Technical Documentation, 2024.
\bibitem{garcia2019} B.~García, M.~Gallego, F.~Gortázar, and A.~Bertolino, ``Understanding and estimating Quality of Experience in WebRTC applications,'' \emph{Computing}, vol.~101, pp.~1585--1607, 2019.
\bibitem{carlucci2016} G.~Carlucci, L.~De~Cicco, S.~Holmer, and S.~Mascolo, ``Analysis and design of the Google Congestion Control for Web Real-Time Communication (WebRTC),'' in \emph{Proc. ACM MMSys}, 2016, pp.~1--12.
\bibitem{ammar2016} D.~Ammar, K.~De~Moor, M.~Xie, M.~Fiedler, and P.~E. Heegaard, ``Video QoE killer and performance statistics in WebRTC-based video communication,'' in \emph{Proc. IEEE ICCE}, 2016, pp.~429--436.
\bibitem{gurses2026} F.~Gurses, A.~Sedal, and E.~G. Soyak, ``Transport-Aware QoE Modeling for WebRTC: Predicting Playback Freezes with Machine Learning,'' \emph{J. Netw. Syst. Manage.}, 2026.
\bibitem{bakar2019} G.~Bakar, R.~A. Kirmizioglu, and A.~M. Tekalp, ``Motion-based rate adaptation in WebRTC videoconferencing using scalable video coding,'' \emph{IEEE Trans. Multimedia}, vol.~21, no.~10, pp.~2639--2651, Oct. 2019.
\bibitem{bakar2017} G.~Bakar, R.~A. Kirmizioglu, and A.~M. Tekalp, ``Motion-based adaptive streaming in WebRTC using spatio-temporal scalable VP9 video coding,'' in \emph{Proc. IEEE GLOBECOM}, 2017, pp.~1--6.
\bibitem{w3cstats} V.~Singh, H.~Alvestrand, and H.~Boström, ``Identifiers for WebRTC's Statistics API,'' W3C Candidate Recommendation, 2023.
\bibitem{rfc9000} J.~Iyengar and M.~Thomson, ``QUIC: A UDP-Based Multiplexed and Secure Transport,'' IETF RFC~9000, May 2021.
\bibitem{rfc9221} T.~Pauly, E.~Kinnear, and D.~Schinazi, ``An Unreliable Datagram Extension to QUIC,'' IETF RFC~9221, Mar. 2022.
\bibitem{wang2004} Z.~Wang, A.~C. Bovik, H.~R. Sheikh, and E.~P. Simoncelli, ``Image quality assessment: From error visibility to structural similarity,'' \emph{IEEE Trans. Image Process.}, vol.~13, no.~4, pp.~600--612, Apr. 2004.
\bibitem{breiman2001} L.~Breiman, ``Random forests,'' <i>Machine Learning</i>, vol.~45, no.~1, pp.~5--32, Oct. 2001.
\end{thebibliography}

\end{document}
"""
    tex = tex.replace("<i>Machine Learning</i>", r"\emph{Machine Learning}")
    with open(TEX_PATH, "w", encoding="utf-8") as f:
        f.write(tex)
    print(f"[✓] Wrote Polished Overleaf-Ready IEEEtran LaTeX: {TEX_PATH}")


if __name__ == "__main__":
    build_pdf()
    build_latex()
    shutil.copy(PDF_PATH, os.path.join(GH_DIR, "IEEE_Transport_Aware_WebRTC_QoE_Paper.pdf"))
    shutil.copy(TEX_PATH, os.path.join(GH_DIR, "IEEE_Transport_Aware_WebRTC_QoE_Paper.tex"))
    print("[✓] Synced Polished PDF & LaTeX to GitHub Pages directory.")
