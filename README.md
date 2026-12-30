# Leak-Free Transport-Aware QoE Modeling and Closed-Loop Playback Freeze Mitigation for WebRTC SFU Conferencing

[![IEEE Paper PDF](https://img.shields.io/badge/IEEE%20Paper-8--Page%20PDF-b31b1b)](IEEE_Transport_Aware_WebRTC_QoE_Paper.pdf)
[![Overleaf LaTeX](https://img.shields.io/badge/LaTeX-IEEEtran%20.tex-008080)](IEEE_Transport_Aware_WebRTC_QoE_Paper.tex)
[![GitHub Pages](https://img.shields.io/badge/Research%20Portal-GitHub%20Pages-2563eb)](https://liu20001107.github.io/webrtc-qoe-ml/)
[![Unseen CIF AUC](https://img.shields.io/badge/Unseen%20CIF%20ROC--AUC-98.81%25-brightgreen)](#)
[![Zero-Shot 720p AUC](https://img.shields.io/badge/Zero--Shot%20720p%20HD%20AUC-96.11%25-10b981)](#)
[![Closed-Loop Freeze Drop](https://img.shields.io/badge/Severe%20Freeze%20Reduction--96.0%25%20(5%2F5%20Wins)-f59e0b)](#)

> **基於真實 `mediasoup` v3 WebRTC SFU 與 Linux 核心 `tc-netem` 實測平台：無洩漏 45 維尺度不變傳輸層感知 QoE 凍結預測、CIF→720p 零樣本跨解析度遷移、以及 16-bit 二進位條碼幀對齊閉環防凍控制研究。**

---

## 📄 完整論文與展示網站 (Paper & Portal)

- **🌐 互動式研究成果網站 (GitHub Pages)**：[https://liu20001107.github.io/webrtc-qoe-ml/](https://liu20001107.github.io/webrtc-qoe-ml/)
- **📑 8 頁標準 IEEE 雙欄會議論文 (PDF)**：[`IEEE_Transport_Aware_WebRTC_QoE_Paper.pdf`](IEEE_Transport_Aware_WebRTC_QoE_Paper.pdf)
- **📝 對應 Overleaf `IEEEtran` 原始碼 (LaTeX)**：[`IEEE_Transport_Aware_WebRTC_QoE_Paper.tex`](IEEE_Transport_Aware_WebRTC_QoE_Paper.tex)

---

## 🌟 五大核心實驗成果 (Verified Leak-Free Results)

1. **物理校準之逐 SSRC 跨協定資料集（共 1,824 個真實視窗）**：
   - 徹底排除 `mediasoup` 閒置探測流（`SSRC 1234`）稀釋、跨串流平均失真、階段切換殘留污染與零值插補反轉；
   - 包含 **1,152 筆訓練視窗**（`foreman_cif.y4m` + `bus_cif.y4m`，576 UDP / 576 TCP，協定純度 100%、健康 FPS 三公式誤差 0.14%、封包大小 219–1,129 B 嚴格合乎 MTU）、**384 筆完全未知高動態盲測視窗**（`football_cif.y4m`），以及 **288 筆 1280×720 HD 實測視窗**。
2. **嚴格零目標洩漏 45 維因果特徵與極低推論延遲**：
   - 完全移除所有播放層輸出欄位（`fps`、`inter_frame_delay`、`frames_decoded`、`freeze_*`），僅使用過去至當下（$t-2, t-1, t$）之傳輸層與 Jitter Buffer 尺度不變相對比例特徵；
   - **6-Fold 逐串流分組交叉驗證 ($t \to t$)**：`Ensemble-Pro` 達 **96.79% Acc / 92.18% F1 / 99.04% ROC-AUC**；提前 1.5 秒預警 ($t \to t+1$) 達 **99.29% ROC-AUC**；
   - **未知高動態影片盲測 (`football_cif.y4m`, $n=384$，凍結門檻 $\tau^*=0.49$)**：`RF-Pro` 達 **98.81% ROC-AUC / 87.96% F1**、`Ensemble-Pro` 達 **98.74% AUC / 87.67% F1**；即使**只看固定參數之困難擁塞灰區（`Congested Only`, $n=96$）仍達 90.47% ROC-AUC**；
   - **單核 CPU 推論僅 3.37 ms/視窗**（`HistGBDT-Pro`，僅佔 1.5 秒採樣週期之 **0.22%**，免 GPU、免解密 SRTP 媒體內容）。
3. **零樣本跨解析度遷移（352×288 CIF → 1280×720 HD，零重新訓練）**：
   - 像素面積放大 9 倍、Good WAN 位元率升至 `2,005.0 kbps`（$n=288$、實際凍結率 `30.9%`），直接套用 CIF 訓練權重與凍結門檻：
   - **`Ensemble-Next (t+1)`** 達 **96.11% ROC-AUC / 83.21% F1 / 90.42% Acc**；**`Ensemble-Pro`** 達 **95.92% AUC / 82.56% F1**（僅看 720p 困難階段 $n=144$ 仍達 **90.31% AUC / 84.52% F1**）。
4. **跨傳輸層（UDP vs. TCP）特徵歸因位移證明**：
   - 在 `TCP_Fallback` 下，底層重傳掩蓋 RTP 掉包（Moderate/Congested RTP 掉包率為 `0.00%`），但 HOL 阻塞使 RTT 膨脹 1.74×、Jitter 暴增 4.1×；
   - 僅依賴 UDP 掉包/NACK 特徵之模型在 TCP 上 F1 崩潰至 **2.6%**，而本系統之統一 **Transport-Aware Ensemble** 維持 **93.1% F1（+90.5 個百分點）**。
5. **5 輪配對閉環實測與 16-bit 二進位條碼 BT.601 幀對齊（$N=5$，共 800 幀，100% 精準對齊）**：
   - 完全不偷看 `tc-netem` 參數，純由線上 ML 風險驅動自適應碼率與解析度階梯控制（搭配 `2.5 s` 防震盪冷卻保護），以 AB/BA 交替順序完成 5 輪配對實測：
   - **極端階段視覺凍結率暴降 96.0%**（`50.0% ± 38.9% → 2.0% ± 4.5%`，**5/5 全勝**、4 輪達成 `0.0%` 凍結，單尾配對 t 檢定 $p_1 = \mathbf{0.0295}$、Wilcoxon $p_1 = 0.031$、Cohen's $d = -1.17$）；
   - **整體視覺凍結率下降 66.7%**（`15.0% → 5.0%`，**5/5 全勝**，$p_1 = 0.0323$）；
   - **極端階段有效視覺 FPS 穩定於 `27.9 ± 1.5 fps`**（對照無 ML 基準於 2 輪崩盤至 `0.0` / `4.6 fps`，整體僅 `18.1 ± 14.5 fps`，標準差下降 **89.4%**）；
   - **誠實呈現空間–時間 Pareto 權衡**：整體空間畫質無統計顯著損失（PSNR `30.30 → 30.07 dB`, $p = 0.301$；SSIM `0.842 → 0.837`, $p = 0.518$），擁塞期僅微幅讓渡 `-1.08 dB` PSNR 即徹底消除嚴重卡頓。

---

## 📊 核心論文圖表預覽 (300 DPI IEEE Figures)

### 1. 5 輪閉環配對統計顯著性 ($N=5$) 與 CIF → 720p HD 零樣本跨解析度遷移 (Fig. 11)
![Fig 11](assets/charts/Fig11_MultiRun_Stats_and_720p_Generalization.png)

### 2. 未知高動態影片 (`football_cif.y4m`) ROC 與 Precision–Recall 曲線 (Fig. 2)
![Fig 2](assets/charts/Fig2_ROC_Curves_RF_MLP.png)

### 3. UDP vs. TCP 特徵重要度位移與跨協定 TCP F1 對比 (Fig. 4)
![Fig 4](assets/charts/Fig4_Feature_Importance_Shift.png)

### 4. 真實 WebRTC 實拍幀號矩陣與極端頻寬 6 格連拍對比：無 ML 卡死 `#146` vs. 有 ML 流暢推進 `#152→#186` (Fig. 9)
![Fig 9](assets/charts/Fig9_WithoutML_vs_WithML_Visual_PSNR.png)

### 5. 閉環對齊 PSNR / SSIM / 實拍幀號 / RTT 與線上 ML 風險時序曲線 (Fig. 10)
![Fig 10](assets/charts/Fig10_WithoutML_vs_WithML_PSNR_Curves.png)

---

## 📂 專案檔案結構 (Repository Structure)

| 目錄 / 檔案 | 說明 |
| :--- | :--- |
| [`IEEE_Transport_Aware_WebRTC_QoE_Paper.pdf`](IEEE_Transport_Aware_WebRTC_QoE_Paper.pdf) | 8 頁標準 IEEE 雙欄會議論文完整 PDF |
| [`IEEE_Transport_Aware_WebRTC_QoE_Paper.tex`](IEEE_Transport_Aware_WebRTC_QoE_Paper.tex) | 對應 Overleaf `IEEEtran` LaTeX 原始碼 |
| [`index.html`](index.html) | 互動式學術展示網頁（GitHub Pages 入口） |
| [`scripts/collect_transport_qoe_metrics.py`](scripts/collect_transport_qoe_metrics.py) | 校準版逐 SSRC WebRTC `getStats()` 採集程式（濾除 SSRC 1234） |
| [`scripts/train_enhanced_qoe_models.py`](scripts/train_enhanced_qoe_models.py) | 45 維零洩漏因果特徵工程、6-Fold 分組 CV、LORO 與嵌套門檻校準訓練程式 |
| [`scripts/test_saved_qoe_models.py`](scripts/test_saved_qoe_models.py) | 未知高動態影片 (`football_cif.y4m`) 盲測與灰區驗證程式 |
| [`scripts/test_zero_shot_720p.py`](scripts/test_zero_shot_720p.py) | CIF → 1280×720 HD 零樣本跨解析度實測程式 |
| [`scripts/generate_numbered_y4m.py`](scripts/generate_numbered_y4m.py) | 幀號 + 16-bit 容錯二進位條碼影片產生器（BT.601 有限色域） |
| [`scripts/compare_ml_vs_noml_psnr_visual.py`](scripts/compare_ml_vs_noml_psnr_visual.py) | 無 ML vs. 預訓練 ML 即時閉環視覺 PSNR/SSIM 對決程式 |
| [`scripts/run_multirun_closedloop_stats.py`](scripts/run_multirun_closedloop_stats.py) | 5 輪配對閉環統計檢定（Mean ± SD、Paired t-test、Cohen's d） |
| [`scripts/generate_academic_paper_figures.py`](scripts/generate_academic_paper_figures.py) | IEEE 300 DPI 學術曲線圖產生器（Fig. 1 ～ Fig. 6） |
| [`scripts/build_ieee_paper.py`](scripts/build_ieee_paper.py) | IEEE 雙欄跨欄大圖 PDF + LaTeX 自動建置器 |
| `models/*.joblib` | 預訓練完成之 `Ensemble-Pro`、`Ensemble-Next`、`HistGBDT-Pro`、`RF-Pro`、`MLP-Pro` 模型權重 |
| `assets/data/*.csv`, `*.json` | 完整實測資料集、盲測報告、720p 零樣本報告與 5 輪統計表 |
| `assets/charts/Fig*.png` | 所有 300 DPI 無冗餘內標之論文圖表 |
