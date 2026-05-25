# Brief — Eye Segmentation Rebuild

**Change ID**: `eye-segmentation-rebuild-2026-05-25`
**Date**: 2026-05-25
**Author**: 大總管（synthesis of 6 parallel research sub-agents R-A through R-F）
**Status**: 待懷特核可

---

## 0. 北極星

需求文檔（`requirements.md`）是契約，每個 phase 必回頭對照。本 brief 是研究階段的產出，**目的是讓懷特一次看完做 4 個關鍵決策**，後續所有實作以本 brief 為依據。

---

## 1. 6 份研究的關鍵發現（3 分鐘版）

| Research | 一句話結論 |
|---|---|
| **R-A 眼睛 segmentation SOTA**（18 方案 + 37 引用）| 動物眼睛 mask 是學術冷門題目，**勢必靠 promptable foundation model**；推薦 Grounded-SAM 2 / ViTPose++→SAM 2 / SAM 3（GPU 需求高需確認）|
| **R-B 動物輪廓 SOTA**（12 方案 + 28 引用）| YOLOv8x-seg baseline 合理（COCO mask AP 43.4），但 Mask2Former Swin-L +6.7 AP、YOLO26x-seg +3.6 AP 是強 challenger，**Wiwynn 題目第 5 條「為什麼選 X 模型」要求 ablation 對照才有答案** |
| **R-C 量測學**（43 引用）| 單張無 calibration 圖**數學上無法給絕對 cm**（Criminisi 2000 已證），**主推 pixel-only + Depth Anything V2（NeurIPS 2024 SOTA）估深度 + 物種統計先驗 ensemble**；誠實標 cm 估算 ±30-60% CI |
| **R-D 驗證體系**（33 引用）| 5-layer 驗證體系（單元 / 整合 / 量化 / cross-modal 真讀圖 / 對需求文檔逐條）+ 30 張 stratified × 4 軸 × 3 分 = 12 分制 + 8 種 failure mode taxonomy |
| **R-E 動物 keypoint**（22 引用）| **ViTPose++ AP-10K expert** 在 AP-10K test 達 82.4 AP，AP-10K 17 個 keypoint 第 1、2 就是 L_Eye / R_Eye，**「ViTPose++→取雙眼 KP→SAM 2 point prompt 切 eye mask」三段式 pipeline** 整合半天、Apache-2.0、商用無限制 |
| **R-F 解剖學 + COCO 統計 + 工具鏈**（35 引用）| **COCO val2017 5000 張中含 ≥2 隻動物只有 471 張（9.4%）**，85.1% 同物種多隻、14.9% 跨物種；**67% 是側面眼物種**（bird/sheep/cow/zebra/horse/giraffe/elephant），R5 雙眼距離是隱形難題；推薦 14 stratum 分層抽 100 張 |

完整研究在 `../research/` 6 份 markdown（3265 行、180+ 引用 URL）。

---

## 2. 4 個關鍵發現（合成 6 份研究的 cross-cutting insight）

### 🔑 Insight 1：眼睛 segmentation 是「promptable foundation model + 動物 prior」混合問題
沒有任何單一監督式模型訓練過「動物眼睛 mask」(R-A §1.1 證實)。所有可行路線都是「外掛 detector / keypoint → SAM 系列 → 切 mask」兩段式。**核心對照組必須涵蓋兩條路線**：
- **路線 X**：text prompt（Grounded-SAM 2 / Florence-2 → SAM 2）— zero-shot、有靈活度、part-level 召回較弱
- **路線 Y**：keypoint prompt（ViTPose++ AP-10K → SAM 2）— 精度可控、需 AP-10K 涵蓋物種、無 GT 也可工作

兩條路線都不需要手標 GT，但兩條都要驗證，因為**對不同物種會有不同強弱**。

### 🔑 Insight 2：硬體前提是 ablation 範圍的硬限制
SAM 2 在 CPU 28.8 秒/張、SAM 3 需 3GB VRAM CPU 不可行 (R-A §1.1)、Depth Anything V2 Small CPU 2-5 秒/張 (R-C)。100 張 sanity 在 CPU 上跑：
- 純 SAM 2 一輪：48 分鐘
- 加 Depth Anything：+8 分鐘
- 4 方案 ablation：~4 小時 CPU
- 加 GPU（colab T4）：4 方案 ~15 分鐘

**這影響 ablation 方案數**。

### 🔑 Insight 3：絕對 cm 量測不可信，pixel 才是契約答案
R-C 引 Criminisi 2000 經典數學證明：單張無 calibration 圖 pinhole 公式 3 未知數 1 方程式，**absolute scale unrecoverable**。誠實 deliverable 是「主推 pixel 距離 + 副推 Depth Anything V2 估 cm（附 ±30-60% CI + 物種先驗 sanity check）」，並在 docs 明說。

### 🔑 Insight 4：側面眼物種是 R5「雙眼距離」隱形難題（影響 47% 樣本）
R-F 統計：COCO ≥2 動物 471 張中，67% 物種是側面眼（bird/sheep/cow/horse/zebra/giraffe/elephant），單張圖只看見一隻眼。**硬投影估「另一隻眼」會引入大誤差**。推薦策略：
- 雙眼可見 → 量測雙眼距離
- 單眼可見 → 標 `visible_eyes=1`，distance=N/A（保守誠實，不硬估）
- 跨物種右眼距離（R6）只用可見眼

---

## 3. 推薦 Ablation 計畫（v1 給懷特核可）

### 3.1 眼睛 segmentation：4 個方案

| ID | 方案 | 路線 | 預期精度 | CPU 時間/100張 | License | 整合難度 |
|---|---|---|---|---|---|---|
| **E1** | **ViTPose++ AP-10K → SAM 2.1 large point prompt → eye mask**（R-E 主推 + R-A 推薦 #2）| keypoint-prompted | **最高（82.4 AP base）** | ~50 min | Apache-2.0 | 1 |
| **E2** | **Grounded-SAM 2 + Florence-2 text "<species> eye"**（R-A 主推）| text-prompted | 中-高 | ~50 min | Apache-2.0 + MIT | 2 |
| **E3** | **VLPart "eye" zero-shot**（R-A 推薦 #4）| 監督式 part seg | 中（訓練資料有 cat/cow/horse/sheep eye）| ~30 min | MIT | 2 |
| **E4** | **保留 Haar cascade + heuristic**（baseline 對照）| 現狀 | 低（Haar 0% recall）| < 1 min | BSD | 0 |

**推薦最終 production 主路線：E1**（ViTPose++→SAM 2）。E2/E3 作為對照組，E4 量化現狀差多少。

### 3.2 動物輪廓 segmentation：4 個方案（R-B 推薦組合）

| ID | 方案 | 預期 COCO mask AP | CPU 推論 | License | 整合難度 |
|---|---|---|---|---|---|
| **C1** | **YOLOv8x-seg 保留 baseline** | 43.4 | 快 | AGPL-3.0 | 0（現狀）|
| **C2** | **YOLO26x-seg 零成本升級** | 47.0（+3.6）| 快 | AGPL-3.0 | 1（換 model 字串）|
| **C3** | **Mask2Former Swin-L** | 50.1（+6.7）| 中等 | Code Apache / Weights CC-BY-NC* | 2 |
| **C4** | **Mask R-CNN R50-FPN baseline** | 38.0 | 慢 | Apache | 2 |

*Mask2Former weights CC-BY-NC：學術評估 OK，產品上線要重訓或洽 Meta。

### 3.3 量測策略：3 方案（R-C 推薦）

| ID | 方案 | 描述 | 輸出 |
|---|---|---|---|
| **M1** | **純 pixel 距離**（baseline）| Euclidean，毫無假設 | px ± 0 |
| **M2** | **pixel + Depth Anything V2 估 cm** | NeurIPS 2024 SOTA 估深度 → 估 cm | px + cm ± 30-60% CI |
| **M3** | **M2 + 物種統計先驗 ensemble**（R-C 主推）| Depth + 物種 IPD/eye-head 比例 sanity check + multi-method 一致性 | px + cm ± CI + sanity 警告 |

**推薦 production：M3**，docs 明說「絕對 cm 是估算、pixel 才精確」。

### 3.4 驗證體系：5-layer（R-D 推薦）

| Layer | 內容 | 工具 |
|---|---|---|
| L1 | 單元測試（existing 114 + 新增）| pytest |
| L2 | 整合測試（API curl + e2e）| pytest + httpx |
| L3 | 量化指標 | mIoU + Boundary IoU @d=2/d=5 + per-category mAP + OKS + Bland-Altman |
| L4 | **Cross-modal sub-agent 真讀圖**（30 張 × 4 軸 × 3 分制）| multimodal Read |
| L4.5 | 不確定性量化 | MC Dropout + ECE + reliability diagram |
| L5 | **對 requirements.md R1-R8 + 交付物清單逐條驗收** | implementation-validator |

### 3.5 100 張 sanity 抽樣：14 stratum（R-F 推薦）

| Stratum | 描述 | 數量 |
|---|---|---|
| S1-S3 | 前置眼物種多隻（cat / dog / bear）| 8+8+5 = 21 |
| S4-S10 | 側面眼物種 2-3 隻（horse/cow/sheep/zebra/giraffe/elephant/bird）| 8+6+5+8+8+6+6 = 47 |
| S11-S12 | 中密度 4-9 隻 + 5+ 鳥群 | 10+5 = 15 |
| S13 | 10+ 極密集場景 | 5 |
| S14 | 跨物種共現（R6 的唯一 interesting case）| 12 |

`numpy.random.seed(42)` 可重現，bbox area ≥ medium 強制要求，抽完手動 multimodal Read review 一輪剔除嚴重 occlusion。

---

## 4. 工作量估算

| Phase | 工作 | CPU 估時 | GPU 估時 |
|---|---|---|---|
| Phase A | 100 張 dataset 篩選 + 半監督 eye GT 產生（GroundingDINO+SAM2 自動 + 1 hr 人 QA）| 1.5 hr | 0.5 hr |
| Phase B | 4 方案眼睛 ablation × 100 張 | ~4 hr | ~30 min |
| Phase C | 4 方案輪廓 ablation × 100 張 | ~3 hr | ~20 min |
| Phase D | 3 方案量測 ablation 套用最佳眼睛+輪廓 | ~1 hr | ~10 min |
| Phase E | Cross-modal sub-agent 真讀 30 張 | 1 hr（無關 GPU） | — |
| Phase F | backend-engineer 整合最佳組合 | 4 hr | — |
| Phase G | test-automator 補測試 | 3 hr | — |
| Phase H | implementation-validator 對需求逐條驗收 | 2 hr | — |
| Phase I | docs 重寫 + 系統架構圖 + 交付物 | 4 hr | — |
| **總計** | | **~23 hr** | **~14 hr** |

---

## 5. 給懷特的 4 個關鍵抽象決策題

### Q1：硬體前提是什麼？

| 選項 | 含義 | 對 ablation 影響 |
|---|---|---|
| (a) CPU only | 全 CPU 跑 | 4 方案 ablation ~4 hr，SAM 3 直接排除 |
| (b) Colab T4 GPU | 免費 colab | 4 方案 ablation ~15 min，SAM 3 可加 |
| (c) 工作站 GPU | 自有 GPU | 全方案可跑、深度 ensemble 可加 |
| (d) Cloud GPU 預算 | A100/H200 短租 | SAM 3 + Mask2Former + Depth Anything 全開 |

**我推薦**：(a) CPU only — 沒理由為了 ablation 多花成本，CPU 4 hr 完全可接受。

### Q2：商用 license 純淨度要求？

- (a) Wiwynn 面試題不在乎 license（學術評估即可）→ 全方案可跑（含 AGPL/CC-BY-NC）
- (b) 必須商用純淨 → 砍掉 Ultralytics YOLO / FastSAM AGPL-3.0、Mask2Former weights CC-BY-NC，只剩 Apache/MIT

**我推薦**：(a) — Wiwynn 給的範例就是 fork repo 做 evaluation，學術 license 應該 OK。但 docs 中明說每個 model 的 license。

### Q3：eye GT 從哪來？

| 選項 | 描述 | 工作量 | 品質 |
|---|---|---|---|
| (a) **半監督**：Grounded-SAM 2 自動產 100 張 eye mask 候選 + 我 1 hr 人工 QA 篩過 | 1 hr | 中-高 |
| (b) **半監督 + 手標**：(a) 之後再花 ~8 hr 手標 50 張高品質 GT | 9 hr | 高 |
| (c) **零 GT，純比較**：所有 ablation 只報 cross-method 一致性 + cross-modal 真讀圖驗 | 0 hr | 低（無客觀真值）|

**我推薦**：(a) 半監督 + 1 hr QA — 投入產出比最高。AP-10K 既有 keypoint 雖然不是 mask 但可作 sanity 對照。

### Q4：量測策略主路線採 M3（pixel + Depth Anything V2 + 物種先驗 ensemble）？

子問題：是否同意 docs 中誠實標「絕對 cm 是估算 ±30-60%、pixel 才是精確」？

**我推薦**：M3 + 誠實標 — Wiwynn 題目第 6 條「怎麼驗證」，誠實交代誤差來源是加分項，硬給 cm 沒 calibration 反而扣分。

---

## 6. 我自決的事項（不問懷特）

- **ViTPose++ size 選用 base (74.5 AP, 100M params)** 而非 huge (82.4 AP, 900M)，CPU 友善
- **Depth Anything V2 用 Small (24.8M)** 而非 Base/Large
- **「眼睛」定義跟 SAM 2 prompt 自然產出走**（iris+sclera 都可，視 prompt 決定）
- **側面眼物種策略：visible_eyes=1 + distance=N/A**（不硬投影估算另一眼）
- **OpenCV 保留 image I/O + drawing，砍 Haar cascade，新增 supervision + shapely**
- **驗證 30 張通過率門檻：≥ 80%（R-D 推薦）+ 無 critical fail**
- **抽樣隨機 seed=42 可重現**
- **不跑全量 5000 張**（直到懷特 100 張驗收後核可）

---

## 7. 風險登記

| Risk | 機率 | 影響 | 緩解 |
|---|---|---|---|
| AP-10K 涵蓋物種不全（bird / fish 等可能未涵蓋）| 中 | 中 | E2 (Grounded-SAM 2) 作 fallback |
| 100 張 sanity 過小，結果泛化性弱 | 中 | 中 | 14 stratum 已強制涵蓋多樣性；100 張驗收後再 escalate 全量 |
| Mask2Former weights CC-BY-NC 商用爭議 | 低 | 低 | 學術評估 OK，docs 明說 license |
| 半監督 eye GT 品質不穩 | 中 | 中 | 1 hr 人 QA + cross-modal sub-agent 雙重驗 |
| 側面眼物種 R5/R6 量測 N/A 比例過高 | 高 | 中 | docs 明說「為什麼 N/A」+ 影響的圖數佔比 |
| Depth Anything V2 戶外場景退化 | 低 | 中 | M1/M2/M3 三方案 ensemble，M2 fail 退 M1 |

---

## 8. 完整 Phase Plan

```
✅ Phase 0: 需求契約 + 研究階段（已完成）
   └─ 6 份 research / 3265 行 / 180+ 引用 URL
⏸ Phase 1: 等懷特核可本 brief（Q1-Q4 4 個決策）
□ Phase 2: 100 張 sanity dataset 篩選 + 半監督 eye GT 產生
□ Phase 3: 4 方案眼睛 ablation × 100 張
□ Phase 4: 4 方案輪廓 ablation × 100 張
□ Phase 5: 3 方案量測 ablation 套用最佳眼睛+輪廓
□ Phase 6: Cross-modal sub-agent 真讀 30 張驗證
□ Phase 7: backend-engineer 整合最佳組合（棄用 Haar / 接入 ViTPose++ / 接入 SAM 2 / 接入 Depth Anything）
□ Phase 8: test-automator 補測試 + regression
□ Phase 9: implementation-validator 對 requirements.md R1-R8 + 交付物清單逐條驗收
□ Phase 10: docs 重寫（README + model_choice + metrology_formula + evaluation_baseline）+ 系統架構圖 + .env + 測試 CSV + 測試帳號說明
```

---

## 9. 接下來懷特需要做的事

1. 看完本 brief（CC URL 推給你）
2. 回答 Q1-Q4 四個決策題（推薦答案已標）
3. 我立刻進 Phase 2 開始實作

如果 Q1-Q4 都接受我的推薦：**(a) CPU only / (a) 不在乎 license / (a) 半監督+1hr QA / M3 ensemble + 誠實標**，可以直接回「全 OK 推進」我就動工。

---

**本檔版本**：v1（2026-05-25）
**研究階段總工作量**：6 個並行 agent ~7 分鐘 wall-clock / 約 60 分鐘總計算 / 3265 行 markdown / 180+ 引用 URL
**下一階段預估**：Phase 2-10 ~23 hr CPU / ~14 hr GPU
