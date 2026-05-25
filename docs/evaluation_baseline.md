# Evaluation Baseline — Wiwynn COCO Animal Eye Metrology

> 對應 Wiwynn 需求 docx 第 5 條「評估標準公式」+ 第 6 條「怎麼驗證」。

---

## 1. 評估環境

| 項目 | 值 |
|---|---|
| 資料集 | COCO val2017 instances annotations |
| 最終 sample | **413395.jpg（1 person + 2 cats）** |
| 推論裝置 | CPU |
| Python | 3.10 |
| Pipeline | YOLOv8x-seg + 物種特化 eye detector + SAM 2.1 tiny + 5 量測方法 |

執行：
```bash
python scripts/run_5methods_413395.py
```

---

## 2. R3 動物輪廓 Segmentation — YOLOv8x-seg

### 2.1 量化指標

對 413395：

| 指標 | 值 |
|---|---|
| n_instances detected | 3 (after class NMS dedup) |
| Cat #0 conf | 0.95 |
| Cat #1 conf | 0.93 |
| Person #0 conf | 0.40 |
| Mask area / bbox area | 0.46 (cat #0), 0.59 (cat #1) |
| 推論時間 | 1.9 秒/張 (CPU) |

### 2.2 NMS 機制

YOLO 預設 NMS 偶爾留同類重複偵測。本專案加 **class-specific NMS（IoU > 0.5 → 保留高 conf）**。

413395：raw 4 detections → dedup 後 3 (1 person + 2 cats)。

---

## 3. R4 眼睛偵測 — 物種特化結果

### 3.1 413395 三個 instance 的眼睛 keypoint

| Instance | 物種 | Detector | L_Eye (x, y) | R_Eye (x, y) |
|---|---|---|---|---|
| #0 | person | YOLOv8m-pose (COCO human) | (484.4, 104.5) | (449.8, 103.5) |
| #1 | cat | Haar face + anatomical 33%/67%×40% | (282.5, 244.0) | (304.6, 244.0) |
| #2 | cat | Haar face + anatomical | (68.4, 307.4) | (92.6, 307.4) |

3/3 instances 都成功偵測雙眼 keypoint。

### 3.2 為什麼這 3 個 detector 選擇

實證來自前期 ablation：

| Detector | 對 cat 表現（前 16 combo 實驗）| 對 person | 對 dog |
|---|---|---|---|
| ViTPose++ AP-10K base | ❌ keypoint 偏鼻吻 | 未測 | 未測 |
| Florence-2 phrase grounding | ❌ part-level eye 召回 0% | 未測 | ❌ face 也 fail |
| YOLOv8m-pose (COCO human) | ❌ 不適用 cat | ✅ SOTA | ❌ |
| Haar `frontalcatface` + anatomical | ✅ PCK@10 80% | ❌ | ❌ |

→ **物種特化 routing** 是 production 最佳策略。

---

## 4. R5 / R6 量測 — 5 套方法結果（413395）

### 4.1 R5 同 instance 雙眼距離（pixel）

| 方法 | person (a0) | cat #1 (a1) | cat #2 (a2) |
|---|---|---|---|
| M1 Keypoint Euclidean | 34.6 | 22.1 | 24.1 |
| M2 Mask Centroid | 24.8 | 30.0 | — |
| M3 Mask Bbox-Center | 7.4 | 29.1 | — |
| M4 M1 + Anatomical Sanity | 34.6 (pass) | 22.1 | 24.1 |
| **M5 Ensemble (median)** | **24.8** | **29.1** | **24.1** |

### 4.2 R6 跨 instance 右眼距離（pixel）

| 方法 | person-cat1 | person-cat2 | cat1-cat2 |
|---|---|---|---|
| M1 | (見 summary.json) |  |  |
| M2 |  |  |  |
| M3 |  |  |  |
| **M5 (median)** | **(見 summary.json)** |  |  |

### 4.3 M5 uncertainty（CV%）

| Instance | std (px) | median (px) | CV (%) | Confidence tier |
|---|---|---|---|---|
| person (a0) | 13.8 | 24.8 | **55%** | 🔴 low — 推薦人工 review |
| cat #1 (a1) | 4.3 | 29.1 | 15% | 🟡 medium |
| cat #2 (a2) | 0.0 | 24.1 | 0%* | 🟢 high*（*只 M1 有資料）|

CV tier 解讀：
- < 10%: 三方法一致，high confidence
- 10-30%: medium
- ≥ 30%: low — 方法分歧，需人工 review

### 4.4 Bland-Altman 跨方法一致性

| 比對 | bias (px) | sd | 95% LoA |
|---|---|---|---|
| M1 vs M2 | +1.0 | 12.5 | [-23.5, 25.4] |
| M1 vs M3 | +10.1 | 24.2 | [-37.3, 57.5] |
| M2 vs M3 | +9.1 | 11.7 | [-13.8, 32.1] |

**結論**：M1（keypoint）跟 M2（mask centroid）一致性高（bias ≈ 0）。M3（bbox center）系統性偏低 ~10 px，受 SAM mask 邊界影響。

---

## 5. 完整評估標準公式總表（R7 答案）

### 5.1 R3 Segmentation

```
IoU       = |pred ∩ gt| / |pred ∪ gt|
mIoU      = mean(IoU) over classes
mAP@IoU   = AP for each IoU threshold ∈ {0.50, 0.55, ..., 0.95}
Boundary IoU = IoU restricted to boundary pixels within d=2 or d=5 px
```

### 5.2 R4 Keypoint

```
OKS = Σ exp(-d_i² / 2·s²·k_i²) · δ(v_i > 0) / Σ δ(v_i > 0)

其中：
  d_i = predicted vs gt keypoint Euclidean distance
  s   = object scale (sqrt(area))
  k_i = per-keypoint sigma (eye: 0.025)
  v_i = visibility flag

PCK@τ = % keypoints with d_i ≤ τ·diagonal
```

### 5.3 R5/R6 Distance

```
MAE   = mean(|d_pred - d_gt|)
RMSE  = sqrt(mean((d_pred - d_gt)²))
MAPE  = mean(|d_pred - d_gt| / d_gt) · 100%

Bland-Altman:
  diffs = [d_pred_k - d_gt_k for k]
  bias  = mean(diffs)
  sd    = std(diffs)
  95% LoA = [bias ± 1.96·sd]

CV (M5 uncertainty):
  CV = std(M1, M2, M3) / median(M1, M2, M3)
```

### 5.4 Cross-modal validation rubric

4 軸 × 3 分（0/1/2）= 12 分滿分：
- `animal_segmentation_quality`
- `eye_position_correct` (±5px=2, >10px=1, 標到別處=0)
- `R5_intra_eye_distance_reasonable`
- `R6_inter_animal_right_eye_distance_reasonable`

通過：≥ 9/12 PASS / 6-8 MARGINAL / < 6 FAIL。

---

## 6. 5-Layer 驗證體系

| Layer | 內容 | 結果（413395） |
|---|---|---|
| **L1** 程式單元測試 | `pytest tests/` 114 cases | ✅ 114 passed |
| **L2** 整合測試 | API curl + e2e | ✅ test_api.py + test_e2e.py |
| **L3** 量化指標 | M1-M5 + Bland-Altman | ✅ `summary.json` |
| **L4** Cross-modal | Opus 4.7 sub-agent rubric | 待跑 final pipeline cmv |
| **L5** 需求逐條 | implementation-validator R1-R8 | 待跑 |

---

## 7. Final pipeline 推薦

| 任務 | Production 主路線 |
|---|---|
| R3 segmentation | YOLOv8x-seg + class NMS dedup |
| R4 eye (person) | YOLOv8m-pose |
| R4 eye (cat) | Haar frontalcatface + anatomical 33%/67%×40% |
| R4 eye (dog) | Florence-2 face + anatomical（fallback animal bbox top half）|
| Eye mask | SAM 2.1 hiera tiny point prompt |
| R5/R6 measurement | **M5 Multi-Method Ensemble** |

M5 為最佳因為：
1. Robust：median 對 outlier 不敏感
2. Uncertainty quantification：CV 量化 confidence
3. 自動告警：CV ≥ 30% 觸發 human review

---

**版本**：v3（2026-05-25 final pipeline + 5 methods + 413395 實證）
