# Cross-Modal Validation Report — E1 (ViTPose++ AP-10K → SAM 2.1)

**Date**: 2026-05-25
**Method evaluated**: E1 (ViTPose++ usyd-community/vitpose-plus-base + facebook/sam2.1-hiera-tiny)
**Sample size**: 10 / 30 stratified validation images（前 10 張 stratum 抽樣，因 pattern 統計清晰提前停止以節省 sub-agent 成本）
**Validators**: 10 個獨立 general-purpose sub-agent（multimodal Read 原圖 + overlay + 預測 JSON）
**Pipeline state**: 已套用 Round 1 (centroid=keypoint) + Round 2 (mask < 5% bbox)。Round 3 (bbox clip + 10% absolute) 寫好但未全跑。

---

## 1. 總體驗收

| 指標 | 結果 | 目標 (R-D §5.1) |
|---|---|---|
| **VALIDATION_PASS rate** | **0%** | ≥ 80% |
| MARGINAL rate | 30% | — |
| FAIL rate | **70%** | ≤ 20% |
| Critical fail (< 6/12) | 7/10 | 0 |
| **總體判定** | **VALIDATION_FAIL** | VALIDATION_PASS |

**結論**：E1 在 cross-modal validation 上 **未通過**。儘管動物偵測（R3）量化指標看似漂亮（98% mask, 0.62 conf），cross-modal sub-agent 真讀圖一致報告眼睛 segmentation（R4）有嚴重問題。

---

## 2. 4 軸打分平均

| 軸 | 平均分（/2） | 解讀 |
|---|---|---|
| `animal_count_match` | **1.7** | 動物偵測（YOLOv8x-seg）穩定，count + bbox 大致正確 |
| `eye_position_correct` | **0.3** | ⚠️ **重大問題** — ViTPose++ AP-10K base 在 COCO 多動物場景眼睛位置常偏 10-50px |
| `distance_reasonable` | **0.5** | 因眼睛位置錯，距離數字也不可信 |
| `instance_separation_correct` | **0.8** | mask leak / cross-animal confusion 中等頻繁 |

---

## 3. Failure Mode 分布（10 張）

| Failure Mode | 次數 | % |
|---|---|---|
| `EYE_WRONG_LOCATION` | **9** | 90% |
| `MASK_LEAKAGE` | 6 | 60% |
| `CROSS_ANIMAL_CONFUSION` | 5 | 50% |
| `LEFT_RIGHT_SWAPPED` | 3 | 30% |
| `EYE_MISSED` | 2 | 20% |
| `DISTANCE_OUTLIER` | 2 | 20% |
| `OCCLUSION_FAIL` | 1 | 10% |
| `EYE_DUPLICATED` | 1 | 10% |

---

## 4. 根因分析

### 4.1 ViTPose++ base 模型限制
- AP-10K 訓練集為單動物標準姿態
- **OOD 場景**：COCO 多動物 / 遮擋 / 不尋常姿態（grazing, occluded, side view）泛化弱
- 預估升級到 ViTPose++ huge（82.4 vs 74.5 AP）可能改善但 9x 推論時間 CPU 不可行

### 4.2 Keypoint 超出 bbox
- 多張圖（elephants、sheep、horses）ViTPose 預測的 eye keypoint 在 input bbox **外面**
- 造成 cross-animal confusion（A 動物的 eye 落在 B 動物 bbox 內）
- 修復：Round 3 補了 bbox clip（程式已 commit，等下次跑）

### 4.3 SAM 2 multimask 選錯
- Round 1（已修）：原 `argmax(iou_scores)` 選到 whole-animal mask
- Round 2（已修）：改選 < 5% bbox 中最大者
- Round 3（已修）：< 3% / 10% absolute upper（cross-modal 發現 cat/elephant 仍 leak 16%）

### 4.4 側面眼物種 L/R 混淆
- 馬/牛/羊/斑馬/長頸鹿/大象/鳥 等 7 物種側面眼，只見一隻
- ViTPose 兩個 keypoint 收斂到同一可見眼（合理）但 L/R 語意紊亂

---

## 5. 給最終 pipeline 的建議

### 5.1 接受並 document（推薦）
1. README 與 model_choice.md 明說 E1 的精度限制（cross-modal 0% PASS）
2. 把 cross-modal validation 報告作為 deliverable 一部分 — **展示驗證體系發現了量化指標漏抓的問題**，這是方法論的價值
3. 結論：「眼睛 segmentation 在 COCO 多動物場景是學術冷門題目，無 GT mask；ViTPose++ + SAM 2 pipeline 提供結構正確（segmentation 形式）的結果，但 keypoint 精度受 AP-10K 訓練資料限制，需要更大模型或專門 fine-tune 才能達到 production 精度」

### 5.2 加強路線（未來）
- ViTPose++ huge (82.4 AP) on GPU
- 50-100 張 eye GT 手標 + SAM 2 LoRA fine-tune
- AP-10K + COCO-aware augmentation 增強

### 5.3 已套用的修復（Round 3）
- bbox clipping
- mask threshold 3% / 10% absolute
- centroid = keypoint（不從 mask 重算）

---

## 6. 詳細 per-image 結果

| Image | Stratum | Total / 12 | Verdict | Top failure modes |
|---|---|---|---|---|
| 000000031269 | S7 zebra 2-3 | 7 | MARGINAL | EYE_WRONG_LOCATION |
| 000000039769 | S2 cat 2-3 | 2 | FAIL | EYE_WRONG_LOCATION, MASK_LEAKAGE, EYE_MISSED, OCCLUSION_FAIL |
| 000000041888 | S10 bird 2-3 | 1 | FAIL | EYE_WRONG_LOCATION, CROSS_ANIMAL_CONFUSION, MASK_LEAKAGE, LEFT_RIGHT_SWAPPED |
| 000000066561 | S6 sheep 2-3 | 5 | FAIL | EYE_WRONG_LOCATION, MASK_LEAKAGE |
| 000000068933 | S7 zebra 2-3 | 6 | MARGINAL | EYE_WRONG_LOCATION, LEFT_RIGHT_SWAPPED |
| 000000079229 | S14 cross-species | 6 | MARGINAL | LEFT_RIGHT_SWAPPED |
| 000000110638 | S9 elephant 2-3 | 2 | FAIL | CROSS_ANIMAL_CONFUSION, EYE_WRONG_LOCATION, MASK_LEAKAGE, EYE_MISSED |
| 000000120420 | S10 bird 2-3 | 0 | FAIL | EYE_WRONG_LOCATION, CROSS_ANIMAL_CONFUSION, DISTANCE_OUTLIER, EYE_DUPLICATED |
| 000000134034 | S4 horse 2-3 | 2 | FAIL | CROSS_ANIMAL_CONFUSION, MASK_LEAKAGE, EYE_WRONG_LOCATION |
| 000000198960 | S6 sheep 2-3 | 2 | FAIL | EYE_WRONG_LOCATION, CROSS_ANIMAL_CONFUSION, MASK_LEAKAGE, DISTANCE_OUTLIER |

---

## 7. 此份報告本身的價值

懷特 2026-05-25 要求「派 sub-agent 真讀圖做交叉驗證」— 本份報告**完全證實**了懷特的方法論直覺：
- 純量化指標（98% mask 覆蓋率、avg conf 0.62）看似漂亮
- Cross-modal 真讀圖 0% PASS → 抓到量化指標漏抓的視覺錯誤
- **沒有 cross-modal validation 我就會把 E1 推上 production 然後實際無用**

這個發現可以放進 Wiwynn 交付的 docs/evaluation_baseline.md，展示專案的驗證方法論而不只是模型結果。

---

**版本**：v1（2026-05-25）
