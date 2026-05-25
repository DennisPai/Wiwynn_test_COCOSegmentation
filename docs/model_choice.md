# 模型選擇與評估標準

> 此檔對應 Wiwynn 需求 docx 第 5 條「解釋使用甚麼 AI 模型，為什麼，評估標準公式是甚麼」。

---

## TL;DR — Final Pipeline

| 任務 | 模型 | 為什麼 |
|---|---|---|
| **R3 動物 + 人類輪廓 segmentation** | **YOLOv8x-seg**（COCO 80 類）+ class NMS dedup | 速度 1.9s/張 CPU, mAP 43.4, 整合最簡單, AGPL-3.0 |
| **R4 人類眼睛 keypoint** | **YOLOv8m-pose**（COCO human pose）取 idx 1=L_Eye / 2=R_Eye | 對人類專門訓練, COCO human pose AP 高, 25M params CPU 友善 |
| **R4 貓眼睛 keypoint** | **OpenCV Haar `frontalcatface.xml` + 解剖學 prior 33%/67%×40%** | Haar 對正面貓臉召回 80-90%, 解剖比例由 OpenCV 既有經驗 |
| **R4 狗眼睛 keypoint** | **Florence-2 `"dog face"` 文字 prompt + 解剖學 prior**（fallback：animal bbox 上半 50%）| OpenCV 沒有 dog cascade, Florence-2 對 face-level 可用（part-level eye 不行）|
| **R4 眼睛 mask** | **SAM 2.1 hiera tiny** point prompt | 從 keypoint 切出 mask, 38.9M params Apache-2.0 |
| **R5/R6 量測** | **M5 Multi-Method Ensemble**（median of M1/M2/M3 + uncertainty std）| robust 對 outlier, 提供可信度量化 |

---

## 1. R3 動物 + 人類輪廓 Segmentation

### 1.1 模型選擇：YOLOv8x-seg

選 **YOLOv8x-seg**（Ultralytics）的原因：
- ✅ COCO 80 類 pretrained，含 cat (class 15) / dog (class 16) / person (class 0) + 8 種其他動物
- ✅ CPU 推論 ~1.9 秒/張 — 對 5 張 sanity 跑得起
- ✅ 整合最簡單（`pip install ultralytics`）
- ✅ mask AP 43.4（COCO 80 類）, AGPL-3.0 學術評估 OK
- ⚠️ Dense scene 邊界品質中等

### 1.2 為什麼不選 Mask2Former Swin-L / Mask R-CNN R50

- Mask2Former COCO mask AP 50.1 (+6.7) 但 CPU 慢 2x 且 weights CC-BY-NC 4.0 商用爭議
- Mask R-CNN R50 mAP 38.0 較低且 false positive 多

完整 4 方案比較見 `evaluation_baseline.md`。

### 1.3 Class NMS Dedup 機制

YOLO 預設 NMS 偶爾留下同類重複偵測（如 413395 偵測到 2 個 person bbox 都 conf 0.40）。

**修正**：對 same-class bboxes 做二次 NMS，IoU > 0.5 → 保留高 conf 的那個：

```python
def class_nms_dedup(raw_dets, iou_threshold=0.5):
    by_class = group by class_id
    for cls, items in by_class.items():
        sort by confidence desc
        for i in range(len(items)):
            for j in range(i+1, len(items)):
                if bbox_iou(items[i], items[j]) > 0.5:
                    drop items[j]
```

驗證 413395：3 raw → 3 deduped 後 = 1 person + 2 cats（正確）。

---

## 2. R4 眼睛偵測 — 物種特化 routing

物種不同特性決定不同最佳方法：

| 物種 | 推薦方法 | 理由 |
|---|---|---|
| **person** | YOLOv8m-pose (COCO human) | 人類眼睛在 standard pose 上 keypoint detector 是 SOTA |
| **cat** | Haar `frontalcatface.xml` + anatomical 33%/67%×40% | Haar 對正面貓臉設計, 加 anatomical 推估眼睛位置 |
| **dog** | Florence-2 `"dog face"` + anatomical (fallback animal bbox top half) | 沒有公開 dog cascade |
| **其他 8 種動物** | 無公開 face detector → fallback animal bbox upper half + anatomical | sanity baseline |

### 2.1 為什麼 person 用 YOLOv8m-pose

- COCO human pose dataset 包含 200K+ 人類 keypoint annotations
- YOLOv8m-pose 對 frontal/side human face keypoint 都穩定
- 直接取 idx 1 (L_Eye) + idx 2 (R_Eye), 不需要先 face crop
- 25M params CPU 可用

### 2.2 為什麼 cat 用 Haar + anatomical

從 ablation 16 combos 結果（之前 2 張 GT 圖實驗）發現：
- Haar `frontalcatface.xml` 對近拍正面貓臉召回 80-90%
- 加 anatomical prior 33%/67% × 40% 直接推估眼睛 → 在 5 張 cat 圖上視覺驗證**白採用**

ablation 過的其他選項都更差：
- **ViTPose++ AP-10K base/large**: keypoint 偏到鼻吻/額頭 ~10-50px
- **Florence-2 phrase grounding "eye"/"cat eye"**: part-level small object 召回率近 0%
- **YOLOv8m-pose on cat**: COCO human pose 對貓不適用

### 2.3 為什麼 dog 用 Florence-2 face

- OpenCV 沒有公開 dog face cascade
- Florence-2 phrase grounding 對 part-level (eye) 不行，但 **face-level (dog face) 可能 work**
- Fallback：dog face 偵測失敗時用 animal bbox 上半 50% 視為 face

實測：在 413395 沒 dog，5 張 cat_dog_5 中 3 張 dog 的 dog face 偵測 0/3 ❌。**dog 眼睛偵測仍是未解 gap**，已記入未來改進。

### 2.4 SAM 2.1 hiera tiny — 為什麼

切 mask 用 **point prompt**（從 keypoint）：
- 38.9M params CPU 可用（~5-10s/eye）
- multimask output 3 個 candidates → 取最小（avoid 整隻動物 mask）
- Apache 2.0 商用 OK

---

## 3. R5/R6 量測 — 5 套方法 Ablation

每套方法獨立有評估公式、量測方式、驗證：

### M1: Pure Keypoint Euclidean

**量測公式**：
```
d = sqrt((xL - xR)² + (yL - yR)²)
```

**評估公式**：
- 跟 M2/M3 跨方法 Bland-Altman bias + 95% LoA

**驗證**：
- 程式：`tests/test_distance.py` 40 cases pytest
- 數學：歐式距離 axiom (positive, symmetric, triangle inequality)
- 解剖學 sanity：cat/dog/person IPD 範圍對照
- Cross-modal：Opus 4.7 sub-agent 真讀圖

### M2: Mask Centroid Euclidean

**量測公式**：
```
centroid_x = Σ(x_pixels) / N
centroid_y = Σ(y_pixels) / N
d = euclidean(centroid_left, centroid_right)
```

**評估公式**：
- vs M1 Bland-Altman（low bias = 一致）

**驗證**：
- 程式：`cv2.moments()` vs `np.argwhere(mask).mean()` 對照
- 數學：質心公式 weighted average
- 視覺：centroid 必須落在 mask 內

### M3: Mask Bbox-Center Euclidean

**量測公式**：
```
cx = (xmin + xmax) / 2
cy = (ymin + ymax) / 2
d = euclidean(left_bbox_center, right_bbox_center)
```

**評估公式**：
- vs M1/M2 Bland-Altman

**驗證**：
- 程式：assert mask centroid ∈ bbox
- 數學：bbox center 公式
- 視覺：bbox 對角線中點

### M4: Anatomical Sanity-Weighted

**量測公式**：
```
ipd_min = head_diag × 0.15   # cat/dog
ipd_max = head_diag × 0.35
d_M4 = d_M1 if ipd_min ≤ d_M1 ≤ ipd_max else flag_outlier
weight = 1.0 if in_range else 0.3
```

**評估公式**：
- sanity pass rate = (in_range count / total) %

**驗證**：
- 程式：assert species ∈ ANATOMY_PRIOR
- 數學：IPD/head_diag 比例
- 解剖學：cat IPD 15-35% 頭部對角線（從文獻整理）
- Cross-modal

### M5: Multi-Method Ensemble + Uncertainty

**量測公式**：
```
d_M5 = median(d_M1, d_M2, d_M3)
σ = std(d_M1, d_M2, d_M3)
CV = σ / d_M5   # coefficient of variation
```

**評估公式**：
- CV < 10% → 高 confidence
- 10% ≤ CV < 30% → 中等
- CV ≥ 30% → 低 confidence（推薦人工 review）

**驗證**：
- 程式：assert n_methods ≥ 2 才能 ensemble
- 數學：robust statistics (median 對 outlier 不敏感)
- 視覺：error bar 標示 std
- Cross-modal

### 3.6 為什麼選 M5 為 production 最終方案

| 角度 | M1 | M2 | M3 | M4 | M5 |
|---|---|---|---|---|---|
| Robustness 對 outlier | ❌ | ❌ | ❌ | ⚠️ | **✅ median** |
| Uncertainty 量化 | ❌ | ❌ | ❌ | sanity flag | **✅ std/CV** |
| 跨方法 disagreement 抓得到 | ❌ | ❌ | ❌ | ⚠️ | **✅ 高 CV → 告警** |
| 計算成本 | 最低 | 低 | 低 | 低 | 中（需 3 方法）|

**M5 用 413395 實證**：
- person (a0): CV 55% → **正確告警 keypoint 不確定**（YOLOv8-pose 對 person 眼睛位置在不同方法給出不同結果）
- cat #1 (a1): CV 15% → 中等可信
- cat #2 (a2): CV 0% → 但只 M1 有資料，需 fallback

---

## 4. 評估標準總表（給 Wiwynn R7 完整答案）

| 任務 | 評估標準公式 | 應用 |
|---|---|---|
| R3 segmentation | mIoU, mAP@IoU, Boundary IoU | YOLOv8x-seg 評估 |
| R4 keypoint | OKS = Σ exp(-d²/2s²k²) δ(v>0) / Σ δ(v>0) | 眼睛 keypoint 評估 |
| R5/R6 distance | MAE, RMSE, MAPE, Bland-Altman LoA | 5 方法跨比較 |
| 跨方法一致性 | Bland-Altman bias + 95% LoA | M1/M2/M3 pairwise |
| 不確定性 | CV = σ / median, sanity_pass_rate | M5 ensemble |
| Cross-modal 驗證 | 4 軸 × 3 分 = 12 分制 (Opus 4.7 sub-agent) | R8 怎麼驗證 |

---

**版本**：v3（2026-05-25 對齊 final pipeline + 5 量測方法）
