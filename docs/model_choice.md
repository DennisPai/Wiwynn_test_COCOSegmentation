# 模型選擇與評估標準

> 對應 Wiwynn 需求 docx 第 5 條：「解釋使用甚麼 AI 模型，為什麼，評估標準公式是甚麼」。

---

## 1. 為什麼用 YOLOv8x-seg 做動物 + 人類輪廓 segmentation

### 1.1 選用理由

| 評估角度 | YOLOv8x-seg | 替代候選 |
|---|---|---|
| **COCO pretrained 含本任務全部類別** | ✅ 80 類含 cat (15) / dog (16) / person (0) + 8 種動物 | Mask R-CNN R50 同樣含但精度較低 |
| **CPU 推論時間（單張）** | ~1.9 秒 | Mask2Former Swin-L ~4.1 秒（2x 慢）|
| **COCO mask AP**（官方）| 43.4 | Mask2Former 50.1（+6.7 但 weights CC-BY-NC 商用受限）|
| **API 整合難度** | 1（pip install ultralytics）| 3（需 mmdetection / detectron2）|
| **License** | AGPL-3.0（學術 OK，商用注意 copyleft）| Mask2Former weights CC-BY-NC |

**選用 YOLOv8x-seg 的核心理由**：在「速度 / 整合複雜度 / 模型大小 / COCO 預訓練完整度」四個維度上是最平衡的選項。對於本任務（單張代表圖片 + 中等動物數量），43.4 mAP 已足夠。

### 1.2 評估標準公式（R3 動物輪廓 segmentation）

```
IoU(c) = |pred_c ∩ gt_c| / |pred_c ∪ gt_c|
mIoU   = (1/C) · Σ IoU(c)    對所有 class c

mAP@IoU = AP(IoU=t) 對 t ∈ {0.50, 0.55, ..., 0.95}
mAP     = (1/10) · Σ mAP@IoU    （COCO 標準 10 個 thresholds 平均）

Boundary IoU @ d 像素：
  pred_b = pred ∩ {x : dist(x, boundary(pred)) ≤ d}
  gt_b   = gt ∩ {x : dist(x, boundary(gt)) ≤ d}
  Boundary IoU(d) = |pred_b ∩ gt_b| / |pred_b ∪ gt_b|
```

Boundary IoU 對小物件（眼睛）邊界誤差敏感，比 mIoU 更嚴格。

### 1.3 後處理：Class-Specific NMS Dedup

YOLOv8 預設 NMS 偶爾留下同類別重複偵測（413395 出現 2 個 person bbox conf=0.40 都通過內建 NMS）。本專案加 **class-specific NMS（IoU > 0.5 → 保留高 conf）** 修正：

```python
for each class c:
    sort detections by conf desc
    for i in 0..N-1:
        for j in i+1..N-1:
            if bbox_iou(d_i, d_j) > 0.5: drop d_j
```

413395 結果：4 raw detections → 3 deduped（1 person + 2 cats）。

---

## 2. 為什麼眼睛偵測採「物種特化 routing」

### 2.1 ablation 過程

從前置 ablation（多套 detector × multiple SAM 變體 × 多 prompt variants）發現**沒有任何單一模型同時對人類 + 動物兩種眼睛都最佳**：

| Detector | Person | Cat | Dog |
|---|---|---|---|
| **YOLOv8m-pose**（COCO human）| ✅ SOTA | ❌ 不適用 | ❌ |
| ViTPose++ AP-10K base | ❌ 不訓練人類 | ⚠️ 偏鼻吻 10-50px | ⚠️ 同 |
| Florence-2 phrase grounding "eye" | ❌ part-level 召回 0% | ❌ | ❌ |
| Haar `frontalcatface` | ❌ 對人類無效 | ✅ 80-90% 正面貓臉 | ❌ 無 dog cascade |

→ **物種特化 routing** 為最終方案。

### 2.2 各物種選用 detector + 公式

#### Person → YOLOv8m-pose (COCO human pose)

```
YOLOv8m-pose 輸出 17 個 COCO human keypoints:
  kp[0]  = nose
  kp[1]  = L_Eye    ← 取此點
  kp[2]  = R_Eye    ← 取此點
  kp[3]  = L_Ear
  kp[4]  = R_Ear
  ...

confidence threshold = 0.20（過濾低 confidence keypoint）

評估標準：
  OKS = Σ exp(-d_i² / 2·s²·κ_i²) · δ(v_i > 0) / Σ δ(v_i > 0)
    d_i = predicted vs GT keypoint Euclidean distance
    s   = √(bbox_area)  （object scale）
    κ_i = 眼睛 sigma = 0.025（COCO 標準）
    v_i = visibility flag
```

#### Cat → Haar frontalcatface + 解剖學 anatomical prior

```
step 1: face_bbox = cv2.CascadeClassifier(frontalcatface).detectMultiScale(animal_crop)
step 2: 取最大 face_bbox
step 3: 計算雙眼位置（解剖學 prior）
  fw = face_bbox.width
  fh = face_bbox.height
  L_eye = (face_bbox.x + 0.33·fw, face_bbox.y + 0.40·fh)
  R_eye = (face_bbox.x + 0.67·fw, face_bbox.y + 0.40·fh)
```

解剖學比例（33%/67% × 40%）來自貓臉解剖學文獻（face 上半 40% 高度、左右 1/3 與 2/3 位置）。

#### Dog → Florence-2 phrase grounding + anatomical（fallback）

```
step 1: face_bbox = Florence-2(image, prompt="<CAPTION_TO_PHRASE_GROUNDING>dog face")
step 2: if face_bbox is None:
          face_bbox = (animal_bbox.x, animal_bbox.y,
                       animal_bbox.x2, animal_bbox.y + 0.5·animal_bbox.h)
step 3: 同 cat 公式
```

實證：Florence-2 對狗臉偵測仍不穩定（fallback 觸發率高）。已知限制。

### 2.3 SAM 2.1 hiera tiny — eye mask 切割

```
input: image, point_prompt = eye_keypoint (x, y)
output: 3 個候選 masks + iou_scores

mask 選擇邏輯：
  從 3 個候選中過濾：
    eye_size_upper = animal_bbox_area · 0.05    # 眼睛上限
    abs_upper      = animal_bbox_area · 0.15    # 絕對上限

  if 任一 candidate 落在 (0, eye_size_upper]：取最大者
  elif 任一 candidate 落在 (eye_size_upper, abs_upper]：取最小者
  else: 視為 mask 失敗 → 回 None
```

**評估**：mask 必須通過下列 sanity check（程式 assert）：
- `mask.shape == (H, W)`
- `mask.dtype == bool`
- `0 < mask.sum() ≤ animal_bbox_area · 0.15`

---

## 3. R5 / R6 量測 — 5 套方法

### 3.1 為什麼做 5 套

題目第 6 條要求「解釋量測方式與公式」+「怎麼驗證」。單一方法無法回答「驗證」— 因為驗證需要對照。

5 套方法各從不同的「眼睛代表點」算距離：
- M1 用 detector keypoint
- M2 用 SAM mask 質心
- M3 用 SAM mask bbox 中心
- M4 用 M1 + 解剖學 sanity 過濾
- M5 用 M1/M2/M3 的中位數

這提供：
1. **跨方法 Bland-Altman LoA** — 量化「不同方法給出的距離有多一致」
2. **盲評對照** — 由獨立評審員（Opus 4.7 sub-agent）對每方法輸出評分，**資料驅動**選最佳
3. 沒有 GT 時 cross-method agreement 是最強驗證信號

### 3.2 各方法公式 — 詳見 [docs/metrology_formula.md](metrology_formula.md)

| 方法 | 量測公式 | 評估公式 | 驗證方式 |
|---|---|---|---|
| M1 Keypoint Euclidean | `sqrt((xL-xR)²+(yL-yR)²)` | Bland-Altman vs M2/M3 | 程式 unit test 40 cases + Euclidean 公理 |
| M2 Mask Centroid | `mean(x_pixels)、mean(y_pixels)` + Euclidean | 同上 | `cv2.moments()` 對照 + centroid ∈ mask |
| M3 Mask Bbox-Center | `((xmin+xmax)/2, (ymin+ymax)/2)` + Euclidean | 同上 | bbox 對角線中點公式 |
| M4 Anatomical Weighted | M1 + IPD 範圍 sanity check | sanity_pass_rate | ANATOMY_PRIOR 對照表 |
| M5 Ensemble | `median(M1, M2, M3) + std` | std 量化分歧 | robust statistics 證明 |

---

## 4. 評估標準總表

| 任務 | 評估標準公式 |
|---|---|
| R3 segmentation | mIoU + COCO mAP@[.5:.95] + Boundary IoU @d=2/d=5 |
| R4 keypoint | OKS + PCK@τ |
| R5/R6 distance | MAE / RMSE / MAPE + Bland-Altman LoA |
| 跨方法一致性 | Bland-Altman bias + 95% LoA |
| 盲評綜合 | 5 軸 × 0/1/2 = 10 分制（Opus 4.7 reviewer） |

---

**版本**：v4 final（2026-05-25 對齊資料驅動盲評結論）
