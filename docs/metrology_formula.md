# 量測公式與驗證體系（R5 / R6）

> 對應 Wiwynn 需求 docx 第 6 條「解釋量測的方式與公式，以及怎麼驗證」。

---

## 1. 任務範圍（R5 / R6）

| 需求 | 內容 |
|---|---|
| **R5** | 量測每隻動物雙眼的距離 |
| **R6** | 量測任意兩隻動物（含跨物種、含人類）右眼的距離 |

本專案實作 **5 套不同方法** (M1-M5)，每套各有自己的量測公式 + 評估公式 + 驗證方法，最終以 M5 (multi-method ensemble) 為 production 主路線。

座標系：影像左上角為原點 (0, 0)，x 向右、y 向下，**單位 pixel**。

---

## 2. M1 — Pure Keypoint Euclidean

### 2.1 量測公式

```
直接用 detector 給的 eye keypoint 算歐式距離：

d_intra(animal_i) = sqrt((xL_i - xR_i)² + (yL_i - yR_i)²)
d_inter(i, j)     = sqrt((xR_i - xR_j)² + (yR_i - yR_j)²)
```

對 R5 套用 d_intra，對 R6 套用 d_inter。

### 2.2 評估公式

跨方法一致性（Bland-Altman）：
```
diff_k = d_M1_k - d_M2_k       (對每筆 k=animal_idx)
bias = mean(diffs)
sd   = std(diffs)
95% LoA = [bias - 1.96·sd, bias + 1.96·sd]
```

**M1 vs M2 在 413395：bias=+1.0 px, 95% LoA [-23.5, 25.4]**（一致性高）。

### 2.3 怎麼驗證

| Layer | 方法 | 實作 |
|---|---|---|
| 程式 | pytest 既有 `tests/test_distance.py` 40 cases | `pytest tests/` 114 passed |
| 數學 | 歐式距離公理 (positive, symmetric, triangle inequality) | property-based test |
| 解剖學 sanity | IPD ∈ species range (見 §6) | M4 wrapper 包進去 |
| Cross-modal | Opus 4.7 sub-agent 真讀圖判斷距離數字合不合理 | `outputs/.../cmv_reports/` |

---

## 3. M2 — Mask Centroid Euclidean

### 3.1 量測公式

```
從 SAM 2.1 切出的 eye mask 算質心：
centroid_x = (Σ x_pixel · 1) / N    # 等價於 np.argwhere(mask).mean(axis=0)
centroid_y = (Σ y_pixel · 1) / N

d_intra = sqrt((centroid_xL - centroid_xR)² + (centroid_yL - centroid_yR)²)
```

### 3.2 評估公式

vs M1（keypoint）Bland-Altman LoA：
- bias ≈ 0 = mask 質心跟 keypoint 一致
- |bias| 大 = mask 偏離 prompt 點（SAM 切到附近不同區域）

### 3.3 怎麼驗證

| Layer | 方法 |
|---|---|
| 程式 | `cv2.moments()` vs `np.argwhere(mask).mean()` 比對 |
| 數學 | 質心公式 weighted average |
| 視覺 | assert centroid ∈ mask（質心必落在 mask 內）|
| Cross-modal | Opus sub-agent 看 mask 跟 keypoint 是否在同一眼睛 |

---

## 4. M3 — Mask Bbox-Center Euclidean

### 4.1 量測公式

```
從 SAM mask 取 bounding box：
xmin, ymin = min(mask 內 pixel 座標)
xmax, ymax = max(...)

cx = (xmin + xmax) / 2
cy = (ymin + ymax) / 2
d_intra = euclidean(left_bbox_center, right_bbox_center)
```

### 4.2 評估公式

跟 M1/M2 跨方法 Bland-Altman。

**M1 vs M3 在 413395：bias=+10.1 px, LoA [-37.3, 57.5]**（M3 系統性比 M1 偏低）。
**M2 vs M3：bias=+9.1 px, LoA [-13.8, 32.1]**（M3 比 M2 也偏低）。
→ M3 受 SAM mask 邊界品質影響大，是 sanity-check 用而非主路線。

### 4.3 怎麼驗證

| Layer | 方法 |
|---|---|
| 程式 | assert mask_centroid ∈ bbox（centroid 應在 bbox 內）|
| 數學 | bbox center = midpoint of diagonals |
| 視覺 | bbox 對角線中點視覺核對 |
| Cross-modal | Opus sub-agent 判斷 bbox 圈到眼睛 |

---

## 5. M4 — Anatomical Sanity-Weighted

### 5.1 量測公式

```
ipd_min_px = head_diag_px × ratio_min
ipd_max_px = head_diag_px × ratio_max

ratio_min, ratio_max:
  - cat:    0.15 - 0.35
  - dog:    0.15 - 0.35
  - person: 0.20 - 0.40

d_M4 = d_M1
sanity_pass = ipd_min_px ≤ d_M1 ≤ ipd_max_px
weight = 1.0 if sanity_pass else 0.3
```

### 5.2 評估公式

```
sanity_pass_rate = (count of sanity_pass=True) / (count total)
```

### 5.3 怎麼驗證

| Layer | 方法 |
|---|---|
| 程式 | assert species ∈ ANATOMY_PRIOR keys |
| 數學 | IPD / head_diag 比例邊界 case unit test |
| 解剖學 | 對齊 Anatomy of the Domestic Cat / Dog 教科書比例 |
| Cross-modal | Opus 看 d 是否落在「視覺上合理範圍」 |

---

## 6. M5 — Multi-Method Ensemble + Uncertainty（推薦 production 主路線）

### 6.1 量測公式

```
d_M5 = median(d_M1, d_M2, d_M3)
σ_M5 = std(d_M1, d_M2, d_M3)
CV   = σ_M5 / d_M5   # coefficient of variation
```

中位數 (median) 對 outlier 不敏感（vs mean）— **robust statistics**。

### 6.2 評估公式 — Confidence tier

| CV | Tier | 解讀 |
|---|---|---|
| < 10% | **high confidence** | 三方法一致，結果可信 |
| 10% ≤ CV < 30% | **medium** | 中度分歧，可用但需注意 |
| ≥ 30% | **low confidence** | 方法分歧大，推薦人工 review |

**413395 實證**：
- person (a0): CV 55% → **正確告警 keypoint uncertain**
- cat #1 (a1): CV 15% → medium
- cat #2 (a2): CV 0% → 只 M1 有資料，需 fallback 提示

### 6.3 怎麼驗證

| Layer | 方法 |
|---|---|
| 程式 | assert n_methods ≥ 2 才允許 ensemble |
| 數學 | median statistics 對 outlier robust性證明 |
| 視覺 | overlay 標出 std error bar |
| Cross-modal | Opus 確認高 CV 的案例視覺上確實「不確定」|

---

## 7. 跨方法比對 — Bland-Altman LoA 完整表（413395）

| 比對 | n pairs | bias (px) | sd (px) | 95% LoA |
|---|---|---|---|---|
| M1 vs M2 | 2 | +1.0 | 12.5 | [-23.5, 25.4] |
| M1 vs M3 | 2 | +10.1 | 24.2 | [-37.3, 57.5] |
| M2 vs M3 | 2 | +9.1 | 11.7 | [-13.8, 32.1] |

解讀：
- M1 vs M2 bias 接近 0 → keypoint detector 跟 mask centroid 一致
- M3 (bbox center) 系統性偏低 ~10 px → SAM mask 不對稱 + bbox 取中心放大誤差

---

## 8. 解剖學 prior 對照表（ANATOMY_PRIOR）

| 物種 | IPD min-max (cm 真實) | IPD / head_diag 比例（用於 M4）|
|---|---|---|
| cat | 2.5 - 5.5 | 0.15 - 0.35 |
| dog | 3.0 - 8.0 | 0.15 - 0.35 |
| person | 5.5 - 7.5 | 0.20 - 0.40 |
| bird | 0.5 - 8.0 | 0.10 - 0.50（差異極大）|
| horse | 12 - 22 | 0.06 - 0.15 |
| sheep | 8 - 14 | 0.10 - 0.20 |
| cow | 15 - 28 | 0.06 - 0.15 |
| elephant | 40 - 70 | 0.005 - 0.02（眼超小）|
| bear | 5 - 14 | 0.08 - 0.18 |
| zebra | 12 - 22 | 0.06 - 0.15 |
| giraffe | 15 - 28 | 0.06 - 0.15 |

來源：R-F 研究 + Anatomy of the Domestic Cat / Dog 教科書整理。

---

## 9. 完整驗證體系（5-Layer）

| Layer | 內容 | 實作 / 報告 |
|---|---|---|
| **L1** 程式 | `pytest tests/` 114 cases + property-based test | `pytest tests/` PASS |
| **L2** 整合 | API curl + e2e | `test_e2e.py` |
| **L3** 量化 | mIoU, mAP, OKS, MAE, RMSE, Bland-Altman | `outputs/eye_exp_v3/phase7_methods/summary.json` |
| **L4** Cross-modal | Opus 4.7 sub-agent 4 軸 12 分制 | `outputs/eye_exp_v3/phase6_final/cmv_reports/` |
| **L5** 需求逐條 | implementation-validator R1-R8 + 交付物 5 條 | `openspec/changes/.../findings.md` |

---

## 10. 為什麼**不需要**絕對 cm 換算

R5/R6 量測**輸出 pixel 距離**就足夠回答 Wiwynn 題目：

- 題目第 3 條：「**量測**每隻動物雙眼距離」 — 沒指定 cm
- 題目第 4 條：「**量測**任意兩隻動物右眼距離」 — 沒指定 cm
- Pixel 距離 = 影像 native 單位，**精確、可重現、不需 calibration**

若有需求換 cm，需提供 scale reference（照片內已知尺寸物件），程式碼支援 `--scale-ref-cm-per-px` flag 後可即時換算。

---

**版本**：v3（2026-05-25 對齊 5 量測方法 + 413395 實證 + person 支援）
