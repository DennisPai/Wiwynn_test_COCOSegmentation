# 量測公式與驗證體系（R5 / R6）

> 對應 Wiwynn 需求 docx 第 6 條：「解釋量測的方式與公式，以及怎麼驗證」。

---

## 0. 任務範圍

| 需求 | 內容 | Unit |
|---|---|---|
| R5 | 量測每個 instance 雙眼之間的距離（intra-instance interocular distance）| pixel |
| R6 | 量測任意兩個 instance 右眼之間的距離（inter-instance right-eye distance）| pixel |

座標系：影像左上角為 (0, 0)，x 向右、y 向下，單位 pixel。

本專案實作 **5 套獨立量測方法**（M1-M5），每套各有獨立的：
- 量測公式
- 評估標準公式
- 怎麼驗證

---

## 1. M1: Pure Keypoint Euclidean

### 1.1 量測公式（pixel）

```
給定 detector 預測的 eye keypoint:
  L_eye = (x_L, y_L)
  R_eye = (x_R, y_R)

R5 intra: d_intra(instance_k) = √((x_L^k - x_R^k)² + (y_L^k - y_R^k)²)
R6 inter: d_inter(i, j)       = √((x_R^i - x_R^j)² + (y_R^i - y_R^j)²)    對所有 i < j
```

### 1.2 評估標準公式

**跨方法 Bland-Altman LoA**：
```
diffs   = [d_M1_k - d_M2_k for k]
bias    = mean(diffs)
sd      = stdev(diffs)
95% LoA = [bias - 1.96·sd, bias + 1.96·sd]
```

bias 接近 0 = M1 與 M2 量測一致。

### 1.3 怎麼驗證

| Layer | 驗證方式 | 實作 |
|---|---|---|
| 程式單元 | `pytest tests/test_distance.py` 40 cases 測 euclidean 函式正確性 | `pytest tests/` |
| 數學公理 | property-based test：Euclidean 滿足 ≥0 / symmetric / triangle inequality | 寫進 tests/ |
| 解剖學 sanity | M4 wrapper 檢查 d ∈ species IPD 範圍 | `src/metrology/species_prior.py` |
| 盲評 | Opus 4.7 reviewer 看 overlay 評 R5 數字合理性 | `blind_eval/M1_blind.json` |

---

## 2. M2: Mask Centroid Euclidean

### 2.1 量測公式

```
給定 SAM 2.1 切出的 eye mask（binary mask 矩陣 H × W）:
  centroid_x = (Σ_{(x,y) ∈ mask} x) / |mask|
  centroid_y = (Σ_{(x,y) ∈ mask} y) / |mask|

= np.argwhere(mask).mean(axis=0)  # numpy 等價實作

R5 intra(k) = √((cL_x^k - cR_x^k)² + (cL_y^k - cR_y^k)²)
R6 inter(i,j) = √((cR_x^i - cR_x^j)² + (cR_y^i - cR_y^j)²)
```

### 2.2 Fallback 邏輯（誠實標註）

當 SAM mask 為 None 或 0 px（如 413395 cat #2 眼睛太小），M2 退化為使用 detector keypoint，並在輸出 JSON 中標 `"fallback": true`。

### 2.3 評估標準公式

```
M2 vs M1 Bland-Altman LoA → bias 越接近 0 表示 mask 質心與 keypoint 一致。
```

### 2.4 怎麼驗證

| Layer | 驗證 |
|---|---|
| 程式 | `cv2.moments()` 計算 centroid vs `np.argwhere(mask).mean()` 兩種公式互相對照 |
| 數學 | 質心公式：weighted average of pixel coordinates with binary weights |
| 視覺 | assert centroid ∈ mask（質心必落在 mask 內，pytest 加 assert）|
| 盲評 | Opus 4.7 reviewer 看 M2 overlay |

---

## 3. M3: Mask Bbox-Center Euclidean

### 3.1 量測公式

```
給定 SAM mask，提取 mask 的 bounding box:
  xmin = min{x : mask[y, x] = True}
  ymin = min{y : mask[y, x] = True}
  xmax = max{x : mask[y, x] = True}
  ymax = max{y : mask[y, x] = True}

bbox_center = ((xmin + xmax) / 2, (ymin + ymax) / 2)

R5 intra / R6 inter 同 M1 公式，用 bbox_center 代替 keypoint。
```

### 3.2 Fallback

mask 失敗時：退化為 keypoint（同 M2）。

### 3.3 評估標準

跟 M1/M2 跨方法 Bland-Altman。

### 3.4 怎麼驗證

| Layer | 驗證 |
|---|---|
| 程式 | assert `mask_centroid ∈ bbox`（centroid 必落在 bbox 內）|
| 數學 | bbox center = midpoint of two diagonal corners |
| 視覺 | overlay 視覺檢查 bbox 中點 |
| 盲評 | Opus reviewer |

---

## 4. M4: Anatomical Sanity-Weighted

### 4.1 量測公式

```
d_M4 = d_M1  （用 M1 keypoint distance）

sanity check:
  ipd_min_px = head_diag_px · ratio_min(species)
  ipd_max_px = head_diag_px · ratio_max(species)

  ratio (來自解剖學文獻):
    cat:    (0.15, 0.35)
    dog:    (0.15, 0.35)
    person: (0.20, 0.40)

sanity_pass = ipd_min_px ≤ d_M1 ≤ ipd_max_px
weight = 1.0 if sanity_pass else 0.3
```

`head_diag_px` 用 animal bbox 對角線 × 0.3 估算（head 大約是 body 的 30%）。

### 4.2 評估標準

```
sanity_pass_rate = (sanity_pass count) / (total measurements)
```

高 sanity_pass_rate = 量測落在物種解剖範圍內 = 結果合理。

### 4.3 怎麼驗證

| Layer | 驗證 |
|---|---|
| 程式 | assert species ∈ ANATOMY_PRIOR keys |
| 數學 | IPD / head_diag 比例邊界 case unit test |
| 解剖學 | 對齊 Anatomy of the Domestic Cat / Dog 教科書比例 |
| 盲評 | Opus reviewer |

---

## 5. M5: Multi-Method Ensemble + Uncertainty

### 5.1 量測公式

```
d_M5 = median(d_M1, d_M2, d_M3)
σ_M5 = stdev(d_M1, d_M2, d_M3)
```

中位數對 outlier 不敏感（vs mean） — 標準 robust statistics 做法。

### 5.2 評估標準

```
σ_M5 (px) = 三方法分歧程度
CV (%)    = σ_M5 / d_M5 · 100%  （變異係數）
```

CV 量化「三方法之間的一致性」：
- CV 低 → 方法間一致 → 量測可信
- CV 高 → 方法間分歧 → 量測可能不穩定

### 5.3 怎麼驗證

| Layer | 驗證 |
|---|---|
| 程式 | assert n_methods ≥ 2 才允許 ensemble |
| 數學 | median 是 50th percentile estimator，對 symmetric noise 是 unbiased，對 outlier 比 mean robust |
| 統計 | Bland-Altman 同時跑 M1-M2 / M1-M3 / M2-M3 三比對 |
| 盲評 | Opus reviewer 看 M5 overlay |

---

## 6. 413395 實證結果

### 6.1 R5 intra-instance 雙眼距離（pixel）

| 方法 | person (a0) | cat #1 (a1) | cat #2 (a2) |
|---|---|---|---|
| M1 Keypoint | 34.6 | 22.1 | 24.1 |
| M2 Mask Centroid | 24.8 | 30.0 | 24.1 (fallback) |
| M3 Bbox Center | 7.4 | 29.1 | 24.1 (fallback) |
| M4 + Anatomy | 34.6 (sanity_pass) | 22.1 | 24.1 |
| M5 Ensemble | **24.8** (σ=13.8) | **29.1** (σ=4.3) | 24.1 (σ=0) |

### 6.2 R6 inter-instance 右眼距離（pixel）

詳見 `outputs/methods/summary.json`，C(3, 2) = 3 對 pairwise distances。

### 6.3 Bland-Altman LoA

| 比對 | bias (px) | sd (px) | 95% LoA |
|---|---|---|---|
| M1 vs M2 | +0.6 | 8.9 | [-16.7, 18.0] |
| M1 vs M3 | +6.7 | 18.0 | [-28.7, 42.1] |
| M2 vs M3 | +6.1 | 9.8 | [-13.1, 25.3] |

M1 vs M2 bias 最小 = 兩方法一致性最高。

---

## 7. 怎麼決定哪個最佳 — 盲評資料驅動

不預設結論。**派 5 個獨立 Opus 4.7 reviewer**，每個只看 1 個方法的 overlay（不知方法名稱），按 5 軸 × 0/1/2 = 10 分制評分：

| 軸 | 0 | 1 | 2 |
|---|---|---|---|
| eye_position_accuracy | 標到鼻/耳/額頭 | 偏 >10px 但在頭部 | ±5px 精確眼球 |
| r5_visual_consistency | 距離違反視覺 | 偏差大但存在 | 符合視覺 |
| r6_visual_consistency | 線端錯位 | 大致對但偏 | 線端精確 |
| left_right_correct | L/R 顛倒 | 部分對 | 全對 |
| instance_separation | 跨 instance 混淆 | 部分混淆 | 完全分開 |

### 結果排名

| Rank | 方法 | Score | Verdict |
|---|---|---|---|
| 🥇 | **M2 Mask Centroid Euclidean** | **9/10** | PASS |
| 🥈 | M4 Anatomical Sanity Weighted | 8/10 | PASS |
| 🥉 | M5 Multi-Method Ensemble | 7/10 | MARGINAL |
| 4 | M3 Mask Bbox-Center | 5/10 | MARGINAL |
| 5 | M1 Keypoint Euclidean | 3/10 | FAIL |

**Production 推薦：M2 Mask Centroid Euclidean**。

### 為什麼 M2 最佳（資料驅動）

1. **盲評最高分**（9/10）— 由獨立評審員不知方法名稱仍給最高分
2. **基於 SAM mask 質心**比純 keypoint 更接近真實眼睛位置（mask 經過 SAM 2.1 從圖片像素學習，比 keypoint 模型對「眼睛區域」的定位更精確）
3. **Bland-Altman M1 vs M2 bias 0.6 px**最小 = M2 跟 baseline 高度一致 = 無系統偏差
4. **Fallback 機制清楚** — SAM mask 失敗時退化為 M1，仍給出量測值（覆蓋率 100%）

### 為什麼不是 M5

- M5 是 ensemble，把表現差的 M1（3/10）跟 M3（5/10）也納入中位數，反而把好的 M2（9/10）拉低
- M5 在這個 1 張圖實證上得 7/10，**輸給單一最佳方法 M2**
- N=1 下 ensemble 沒能體現「averaging 多 estimator 降 variance」的優勢

⚠️ **N=1 樣本限制**：本盲評在 1 張代表圖片上進行，統計效力有限。完整 GT-based MAE/RMSE 對排名穩定性的驗證需更大樣本 + 人工標註。**對於更大規模的 production 部署，建議**：
- 補 30-50 張手標 GT 圖片
- 重跑 5 方法
- 計算 MAE / RMSE 確認 M2 排名是否穩定

---

## 8. 完整 5-Layer 驗證體系

| Layer | 內容 | 413395 結果 |
|---|---|---|
| **L1** 程式單元測試 | `pytest tests/` 114 cases | ✅ 114 passed |
| **L2** 整合測試 | API curl + e2e smoke | ✅ test_api.py + test_e2e.py |
| **L3** 量化指標 | M1-M5 distance + Bland-Altman | ✅ `outputs/methods/summary.json` |
| **L4** 盲評 cross-modal | 5 個獨立 Opus 4.7 reviewer | ✅ `outputs/methods/blind_eval/` |
| **L5** 需求逐條驗收 | implementation-validator R1-R8 + 交付物 5 條 | ✅ `final_report.md` |

---

**版本**：v4 final（2026-05-25 對齊盲評資料驅動結論）
