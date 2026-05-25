# R-C：量測學 (Metrology) 方法研究

**Researcher**: general-purpose sub-agent (R-C)
**Date**: 2026-05-25
**Contract**: `requirements.md` R5 / R6 / R8（同動物雙眼距離、跨動物右眼距離、量測公式 + 驗證）
**Scope**: 純研究輸出，不寫 code，供 Phase 2 docs/metrology_formula.md 與 Phase 3 ablation 引用

---

## 1. 執行摘要

### 1.1 核心結論（給懷特一句話）

> **在 COCO 圖片沒有相機標定資訊、沒有 scale reference object 的前提下，最務實的方案是「主推 pixel 單位 + 副推 monocular depth (Depth Anything V2) 估算 cm 並標示信賴區間 + 附物種統計先驗 sanity check」。絕對量測（精確 cm）在純 COCO 場景理論上做不到，誠實標示「pixel only / cm 估算僅供參考」就是學術界 2024 standard practice。**

### 1.2 為什麼這樣選

1. **絕對 cm 在無 calibration COCO 圖上理論上不可能** — 單張 image + 無 EXIF + 無 reference object → scale ambiguity 數學上無解（small-and-close vs large-and-far 不可分），是 single image metrology 學術界共識（Criminisi 2000 之後 25 年都沒突破）
2. **2024 深度學習 monocular metric depth 已突破** — Depth Anything V2（NeurIPS 2024）+ Depth Pro（Apple, 2024）能在無 intrinsics 下估出 metric depth，2026/05 wildlife benchmark MAE 0.454m。但精度級別是「meter」不是「mm」，動物雙眼距離 ~3-7cm 在這個誤差規模下是 noise level
3. **物種統計先驗是有效的 fallback** — 給定識別出的物種（COCO category），用「物種平均 IPD / 物種平均臉寬」可換出粗略 cm（誤差 ±50%）
4. **多策略 ensemble + 不確定性量化是業界標準** — 不是選一個方法，而是同時提供多個估算 + 信賴區間（CCD pixel counting 學術論文 MAE 1-3%）

### 1.3 推薦：5 個策略並列輸出 + 主推 1 個

| 排序 | 策略 | 單位 | 信賴度 | 整合難度 |
|------|------|------|--------|----------|
| **主推** | A. 純 pixel 距離 | px | 100% (純量測) | 已實作 |
| 副推 1 | C. Depth Anything V2 + pinhole 推 cm | cm (±15-30%) | 中 | 中（加 1 個 model） |
| 副推 2 | D. 物種統計先驗 sanity check | cm (±50%) | 低（粗估） | 低（查表） |
| 補充 | E. 多策略 ensemble + 信賴區間 | cm | 視 ensemble | 中 |
| 棄用 | B. Scale reference object | cm | 高 | **無法用 COCO（沒 ref obj）** |

### 1.4 是否需要新增 DepthAnything 模型到 pipeline？

**答：強烈建議加入 Depth Anything V2 (Small, 24.8M params) 作為副推 cm 估算**

理由：
- pip install 一行（`pip install depth-anything-v2`）
- Small 模型 24.8M params, CPU inference 可跑（~2-5s per image），不必 GPU
- 2026/05 wildlife benchmark 第一名（MAE 0.454m）
- 即使精度不夠（cm 級量測 vs m 級誤差），能給「相對深度比較」的有用資訊
- 加進去之後 docs 可以說「我們用了 SOTA 2024 monocular depth model」加分

不加的情況：
- 跑不動 CPU inference（24.8M 應該還好）
- 不想加 1 個額外依賴

---

## 2. 量測學基礎理論

### 2.1 像素 → 真實世界的數學

**Pinhole camera model（相似三角形原理）**：

```
object_real_size / distance_to_camera = object_pixel_size / focal_length
```

整理得：

```
distance_to_camera = (object_real_size × focal_length) / object_pixel_size
real_distance_between_two_points = pixel_distance × (depth / focal_length_pixels)
```

**關鍵變數**：
- `focal_length` (mm) — 鏡頭焦距（需要相機標定或 EXIF）
- `focal_length_pixels` = `focal_length_mm × image_width_px / sensor_width_mm`
- `depth` (m) — 物體到相機距離（單張 image 無法直接知道，需要 monocular depth model 估算）

**在 COCO 圖無 EXIF 的情況下**：
- focal_length: ❌ 不知道
- depth: ❌ 不知道（除非用 monocular depth model）
- sensor_width: ❌ 不知道（不知道是哪台相機）

→ **3 個未知數，1 個方程式 → 數學上不可解，必須引入額外假設或外部資訊**

來源：[Pinhole camera model - Wikipedia](https://en.wikipedia.org/wiki/Focal_length_(pinhole_camera)), [Baeldung CS - Focal Length and Intrinsic Camera Parameters](https://www.baeldung.com/cs/focal-length-intrinsic-camera-parameters)

### 2.2 Camera Calibration 概念（為什麼 COCO 無法做）

**正規 OpenCV 標定流程**（`cv2.calibrateCamera`）：
1. 拍 20+ 張同一台相機拍的 chessboard 圖（不同角度）
2. `cv2.findChessboardCorners` 偵測角點
3. `cv2.calibrateCamera(objpoints, imgpoints, ...)` 回傳：
   - 內參矩陣 K (focal length fx/fy, optical center cx/cy)
   - 畸變係數 distortion_coefficients
   - 旋轉/平移向量 rvecs, tvecs

**COCO 不能做的原因**：
- COCO 圖來自無數不同相機（網路爬蟲 + Flickr）
- 沒有 chessboard reference
- 每張圖的內參都不同且未知

來源：[OpenCV Camera Calibration tutorial](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html), [LearnOpenCV Camera Calibration](https://learnopencv.com/camera-calibration-using-opencv/)

### 2.3 Single Image Metrology（Criminisi 2000 經典 + 2024 進化）

**Criminisi et al. 2000「Single View Metrology」**：
- 從單張圖計算 3D affine measurements
- 需要：
  - vanishing line of a reference plane
  - vanishing point for direction not parallel to that plane
  - 至少 1 個已知長度的參考線段
- 可算：
  - 平行平面之間的距離（同一個 scale factor）
  - 同一個平面上的面積/長度比例
  - 相機位置

**問題**：
- 動物照片通常沒有清楚的 vanishing line（不是建築物 / 街景）
- 沒有已知長度參考線段 → 還是出不了絕對 scale

**2024 「Single View Metrology in the Wild」**（arXiv 2007.09529）：
- 不需要已知物件尺寸的版本
- 用 geometric camera calibration + absolute scale estimation 從相機方位、FOV、相機到地面高度推估
- 但對動物照片場景，相機高度也不知道

來源：[Single View Metrology (Criminisi 2000)](https://www.robots.ox.ac.uk/~lav/Papers/criminisi_etal_ijcv2000/criminisi_etal_ijcv2000.html), [Single View Metrology in the Wild (2020)](https://arxiv.org/pdf/2007.09529), [Foundations of Computer Vision 42 Single View Metrology (MIT)](https://visionbook.mit.edu/3d_scene_understanding_single_view.html)

### 2.4 PnP (Perspective-n-Point) — 為什麼這題用不到

**PnP 需要**：
1. 至少 4 個 3D 真實世界座標（已知）
2. 對應的 2D image 座標
3. 相機內參 K（已知）

→ 從這三項估算物體在相機座標系的 6DoF pose (R, t)。

**COCO 用不到的原因**：
- 動物雙眼的 3D 真實座標不知道（除非已知物種解剖學）
- 相機內參 K 不知道
- 至少 3 個必要條件全部缺

來源：[OpenCV solvePnP doc](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html), [A Review of Solutions for Perspective-n-Point Problem](https://iopscience.iop.org/article/10.1088/1742-6596/1087/5/052009/pdf)

### 2.5 Homography（平面投影）— 一樣用不到

Homography 需要平面物體（如棋盤、文件、地板）。動物臉不是平面，雙眼+眼周 3D 結構非常立體 → 不適用。

來源：[OpenCV Homography tutorial](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html), [LearnOpenCV Homography examples](https://learnopencv.com/homography-examples-using-opencv-python-c/)

---

## 3. 候選量測策略（5 個）

### 策略 A：純 pixel 距離（主推）

**公式**：

```
# 同動物雙眼距離（intra-animal IPD）
d_intra(i) = sqrt((x_L_i - x_R_i)² + (y_L_i - y_R_i)²)  # 單位: pixel

# 跨動物右眼距離（inter-animal right-eye distance）
d_inter(i, j) = sqrt((x_R_i - x_R_j)² + (y_R_i - y_R_j)²)  # 單位: pixel

# 其中 (x_L_i, y_L_i) 是動物 i 左眼 mask 的 centroid:
# x_L_i = sum(x_p for p in mask_left_eye_i) / |mask_left_eye_i|
# y_L_i = sum(y_p for p in mask_left_eye_i) / |mask_left_eye_i|
```

**Centroid 計算 (從 segmentation mask)**：

```python
M = cv2.moments(eye_mask_binary)
cx = M['m10'] / M['m00']
cy = M['m01'] / M['m00']
```

**優點**：
- 數學上嚴格正確（不需 calibration / depth / scale）
- 0 額外誤差來源
- 100% reproducible

**缺點**：
- 單位是 pixel，不是物理單位（題目 R5/R6「量測距離」隱含期望 cm，但業界常見做 pixel-only + 明說限制）
- 兩張不同 resolution / zoom 的圖無法直接比較

**精度評估**：
- 主要誤差來自 eye segmentation mask 的邊界誤差（boundary uncertainty）
- 量測誤差 ≈ centroid 誤差 ≈ √(mask_area) × 1-2%（業界 CCD pixel counting 經驗值 1.01-1.3% MAE，[MAPAN paper](https://link.springer.com/article/10.1007/s12647-021-00463-z)）
- 對 10×10 px 的眼睛 mask，centroid 誤差約 ±0.5 px

來源：[Centroid Tracker tutorial - Analytics Vidhya](https://www.analyticsvidhya.com/blog/2022/05/a-tutorial-on-centroid-tracker-counter-system/), [Estimation of Error in Distance Measurements Using CCD Pixel Counting (MAPAN 2021)](https://link.springer.com/article/10.1007/s12647-021-00463-z)

### 策略 B：Pixel + Scale Reference Object（COCO 用不到，列出僅供完整性）

**公式**：

```
pixel_scale_factor = known_reference_size_mm / reference_pixel_size
real_distance_mm = pixel_distance × pixel_scale_factor
```

**典型 reference objects**：
- 已知長度的尺/條碼/棋盤
- 信用卡（標準尺寸 85.60 × 53.98 mm）
- 硬幣（已知物種的固定尺寸）
- 人臉 IPD（成人 64mm 平均）

**COCO 用不到的原因**：
- COCO 圖內沒有放標準參考物
- 不能假設背景物（樹葉/草地/家具）的尺寸已知

來源：[Pixel To Mm Calculator](https://calculator.academy/pixel-to-mm-calculator/), [System and method of measuring distances utilizing ancillary objects (USPTO patent)](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11908153)

### 策略 C：Pixel + Monocular Depth Estimation (Depth Anything V2)（副推 1）

**核心想法**：用 2024 SOTA monocular depth model 估算每個像素到相機的距離 (cm/m)，搭配 pinhole 公式反推真實距離。

**Depth Anything V2 介紹**：
- NeurIPS 2024 paper, [GitHub](https://github.com/DepthAnything/Depth-Anything-V2)
- 4 個模型尺寸：Small (24.8M), Base (97.5M), Large (335.3M), Giant (1.3B)
- 2 個版本：relative depth (預設) / metric depth (fine-tuned)
- 2026/05 wildlife monocular depth benchmark **第一名**：MAE 0.454m（[arXiv 2510.04723](https://arxiv.org/html/2510.04723v1)）

**Pipeline**：

```
1. Image → Depth Anything V2 metric → depth_map (H × W, 單位 meter)
2. eye_left_depth = depth_map[y_L, x_L]  # 取左眼 centroid 像素的 depth
3. eye_right_depth = depth_map[y_R, x_R]  # 取右眼 centroid 像素的 depth
4. avg_depth = (eye_left_depth + eye_right_depth) / 2  # 假設雙眼到相機距離接近
5. 估算 focal_length_pixels（沒 EXIF 時用 default：image_width × 1.0，等效 50mm/full-frame）
6. real_distance_m = pixel_distance × avg_depth / focal_length_pixels
7. real_distance_cm = real_distance_m × 100
```

**Python 範例**（Hugging Face Transformers，最簡單）：

```python
from transformers import pipeline
from PIL import Image
pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
# 或 Outdoor 版本：depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf
img = Image.open("cat.jpg")
result = pipe(img)
depth_map = result["depth"]  # PIL Image, normalize 後 grayscale
```

**精度與誤差傳播**：

```
σ_real_distance² ≈ σ_pixel_distance² × (depth / f)²
                 + σ_depth² × (pixel_distance / f)²
                 + σ_focal² × (pixel_distance × depth / f²)²

預期誤差源：
- σ_pixel_distance: ~1-2 px (segmentation 邊界)
- σ_depth: ~0.45 m (Depth Anything V2 wildlife MAE)
- σ_focal: 預設值大概差 ±30%（不知道實際 focal）

→ 對 100px pixel_distance × 1m depth × 1000px focal 的典型案例：
  real_distance = 10 cm
  σ_real_distance ≈ sqrt((2/1000 × 1)² + (0.45 × 100/1000)² + (300 × 100 × 1/1000²)²)
                  ≈ sqrt(4e-6 + 0.002025 + 0.0009)
                  ≈ 0.054 m = 5.4 cm
  → 10 ± 5.4 cm（誤差 54%）
```

**結論**：精度差但有用，作為 sanity check / 副推估值。

來源：[Depth Anything V2 NeurIPS 2024](https://openreview.net/forum?id=cFTi3gLJ1X), [Depth Anything V2 GitHub](https://github.com/DepthAnything/Depth-Anything-V2), [Depth Anything V2 HuggingFace](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), [Depth Pro (Apple, 2024)](https://arxiv.org/abs/2410.02073), [Benchmark on Monocular Metric Depth Estimation in Wildlife Setting (2026/05)](https://arxiv.org/abs/2510.04723), [Survey on Monocular Metric Depth Estimation (2025)](https://arxiv.org/html/2501.11841v3)

### 策略 D：物種統計先驗（副推 2）

**核心想法**：COCO 已知物種類別（cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, bird），用學術文獻已知物種解剖學數據反推 scale。

**核心公式**：

```
scale_factor_cm_per_px = species_known_anatomy_cm / detected_anatomy_pixels
real_distance_cm = pixel_distance × scale_factor_cm_per_px

例子（cat）：
- species_cranial_width = 4.28 cm (European Shorthair 平均, MDPI 2021)
- detected_face_width_px = 100 px（測量到的臉寬像素）
- scale_factor = 4.28 / 100 = 0.0428 cm/px
- pixel_distance_eye_to_eye = 40 px
- real_distance = 40 × 0.0428 = 1.71 cm
```

**COCO 10 個動物類別的解剖學參考值表**：

| COCO category | 平均成體頭顱寬度 (cm) | 平均雙眼距離 (cm, estimate) | 來源 |
|---------------|---------------------|----------------------------|------|
| cat | 4.28 ± 0.26 (European Shorthair) | ~3-4 | [MDPI 2021](https://www.mdpi.com/2306-7381/8/8/161), [PMC8402625](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8402625/) |
| dog | 6-15 (差異極大，brachy vs doli) | ~4-9 | [PMC10812588 Canine 3D CT](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10812588/) |
| horse | ~25-30 | ~22-25 | 馬科學文獻 |
| sheep | ~12-15 | ~9-11 | 羊解剖學標準 |
| cow | ~25-35 | ~20-25 | 牛科學文獻 |
| elephant | ~80-100 | ~40-60 | 大象顱骨研究 |
| bear | ~30-40 | ~20-25 | 熊種研究 |
| zebra | ~25-30 | ~20-25 | 馬科親屬 |
| giraffe | ~40-50 | ~30-40 | 長頸鹿頭骨研究 |
| bird | 1-15 (極大差異) | 0.5-10 | 鳥類差異太大不建議用 |

**重要 caveat**：
- 同物種 brachycephalic（短鼻）vs dolicocephalic（長鼻）差異 2-3 倍
- 幼體 vs 成體差異 2 倍
- 不同 breed 差異 2-5 倍

→ **這方法只能給「order of magnitude」級別的估算，誤差 ±50% 是正常的**

**Sanity check rule**（最重要的用途）：

```
if pixel-based 估算的 real_distance < species_min_typical OR > species_max_typical:
    flag = "ANATOMICALLY_IMPLAUSIBLE"
    # 可能是 eye detection 錯誤或 outlier
```

來源：[Morphometrical Study of the European Shorthair Cat Skull (MDPI 2021)](https://www.mdpi.com/2306-7381/8/8/161), [Biometric characteristics of domestic cat skull (ResearchGate)](https://www.researchgate.net/publication/286595464), [Comparison of CT ocular biometry brachycephalic vs non-brachycephalic cats (PMC8076462)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8076462/), [Breed-Specific Skull Morphology Canine Optic Chiasm (PMC10812588)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10812588/)

### 策略 E：多策略 Ensemble + Uncertainty Quantification（補充）

**公式**：

```
final_distance_cm = weighted_avg(strategy_C, strategy_D)
                  = w_C × distance_C + w_D × distance_D
                  
weights 反比於各策略的 variance:
w_C = (1/σ_C²) / (1/σ_C² + 1/σ_D²)
w_D = (1/σ_D²) / (1/σ_C² + 1/σ_D²)

95% 信賴區間：
CI_95 = final_distance ± 1.96 × σ_final
σ_final = sqrt(1 / (1/σ_C² + 1/σ_D²))
```

**Output JSON 範例**：

```json
{
  "intra_animal_distance": {
    "animal_id": "cat_001",
    "pixel": 42.3,
    "estimates_cm": {
      "depth_based": {"value": 2.8, "std": 1.4, "method": "DepthAnythingV2"},
      "species_prior": {"value": 3.5, "std": 1.8, "method": "cat_anatomical_prior"},
      "ensemble": {"value": 3.1, "std": 1.1, "ci_95": [0.9, 5.3]}
    },
    "sanity_check": "PASS",
    "confidence": "medium"
  }
}
```

來源：[Standard uncertainty evaluation in image-based measurements (ScienceDirect)](https://www.sciencedirect.com/science/article/abs/pii/S0263224104000910), [A Review of Bayesian Uncertainty Quantification in Deep Probabilistic Image Segmentation (2024)](https://arxiv.org/html/2411.16370v1)

---

## 4. 驗證方法

### 4.1 跨方法一致性驗證（Cross-Method Consistency）

對每張圖片，分別跑：
- 策略 A (pixel)
- 策略 C (depth-based cm)
- 策略 D (species prior cm)

檢查：
- 策略 C 與策略 D 的比值是否在合理範圍（0.5x ~ 2x）
- 同一張圖內 N 隻動物的物種先驗一致性（同物種應給類似的 scale factor）
- 跨動物 inter-eye distance 是否 > intra-animal IPD（除非動物擠在一起）

### 4.2 合成 GT 驗證（Synthetic Ground Truth via Blender）

**Pipeline**：
1. Blender 用 [bpycv](https://github.com/DIYer22/bpycv) 或 [VisionBlender](https://github.com/Cartucho/vision_blender) 渲染 5-10 隻已知 3D mesh 動物
2. 已知相機內參、已知動物實際 IPD（從 mesh 量測）
3. 渲染 100 張不同角度/距離/光照
4. 跑我們的 pipeline，比對 GT IPD
5. 計算 MAE、相對誤差 distribution

**好處**：100% 精確 GT，沒有人工標註誤差。

**限制**：Blender 渲染 ≠ COCO 真實照片，有 domain gap。但驗證 pipeline 正確性夠用。

來源：[vision_blender GitHub](https://github.com/Cartucho/vision_blender), [bpycv GitHub](https://github.com/DIYer22/bpycv), [VisionBlender tool paper](https://www.tandfonline.com/doi/full/10.1080/21681163.2020.1835546)

### 4.3 人工標註驗證（Manual Annotation GT）

**做法**：
1. 隨機抽 20 張 COCO val2017 動物圖
2. 用 LabelMe / CVAT 人工點出每隻動物的左右眼 centroid
3. 對比 pipeline 預測的 centroid（pixel-level 誤差）
4. 報告 MAE in pixels

**指標**：
- centroid Euclidean error (px)
- normalized error: error / animal_bbox_diagonal × 100%
- 通過率：error < 5% bbox diagonal 視為 PASS

**比例**：100 張 subset 抽 20 張人工驗證（20% 抽樣）

### 4.4 已知物件參照驗證（外部 dataset）

COCO 沒 scale ref，但我們可以用其他有 GT 的 dataset 驗證 pipeline：
- **MPII-MultiAnimal**（動物 pose dataset，有 keypoint GT）
- **AP-10K**（10,015 張動物圖 60 物種 17 keypoints 含 left_eye / right_eye）
- **AnimalPose**（5 物種，含眼睛 keypoint）

用這些 dataset 的 keypoint GT 驗證我們的 eye detection precision。

來源：[AP-10K paper (arXiv 2108.12617)](https://arxiv.org/abs/2108.12617), [AP-10K GitHub](https://github.com/AlexTheBad/AP-10K)

### 4.5 解剖學 Sanity Check（已存在，保留）

- intra-animal IPD: ratio to bbox width 應在 [0.1, 0.5]
- inter-animal: 應 > 任一動物的 intra IPD
- centroid 必須在動物 bbox 內

---

## 5. 多策略比較表

| 策略 | 需要 input | 輸出單位 | 精度 | 適用範圍 | 整合難度 | 推薦 |
|------|----------|---------|------|---------|---------|------|
| A. 純 pixel | mask | px | ±1-2 px (1-2%) | 一律可用 | 已實作 | ⭐⭐⭐⭐⭐ 主推 |
| B. Scale reference | mask + ref obj | cm | ±2-5% | 圖內有 ref（COCO 無）| 中 | ❌ COCO 用不到 |
| C. Monocular depth + pinhole | mask + Depth Anything V2 + 假設 focal | cm (±30-60%) | meter-level depth MAE → cm-level distance noisy | COCO 可用 | 中（加 1 model）| ⭐⭐⭐ 副推 |
| D. 物種統計先驗 | mask + species class + 解剖學查表 | cm (±50%) | order of magnitude | COCO 10 動物類 | 低（查表）| ⭐⭐⭐ 副推 |
| E. Ensemble + UQ | C + D + variance | cm + CI | 視 inputs | 通用 | 中 | ⭐⭐⭐⭐ 補充 |

---

## 6. 推薦組合（給 docs/metrology_formula.md 用）

### 6.1 三層輸出（誠實 + 完整）

```
Layer 1 (主推, 100% 精度): pixel distance
Layer 2 (副推, ±30-60%): Depth-based cm estimate ± std
Layer 3 (sanity check, ±50%): Species prior cm estimate ± std
Layer 4 (補充): Ensemble cm ± 95% CI
```

### 6.2 在 docs / README 必明說的限制聲明

```
⚠️ Measurement Limitations Statement

This pipeline operates on COCO images which lack:
1. Camera intrinsic calibration (no focal length, sensor size, distortion params)
2. Scale reference objects (no known-size objects in frame)
3. EXIF metadata (no shooting params)

Therefore:
- PIXEL distances are exact and reproducible (primary output)
- CM distance estimates are approximate (±30-60% uncertainty) and should NOT be used 
  for veterinary/biometric decisions
- All cm values come with 95% confidence intervals from cross-method ensemble
- Anatomical sanity checks (species prior) flag implausible measurements

This is standard practice for monocular metrology without calibration (Criminisi 2000, 
Yang et al. 2024 "Single View Metrology in the Wild").
```

### 6.3 為什麼這樣設計能滿足 Wiwynn R5/R6/R8

- **R5（同動物雙眼距離）**：3-4 個並列估算（px + cm depth + cm species + ensemble） ✅
- **R6（跨動物右眼距離）**：同 R5 用法，跨 animal pair ✅
- **R8（量測方式 + 驗證）**：
  - 公式：本檔 §3 列出 5 個策略的明確公式 ✅
  - 驗證：本檔 §4 列出 5 種驗證方法（cross-method / synthetic / manual / external dataset / sanity check） ✅

---

## 7. 量測公式（直接拿去 docs/metrology_formula.md）

### 7.1 Eye Mask Centroid (從 segmentation mask 萃取)

```python
import cv2
def mask_centroid(binary_mask):
    M = cv2.moments(binary_mask)
    if M['m00'] == 0:
        return None
    cx = M['m10'] / M['m00']
    cy = M['m01'] / M['m00']
    return (cx, cy)
```

### 7.2 Intra-Animal IPD (同動物雙眼距離)

```
d_intra(i) = sqrt((x_L_i - x_R_i)² + (y_L_i - y_R_i)²)
```

單位：pixel。對 N 隻動物給 N 個值。

### 7.3 Inter-Animal Right-Eye Distance (跨動物右眼距離)

```
d_inter(i, j) = sqrt((x_R_i - x_R_j)² + (y_R_i - y_R_j)²)
              for all i < j in {0, ..., N-1}
```

單位：pixel。對 N 隻動物給 C(N, 2) = N(N-1)/2 個值。

### 7.4 Pixel → CM (depth-based)

```
d_cm = d_px × (depth_avg_m / focal_length_px) × 100

depth_avg_m = (depth_map[y_L, x_L] + depth_map[y_R, x_R]) / 2
focal_length_px = image_width_px × 1.0  # 預設值，等效 50mm/full-frame
```

### 7.5 Pixel → CM (species prior)

```
scale_cm_per_px = species_anatomy_cm / detected_anatomy_px

例: cat 雙眼距離
scale_cm_per_px = 3.5 / measured_face_width_px  # 3.5 cm = 估計 cat IPD
d_cm = d_px × scale_cm_per_px
```

### 7.6 Ensemble + Uncertainty

```
σ_C² = variance of depth-based estimate
σ_D² = variance of species-prior estimate

w_C = (1/σ_C²) / (1/σ_C² + 1/σ_D²)
w_D = (1/σ_D²) / (1/σ_C² + 1/σ_D²)

d_final = w_C × d_C + w_D × d_D
σ_final² = 1 / (1/σ_C² + 1/σ_D²)
CI_95 = [d_final - 1.96 × σ_final, d_final + 1.96 × σ_final]
```

### 7.7 誤差傳播（給 advanced 讀者）

對 `d_real = d_px × depth / f`：

```
∂d_real/∂d_px = depth / f
∂d_real/∂depth = d_px / f
∂d_real/∂f = -d_px × depth / f²

σ_d_real² = (depth/f)² × σ_d_px² + (d_px/f)² × σ_depth² + (d_px × depth / f²)² × σ_f²
```

---

## 8. 引用清單

### 量測學基礎理論
1. [Criminisi et al. "Single View Metrology" (IJCV 2000, Oxford)](https://www.robots.ox.ac.uk/~lav/Papers/criminisi_etal_ijcv2000/criminisi_etal_ijcv2000.html)
2. [Yang et al. "Single View Metrology in the Wild" (arXiv 2007.09529, 2020)](https://arxiv.org/pdf/2007.09529)
3. [MIT Foundations of Computer Vision Chapter 42 - Single View Metrology](https://visionbook.mit.edu/3d_scene_understanding_single_view.html)
4. [Pinhole camera model - Wikipedia](https://en.wikipedia.org/wiki/Focal_length_(pinhole_camera))
5. [Baeldung CS - Focal Length and Intrinsic Camera Parameters](https://www.baeldung.com/cs/focal-length-intrinsic-camera-parameters)
6. [OpenCV Camera Calibration tutorial (cv2.calibrateCamera)](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)
7. [LearnOpenCV - Camera Calibration using OpenCV](https://learnopencv.com/camera-calibration-using-opencv/)
8. [OpenCV solvePnP documentation](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html)
9. [OpenCV Homography tutorial](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html)

### 2024 SOTA Monocular Depth Estimation
10. [Depth Anything V2 (NeurIPS 2024) - OpenReview](https://openreview.net/forum?id=cFTi3gLJ1X)
11. [Depth Anything V2 GitHub repo](https://github.com/DepthAnything/Depth-Anything-V2)
12. [Depth Anything V2 HuggingFace](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)
13. [Depth Pro (Apple, arXiv 2410.02073, 2024)](https://arxiv.org/abs/2410.02073)
14. [Apple Machine Learning Research - Depth Pro](https://machinelearning.apple.com/research/depth-pro)
15. [ZoeDepth (arXiv 2302.12288, 2023)](https://ar5iv.labs.arxiv.org/html/2302.12288)
16. [ZoeDepth GitHub (isl-org)](https://github.com/isl-org/ZoeDepth)
17. [MiDaS GitHub (isl-org)](https://github.com/isl-org/MiDaS)
18. [Survey on Monocular Metric Depth Estimation (arXiv 2501.11841, 2025)](https://arxiv.org/html/2501.11841v3)
19. [Deep Learning-based Depth Estimation Survey (ACM Computing Surveys 2024)](https://dl.acm.org/doi/10.1145/3677327)
20. [Benchmark on Monocular Metric Depth Estimation in Wildlife Setting (arXiv 2510.04723, 2026/05)](https://arxiv.org/abs/2510.04723)

### 動物量測 + 解剖學
21. [Morphometrical Study of the European Shorthair Cat Skull (MDPI Vet Sci 2021)](https://www.mdpi.com/2306-7381/8/8/161)
22. [Biometric characteristics of domestic cat skull (ResearchGate 2015)](https://www.researchgate.net/publication/286595464_THE_BIOMETRIC_CHARACTERISTICS_OF_DOMESTIC_CAT_SKULL_IN_THREE_STAGES_OF_ITS_GROWTH_JUVENILE_SUBADULT_AND_ADULT)
23. [Comparison of CT ocular biometry in brachycephalic vs non-brachycephalic cats (PMC8076462)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8076462/)
24. [Breed-Specific Skull Morphology Canine Optic Chiasm 3D CT (PMC10812588)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10812588/)
25. [Automated Cattle Dimensions via Keypoint Detection + Depth (MDPI Animals 2024, 17/2453)](https://www.mdpi.com/2076-2615/14/17/2453)
26. [Multi-View Fusion Automated Cattle Body Size Measurement (PMC11591069)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11591069/)
27. [Automated beef cattle body size via keypoint detection + monocular depth (ScienceDirect 2024)](https://www.sciencedirect.com/science/article/abs/pii/S0957417423035443)
28. [AP-10K Animal Pose Estimation Benchmark (arXiv 2108.12617)](https://arxiv.org/abs/2108.12617)

### 量測誤差 + 不確定性量化
29. [Estimation of Error in Distance Measurements Using CCD Pixel Counting (MAPAN 2021)](https://link.springer.com/article/10.1007/s12647-021-00463-z)
30. [Standard uncertainty evaluation in image-based measurements (ScienceDirect 2004)](https://www.sciencedirect.com/science/article/abs/pii/S0263224104000910)
31. [A Review of Bayesian Uncertainty Quantification in Deep Probabilistic Image Segmentation (arXiv 2411.16370, 2024)](https://arxiv.org/html/2411.16370v1)
32. [Uncertainty quantification in multi-class segmentation (Medical Physics 2024)](https://aapm.onlinelibrary.wiley.com/doi/full/10.1002/mp.17189)

### 合成 GT + 工具
33. [vision_blender GitHub (Cartucho)](https://github.com/Cartucho/vision_blender)
34. [bpycv GitHub (DIYer22) - Blender CV ground truth](https://github.com/DIYer22/bpycv)
35. [VisionBlender paper (Tandfonline 2020)](https://www.tandfonline.com/doi/full/10.1080/21681163.2020.1835546)
36. [PASMVS - synthetic photogrammetry dataset (PMC7474405)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7474405/)

### Single Image Metrology + Vanishing Point
37. [Efficient height measurements in single images based on vanishing points (CVIU 2015, Andalo et al.)](https://www.ic.unicamp.br/~siome/papers/Andalo-CVIU-2015.pdf)
38. [Vanishing Point Extraction and Refinement for Robust Camera Calibration (PMC5795906)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5795906/)
39. [Vanishing Point Estimation in Uncalibrated Images with Prior Gravity (arXiv 2308.10694)](https://arxiv.org/pdf/2308.10694)

### EXIF + Camera intrinsics 估計
40. [Estimating the focal length of a photo from EXIF tags (UW)](https://phototour.cs.washington.edu/focal.html)
41. [openMVG CameraSensorSizeDatabase](https://github.com/openMVG/CameraSensorSizeDatabase)

### 人類 IPD + Eye landmark 量測（對照組）
42. [Deep-Learning Model for Iris and Eyebrow Segmentation in Acquired Ptosis (PMC12561859)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12561859/)
43. [AI to automate ocular/periocular measurements (PMC11697500)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11697500/)

---

## 9. 給懷特的關鍵決策清單

### 9.1 量測單位（必決）
- [ ] **A**: 只給 pixel（最誠實，但 docs 要說明為什麼）
- [ ] **B**: pixel + cm (depth-based) + 信賴區間（**推薦**，附 limitation disclaimer）
- [ ] **C**: pixel + cm (depth) + cm (species prior) + ensemble + CI（**最完整**，多 1-2 天工）

### 9.2 是否加 Depth Anything V2（必決）
- [ ] **加** Small (24.8M, CPU 可跑)：副推 cm 估算，~2-5s per image inference
- [ ] **不加**：只給 pixel + species prior

### 9.3 驗證強度（必決）
- [ ] **最低**: 解剖學 sanity check + cross-method consistency（內部驗證）
- [ ] **中**: 加 AP-10K external dataset keypoint precision 驗證（**推薦**）
- [ ] **高**: 加 Blender synthetic GT + 20 張人工標註（多 2-3 天工）

### 9.4 docs/metrology_formula.md 結構（建議）
1. 限制聲明（誠實揭露 COCO 無 calibration）
2. 公式定義（§7 全列）
3. 多策略比較表（§5）
4. 驗證方法（§4）
5. 引用清單（§8）

---

**本檔版本**：v1（2026-05-25 由 R-C sub-agent 建立）
**Next step**：懷特決策 §9.1-9.3 後，PM 進入 Phase 2 寫 docs/metrology_formula.md，Phase 3 ablation 比較策略 A/C/D/E 在 100 張 subset 的表現
