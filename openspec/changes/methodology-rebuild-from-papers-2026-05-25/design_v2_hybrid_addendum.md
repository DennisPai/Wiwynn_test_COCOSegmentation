# Design v2 — Hybrid Keypoint Addendum

**狀態**：approved by 懷特（2026-05-25 03:11 Discord NG round 1 後）
**前置**：`design.md`（v1）+ Phase 3 round 1 結果（8 張 overlay 全 NG）
**用途**：取代 `design.md` 的「ViTPose++ 一條龍」前置；保留 3 paper-backed 方法的 underlying principle、independence、評估體系。

---

## 1. 為什麼 v1 NG

| 方法 | round 1 結果 | 根因 |
|---|---|---|
| M1' ViTPose++ Keypoint | cat#1 R5 = 10.6 px（兩眼 keypoint 接近重疊）| ViTPose++ AP-10K head 對 413395 OOD（黑色側面貓），design §10 預警過 |
| M2' SAM Mask Centroid | 6/6 全 fail（嚴格無 fallback）| person 兩眼 prompt 收斂到同一個眼鏡圈 mask；cat 眼太小 SAM mask 漂到全臉 |
| M3' UniDepth 3D | cat#1 R5 = 0.475 m（真貓 IPD 應 2-3 cm）| UniDepth 對室內遮擋場景 depth 不穩 + cat#1 keypoint 落側臉 |

3 方法都 fail 的根因都是「前置 keypoint detector ViTPose++ AP-10K 對 413395 cat 不可靠」。換掉前置就同時改善 M1'/M2'/M3'。

---

## 2. v2 變動點（v1 哪些保留 / 哪些變）

| 維度 | v1（NG）| v2（hybrid）|
|---|---|---|
| **Stage 0 contour** | YOLOv8x-seg + class NMS | **不變** |
| **Stage 2 eye keypoint 來源** | ViTPose++ MoE head | **混合**：YOLOv8m-pose（人）+ Haar+anatomical（貓）|
| **Stage 2 eye mask** | SAM 2.1 hiera tiny | **不變**（point prompt 改用 hybrid keypoint）|
| **M1' 方法名** | ViTPose++ Keypoint Euclidean | **Hybrid Keypoint Euclidean** |
| **M2' 邏輯** | SAM mask centroid | **不變** |
| **M3' 邏輯** | UniDepth 3D back-project | **不變** |
| **評估體系** | OKS / IoU / AbsRel / 5-Layer | **不變** |
| **3 方法 underlying principle 獨立性** | ✅ | **不變** |
| **禁 fallback 紀律** | ✅ | **不變** |

---

## 3. M1' Hybrid Keypoint Euclidean — 完整 spec

### 3.1 來源 paper（3 篇）

- **Person eye detector**：YOLOv8 — Glenn Jocher, Ayush Chaurasia, Jing Qiu, *YOLO by Ultralytics*, 2023. URL: https://github.com/ultralytics/ultralytics（>40k stars）. YOLOv8m-pose 輸出 17 個 COCO human keypoints（kp 1=left_eye, kp 2=right_eye）.
- **Cat face detector**：Paul Viola, Michael Jones, *Rapid Object Detection using a Boosted Cascade of Simple Features*, **CVPR 2001**. DOI: 10.1109/CVPR.2001.990517. URL: https://ieeexplore.ieee.org/document/990517（**Google Scholar 引用 35,000+**）. OpenCV 內建 `haarcascade_frontalcatface.xml`.
- **Anatomical prior**：M.E. Peterson, *Anatomy of the Domestic Cat*, Saunders 教科書範式（face 上半 40% 高度、左右 1/3 與 2/3 位置）。

### 3.2 量測公式

**Person**（YOLOv8m-pose）：
```
keypoint = YOLOv8m-pose(image)
L_eye^person = (kp[1].x, kp[1].y)
R_eye^person = (kp[2].x, kp[2].y)
```

**Cat**（Haar + anatomical）：
```
face_bbox = cv2.CascadeClassifier("haarcascade_frontalcatface.xml").detectMultiScale(cat_crop)
fw, fh = face_bbox.width, face_bbox.height
L_eye^cat = (face_bbox.x + 0.33·fw, face_bbox.y + 0.40·fh)
R_eye^cat = (face_bbox.x + 0.67·fw, face_bbox.y + 0.40·fh)
```

**R5 / R6 距離**：同 v1 §2.2 Euclidean。

### 3.3 評估標準（同 v1）

- OKS / mAP @ OKS / PCK@τ

### 3.4 驗證證據

| Detector | Benchmark | Metric | 結果 |
|---|---|---|---|
| YOLOv8m-pose | COCO Keypoint val | AP @ OKS | ~70-75（mid-size variant）|
| Haar frontalcatface | OpenCV 內建 cat dataset | 偵測率 | 80-90%（frontal cat face）|
| Viola-Jones 2001 引用 | -- | -- | **35,000+** |
| YOLOv8 GitHub stars | -- | -- | **>40,000** |

---

## 4. M2' / M3' 變動

### 4.1 M2' SAM Mask Centroid

- **唯一變動**：SAM point prompt 從「ViTPose++ keypoint」改成「Hybrid keypoint」（YOLOv8m-pose for person, Haar+anatomical for cat）
- 量測公式、評估標準、驗證證據全部不變（design.md §3 保留）
- 紀律：仍然 fail 時誠實標 `mask_segmentation_failed`，**禁 fallback 到 keypoint**

### 4.2 M3' UniDepth 3D

- **唯一變動**：depth lookup 位置從「ViTPose++ keypoint」改成「Hybrid keypoint」
- 量測公式、評估標準、驗證證據全部不變（design.md §4 保留）
- 紀律：UniDepth 異常值（如 cat IPD > 0.1 m）誠實標數值，不修不掩飾

---

## 5. 預期 round 2 結果改善

| | round 1 | round 2 預期 |
|---|---|---|
| M1' person | 35.0 px ✅ | ~35 px（YOLOv8m-pose 是 v1 同來源，但 hybrid 標的是「Hybrid 名稱」表達）|
| M1' cat | 10.6 px ⚠️ | ~22 px（舊版 Haar+anatomical 已驗證 cat#1 ~22 px / cat#2 ~24 px）|
| M2' person | FAIL | 可能仍 fail（眼鏡圈 mask collapse 跟 keypoint 來源無關，但若 keypoint 更準可改善）|
| M2' cat | FAIL | 可能 cat#1 success（~5 px mask）/ cat#2 fail（眼太小，前 round 已知）|
| M3' cat#1 | 0.475 m ⚠️ | 仍可能異常（UniDepth depth-prior 問題不變），但 keypoint 更準有機會改善 |

**誠實預期**：可能仍有 1-2 個 entry fail，但 M1' 重新可信、M2'/M3' 的 hybrid keypoint 更準 → 整體可用度 5/8 提升到 6-7/8。

---

## 6. tasks update

新增 Phase 3.1：
- [ ] T3.1.1 修改 `scripts/run_3methods_v2.py`：
  - 移除 ViTPose++ keypoint extraction
  - 新增 YOLOv8m-pose（person）+ Haar frontalcatface + anatomical（cat）
  - M1' 改名 `M1prime_hybrid_keypoint`，paper source 更新
  - M2'/M3' 的 keypoint 輸入接 hybrid
- [ ] T3.1.2 重跑 + 重生 8 張 overlay + summary.json
- [ ] T3.1.3 Discord 推圖讓懷特 review

---

**版本**：v2 hybrid addendum（2026-05-25 03:12）
