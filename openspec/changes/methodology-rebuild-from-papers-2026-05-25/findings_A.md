# Findings A — 經典 CV / 攝影測量學方法

**研究情境**：COCO val2017 image 413395.jpg（1 person + 2 cats 居家照）、單張未校準 RGB、無 GT、無相機 intrinsics、R5/R6 需 pixel 距離輸出。

---

## M1: Reference-Object Scaling（PyImageSearch / OpenCV pixels-per-metric）

**來源**
- Adrian Rosebrock, "Measuring size of objects in an image with OpenCV", PyImageSearch, 2016/03/28
- URL: https://pyimagesearch.com/2016/03/28/measuring-size-of-objects-in-an-image-with-opencv/
- GitHub 重現: https://github.com/Practical-CV/Measuring-Size-of-Objects-with-OpenCV
- 影響力：CV 從業者最廣引用實作教學

**量測公式**
- 變數：`W_real`（參考物實寬 mm，例：信用卡 85.6mm）、`W_pix`（參考物像素寬）、`K`（pixels-per-metric）
- 比例尺：K = W_pix / W_real
- 目標物：D_real = D_pix / K
- 兩點 Euclidean：d_pix = √((x2-x1)² + (y2-y1)²)，d_real = d_pix / K

**評估標準**
- 相對誤差 ε = |d_measured - d_true| / d_true
- MAE = (1/N)Σ|d_meas - d_true|
- PyImageSearch 報告 ±2-5% 相對誤差（鏡頭中央、無嚴重畸變、reference 平行 image plane）

**驗證證據**
- PyImageSearch 原文用美元 quarter（24.26mm）對 game pieces 驗證，誤差 ±1.5-3%
- OpenCV-Python 教科書、ROS、品管檢測廣為採用

**適用度：1/5** — 圖中**無已知尺寸 reference object**；即便有，3D 場景跨深度平面會失效；R5/R6 要 pixel 不是 mm，方向相反。

**Pros**：實作極簡、誤差數量級可控。**Cons**：沒 reference 直接無解。

---

## M2: Credit Card ISO/IEC 7810 ID-1 標準參考物

**來源**
- 標準：ISO/IEC 7810:2003 ID-1（85.60 × 53.98 mm 全球統一）
- Patent: US 11,908,153 B2 https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11908153
- 教學：https://screenruler.online/blog/credit-card-size

**量測公式**
- 同 M1 形式，W_real = 85.60mm（長邊）或 53.98mm（短邊）
- 比 coin reference 精準 ~4×（同 pixel-alignment 誤差下相對誤差小 ~3.5×）

**評估標準**
- Controlled lab ±0.5-1.5% 相對誤差

**驗證證據**
- 皮膚癌病灶追蹤（dermatology paper）達 ±1mm 精度
- e-commerce 視覺搜尋商品尺寸偵測廣為採用

**適用度：1/5** — 圖中無信用卡，無法直接套用。

---

## M3: Pinhole Camera Model + Similar Triangles

**來源**
- Forsyth & Ponce, "Computer Vision: A Modern Approach" (2nd ed., 2011), Ch.1-2
- Rahman, T. et al. "Monocular distance estimation using pinhole camera approximation to avoid vehicle crash and back-over accidents", IEEE 2017, ResearchGate 309775235
- Wikipedia: https://en.wikipedia.org/wiki/Pinhole_camera_model
- Stanford CS231a Lecture 2: https://cvgl.stanford.edu/teaching/cs231a_winter1415/lecture/lecture2_camera_models_note.pdf

**量測公式**
- 變數：f（焦距 px）、H_real（實高 mm）、H_pix（像素高）、Z（光心到物距離 mm）
- 相似三角形：H_pix / f_pix = H_real / Z → **Z = f_pix · H_real / H_pix**
- 反推實距：d_real = d_pix · Z / f_pix

**評估標準**
- MAE on Depth、AbsRel = (1/N)Σ|Z_meas - Z_true| / Z_true
- 車載 monocular paper 報告 AbsRel 0.05-0.15

**驗證證據**
- Rahman 2017 在 vehicle back-over 警示 2-15m 範圍 ±5-10% 距離誤差
- ADAS 業界廣泛採用、教科書級理論

**適用度：2/5** — 未校準無 f_pix（COCO EXIF 通常被 strip）；人有 anthropometric height prior 但貓 variance 大（30-50cm）；R5/R6 要 pixel 不需此 metric 換算。

---

## M4: Zhang's Camera Calibration（Zhang 2000）

**來源**
- Zhang, Z. "A Flexible New Technique for Camera Calibration", IEEE TPAMI Vol.22 No.11 pp.1330-1334, 2000
- DOI: 10.1109/34.888718
- Microsoft Tech Report: https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr98-71.pdf
- **Google Scholar 引用：14,887**（CV 領域 top paper）

**量測公式**
- Homography: s·m̃ = K[r1 r2 t]M̃
- K = [[fx, γ, cx], [0, fy, cy], [0, 0, 1]] 內參矩陣
- Closed-form 求解 + Levenberg-Marquardt 非線性 refinement 最小化 reprojection error
- 得 K 後 + known-size object → Z = fx · H_real / H_pix

**評估標準**
- Reprojection Error: E = Σ ||m_ij - m̂(K, R_i, t_i, M_j)||²
- 典型 sub-pixel（0.1-0.5 px RMS）

**驗證證據**
- OpenCV cv2.calibrateCamera、MATLAB Computer Vision Toolbox、ROS camera_calibration 全內建
- 工業檢測、SLAM、AR/VR 全採用

**適用度：1/5** — **完全不適用單張原圖**，Zhang's 需要同相機多張 checkerboard pose；無法事後 calibrate。

---

## M5: Single View Metrology in the Wild（Zhu et al. 2020）

**來源**
- Rui Zhu, Xingyi Yang, Yannick Hold-Geoffroy, Federico Perazzi, Jonathan Eisenmann, Kalyan Sunkavalli, Manmohan Chandraker, "Single View Metrology in the Wild", ECCV 2020
- arXiv: https://arxiv.org/abs/2007.09529
- DOI: 10.1007/978-3-030-58621-8_19

**量測公式**
- Deep network + 弱監督，輸出 camera pitch/roll、FOV、camera height h_cam、object height H_i
- 關鍵約束（pinhole + ground plane）：**h_cam = H_i · (y_bot - y_horizon) / (y_bot - y_top)**
- 利用 category prior（人 1.7m、車 1.5m）作弱監督

**評估標準**
- AbsRel（depth）、Height MAE
- KITTI/Cityscapes 上 height MAE 0.1-0.3m

**驗證證據**
- ECCV 2020 official；KITTI、Cityscapes、SUN360 驗證
- Application：virtual object insertion (AR)

**適用度：2/5** — 主打 outdoor with horizon（KITTI 街景），413395 室內無明顯地平線；cat 無 category prior；輸出 meters 非 pixel。

---

## M6: Mask-based Pixel Metrology（Cellpose / Stringer 2021）⭐

**來源**
- Stringer, C., Wang, T., Michaelos, M. et al. "Cellpose: a generalist algorithm for cellular segmentation", **Nature Methods 18, 100-106 (2021)**
- DOI: 10.1038/s41592-020-01018-x
- GitHub: https://github.com/MouseLand/cellpose（**14k+ stars**）
- Follow-up: Cellpose 2.0, Pachitariu & Stringer, Nature Methods 19, 1634-1641 (2022)；Cellpose 3.0 (2025)

**量測公式**
- 每 instance mask M_i（binary 像素集合）
- Area (px²): A_i = Σ 1[M_i(x,y) = 1]
- Centroid: x̄_i = (1/A_i) Σ x, ȳ_i = (1/A_i) Σ y
- Equivalent diameter (px): d_i = 2√(A_i / π)
- **Inter-instance pixel distance: d_ij = √((x̄_i - x̄_j)² + (ȳ_i - ȳ_j)²)**

**評估標準**
- IoU = |M_pred ∩ M_gt| / |M_pred ∪ M_gt|
- AP@0.5, AP@0.75；Cellpose specialized cell dataset AP@0.5 = 0.74-0.88

**驗證證據**
- Nature Methods 旗艦 paper（**~5000+ citations**）
- 訓練 dataset 70,000+ segmented objects
- 病理切片、單細胞分析、神經元 morphology 廣用

**適用度：4/5（最高）** — 為何適用：
1. **不需 reference object**（pure pixel-space）
2. **不需 calibration**（顯微鏡同理）
3. **多 instance 相互距離**正是 Cellpose 範式
4. **R5/R6 要 pixel 距離**完美對齊
- Adapt 方法：用 Mask R-CNN / SAM 取 masks（取代細胞 model）+ dlib / MediaPipe / DeepLabCut 抓眼睛 keypoints + Euclidean

**Pros**：單位天然 pixel、不需 reference / calibration、多 instance scalable。**Cons**：cat 無專屬 facial landmark model（需 DeepLabCut / SAM keypoint）、純 2D 不含深度。

---

## M7: Anthropometric IPD-based Distance Measurement

**來源**
- Patent US 12,469,254 "Interpupillary distance estimation method" https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12469254
- Scilit: "Distance Measurement Between a Camera and a Human Subject Using Statistically Determined Interpupillary Distance"
- TVST paper: https://tvst.arvojournals.org/article.aspx?articleid=2642909 — Normative IPD eye-tracking data
- ANSUR II (US Army 2012 Anthropometric Survey)、MIL-HDBK-743A
- dlib 68-landmark / MediaPipe Face Mesh 為主流 landmark extractor

**量測公式**
- IPD_real ≈ 63mm（成人均值，範圍 54-74mm；ANSUR II 男 63.36 ± 3.83mm）
- IPD_pix = 兩瞳孔像素歐氏距離
- **Z_face = f_pix · IPD_real / IPD_pix**
- 若 f 未知，IPD 作 in-image scale anchor: K_face = IPD_pix / IPD_real (px/mm at face depth)

**評估標準**
- Distance MAE (cm/mm) = (1/N)Σ|Z_pred - Z_true|
- IPD inter-subject variance ~6% → distance 估計**下限誤差 ±6%**

**驗證證據**
- TVST 2018 報告 normative IPD = 63.36mm（男）、61.7mm（女），ethnic diff 顯著
- ANSUR II 2012 6000+ 受試者 IPD 完整分布
- Oculus、Apple Vision Pro 內建 IPD calibration 用此原理

**適用度：3/5** — 人 instance 強（ANSUR II prior），貓無對應 prior（品種差異大 5-9cm）；R5/R6 純 pixel 用不到 mm，但若未來要 mm 真實單位這是最強 anchor；cross-instance 不同深度時不能 scale propagation。

---

## M8: AprilTag Fiducial Marker（Olson 2011）

**來源**
- Edwin Olson, "AprilTag: A robust and flexible visual fiducial system", IEEE ICRA 2011, Shanghai
- PDF: https://april.eecs.umich.edu/pdfs/olson2011tags.pdf
- 引用：~2,500+ Google Scholar

**量測公式**
- AprilTag 為 known-size 黑白方塊 fiducial（5-20cm 邊長）
- PnP 求解 4 角 → 6DOF pose
- Distance: Z_tag = ||t||_2

**適用度：1/5** — **413395 沒 AprilTag**。

---

## M9: ArUco Marker（Garrido-Jurado 2014）

**來源**
- Garrido-Jurado et al., Pattern Recognition Vol.47 No.6 pp.2280-2292, 2014
- DOI: 10.1016/j.patcog.2014.01.005

**適用度：1/5** — 同 M8。

---

## M10: Vanishing Point-Based Metrology（Tardif 2009）

**來源**
- Jean-Philippe Tardif, "Non-Iterative Approach for Fast and Accurate Vanishing Point Detection", ICCV 2009
- 引用：~700+ Google Scholar

**量測公式**
- LSD + J-Linkage → 3 orthogonal VP → 由 VP 求 f：(v_i - p_0)^T ω (v_j - p_0) = 0

**適用度：2/5** — Manhattan-world 室內遮擋多、與 R5/R6 任務 mismatch。

---

## Summary Table

| # | 方法 | 來源 | 適用度 | 排名 | 推薦 final 3? |
|---|---|---|---|---|---|
| M1 | Reference-Object Scaling | Rosebrock 2016, OpenCV | 1/5 | 6 | ❌ |
| M2 | Credit Card ISO 7810 | ISO + US Patent 11908153 | 1/5 | 6 | ❌ |
| M3 | Pinhole + Similar Triangles | Forsyth & Ponce 2011, Rahman 2017 | 2/5 | 3 | 🟡 候選 |
| M4 | Zhang Camera Calibration | Zhang 2000 IEEE TPAMI（14,887 cites）| 1/5 | 6 | ❌ |
| M5 | Single View Metrology in the Wild | Zhu et al. 2020 ECCV | 2/5 | 3 | 🟡 候選 |
| **M6** | **Mask-based Pixel Metrology** | **Stringer 2021 Nature Methods** | **4/5** | **1** | **✅ 強推** |
| M7 | Anthropometric IPD | ANSUR II + Patent 12469254 | 3/5 | 2 | ✅ 推薦（人）|
| M8 | AprilTag | Olson 2011 ICRA | 1/5 | 6 | ❌ |
| M9 | ArUco | Garrido-Jurado 2014 Pattern Recognition | 1/5 | 6 | ❌ |
| M10 | Vanishing Point (Tardif) | Tardif 2009 ICCV | 2/5 | 3 | 🟡 候選 |

### A 組推薦進 Final 3
1. **M6 Mask-based Pixel Metrology**（強推）
2. **M7 Anthropometric IPD**（推薦，限 person）
3. **M3 + M10 組合**（候選）— M10 self-calibrate f → 餵 M3 推 Z

---

## A 組關鍵 insight（給整合者）

1. **R5/R6 任務本質是 pixel 距離**：絕大多數經典 CV 法是「pixel → mm」換算，但 R5/R6 要的就是 pixel 距離本身 → 不需 calibration / reference → M6 範式天然對齊。

2. **「無 reference object」是 hard constraint**：M1, M2, M8, M9 全部一票否決。

3. **「無相機 intrinsics」kill Zhang calibration**：M4 需 multiple checkerboard pose，COCO 單張無法事後 calibrate；VP-based self-calibration (M10) 是唯一補救路徑但室內穩定度待驗。

4. **「貓無 anthropometric prior」是 cross-instance scale 痛點**：M7 對人強，但 R6 跨 instance（人眼-貓眼）無法 propagate scale（不同深度）。建議 R6 純 pixel-space，避免 forced metric。

5. **A 組缺「深度估計」面向**：Single-view depth（MiDaS、DPT、Marigold、Depth Anything）可補 M3 缺 Z 的痛點，預期 B 組會涵蓋。
