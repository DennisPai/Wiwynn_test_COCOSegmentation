# 模型選擇與評估標準（R7）

> 對應 Wiwynn 需求第 5 條：「解釋使用什麼 AI 模型，為什麼，評估標準公式是什麼」。本文件涵蓋全 pipeline 7 個模型：YOLOv8x-seg（R3）→ Hybrid Keypoint（YOLOv8m-pose + Haar + anatomical，R4 keypoint）→ SAM 2.1（R4 mask 可視化）→ Quad-Depth（M1' UniDepth / M2' Depth-Anything V2 / M3' Metric3D v2 / M4' ZoeDepth，R5/R6 量測）。

---

## 1. 為什麼選 YOLOv8x-seg 做 R3 動物 + 人類輪廓 Segmentation

### 1.1 候選對比

| 模型 | 來源 | COCO mask AP | CPU/單張 | License | 部署複雜度 |
|---|---|---|---|---|---|
| **YOLOv8x-seg** | Ultralytics 2023 (Glenn Jocher et al., GitHub >40k stars) | 43.4 | ~1.9 s | AGPL-3.0 | 1（`pip install ultralytics`）|
| Mask R-CNN R50-FPN | He et al. ICCV 2017 *Mask R-CNN* arXiv:1703.06870 | 37.5 | ~3.0 s | Apache 2.0 | 2（detectron2）|
| Mask2Former Swin-L | Cheng et al. CVPR 2022 arXiv:2112.01527 | 50.1 | ~4.1 s | CC-BY-NC（商用受限）| 3（mmdetection）|

**選用理由**：在「COCO 預訓練完整度 / 推論速度 / License / 整合複雜度」四個維度平衡最佳。YOLOv8x-seg COCO 80 類涵蓋本任務全部 instance（class 0 person + class 15 cat + class 16 dog + class 14/17–23 八種動物），43.4 mAP 對單張代表性圖片已足夠；Mask2Former 雖更高 AP 但商用 License 受限，Mask R-CNN AP 較低。

### 1.2 評估標準公式（R3）

**Mask IoU**（per-instance）：

```
IoU(c) = |pred_c ∩ gt_c| / |pred_c ∪ gt_c|
```

**mIoU**（per-class 平均）：

```
mIoU = (1/C) · Σ_c IoU(c)
```

**COCO Mask mAP**（10 個 IoU threshold 平均）：

```
mAP@IoU=t = AP at IoU threshold t,   t ∈ {0.50, 0.55, ..., 0.95}
mAP       = (1/10) · Σ_t mAP@IoU=t
```

**Boundary IoU @ d 像素**（對小物件邊界精度敏感，Cheng et al. CVPR 2021 *Boundary IoU* arXiv:2103.16562）：

```
pred_b = pred ∩ { x : dist(x, ∂pred) ≤ d }
gt_b   = gt   ∩ { x : dist(x, ∂gt)   ≤ d }
Boundary IoU(d) = |pred_b ∩ gt_b| / |pred_b ∪ gt_b|
```

### 1.3 後處理：Class-Specific NMS Dedup

YOLOv8 內建 NMS 偶有同類別重複偵測（413395 raw 結果含 2 個 person bbox conf=0.40 都通過內建 NMS）。本專案加 class-specific NMS dedup（IoU > 0.5 → 保留高 conf）：

```python
for each class c:
    sort detections by conf desc
    for i in range(N):
        for j in range(i + 1, N):
            if bbox_iou(d_i, d_j) > 0.5:
                drop d_j
```

413395 實證：4 raw detection → dedup 後 **3 instances**（1 person + 2 cats），完整對應 R2「≥ 2 隻動物」需求。

---

## 2. 為什麼選 Hybrid Keypoint Detector 做 R4 眼睛 keypoint

### 2.1 為什麼是 Hybrid（不是一條龍）

我們在 round 1（design v1）一開始選 ViTPose++ MoE head（Xu et al. TPAMI 2023）做「一條龍人 + 動物 keypoint」，但實證對 413395 黑色側面貓 cat#1 失敗（兩眼 keypoint 重疊、R5=10.6 px 視覺明顯錯誤）— 屬於 AP-10K head 的 OOD 場景（design v1 §10 預警過）。

Round 2 起切換為 **物種特化 routing**：

| Detector | Person | Cat | Dog |
|---|---|---|---|
| **YOLOv8m-pose**（COCO 17-kp）| ✅ SOTA | ❌ 不訓練動物 | ❌ |
| ViTPose++ AP-10K base | ⚠️ 仍可跑但被 YOLOv8m-pose 取代 | ⚠️ OOD 偏鼻吻 10-50 px | ⚠️ 同 |
| Florence-2 phrase grounding `"eye"` | ❌ part-level 召回近 0 | ❌ | ❌ |
| **Haar `frontalcatface`** | ❌ 對人臉無效 | ✅ 80-90% frontal cat face | ❌ 無 dog cascade |

→ 採 **Hybrid Keypoint Detector**：person → YOLOv8m-pose、cat → Haar + anatomical individual perspective。

### 2.2 Person → YOLOv8m-pose

**Paper / Project**：

- *YOLO by Ultralytics*（YOLOv8 family）— Glenn Jocher, Ayush Chaurasia, Jing Qiu, 2023.
- GitHub: https://github.com/ultralytics/ultralytics（>40k stars）
- 輸出 17 個 COCO human keypoints（COCO format kp 0=nose, 1=L_Eye, 2=R_Eye, 3=L_Ear, 4=R_Ear, …）

**抽取邏輯**：

```
keypoint = YOLOv8m-pose(image, conf=0.25)
L_eye    = (kp[1].x, kp[1].y),  conf_L = kp[1].conf
R_eye    = (kp[2].x, kp[2].y),  conf_R = kp[2].conf

filter:
  conf < 0.20            → reject
  keypoint ∉ instance bbox → reject
  bbox IoU(YOLOv8m-pose person bbox, YOLOv8x-seg person bbox) < 0.30 → reject
```

**評估標準（學術界 standard）— OKS（Object Keypoint Similarity）**：

```
OKS = Σ_i [ exp(- d_i² / (2 · s² · κ_i²)) · δ(v_i > 0) ] / Σ_i δ(v_i > 0)
```

其中 `d_i`：predicted vs GT keypoint 像素距離；`s = √(bbox_w · bbox_h)`：object scale；`κ_i`：keypoint-specific sigma（COCO eye = 0.025）；`v_i`：visibility flag。

**mAP @ OKS = {0.50, 0.55, …, 0.95}**：COCO Keypoint Challenge 標準。

**PCK@τ**：predicted keypoint 落在 GT ±τ·head_diag 內的比例。

**驗證證據（paper-reported）**：YOLOv8m-pose COCO val AP @ OKS ≈ 70–75（mid-size variant 公開 benchmark），用 COCO train2017 pre-trained，>40k GitHub stars 工業驗證。

### 2.3 Cat → OpenCV Haar `frontalcatface` + Anatomical Prior

**Paper / Project**：

- Paul Viola, Michael Jones, *Rapid Object Detection using a Boosted Cascade of Simple Features*, **CVPR 2001**. DOI: 10.1109/CVPR.2001.990517. Google Scholar 引用 **35,000+**。
- OpenCV 內建 `haarcascade_frontalcatface.xml`（`cv2.data.haarcascades`）。
- 解剖學 prior 參考 M.E. Peterson *Anatomy of the Domestic Cat* Saunders 教科書（face 上半 40% 高度、左右 1/3 與 2/3 位置）。

**抽取邏輯**（individual perspective v3 — 個體自身視角）：

```
face_bbox = cv2.CascadeClassifier("haarcascade_frontalcatface.xml")
                .detectMultiScale(cat_crop, scaleFactor=1.05,
                                   minNeighbors=2, minSize=(20, 20))
fx, fy, fw, fh = max(face_bbox, key=area)        # 取最大臉

L_eye = (face_x + 0.67 · fw, face_y + 0.40 · fh) # 個體自身左眼
R_eye = (face_x + 0.33 · fw, face_y + 0.40 · fh) # 個體自身右眼
```

**為什麼 L = 0.67·fw、R = 0.33·fw**：依「個體視角」（individual perspective），個體**自己的**左眼在影像 x 大的一側、右眼在影像 x 小的一側（觀察者站在貓前，貓的左/右眼跟觀察者鏡像）。round 2 → round 3 已嚴格驗證此 convention。

**Haar 失敗時 fallback**：以 cat bbox 上半 50%（`fx=0, fy=0, fw=bbox_w, fh=bbox_h·0.5`）作為臉部 ROI，conf 由 0.85 降到 0.25 標 `anatomical_prior_from_cat_bbox_upper_half`。

**評估標準**：同 person — OKS / PCK@τ。動物 keypoint 評估用 AP-10K benchmark（Yu et al. NeurIPS 2021 D&B arXiv:2108.12617）的 keypoint sigma 規範。

**驗證證據**：

- Viola-Jones 2001 CVPR：cat face frontal AP ~80–90%（OpenCV 內建貓臉 cascade 驗證集）。
- 個體自身視角的解剖學 prior 33%/67% × 40%：對 413395 兩隻 frontal-ish 貓在 round 3 視覺驗證通過。

### 2.4 為什麼 Hybrid 而不是純 ViTPose++

ViTPose++ MoE head（Xu et al. TPAMI 2023 arXiv:2212.04246）能涵蓋人 + AP-10K 動物，但對 **413395 cat#1 黑色側面貓** round 1 實證偏鼻吻、雙眼 keypoint 重疊（R5 = 10.6 px 視覺明顯錯誤）。OOD 風險高、且部署需 mmpose + ViTPose++ checkpoint 較重；YOLOv8m-pose（人）+ Haar+anatomical（貓）的部署更輕量、更穩定，round 3 onward 視覺一致。

---

## 3. 為什麼選 SAM 2.1 hiera tiny 做 R4 眼睛 Mask 可視化

### 3.1 Paper / Project

- Alexander Kirillov et al., *Segment Anything*, **ICCV 2023**. arXiv:2304.02643. SA-1B 1.1B masks 訓練。
- Nikhila Ravi et al., *SAM 2: Segment Anything in Images and Videos*, **ICLR 2025**. arXiv:2408.00714.
- HuggingFace ID：`facebook/sam2.1-hiera-tiny`
- GitHub: https://github.com/facebookresearch/sam2（>15k stars）

### 3.2 為什麼選 hiera tiny（不是 large）

- **眼睛是小物件**（人眼 ~25-35 px²、貓眼 ~5-15 px²），tiny 對小 mask 召回足夠且 CPU 跑得動。
- **Promptable**（point / box prompt）：能用 hybrid keypoint 當 prompt。
- 整合難度低：transformers `Sam2Model + Sam2Processor` 接口。

### 3.3 Stage 2 Prompt 策略（design v3 / round 3 preserved）

| Instance | Prompt 組合 |
|---|---|
| Person | box（kp ± 8 px）+ point=keypoint label 1 + bridge_point label 0（鼻樑作 negative，避免眼鏡圈 mask collapse）|
| Cat（大臉 face_bbox 可用）| ROI 2× zoom（face_bbox margin 20%）+ box（kp ± 4×2 px in 2×）+ point=keypoint label 1 |
| Cat（fallback）| 同上但 ROI = cat bbox 上半 |

**Mask area cap**（避免 mask 漂到整張臉）：

```
person_eye_area ≤ 800 px²
cat_big_eye_area ≤ 400 px²       # 較大那隻貓
cat_small_eye_area ≤ 200 px²     # 較小那隻貓
```

**Centroid drift sanity**：mask 質心離 keypoint > bbox_side · 0.10 即拒絕。

### 3.4 評估標準（Mask）

**Mask IoU**（per eye instance）：

```
IoU = |M_pred ∩ M_gt| / |M_pred ∪ M_gt|
```

**Boundary IoU @ d 像素**（小物件敏感，Cheng et al. CVPR 2021）：公式同 §1.2。

**Centroid stability**：

- assert `c_x, c_y ∈ M_e`（質心必落在 mask 內）
- 對 mask 加 Gaussian perturbation 後 centroid drift 應 < 1 pixel

### 3.5 驗證證據（paper-reported）

| Benchmark | Metric | 結果 | 來源 |
|---|---|---|---|
| SAM zero-shot COCO | mIoU | **77.9** | Kirillov 2023 ICCV |
| SAM 2 zero-shot COCO | mIoU | **80.5** | Ravi 2025 ICLR |
| SAM training dataset | SA-1B | 1.1B masks | Kirillov 2023 |
| SAM Google Scholar 引用 | — | >4,000 | — |
| SAM 2 GitHub stars | — | >15,000 | — |

### 3.6 紀律（design v3 §3 / §8）

**SAM mask 僅用於 Stage 2 可視化、不參與 R5/R6 距離計算**。距離 100% 由 4 個 depth method 對 hybrid keypoint 位置做 3D back-projection 算出。

---

## 4. 為什麼選 Quad-Depth 4 Method 做 R5/R6 量測

### 4.1 為什麼換成 4 個 monocular metric depth model

Design v1 / v2 嘗試過 pixel 距離（M1' Hybrid Keypoint Euclidean）+ mask centroid（M2' SAM Mask Centroid）+ 公尺距離（M3' UniDepth）的三方法 hybrid，但單位不統一（pixel vs 公尺）— 懷特 2026-05-25 03:50 Discord 嚴令：「我要 UniDepth + DA-V2 + Metric3D v2 + ZoeDepth」（design v3 quad-depth addendum）。理由：

1. **統一公尺單位**，跨方法直接比較。
2. 4 個 underlying algorithm 真正獨立（self-intrinsic / DPT-foundation / canonical-transform / relative+metric bin），cross-validation 有意義。
3. 全 paper-backed（CVPR 2024、NeurIPS 2024、arXiv 2404、arXiv 2302）。

### 4.2 4 Method underlying algorithm 對照表

| Method | Underlying algorithm | Intrinsic 來源 | Paper venue / year |
|---|---|---|---|
| **M1' UniDepth** | Self-predict camera intrinsic + pseudo-spherical decomposition + metric depth | self-predicted | CVPR 2024 |
| **M2' Depth-Anything V2** | DPT-style decoder + foundation-scale data distillation（62M+ unlabeled real + 595K synthetic）+ metric variant fine-tuned on Indoor (Hypersim) / Outdoor (Virtual KITTI) | EXIF / default focal | NeurIPS 2024 |
| **M3' Metric3D v2** | Canonical camera space transformation + scale recovery + monocular geometric foundation | canonical camera transform | arXiv 2024/04 |
| **M4' ZoeDepth** | MiDaS-style relative depth backbone + lightweight metric bin head + zero-shot transfer | EXIF / default focal | arXiv 2023/02 |

4 個方法獨立 → cross-method consensus（median ± σ ± 95% LoA）作為共識估計。

### 4.3 各 Method paper-backed 完整引用

#### M1' UniDepth

- **論文**：Luigi Piccinelli, Yung-Hsu Yang, Christos Sakaridis, Mattia Segu, Siyuan Li, Luc Van Gool, Fisher Yu, *UniDepth: Universal Monocular Metric Depth Estimation*, **CVPR 2024**. arXiv:2403.18913 — https://arxiv.org/abs/2403.18913
- **V2**：arXiv:2502.20110 — https://arxiv.org/abs/2502.20110
- **GitHub**：https://github.com/lpiccinelli-eth/UniDepth（>1.3k stars）
- **HuggingFace**：`lpiccinelli/unidepth-v2-vitl14`

#### M2' Depth-Anything V2

- **論文**：Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, Hengshuang Zhao, *Depth Anything V2*, **NeurIPS 2024**. arXiv:2406.09414 — https://arxiv.org/abs/2406.09414
- **V1**：arXiv:2401.10891
- **GitHub**：https://github.com/DepthAnything/Depth-Anything-V2（>14k stars）
- **HuggingFace**：`depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf`（fine-tuned 在 Hypersim indoor）

#### M3' Metric3D v2

- **論文 v1**：Wei Yin, Chi Zhang, Hao Chen, Zhipeng Cai, Gang Yu, Kaixuan Wang, Xiaozhi Chen, Chunhua Shen, *Metric3D: Towards Zero-shot Metric 3D Prediction from A Single Image*, **ICCV 2023**. arXiv:2307.10984
- **論文 v2**：Mu Hu, Wei Yin, Chi Zhang, Zhipeng Cai, Xiaoxiao Long, Hao Chen, Kaixuan Wang, Gang Yu, Chunhua Shen, Shaojie Shen, *Metric3D v2*, **arXiv 2024/04**. arXiv:2404.15506 — https://arxiv.org/abs/2404.15506
- **GitHub**：https://github.com/YvanYin/Metric3D（>1.7k stars）
- **Checkpoint**：`JUGGHM/Metric3D` 1.53 GB ViT-Large（torch.hub `YvanYin/Metric3D` 拉）

#### M4' ZoeDepth

- **論文**：Shariq Farooq Bhat, Reiner Birkl, Diana Wofk, Peter Wonka, Matthias Müller, *ZoeDepth: Zero-shot Transfer by Combining Relative and Metric Depth*, **arXiv 2023/02**. arXiv:2302.12288 — https://arxiv.org/abs/2302.12288
- **GitHub**：https://github.com/isl-org/ZoeDepth（>2k stars）
- **HuggingFace**：`Intel/zoedepth-nyu-kitti`（NYU + KITTI head）

### 4.4 評估標準公式（depth metric — 所有 4 method 共用）

**Absolute Relative Error**：

```
AbsRel = (1/N) · Σ_i |z_pred_i − z_gt_i| / z_gt_i
```

**δ < threshold accuracy**（standard `τ ∈ {1.25, 1.25², 1.25³}`）：

```
δ_τ = (1/N) · | { i : max(z_pred_i / z_gt_i, z_gt_i / z_pred_i) < τ } |
```

**RMSE / RMSE_log**：

```
RMSE     = √( (1/N) · Σ_i (z_pred_i − z_gt_i)² )
RMSE_log = √( (1/N) · Σ_i (log z_pred_i − log z_gt_i)² )
```

**Focal F1**（自預測 intrinsic 精度，UniDepth 額外 metric）：UniDepth 原 paper 自報。

### 4.5 驗證證據（paper-reported metric）

| Method | NYU Depth v2 δ<1.25 | KITTI δ<1.25 | NYU AbsRel | KITTI AbsRel | Google Scholar 引用 |
|---|---|---|---|---|---|
| M1' UniDepth | **0.987** | **0.972** | — | — | >100 |
| M2' Depth-Anything V2 | **0.979** (giant) | — | **0.045** (giant) | **0.074** | >500 |
| M3' Metric3D v2 | **0.989** | **0.985** | **0.045** | **0.058** (giant) | >200 |
| M4' ZoeDepth | **0.955** | **0.971** | **0.075** | **0.057** | >700 |

### 4.6 為什麼 4 method 都適合 413395

| 條件 | M1' UniDepth | M2' DA-V2 | M3' Metric3D v2 | M4' ZoeDepth |
|---|---|---|---|---|
| 單張未校準 RGB | ✅ self-predict K | ⚠️ 需粗估 K | ✅ canonical transform | ⚠️ 需粗估 K |
| 居家室內訓練分布內 | ✅ | ✅ Hypersim indoor variant | ✅ | ✅ NYU head |
| Metric 公尺直出 | ✅ | ✅ metric variant | ✅ | ✅ |
| zero-shot（不訓練）| ✅ | ✅ | ✅ | ✅ |
| 對未知 intrinsic robust | ✅✅✅（不需任何 input）| ⚠️ default focal=max(W,H)| ✅✅（canonical transform）| ⚠️ default focal=max(W,H)|

對 413395（單張 COCO val2017、EXIF 通常被 strip、居家室內）→ M1' / M3' 在 intrinsic 處理上最佳，M2' / M4' 用 default focal=max(W,H) 作為合理替代。

---

## 5. 評估標準總表

| 任務 | 模型 | 評估標準公式（學術 standard）|
|---|---|---|
| R3 動物輪廓 segmentation | YOLOv8x-seg | IoU, mIoU, COCO Mask mAP@[0.5:0.95], Boundary IoU@d |
| R4 person 眼睛 keypoint | YOLOv8m-pose | OKS, mAP@OKS, PCK@τ |
| R4 cat 眼睛 keypoint | Haar + anatomical prior | OKS, PCK@τ（AP-10K eye sigma 規範）|
| R4 eye mask 可視化 | SAM 2.1 hiera tiny | Mask IoU, Boundary IoU@d, Centroid stability |
| R5 / R6 距離（4 method）| UniDepth / DA-V2 / Metric3D v2 / ZoeDepth | AbsRel, δ<1.25, RMSE, RMSE_log（depth metric）|
| Cross-method consensus | quad-depth ensemble | Median ± σ ± 95% LoA（Bland-Altman 概念延伸 n=4 methods）|

---

## 6. 紀律：禁 Fallback 黑魔法（design v3 §8）

- 任 1 個 depth network 失敗 → 標 `status="depth_estimation_failed"`，**不用其他 method 補洞**。
- `z(u,v) ≤ 0` 或 `NaN` → 該 entry 標 `status="depth_invalid_at_keypoint"`。
- SAM mask 失敗 → 該 eye 留 None，**不退化為 keypoint 取代距離計算**（v1 舊版 M2 fallback 黑魔法已嚴禁）。
- summary.json 每 entry 含明確 status field。

實證 413395：M3' Metric3D v2 第一次跑時遇到 CUDA hardcode（`mono/model/decode_heads/RAFTDepthNormalDPTDecoder5.py:795,850` 寫死 `device="cuda"`），CPU-only 環境拋 `RuntimeError`，當下 sub-agent 誠實標 `status="inference_failed"` 寫進 summary；patch 後重跑全 4 method status="ok" 全綠。

---

**版本**：v6 quad-depth final（2026-05-25 對齊 design v3 + round 4 實證）
