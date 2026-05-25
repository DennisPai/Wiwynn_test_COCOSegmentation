# Design — 3 Paper-Backed 方法論

**狀態**：approved by main（2026-05-25 02:50）
**Owner**：大總管（白）+ Phase 1 兩個 research agent
**前置**：`proposal.md`、`findings_A.md`（10 個經典 CV 候選）、`findings_B.md`（16 個 DL 候選）

---

## 1. 為什麼選這 3 個

### 1.1 篩選原則

由 proposal §3 制定 4 條 hard requirements：
1. **paper / project source** 完整（標題 + 作者 + 年份 + DOI/URL）
2. **適用 413395 場景**（單張未校準 RGB + 無 GT + 多 instance）
3. **三要素完備**（量測公式 + 評估公式 + 驗證證據）
4. **方法獨立性**（underlying principle 不同，不能都是同範式變種）

### 1.2 最終 3 方法

| # | 方法名 | Underlying principle | 來源 paper | 主推 R5 / R6 |
|---|---|---|---|---|
| **M1'** | **ViTPose++ Keypoint Pixel Distance** | Top-down 2D keypoint heatmap argmax + Euclidean | Xu et al. TPAMI 2023 + AP-10K Yu et al. NeurIPS 2021 D&B | R5/R6 字面像素距離 |
| **M2'** | **SAM Mask Centroid Pixel Distance** | Promptable instance segmentation + mask pixel statistics（Cellpose 範式）| Stringer et al. Nature Methods 2021 + Kirillov et al. SAM ICCV 2023 + Ravi et al. SAM 2 ICLR 2025 | R5/R6 像素 + 像素級驗證 |
| **M3'** | **UniDepth Monocular Metric 3D Distance** | Single-image dense metric depth + self-predicted camera intrinsic + 3D back-projection | Piccinelli et al. CVPR 2024 | R5/R6 真實公尺距離（無需相機 calibration）|

### 1.3 為什麼 underlying principle 完全獨立

| 維度 | M1' Keypoint | M2' Mask | M3' Depth |
|---|---|---|---|
| 輸入特徵 | 2D image | 2D image | 2D image |
| 中介產出 | (x, y) point | binary pixel set | dense depth map z(u,v) |
| 距離計算 | 兩點 Euclidean | 兩 centroid Euclidean | 3D back-project Euclidean |
| 評估 metric | OKS / mAP | IoU / Boundary IoU | AbsRel / δ<1.25 |
| 失敗模式 | 遮擋導致 keypoint hidden | 眼睛太小 mask 切失敗 | 室內遮擋導致 depth 不穩 |

任 1 個失敗，另 2 個可獨立驗證 → cross-method validation。

### 1.4 被淘汰方法（一票否決原因）

| 方法 | 否決原因 |
|---|---|
| Reference-Object Scaling (PyImageSearch) | 413395 無 known-size reference |
| Credit Card / Coin scaling | 同上 |
| AprilTag / ArUco | passive 拍照無 marker |
| Zhang Camera Calibration 2000 | 需 multi-pose checkerboard，COCO 單張無法事後 calibrate |
| Single View Metrology (Criminisi 系列) | 懷特明令禁用 |
| Single View Metrology in the Wild (Zhu 2020) | 主打 outdoor with horizon，413395 室內 |
| MiDaS / DPT / Marigold | 被 UniDepth + Depth-Anything V2 取代（UniDepth 唯一 self-predict intrinsic）|
| OpenPose / HRNet | 不偵測動物 keypoint，被 ViTPose++ MoE head 取代 |
| MediaPipe FaceMesh | 只 human face；M1' 已涵蓋人眼 keypoint |
| DeepLabCut | 需自訓練，非 zero-shot |
| PIFu / ECON | 殺雞用牛刀；3D human reconstruction 不必要 |
| NeRF / 3D Gaussian | 需多視角，無解 |

---

## 2. Method 1: ViTPose++ Keypoint-based Pixel Distance

### 2.1 來源 paper（兩篇 + AP-10K dataset paper）

- **論文 v1**: *ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation*, Yufei Xu, Jing Zhang, Qiming Zhang, Dacheng Tao, **NeurIPS 2022**. arXiv:2204.12484. URL: https://arxiv.org/abs/2204.12484
- **論文 v2**: *ViTPose++: Vision Transformer for Generic Body Pose Estimation*, Yufei Xu et al., **TPAMI 2023**. arXiv:2212.04246. URL: https://arxiv.org/abs/2212.04246
- **AP-10K dataset**: *AP-10K: A Benchmark for Animal Pose Estimation in the Wild*, Hang Yu, Yufei Xu, Jing Zhang, Wei Zhao, Ziyu Guan, Dacheng Tao, **NeurIPS 2021 Datasets & Benchmarks**. arXiv:2108.12617. URL: https://arxiv.org/abs/2108.12617
- **GitHub**: https://github.com/ViTAE-Transformer/ViTPose（>1.5k stars）

### 2.2 量測公式

對 instance k，由 ViTPose++ MoE head 取得 keypoint：
- Person head（COCO 17 keypoints）：`kp[1] = left_eye, kp[2] = right_eye`
- Animal head（AP-10K 17 keypoints）：`kp[0] = L_Eye, kp[1] = R_Eye`

**R5 同 instance 雙眼距離**：
```
d_R5(k) = √((x_L^k - x_R^k)² + (y_L^k - y_R^k)²)
```

**R6 跨 instance 右眼距離**（i, j 為兩 instance）：
```
d_R6(i, j) = √((x_R^i - x_R^j)² + (y_R^i - y_R^j)²)
```

對 413395（3 instances）→ R6 共 C(3,2) = 3 對。

### 2.3 評估標準公式（學術界 standard）

**OKS（Object Keypoint Similarity）**：
```
OKS = Σ_i [exp(-d_i² / (2 s² k_i²)) · δ(v_i > 0)] / Σ_i δ(v_i > 0)
```
- d_i：predicted vs GT keypoint 像素距離
- s：bbox area scale = √(bbox_w · bbox_h)
- k_i：keypoint-specific sigma（COCO eye = 0.025；AP-10K eye 同等級）
- v_i：visibility flag

**mAP @ OKS=0.50:0.05:0.95**（COCO Keypoint Challenge standard）

**PCK@τ**：predicted keypoint 落在 GT ±τ·head_diag 內的比例。

### 2.4 驗證證據（paper 報告）

| Benchmark | Metric | ViTPose++ 結果 | 來源 |
|---|---|---|---|
| COCO test-dev | AP @ OKS | **81.1**（當時 SOTA）| TPAMI 2023 |
| MS COCO val | AP @ OKS | **80.9** | TPAMI 2023 |
| AP-10K val（17 animal classes 含 cat）| AP @ OKS | **78.4** | TPAMI 2023 |
| APT-36K val | AP @ OKS | **81.5** | TPAMI 2023 |
| Google Scholar 引用 | -- | >700 | -- |

### 2.5 對 413395 適用度

- ✅ 同時 cover 人 + 貓 keypoint（MoE head）
- ✅ AP-10K 含 cat family 訓練資料
- ✅ R5 / R6 字面要求都直接出像素座標差
- ⚠️ AP-10K eye keypoint 是「眼睛中心」非「瞳孔」（合理近似）
- ⚠️ 多 cat 同時偵測時需 top-down + bbox-level 分離

**適用度：5/5**

---

## 3. Method 2: SAM Mask Centroid Pixel Distance

### 3.1 來源 paper（3 篇）

- **核心範式**：Stringer, C., Wang, T., Michaelos, M. et al. *Cellpose: a generalist algorithm for cellular segmentation*, **Nature Methods 18, 100–106 (2021)**. DOI: 10.1038/s41592-020-01018-x. URL: https://www.nature.com/articles/s41592-020-01018-x
- **Segmentation 工具 1**: Alexander Kirillov et al., *Segment Anything*, **ICCV 2023**. arXiv:2304.02643. URL: https://arxiv.org/abs/2304.02643
- **Segmentation 工具 2**: Nikhila Ravi et al., *SAM 2: Segment Anything in Images and Videos*, **ICLR 2025**. arXiv:2408.00714. URL: https://arxiv.org/abs/2408.00714
- **GitHub**: 
  - https://github.com/MouseLand/cellpose（>14k stars，Nature Methods rangking method）
  - https://github.com/facebookresearch/sam2（>15k stars）

### 3.2 量測公式

對眼睛 mask M_e（binary H×W matrix），定義：

**Mask area**：
```
A = Σ_{(x,y)} 1[M_e(x,y) = True]
```

**Mask centroid**（pixel-space center of mass）：
```
c_x = (1/A) Σ_{(x,y) ∈ M_e} x
c_y = (1/A) Σ_{(x,y) ∈ M_e} y
```

numpy 等價：`c = np.argwhere(mask).mean(axis=0)[::-1]`（y, x → x, y）

**R5 同 instance 雙眼距離**：
```
d_R5(k) = √((c_L_x^k - c_R_x^k)² + (c_L_y^k - c_R_y^k)²)
```

**R6 跨 instance 右眼距離**：
```
d_R6(i, j) = √((c_R_x^i - c_R_x^j)² + (c_R_y^i - c_R_y^j)²)
```

### 3.3 評估標準公式

**Mask IoU**（per-instance）：
```
IoU = |M_pred ∩ M_gt| / |M_pred ∪ M_gt|
```

**Boundary IoU @ d 像素**（對小物件如眼睛敏感）：
```
M_pred_b = M_pred ∩ {x : dist(x, ∂M_pred) ≤ d}
M_gt_b   = M_gt   ∩ {x : dist(x, ∂M_gt) ≤ d}
Boundary IoU(d) = |M_pred_b ∩ M_gt_b| / |M_pred_b ∪ M_gt_b|
```

**AP @ IoU = 0.5, 0.75, 0.5:0.95**（COCO Mask AP standard）

**Centroid stability**（mask 質量 sanity）：
- assert `c_x, c_y ∈ M_e`（質心必落在 mask 內）
- 對 mask 加 Gaussian perturbation 後 centroid drift 應 < 1 pixel

### 3.4 驗證證據

| Benchmark | Metric | 結果 | 來源 |
|---|---|---|---|
| Cellpose specialized cyto2 | AP @ IoU=0.5 | **0.74-0.88** | Stringer 2021 Nat Methods |
| SAM zero-shot COCO | mIoU | **77.9** | Kirillov 2023 ICCV |
| SAM 2 zero-shot COCO | mIoU | **80.5** | Ravi 2025 ICLR |
| Cellpose Google Scholar 引用 | -- | **>5,000** | -- |
| SAM Google Scholar 引用 | -- | **>4,000** | -- |
| Cellpose GitHub stars | -- | >14k | -- |
| SAM training dataset | -- | SA-1B（1.1B masks）| Kirillov 2023 |

### 3.5 對 413395 適用度

- ✅ 單位天然 pixel（與 R5/R6 對齊）
- ✅ 不需 reference / calibration / marker
- ✅ Promptable（point / bbox prompt）對眼睛這種小物件友善
- ⚠️ 眼睛太小時（cat #2 眼睛只有 ~5×5 px）SAM 可能切失敗 → 必須誠實標 fail，**禁止 fallback 到 keypoint**（這次嚴格禁止舊版 M2 的 fallback 黑魔法）

**適用度：4/5**

---

## 4. Method 3: UniDepth Monocular Metric 3D Distance

### 4.1 來源 paper

- **論文 v1**: *UniDepth: Universal Monocular Metric Depth Estimation*, Luigi Piccinelli, Yung-Hsu Yang, Christos Sakaridis, Mattia Segu, Siyuan Li, Luc Van Gool, Fisher Yu, **CVPR 2024**. arXiv:2403.18913. URL: https://arxiv.org/abs/2403.18913
- **論文 v2**: *UniDepthV2*, Piccinelli et al., 2025. arXiv:2502.20110. URL: https://arxiv.org/abs/2502.20110
- **GitHub**: https://github.com/lpiccinelli-eth/UniDepth（>1.3k stars）

### 4.2 量測公式

UniDepth 為單張影像 I 預測 dense metric depth map `z(u, v)`（單位：公尺）+ self-predicted camera intrinsic `K̂`。

對 keypoint p = (u, v)，3D back-projection：
```
P = z(u, v) · K̂⁻¹ · [u, v, 1]ᵀ
```

或用 UniDepth pseudo-spherical 形式：
```
P(u, v) = z(u, v) · r̂(u, v)
```
其中 `r̂(u, v)` 為 model 自己預測的 unit ray direction。

**R5 同 instance 雙眼 3D 距離（公尺）**：
```
dist_R5_3D(k) = ‖P_L^k - P_R^k‖₂
```

**R6 跨 instance 右眼 3D 距離（公尺）**：
```
dist_R6_3D(i, j) = ‖P_R^i - P_R^j‖₂
```

### 4.3 評估標準公式（學術界 standard）

**Absolute Relative Error**：
```
AbsRel = (1/N) Σ |z_pred - z_gt| / z_gt
```

**δ < threshold accuracy**（standard 用 1.25, 1.25², 1.25³）：
```
δ_τ = (1/N) · |{(u,v) : max(z_pred/z_gt, z_gt/z_pred) < τ}|
```

**RMSE / RMSE_log**：
```
RMSE     = √((1/N) Σ (z_pred - z_gt)²)
RMSE_log = √((1/N) Σ (log z_pred - log z_gt)²)
```

**Focal length F1**（self-predicted intrinsic 精度）：UniDepth 額外 metric。

### 4.4 驗證證據

| Benchmark | Metric | UniDepth 結果 | 來源 |
|---|---|---|---|
| Zero-shot NYU Depth v2 | δ < 1.25 | **0.987** | CVPR 2024 |
| Zero-shot KITTI | δ < 1.25 | **0.972** | CVPR 2024 |
| 10 個 unseen datasets | 各 metric | **全 SOTA** | CVPR 2024 |
| Google Scholar 引用 | -- | >100 | -- |
| 自家 intrinsic prediction | Focal F1 | 高 | CVPR 2024 |

### 4.5 對 413395 適用度

- ✅ **完全不需要相機 intrinsic**（self-predict）— 完美對應「無 camera intrinsic」任務條件
- ✅ Metric depth zero-shot（不需訓練）
- ✅ 居家室內為訓練分布內
- ✅ R5 / R6 都可從 pixel-space 升級到 3D 公尺
- ⚠️ Affine 模糊不存在（UniDepth 是 metric 不是 disparity），但仍需報告 absolute error 限制
- ⚠️ 部署需 PyTorch + GPU 較好（CPU 也可跑但慢）

**適用度：5/5**

---

## 5. 對 413395 整合 Pipeline

```
COCO val2017 413395.jpg
  ↓
[Step 0] YOLOv8x-seg（COCO 80 類） + class-specific NMS dedup（IoU > 0.5）
  ↓ 3 instances: 1 person + 2 cats（bbox + mask）
  ↓
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│ M1' ViTPose++    │  │ M2' SAM 2 Mask  │  │ M3' UniDepth     │
│ (keypoint)        │  │ (mask centroid)  │  │ (3D depth)       │
└──────────────────┘  └──────────────────┘  └──────────────────┘
       │                       │                       │
       │ R5/R6 pixel           │ R5/R6 pixel           │ R5/R6 metric
       │ (Euclidean kp)        │ (Euclidean centroid)  │ (3D back-project)
       ↓                       ↓                       ↓
   summary.json （3 方法 × R5(3) + R6(3) = 9 + 9 = 18 數字）
       ↓
   outputs/stages/ 共 8 張 overlay（Stage 1-4）：
     - stage1_contour_segmentation.jpg（R3 YOLOv8x-seg 三 instance）
     - stage2_eye_segmentation.jpg（R4 SAM 2 六 eye mask，左右眼分色）
     - stage3_r5_intra_eye_distance_M1prime.jpg（M1' keypoint）
     - stage3_r5_intra_eye_distance_M2prime.jpg（M2' mask centroid）
     - stage3_r5_intra_eye_distance_M3prime.jpg（M3' UniDepth 3D）
     - stage4_r6_inter_right_eye_distance_M1prime.jpg
     - stage4_r6_inter_right_eye_distance_M2prime.jpg
     - stage4_r6_inter_right_eye_distance_M3prime.jpg
```

---

## 6. 工作階段（Stage）對應 Wiwynn 6 條需求

| Stage | Wiwynn 需求 | Pipeline 步驟 | 主要模型 | Overlay 檔名 |
|---|---|---|---|---|
| **Stage 1** | R3 動物 + 人類輪廓 segmentation | YOLOv8x-seg + class NMS | YOLOv8x-seg | `stage1_contour_segmentation.jpg` |
| **Stage 2** | R4 動物眼睛 segmentation | SAM 2 promptable point prompt | SAM 2.1 hiera tiny | `stage2_eye_segmentation.jpg` |
| **Stage 3** | R5 同 instance 雙眼距離 | M1' / M2' / M3' 三方法各算 | ViTPose++ / SAM / UniDepth | `stage3_r5_intra_eye_distance_<method>.jpg` × 3 |
| **Stage 4** | R6 跨 instance 右眼距離 | M1' / M2' / M3' 三方法各算 | 同上 | `stage4_r6_inter_right_eye_distance_<method>.jpg` × 3 |

R7（模型選擇解釋）→ `docs/model_choice.md` 完整寫
R8（量測方式與驗證）→ `docs/metrology_formula.md` 完整寫

---

## 7. 「禁止 fallback 黑魔法」紀律

舊版 M1-M5 的最大問題：M2 SAM 切不出 cat#2 眼睛時，**fallback 用 keypoint 代替 mask centroid**，導致 M2 數據被污染（cat#2 的 M2 = M1，cross-method 驗證失效）。

本次嚴格紀律：
- M2' SAM mask 切失敗時：報告 `"status": "mask_segmentation_failed"`，**不假裝有結果**
- M3' UniDepth 失敗時：同上
- summary.json 必須有 status field 標清楚
- overlay 圖上失敗 instance 用 `[FAIL]` 標籤明確標出

---

## 8. 驗證體系（5-Layer，對應 Wiwynn R8）

| Layer | 內容 | 怎麼跑 |
|---|---|---|
| **L1** 程式單元 | pytest tests/，含 Euclidean property test、mask centroid in-bounds test、UniDepth output shape test | `pytest tests/` |
| **L2** 整合 | API curl + run_3methods_v2.py end-to-end | `python scripts/run_3methods_v2.py` |
| **L3** 量化（學術 metric）| OKS / IoU / AbsRel 對 413395 各方法輸出 | `outputs/methods_v2/summary.json` |
| **L4** Cross-modal 盲評 | 3 個獨立 Opus 4.7 reviewer 各看 1 方法 overlay，盲評 | `outputs/methods_v2/blind_eval/` |
| **L5** 需求逐條 | implementation-validator 對照 OpenSpec | `findings_v2.md` |

L4 盲評 rubric（5 軸 × 0/1/2 = 10 分制）：
| 軸 | 0 | 1 | 2 |
|---|---|---|---|
| eye_position_accuracy | 標到鼻/耳/額頭 | 偏 >10px 但在頭部 | ±5px 精確眼球 |
| r5_visual_consistency | 距離違反視覺 | 偏差大但存在 | 符合視覺 |
| r6_visual_consistency | 線端錯位 | 大致對但偏 | 線端精確 |
| left_right_correct | L/R 顛倒 | 部分對 | 全對 |
| instance_separation | 跨 instance 混淆 | 部分混淆 | 完全分開 |

Verdict：≥ 8 = PASS / 5-7 = MARGINAL / < 5 = FAIL

---

## 9. 不做什麼

- ❌ 不做大規模 30+ 張評估（依需求只跑 413395 1 張）
- ❌ 不做 fine-tuning（zero-shot 即可）
- ❌ 不做 fallback 黑魔法（失敗就明確標 fail）
- ❌ 不引用 Criminisi 2000 系列（懷特明令）
- ❌ 不寫 multi-language docs
- ❌ 不建 CI/CD

---

## 10. 預期實作問題（給 Phase 3 sub-agent 提醒）

1. **ViTPose++ MoE head 部署**：需 mmpose + ViTPose++ checkpoint。可考慮 ViTPose-base 或 ViTPose-large（避免 ViTPose-Huge 1.3GB）。若 mmpose 配置麻煩，可暫退到 ViTPose-base 單 head + cat 用 AP-10K finetune。
2. **SAM 2.1 hiera tiny**：已驗可 CPU 跑，但對 cat#2 眼睛太小可能 fail，請誠實標 fail。
3. **UniDepth**：較新（2024 CVPR），HuggingFace 有 ckpt（lpiccinelli/unidepth-v2-vitl14）。CPU 跑 1 張需 ~5-15 秒，可接受。
4. **若 ViTPose++ AP-10K head 對 413395 cat 仍失效**（舊版實證過會偏到鼻吻），請報告，由 main 決定是否退到「YOLOv8m-pose 對 person + SAM 2 點 prompt 對 cat」混合 keypoint 抽取策略。

---

**版本**：v1（2026-05-25 02:50）
