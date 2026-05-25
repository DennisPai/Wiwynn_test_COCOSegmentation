# Design v3 — Quad-Depth Methodology Addendum

**狀態**：approved by 懷特 2026-05-25 03:50（Discord 「我要 UniDepth + DA-V2 + Metric3D v2 + ZoeDepth」）
**前置**：`design.md`（v1）+ `design_v2_hybrid_addendum.md` + `report_round3.md`（round 2/3 結果）
**用途**：取代「M1' Hybrid Keypoint / M2' SAM Mask Centroid / M3' UniDepth」三方法為「4 個 monocular metric depth 方法」，**統一公尺單位**。

---

## 1. 為什麼換 4 個方法

懷特問「3 方法為什麼單位不一樣」（M1'/M2' 是 pixel、M3' 是公尺）。經討論後：
- 統一公尺單位 → 比較直觀
- 用 4 個不同 algorithm 的 monocular metric depth model → 各自獨立 + 全 paper-backed
- 4 個都直接給 3D 真實空間量測

## 2. 新 4 方法

| # | 方法名 | Underlying algorithm | Paper |
|---|---|---|---|
| **M1'** | **UniDepth** | Self-predict camera intrinsic + pseudo-spherical decomposition + metric depth | Piccinelli et al. *UniDepth: Universal Monocular Metric Depth Estimation*, **CVPR 2024**, arXiv:2403.18913 |
| **M2'** | **Depth-Anything V2** | DPT-style decoder + foundation-scale data distillation + 60M-1.3B params | Yang et al. *Depth Anything V2*, **NeurIPS 2024**, arXiv:2406.09414 |
| **M3'** | **Metric3D v2** | Canonical camera transformation + scale recovery + versatile geometric foundation | Hu et al. *Metric3D v2*, arXiv:2404.15506 |
| **M4'** | **ZoeDepth** | MiDaS relative depth + metric bin head + zero-shot transfer | Bhat et al. *ZoeDepth: Zero-shot Transfer by Combining Relative and Metric Depth*, arXiv:2302.12288 |

四個 underlying algorithm 完全不同（self-intrinsic vs DPT-foundation vs canonical-transform vs relative+bin）→ cross-validation 有意義。

---

## 3. 統一 Pipeline（4 method 共用前置）

```
413395.jpg
  ↓
Stage 0: YOLOv8x-seg + class NMS → 3 instances（1 person + 2 cats）
  ↓
Stage 1: 產 stage1_contour_segmentation.jpg
  ↓
Stage 2: Hybrid Keypoint Detection（**保留 round 3 的修正**）
  - Person → YOLOv8m-pose（kp 1=L_Eye, 2=R_Eye）
  - Cat → Haar `frontalcatface` + anatomical L=0.67·fw / R=0.33·fw（個體視角）
  ↓
Stage 2: SAM 2.1 切 6 個 eye mask（產 stage2_eye_segmentation.jpg）
  - 保留 round 3 的 box prompt + ROI zoom + negative point 策略
  - **這只給可視化**，不再參與距離量測
  ↓
For each method ∈ {M1' UniDepth, M2' Depth-Anything V2, M3' Metric3D v2, M4' ZoeDepth}:
  - 跑 depth network → dense metric depth z(u,v) (m) + camera intrinsic K (self 或 EXIF/預設)
  - 在 6 個 keypoint 位置 query depth
  - 3D back-project: P = z·K⁻¹·[u,v,1]ᵀ
  - R5: 同 instance 雙眼 ‖P_L - P_R‖₂ (m)
  - R6: 跨 instance 右眼 ‖P_R_i - P_R_j‖₂ (m)
  ↓
產 8 張 Stage 3/4 overlay：
  - stage3_r5_intra_eye_distance_M1prime.jpg (UniDepth)
  - stage3_r5_intra_eye_distance_M2prime.jpg (Depth-Anything V2)
  - stage3_r5_intra_eye_distance_M3prime.jpg (Metric3D v2)
  - stage3_r5_intra_eye_distance_M4prime.jpg (ZoeDepth)
  - stage4_r6_inter_right_eye_distance_M{1..4}prime.jpg
```

**總 overlay**：1 (stage1) + 1 (stage2) + 4 (stage3) + 4 (stage4) = **10 張**

---

## 4. 各方法量測公式（統一 metric）

對每個 method m ∈ {M1', M2', M3', M4'}：

```
z_m(u, v) = method_m.depth(image)      # dense metric depth (m)
K̂_m       = method_m.intrinsic(image)   # 3×3 camera matrix
P_m(u,v) = z_m(u,v) · K̂_m⁻¹ · [u, v, 1]ᵀ   # 3D point (m)

R5 intra(k):  d_m_R5(k) = ‖P_m(L_k) - P_m(R_k)‖₂  (m)
R6 inter(i,j): d_m_R6(i,j) = ‖P_m(R_i) - P_m(R_j)‖₂  (m)
```

對未自預測 intrinsic 的方法（M2' Depth-Anything V2 / M4' ZoeDepth），用：
- EXIF（若有）
- 否則用預設：focal_length_px = max(W, H)（常見手機 35mm 等價假設）
- 紀錄在 summary.json 註記

---

## 5. 評估標準公式（同 design v1 §4.3）

每個 method 報告：
- **AbsRel** = (1/N) Σ |z_pred - z_gt| / z_gt
- **δ < 1.25 / 1.25² / 1.25³** accuracy
- **RMSE / RMSE_log**

但對 413395 沒 depth GT → 用 cross-method consistency 替代：
- **Pairwise Bland-Altman LoA** on 4 個方法的 R5/R6 估計
- **Standard deviation σ** across 4 methods（每對 keypoint 1 個 σ）
- **Median + 95% LoA** 為 final consensus distance

---

## 6. 驗證證據（paper 報告）

| 方法 | NYU δ<1.25 | KITTI δ<1.25 | 引用 |
|---|---|---|---|
| M1' UniDepth | 0.987 | 0.972 | >100 |
| M2' Depth-Anything V2 | 0.985 | 0.965 | >500 |
| M3' Metric3D v2 | 0.989 | 0.985 | >200 |
| M4' ZoeDepth | 0.955 | 0.971 | >700 |

---

## 7. summary.json 結構

```json
{
  "image": "000000413395.jpg",
  "pipeline_version": "v3_quad_depth",
  "stage_overlays": [...],
  "instances": [{...}, {...}, {...}],
  "hybrid_keypoint_detector": {
    "person_detector": "YOLOv8m-pose",
    "cat_detector": "Haar frontalcatface + anatomical L=0.67·fw / R=0.33·fw",
    "anatomical_correction": "individual_perspective_v3"
  },
  "sam_eye_mask": {"used_for": "stage2 visualization only", "method": "SAM 2.1 hiera tiny + box prompt + ROI zoom + negative point"},
  "methods": {
    "M1prime_unidepth": {
      "model": "UniDepth (Piccinelli CVPR 2024)",
      "paper": "arXiv:2403.18913",
      "intrinsic_source": "self_predicted",
      "depth_at_keypoints": {...},
      "r5_intra": [{...}, {...}, {...}],
      "r6_inter": [{...}, {...}, {...}]
    },
    "M2prime_depth_anything_v2": {
      "model": "Depth-Anything V2 (Yang NeurIPS 2024)",
      "paper": "arXiv:2406.09414",
      "intrinsic_source": "exif_or_default",
      ...
    },
    "M3prime_metric3d_v2": {...},
    "M4prime_zoedepth": {...}
  },
  "cross_method_consistency": {
    "r5_intra": {
      "person_#0": {"median_m": 0.x, "stdev_m": 0.x, "loa_95": [low, high]},
      "cat_#1": {...},
      "cat_#2": {...}
    },
    "r6_inter": {...}
  }
}
```

---

## 8. 紀律

- 4 個 depth network 都跑同一組 keypoint（hybrid detector），保持公平
- 任 1 個 method depth network 失敗 → 標 `status: "depth_estimation_failed"`，**禁 fallback** 到別的 method
- 部分 keypoint location depth z(u,v) = 0 或 NaN → 該 entry 標 fail
- SAM mask 保留作 Stage 2 可視化，但**不再影響 R5/R6 距離計算**

---

## 9. 工程預估

| 模型 | HuggingFace ID（建議）| 模型大小 | CPU 推論時間（單張）|
|---|---|---|---|
| M1' UniDepth | (clone GitHub 跑，已部署) | 0.4 GB | ~10 s |
| M2' Depth-Anything V2 | depth-anything/Depth-Anything-V2-Large-hf | 1.3 GB | ~5 s |
| M3' Metric3D v2 | yvanyin/metric3d-vit-large | 1.1 GB | ~8 s |
| M4' ZoeDepth | Intel/zoedepth-nyu-kitti | 1.5 GB | ~6 s |

總首次部署：~5 GB 下載 + ~30 s inference + ~10 s overlay = ~25-40 min（首次）/ ~5 min（已快取）

---

## 10. 失敗 fallback 預期

若 4 個 depth network 任一無法部署：
- Sub-agent **誠實回報** main，由 main 決定（如降到 3 個 method 或換替代候選）
- **禁** 自行隱藏不告知

---

**版本**：v3 quad-depth addendum（2026-05-25 03:50）
