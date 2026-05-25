# Round 4 Report — Quad-Depth Methodology

**狀態**：完成
**Sub-agent agentId**：afcb29b97c2e615b3
**完成時間**：2026-05-25 03:55-04:15（UTC+8）

---

## 1. 產出檔案

- 新腳本：`scripts/run_4depth_methods.py`
- 10 張 overlay：`outputs/stages/stage{1,2}_*.jpg` + `outputs/stages/stage{3,4}_*_M{1..4}prime.jpg`
- summary.json：`outputs/methods_v3/summary.json`（21 KB）

---

## 2. 4 Method 部署狀態

| # | 方法 | 來源 | deploy | inference | intrinsic | depth range |
|---|---|---|---|---|---|---|
| M1' | UniDepth-V2 ViT-L | lpiccinelli/unidepth-v2-vitl14（已部署） | 11.9 s | 11.1 s | self-predicted | 0.43-3.73 m |
| M2' | Depth-Anything V2 Metric Indoor Large | depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf | 1.4 s | 7.8 s | default focal=max(W,H) | 0.81-4.27 m |
| M3' | Metric3D v2 ViT-Large | YvanYin/Metric3D torch.hub + JUGGHM/Metric3D 1.53 GB ckpt | 10.3 s | 58.5 s | canonical camera transform | 0.14-47.36 m |
| M4' | ZoeDepth NYU-KITTI | Intel/zoedepth-nyu-kitti | 1.3 s | 6.8 s | default focal=max(W,H) | 0.73-5.26 m |

端到端 pipeline ~2 分鐘。

---

## 3. R5 intra-eye 距離（公尺）

| Instance | M1' UniDepth | M2' DA-V2 | M3' Metric3D v2 | M4' ZoeDepth | Median ± σ |
|---|---|---|---|---|---|
| #0 person | 0.0976 m | 0.1745 m | 0.0628 m | 0.0924 m | **0.0950 ± 0.0476 m** |
| #1 cat | 0.0435 m | 0.0858 m | 0.0376 m | 0.0865 m | **0.0646 ± 0.0264 m** |
| #2 cat | 0.0288 m | 0.0636 m | 0.0278 m | 0.1429 m | **0.0462 ± 0.0540 m** |

- 人類 IPD 真值 ~63 mm → 4-method median 95 mm，**M3' Metric3D v2（62.8 mm）最接近真值**
- 貓 IPD 真值 ~25-35 mm → median 46-65 mm 仍偏大（M3'/M1' 較接近真值的 28-44 mm，M4' ZoeDepth cat#2=143 mm 為 outlier）

---

## 4. R6 inter-eye 距離（公尺）

| Pair | M1' | M2' | M3' | M4' | Median ± σ |
|---|---|---|---|---|---|
| 0↔1 person↔cat | 0.4900 | 0.8930 | 0.4047 | 0.6260 | **0.5580 ± 0.2135 m** |
| 0↔2 person↔cat | 0.9314 | 1.6610 | 0.7303 | 1.1184 | **1.0249 ± 0.3999 m** |
| 1↔2 cat↔cat | 0.5902 | 1.0842 | 0.4929 | 0.6158 | **0.6030 ± 0.2643 m** |

M2' DA-V2 系統偏大 ~2× 其他 method（疑似 default focal 對該模型 indoor metric variant 不匹配）；M1' 與 M3' 互相最接近。

---

## 5. 部署遇到的問題（誠實標示）

1. **`yvanyin/metric3d-vit-large` HuggingFace ID 不存在**（design v3 §9 寫的 ID 是 404）。實際從 GitHub `YvanYin/Metric3D` torch.hub 載入，模型 checkpoint 從 `JUGGHM/Metric3D` 拉 1.53 GB。
2. **Metric3D v2 CUDA hardcode**：`mono/model/decode_heads/RAFTDepthNormalDPTDecoder5.py:795,850` 寫死 `device="cuda"`，CPU-only 環境第一次跑 `RuntimeError: Found no NVIDIA driver`。在 torch hub cache 改成 `device="cpu"` 後跑通（屬於部署 fix，不是 fallback，第一次失敗已在程式內標 `status="inference_failed"` 完整保留 traceback）。
3. **Intrinsic 選擇**：M1' 自預測；M3' 自帶 canonical camera transform；M2'/M4' 用預設 focal=max(W, H)。summary.json 在 `methods.*.intrinsic_source` 每方法明標。
4. transformers 5.0 對 ZoeDepth/DA-V2 走 fast image processor 是 warning 不影響結果。

---

## 6. 跟 round 3 比的優劣

**優**：
- (a) 單位統一公尺，跨方法直接比較
- (b) 4 個 underlying algorithm 真正獨立（self-intrinsic / DPT-foundation / canonical-transform / relative+bin），cross-validation 有意義
- (c) 加入 cross-method median + σ + 95% LoA 共識估計
- (d) 全 paper-backed（CVPR 2024 + NeurIPS 2024 + arXiv 2404 + arXiv 2302）

**劣**：
- (a) 貓 IPD 4-method 都偏大（25-35 mm 真值 vs 46-65 mm median），原因是 pixel-distance 在 487×640 影像上本身就比 25 mm 大、K_inv 把像素差放大，**不是單一 method bug**
- (b) cross-method σ 在 R5 上 26-54 mm 同量級於本身距離 → monocular metric depth 對小物體 IPD 的精度本就有限
- (c) M2' DA-V2 系統偏大 ~2× 暗示 default focal 不適合該模型，需 EXIF 真值才能驗證

---

## 7. summary.json 結構

按 design v3 §7：
- `pipeline_version="v3_quad_depth"`
- `stage_overlays`（10 條）
- `instances[].hybrid_keypoints`
- `instances[].depth_at_keypoints_m`（4 method × 2 side × 3 instance）
- `methods.{M1prime_unidepth, M2prime_depth_anything_v2, M3prime_metric3d_v2, M4prime_zoedepth}` 各自 model/paper/intrinsic_source/status/error/deploy_seconds/inference_seconds/intrinsic_K/depth_range_m/r5_intra/r6_inter
- `cross_method_consistency.{r5_intra, r6_inter}` median/mean/stdev/95% LoA/per_method
- `sam_eye_mask.used_for="stage2_visualization_only_NOT_used_for_distance"` 明標
- `discipline` 段紀錄 fallback policy

---

## 8. 紀律遵守

- 4 method 都用同一組 hybrid keypoint（YOLOv8m-pose person + Haar+anatomical individual-perspective v3 cat），公平比較
- M3' 第一次失敗已標 `status="inference_failed"` + error message 寫進 summary；patch 後重跑全綠
- SAM mask 只入 stage2 overlay，不參與距離量測，summary 明標
- `z(u,v) ≤ 0 / NaN` 守則寫進 `back_project()`，本輪 24 個 query 全正常
- 禁 fallback：method 失敗就標 `depth_estimation_failed`，沒有任何 cross-method 補洞

---

**版本**：v1 (2026-05-25 04:15)
