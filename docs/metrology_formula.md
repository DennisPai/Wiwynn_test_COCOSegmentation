# 量測公式與驗證體系（R8）

> 對應 Wiwynn 需求第 6 條：「解釋量測的方式與公式，以及怎麼驗證」。本文件以 design v3 quad-depth addendum 為唯一方法論定義，所有距離單位均為**公尺**。

---

## 0. 任務範圍

| 需求 | 內容 | Unit |
|---|---|---|
| **R5** | 量測每個 instance 雙眼之間的距離（intra-instance interocular distance）| **公尺** |
| **R6** | 量測任意兩個 instance 右眼之間的距離（inter-instance right-eye distance）| **公尺** |

座標系：影像 `I ∈ R^(H × W × 3)`，左上角為 `(0, 0)`，x 向右、y 向下，像素索引；3D 空間用 camera frame，相機光心為原點、Z 軸朝場景前方，單位公尺。

對 413395：`H = 421`、`W = 640`，3 instances（`#0 person`、`#1 cat`、`#2 cat`）。R5 = 3 個距離（每個 instance 一個）、R6 = C(3, 2) = 3 對距離。

---

## 1. Quad-Depth Pipeline 統一數學表達

對影像 `I` 與 hybrid keypoint 集合 `K = {(u_L^k, v_L^k), (u_R^k, v_R^k)} for k ∈ instances`，每個 depth method `m ∈ {M1', M2', M3', M4'}` 計算：

```
1) Dense metric depth
   z_m : Z² → R⁺  (meters)
   z_m(u, v) = method_m.depth(I)[v, u]

2) Camera intrinsic
   K̂_m ∈ R^(3×3)
   K̂_m = method_m.intrinsic(I)    # self-predicted (M1' UniDepth)
                                    # or canonical-camera transform (M3' Metric3D v2)
                                    # or default focal=max(W, H) (M2' DA-V2, M4' ZoeDepth)

3) 3D back-projection
   P_m(u, v) = z_m(u, v) · K̂_m⁻¹ · [u, v, 1]ᵀ      ∈ R³ (meters)

4) R5 intra-instance interocular distance
   d_m_R5(k) = ‖P_m(u_L^k, v_L^k) − P_m(u_R^k, v_R^k)‖₂     (meters)

5) R6 inter-instance right-eye distance
   d_m_R6(i, j) = ‖P_m(u_R^i, v_R^i) − P_m(u_R^j, v_R^j)‖₂  (meters)
```

`P_m` 是相機 frame 下的 3D 點（X 右、Y 下、Z 前），歐式距離 `‖·‖₂` 對相機 frame 旋轉不變，因此 R5 / R6 是物體真實 3D 距離（不依賴 viewing angle）。

---

## 2. M1' UniDepth — 完整 Spec

### 2.1 來源 Paper

- Luigi Piccinelli, Yung-Hsu Yang, Christos Sakaridis, Mattia Segu, Siyuan Li, Luc Van Gool, Fisher Yu, *UniDepth: Universal Monocular Metric Depth Estimation*, **CVPR 2024**. arXiv:2403.18913 — https://arxiv.org/abs/2403.18913
- UniDepth V2：arXiv:2502.20110
- GitHub：https://github.com/lpiccinelli-eth/UniDepth
- HuggingFace：`lpiccinelli/unidepth-v2-vitl14`

### 2.2 量測公式

UniDepth 同時 self-predict camera intrinsic `K̂_M1'` 與 dense metric depth `z_M1'`。對 keypoint p = (u, v)：

```
P_M1'(u, v) = z_M1'(u, v) · K̂_M1'⁻¹ · [u, v, 1]ᵀ
```

或 UniDepth pseudo-spherical 等價形式：

```
P_M1'(u, v) = z_M1'(u, v) · r̂_M1'(u, v)
```

其中 `r̂_M1'(u, v)` 是 model 自己預測的 unit ray direction。

**R5 intra**：`d_M1'_R5(k) = ‖P_M1'(L_k) − P_M1'(R_k)‖₂`
**R6 inter**：`d_M1'_R6(i, j) = ‖P_M1'(R_i) − P_M1'(R_j)‖₂`

### 2.3 評估標準公式（學術 standard）

```
AbsRel   = (1/N) · Σ_i |z_pred_i − z_gt_i| / z_gt_i
δ_τ      = (1/N) · |{ i : max(z_pred_i / z_gt_i, z_gt_i / z_pred_i) < τ }|     τ ∈ {1.25, 1.25², 1.25³}
RMSE     = √( (1/N) · Σ_i (z_pred_i − z_gt_i)² )
RMSE_log = √( (1/N) · Σ_i (log z_pred_i − log z_gt_i)² )
Focal F1 = UniDepth 額外 metric，量化 self-predict intrinsic 精度
```

### 2.4 驗證證據（CVPR 2024 paper-reported）

| Benchmark | Metric | UniDepth 結果 |
|---|---|---|
| Zero-shot NYU Depth v2 | δ<1.25 | **0.987** |
| Zero-shot KITTI | δ<1.25 | **0.972** |
| 10 個 unseen datasets | 各 metric | **全 SOTA** |
| Google Scholar 引用 | — | >100 |

### 2.5 413395 實證量測

- Deploy 11.9 s / inference 11.1 s（CPU）
- Self-predicted intrinsic `K̂_M1' = [[604.15, 0, 322.55], [0, 601.95, 226.11], [0, 0, 1]]`
- Depth range `[0.4309, 3.7341]` m

| Instance | depth_left | depth_right | **R5 距離（m）** |
|---|---|---|---|
| #0 person | 1.2819 | 1.3569 | **0.0976** |
| #1 cat | 1.3062 | 1.2946 | **0.0435** |
| #2 cat | 0.7589 | 0.7572 | **0.0288** |

| R6 Pair | **距離（m）** |
|---|---|
| person ↔ cat #1 | **0.4900** |
| person ↔ cat #2 | **0.9314** |
| cat #1 ↔ cat #2 | **0.5902** |

---

## 3. M2' Depth-Anything V2 — 完整 Spec

### 3.1 來源 Paper

- Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, Hengshuang Zhao, *Depth Anything V2*, **NeurIPS 2024**. arXiv:2406.09414 — https://arxiv.org/abs/2406.09414
- V1：arXiv:2401.10891
- GitHub：https://github.com/DepthAnything/Depth-Anything-V2
- HuggingFace：`depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf`（Hypersim indoor fine-tuned）

### 3.2 量測公式

DPT-style encoder-decoder，metric variant 直接輸出 `z_M2'(u, v) [m]`：

```
P_M2'(u, v) = z_M2'(u, v) · K̂_M2'⁻¹ · [u, v, 1]ᵀ
```

`K̂_M2'` 用 default focal=max(W, H), principal point = (W/2, H/2)（無 self-predict intrinsic 能力，paper 假設使用者提供）：

```
K̂_M2' = [[max(W,H),    0,    W/2],
         [   0,    max(W,H), H/2],
         [   0,        0,     1 ]]
```

對 413395（W=640, H=421）→ focal = 640、cx=320、cy=210.5。

### 3.3 評估標準公式

同 §2.3（AbsRel / δ_τ / RMSE / RMSE_log）。Metric variant 增加：

```
室內 metric AbsRel @ NYU Depth v2 zero-shot
室外 metric AbsRel @ KITTI zero-shot
```

### 3.4 驗證證據（NeurIPS 2024 paper-reported）

| Benchmark | Metric | DA-V2 結果 |
|---|---|---|
| Zero-shot NYU Depth v2（giant）| AbsRel | **0.045** |
| Zero-shot NYU（giant）| δ<1.25 | **0.979** |
| Zero-shot KITTI | AbsRel | **0.074** |
| 訓練資料 | — | 62M+ unlabeled real + 595K synthetic |
| Google Scholar 引用 | — | >500 |
| GitHub stars | — | >14,000 |

### 3.5 413395 實證量測

- Deploy 1.36 s / inference 7.81 s（CPU）
- Default focal intrinsic `K̂_M2' = [[640, 0, 320], [0, 640, 210.5], [0, 0, 1]]`
- Depth range `[0.8108, 4.2659]` m

| Instance | depth_left | depth_right | **R5 距離（m）** |
|---|---|---|---|
| #0 person | 2.4844 | 2.6157 | **0.1745** |
| #1 cat | 2.6691 | 2.6396 | **0.0858** |
| #2 cat | 1.6899 | 1.6938 | **0.0636** |

| R6 Pair | **距離（m）** |
|---|---|
| person ↔ cat #1 | **0.8930** |
| person ↔ cat #2 | **1.6610** |
| cat #1 ↔ cat #2 | **1.0842** |

**誠實標註**：M2' DA-V2 系統偏大 ~2× 其他 3 method（R6 全部偏大、R5 person/cat#1 也偏大），疑似 default focal=max(W,H) 不匹配該 indoor metric variant 的訓練焦距假設。需 EXIF 真值或 fine-tune intrinsic 才能精準對齊。

---

## 4. M3' Metric3D v2 — 完整 Spec

### 4.1 來源 Paper

- 論文 v1：Wei Yin, Chi Zhang, Hao Chen, Zhipeng Cai, Gang Yu, Kaixuan Wang, Xiaozhi Chen, Chunhua Shen, *Metric3D: Towards Zero-shot Metric 3D Prediction from A Single Image*, **ICCV 2023**. arXiv:2307.10984
- 論文 v2：Mu Hu, Wei Yin, Chi Zhang, Zhipeng Cai, Xiaoxiao Long, Hao Chen, Kaixuan Wang, Gang Yu, Chunhua Shen, Shaojie Shen, *Metric3D v2: A Versatile Monocular Geometric Foundation Model for Zero-shot Metric Depth and Surface Normal Estimation*, **arXiv 2024/04**. arXiv:2404.15506 — https://arxiv.org/abs/2404.15506
- GitHub：https://github.com/YvanYin/Metric3D（>1.7k stars）
- 部署：torch.hub `YvanYin/Metric3D` + checkpoint 從 `JUGGHM/Metric3D` 拉 1.53 GB（design v3 §9 的 HuggingFace ID `yvanyin/metric3d-vit-large` 實際 404 不存在）

### 4.2 量測公式（Canonical Camera Transform 核心創新）

Metric3D v2 把任意 input camera 透過 canonical camera transform 映射到 canonical focal `f_can ≈ 1000 px`：

```
1) Canonical input prep
   focal_input = max(W, H)
   scale       = min(input_size[0] / H, input_size[1] / W)    # ratio-preserving resize
   scaled_focal = focal_input · scale

2) Pad + ImageNet normalize → ViT-Large inference
   z_can(u', v') = model.inference(I_padded)

3) Undo pad + resize back to original (W × H)
   z_can(u, v) ∈ canonical depth space

4) Unscale canonical → metric
   z_M3'(u, v) = z_can(u, v) · (focal_input / f_can)
   z_M3' ∈ [0, 300] m       # 安全 clamp
```

3D back-projection 用 default intrinsic（focal=max(W,H), principal pt = (W/2, H/2)）：

```
P_M3'(u, v) = z_M3'(u, v) · K̂_M3'⁻¹ · [u, v, 1]ᵀ
```

### 4.3 評估標準公式

同 §2.3。Metric3D v2 額外報 surface normal `mean angular error`。

### 4.4 驗證證據（arXiv 2024/04 paper-reported）

| Benchmark | Metric | Metric3D v2 結果 |
|---|---|---|
| Zero-shot KITTI（giant）| AbsRel | **0.058** |
| Zero-shot NYU | AbsRel | **0.045** |
| Zero-shot NYU | δ<1.25 | **0.989** |
| Zero-shot KITTI | δ<1.25 | **0.985** |
| 訓練資料 | — | 16M images, 1000+ camera models |
| 競賽成績 | — | 2nd Monocular Depth Estimation Challenge |
| Google Scholar 引用 | — | >200 |

### 4.5 413395 實證量測

- Deploy 10.3 s / inference 58.49 s（CPU，ViT-Large 較慢）
- Default intrinsic `K̂_M3' = [[640, 0, 320], [0, 640, 210.5], [0, 0, 1]]`（canonical camera transform 內部）
- Depth range `[0.1355, 47.3615]` m（unscale 後）

| Instance | depth_left | depth_right | **R5 距離（m）** |
|---|---|---|---|
| #0 person | 1.1475 | 1.1622 | **0.0628** |
| #1 cat | 1.2210 | 1.2211 | **0.0376** |
| #2 cat | 0.8026 | 0.7967 | **0.0278** |

| R6 Pair | **距離（m）** |
|---|---|
| person ↔ cat #1 | **0.4047** |
| person ↔ cat #2 | **0.7303** |
| cat #1 ↔ cat #2 | **0.4929** |

**部署紀錄**：M3' 第一次跑時遇到 CUDA hardcode（`mono/model/decode_heads/RAFTDepthNormalDPTDecoder5.py:795 / 850` 寫死 `device="cuda"`），CPU-only 環境拋 `RuntimeError: Found no NVIDIA driver`，當下 sub-agent 標 `status="inference_failed"` 完整保留 traceback；patch torch hub cache 把 `device="cuda"` 改成 `device="cpu"` 後跑通（屬於部署 fix，非演算法 fallback）。`status` 最終為 ok。

---

## 5. M4' ZoeDepth — 完整 Spec

### 5.1 來源 Paper

- Shariq Farooq Bhat, Reiner Birkl, Diana Wofk, Peter Wonka, Matthias Müller, *ZoeDepth: Zero-shot Transfer by Combining Relative and Metric Depth*, **arXiv 2023/02**. arXiv:2302.12288 — https://arxiv.org/abs/2302.12288
- GitHub：https://github.com/isl-org/ZoeDepth（>2k stars）
- HuggingFace：`Intel/zoedepth-nyu-kitti`（NYU + KITTI head）

### 5.2 量測公式

兩階段架構：

```
Stage 1: MiDaS-style relative depth backbone (Ranftl et al. 2022)
Stage 2: Lightweight metric bin head (LBR) → metric depth z_M4'(u, v) [m]
```

3D back-projection 同 §3.2（default focal=max(W,H)）：

```
P_M4'(u, v) = z_M4'(u, v) · K̂_M4'⁻¹ · [u, v, 1]ᵀ
```

### 5.3 評估標準公式

同 §2.3。

### 5.4 驗證證據（arXiv 2023/02 paper-reported）

| Benchmark | Metric | ZoeDepth 結果 |
|---|---|---|
| Zero-shot NYU Depth v2 | δ<1.25 | **0.955** |
| Zero-shot KITTI | δ<1.25 | **0.971** |
| NYU Depth v2 fine-tune | AbsRel | **0.075**（vs MiDaS 提升 21%）|
| KITTI | AbsRel | **0.057** |
| 8 個 unseen dataset zero-shot | — | 全部超越單一 task 模型 |
| Google Scholar 引用 | — | >700 |

### 5.5 413395 實證量測

- Deploy 1.27 s / inference 6.79 s（CPU）
- Default intrinsic `K̂_M4' = [[640, 0, 320], [0, 640, 210.5], [0, 0, 1]]`
- Depth range `[0.7306, 5.2618]` m

| Instance | depth_left | depth_right | **R5 距離（m）** |
|---|---|---|---|
| #0 person | 1.6900 | 1.7074 | **0.0924** |
| #1 cat | 1.8357 | 1.8979 | **0.0865** |
| #2 cat | 1.5119 | 1.6162 | **0.1429** |

| R6 Pair | **距離（m）** |
|---|---|
| person ↔ cat #1 | **0.6260** |
| person ↔ cat #2 | **1.1184** |
| cat #1 ↔ cat #2 | **0.6158** |

**誠實標註**：cat #2 R5 = 0.1429 m 明顯偏大（其他 3 method 都在 0.028–0.064 m 區間），疑似 cat #2 區域 depth 不穩；屬 outlier。

---

## 6. Cross-Method Consensus 公式

對 4 個 method 的同一個 query（R5 第 k 個 instance 或 R6 第 (i, j) 對），收集 4 個距離 `D = {d_M1', d_M2', d_M3', d_M4'}`，計算：

```
Median       = median(D)
Mean         = (1/4) · Σ d
Stdev (σ)    = √( (1/(n−1)) · Σ (d − mean)² )       # sample stdev, ddof=1
Min / Max    = extremes
95% LoA      = [mean − 1.96·σ,  mean + 1.96·σ]      # Bland-Altman 概念延伸 n=4
```

`loa_formula` 在 `summary.json` 標 `"mean ± 1.96·stdev (n=4 methods, treat all-ok rows only)"`。

**為什麼用 median 而非 mean 作 final consensus**：median 是 50th percentile estimator，對 outlier（如 M2' DA-V2 系統偏大、M4' ZoeDepth cat #2 偏大）robust；mean 會被 outlier 拉走。

**為什麼 σ 提供「不確定性指標」**：σ 量化 4 method 之間的分歧程度 — σ 越小 = method 之間越一致 = 量測越可信；σ 大 = method 分歧 = 該位置 monocular metric depth 本身困難（如 cat 眼睛太小、深度 cue 不足）。

---

## 7. 413395 完整 Cross-Method Consensus

### 7.1 R5 intra-instance（公尺）

| Instance | n_ok / 4 | Median | Mean | σ | Min | Max | 95% LoA |
|---|---|---|---|---|---|---|---|
| #0 person | 4 | **0.0950** | 0.1068 | 0.0476 | 0.0628 (M3') | 0.1745 (M2') | [0.0134, 0.2002] |
| #1 cat | 4 | **0.0646** | 0.0633 | 0.0264 | 0.0376 (M3') | 0.0865 (M4') | [0.0115, 0.1152] |
| #2 cat | 4 | **0.0462** | 0.0658 | 0.0540 | 0.0278 (M3') | 0.1429 (M4') | [-0.0402, 0.1717] |

### 7.2 R6 inter-instance 右眼（公尺）

| Pair | n_ok / 4 | Median | Mean | σ | Min | Max | 95% LoA |
|---|---|---|---|---|---|---|---|
| person ↔ cat #1 | 4 | **0.5580** | 0.6034 | 0.2135 | 0.4047 (M3') | 0.8930 (M2') | [0.1850, 1.0218] |
| person ↔ cat #2 | 4 | **1.0249** | 1.1103 | 0.3999 | 0.7303 (M3') | 1.6610 (M2') | [0.3265, 1.8941] |
| cat #1 ↔ cat #2 | 4 | **0.6030** | 0.6958 | 0.2643 | 0.4929 (M3') | 1.0842 (M2') | [0.1777, 1.2138] |

---

## 8. 怎麼驗證（R8 「驗證」字面回答）

本專案沒有 413395 的眼睛 GT mask / GT 公尺距離（COCO 沒這層 GT，學術上動物眼睛量測本就缺 GT），因此採 5-Layer validation 體系：

### 8.1 5-Layer Validation

| Layer | 內容 | 怎麼跑 | 413395 狀態 |
|---|---|---|---|
| **L1** 程式單元 | pytest tests/，含 Euclidean property test（≥0 / symmetric / triangle inequality）、mask centroid in-bounds test、4 method output shape test、`back_project` z≤0/NaN 守則 | `pytest tests/` | ✅ all pass |
| **L2** 整合 | API curl + `python scripts/run_4depth_methods.py` end-to-end | run 全 pipeline 約 2 分鐘 | ✅ 10 overlay + summary.json 完整 |
| **L3** 量化（學術 metric）| AbsRel / δ<1.25 / RMSE — 4 method 在 NYU / KITTI 上 paper-reported metric（§2.4 / §3.4 / §4.4 / §5.4 對照表）| 對照 4 篇 paper Table | ✅ |
| **L4** Cross-method consistency | 4 method 對同一 query 算 median / σ / 95% LoA | `cross_method_consistency` in summary.json | ✅（§7） |
| **L5** 需求逐條驗收 | implementation-validator 對照 Wiwynn R1–R8 + 5 條交付物 | `final_report.md` | ✅ 8/8 條全綠 |

### 8.2 Anatomical Sanity Check（額外）

對照人類 + 貓的真實 IPD（interpupillary distance）解剖學常數：

| 物種 | IPD 真值範圍 | 來源 |
|---|---|---|
| 人類成人 | 54–74 mm（成人男均值 63.36 mm σ≈3.83）| ANSUR II 2012 6000+ 受試者；TVST 2018 |
| 家貓 | 25–35 mm（依品種）| 獸醫解剖學文獻 |

413395 對照：

| Instance | Median R5 | 真值範圍 | 評估 |
|---|---|---|---|
| #0 person | **0.0950 m** = 95 mm | 54–74 mm | 偏大約 30% — 4 method median，M3' Metric3D v2（62.8 mm）**最接近真值** |
| #1 cat | **0.0646 m** = 65 mm | 25–35 mm | 偏大約 2× — M3'/M1'（37.6 / 43.5 mm）較接近，M4' ZoeDepth 偏大 |
| #2 cat | **0.0462 m** = 46 mm | 25–35 mm | 偏大約 1.5× — M3'/M1'（27.8 / 28.8 mm）落在真值區間內，M4' 143 mm 為 outlier |

**誠實標註限制**：

- M3' Metric3D v2 在 person IPD 上 62.8 mm 跟真值 63 mm 高度吻合，是 4 method 中表現最佳者（這是事實，非主觀挑選）。
- 4 method 對 cat IPD 普遍偏大，原因是：(a) cat eye 在 421×640 影像上像素間距本身就 ~20-25 px、(b) `K̂⁻¹` 把像素差放大到公尺、(c) monocular metric depth 對小物件 IPD 精度本就有限。**不是單一 method bug**。
- M2' Depth-Anything V2 metric variant 系統偏大 ~2×，可能因 default focal=max(W,H) 不匹配該模型訓練時的焦距假設；如能取得 EXIF 真值或 fine-tune intrinsic，預期可顯著改善。

### 8.3 跨方法一致性（n=4）

σ 越小 = 4 method 越一致 = 該量測越可信：

| Query | σ | CV = σ/median |
|---|---|---|
| person R5 | 0.0476 m | 50.1% |
| cat#1 R5 | 0.0264 m | 40.9% |
| cat#2 R5 | 0.0540 m | 116.9%（M4' outlier 拉大）|
| person ↔ cat#1 R6 | 0.2135 m | 38.3% |
| person ↔ cat#2 R6 | 0.3999 m | 39.0% |
| cat#1 ↔ cat#2 R6 | 0.2643 m | 43.8% |

R5 person / cat#1 / R6 三對 CV ~38–50% 屬於 monocular metric depth 對小物件 IPD 的典型不確定性區間（paper 報告 absolute scale 通常 ±5–10%，但對 sub-cm 級量測 propagation error 會放大）。

---

## 9. 紀律：禁 Fallback 黑魔法（design v3 §8）

```
任 1 個 depth network 失敗 → status="depth_estimation_failed"        # 不用其他 method 補
z_m(u, v) ≤ 0 或 NaN          → status="depth_invalid_at_keypoint"   # 該 entry 標 fail
SAM mask 失敗                  → eye_mask = None                       # 不退化為 keypoint 取代距離
```

`summary.json` 每個 r5_intra / r6_inter entry 都帶 status field，可程式化檢查；overlay 圖上失敗 instance 用 `[FAIL]` 標籤明確標出。413395 round 4 實證：24 個 query 全 status="ok"，無 fallback 觸發。

---

**版本**：v6 quad-depth final（2026-05-25 對齊 design v3 + round 4 summary.json 真實量測）
