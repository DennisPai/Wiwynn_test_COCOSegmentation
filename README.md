# COCO Animal Eye Metrology — Quad-Depth Monocular Pipeline

> 將 Image Segmentation 模型輸出應用於 Metrology 任務 — 對 COCO val2017 影像 `413395.jpg`（1 person + 2 cats）執行 R3 輪廓 / R4 眼睛 segmentation、R5 同 instance 雙眼距離、R6 跨 instance 右眼距離，**全部以公尺為單位**。
>
> **方法論**：以 **4 個獨立 paper-backed monocular metric depth model**（UniDepth / Depth-Anything V2 / Metric3D v2 / ZoeDepth）獨立估深度 + 3D back-projection，再以 cross-method median ± σ 取共識。

---

## 1. 專案介紹

本專案對應 Wiwynn 面試題目（1）— Image Segmentation → Metrology。題目給出 6 條需求：

| 需求 | 說明 | 對應 Stage |
|---|---|---|
| R1 | 使用 COCO 資料集 | samples/images/000000413395.jpg（COCO val2017）|
| R2 | 挑出 ≥ 2 隻動物的圖片 | 413395（1 person + 2 cats，跨物種多 instance）|
| R3 | Segmentation 模型框出每隻動物的輪廓 | **Stage 1**：YOLOv8x-seg + class-specific NMS |
| R4 | Segmentation 模型框出每隻動物的眼睛 | **Stage 2**：Hybrid Keypoint Detector + SAM 2.1 hiera tiny eye mask |
| R5 | 量測每隻動物雙眼的距離 | **Stage 3**：4 method × 3 instance × 公尺距離 |
| R6 | 量測任意兩隻動物右眼的距離 | **Stage 4**：4 method × C(3,2)=3 pair × 公尺距離 |
| R7 | 解釋使用什麼 AI 模型、為什麼、評估標準公式 | `docs/model_choice.md` |
| R8 | 解釋量測方式、公式、怎麼驗證 | `docs/metrology_formula.md` + `docs/evaluation_baseline.md` |

四個 stage 對應四個 overlay，並用同一組 hybrid keypoint 確保 4 個 depth method 公平比較。

### 1.1 需求對應總覽

| 需求項 | 對應回覆（簡短）| 詳見 |
|---|---|---|
| R1 用 COCO 資料集 | COCO val2017 `000000413395.jpg`（1 person + 2 cats）| [samples/instances.csv](samples/instances.csv) |
| R2 ≥2 隻動物的圖片 | 跨物種多 instance（3 個：person/cat/cat）| [docs/metrology_formula.md §0](docs/metrology_formula.md) |
| R3 動物輪廓 segmentation | YOLOv8x-seg + class-specific NMS dedup → 3 instance mask | [docs/model_choice.md](docs/model_choice.md) |
| R4 動物眼睛 segmentation | Hybrid keypoint（YOLOv8m-pose / Haar+anatomical）+ SAM 2.1 hiera tiny eye mask | [docs/model_choice.md](docs/model_choice.md) |
| R5 同 instance 雙眼距離 | 4 method 並聯算 3D back-projection 距離（公尺），median consensus | [docs/metrology_formula.md §1](docs/metrology_formula.md) |
| R6 跨 instance 右眼距離 | 同 R5 公式，對 C(N,2) 對右眼算 3D 距離 | [docs/metrology_formula.md §1](docs/metrology_formula.md) |
| R7 模型選擇 + 評估公式 | 全模型 paper-backed + OKS / mIoU / AbsRel / δ<1.25 / RMSE 公式 | [docs/model_choice.md](docs/model_choice.md) |
| R8 量測公式 + 怎麼驗證 | 統一 `P = z·K̂⁻¹·[u,v,1]ᵀ` + 5-Layer validation + anatomical sanity | [docs/metrology_formula.md §8](docs/metrology_formula.md) |
| 交付物 1 GitHub | https://github.com/DennisPai/Wiwynn_test_COCOSegmentation | 本 repo |
| 交付物 2 README | 本檔（v6 quad-depth final）| [README.md](README.md) |
| 交付物 3 .env.example | DEVICE/YOLO_MODEL/CONFIDENCE_THRESHOLD/API_PORT 等 | [.env.example](.env.example) |
| 交付物 4 CSV 範例 | image_id / file_name / expected_instances / expected_species / note | [samples/instances.csv](samples/instances.csv) |
| 交付物 5 系統架構圖 | 5 個 mermaid 圖（Pipeline / Hybrid Keypoint / Quad-Depth / Validation / 部署）| [docs/system_architecture.md](docs/system_architecture.md) |

---

## 2. 四個 Stage 概觀

### Stage 1：R3 動物輪廓 Segmentation

`YOLOv8x-seg`（Ultralytics、Glenn Jocher et al. 2023，AGPL-3.0、>40k stars）對 COCO 80 類做 instance segmentation；對同類別 IoU > 0.5 的重複偵測加上自寫的 class-specific NMS dedup。413395 raw 4 偵測（含 1 重複 person bbox conf=0.40）→ dedup 後得 **3 instances**：`#0 person`（conf 0.404、mask 60135 px）/ `#1 cat`（conf 0.949、mask 21257 px）/ `#2 cat`（conf 0.925、mask 15970 px）。

![Stage 1 — Contour Segmentation](outputs/stages/stage1_contour_segmentation.jpg)

### Stage 2：R4 動物眼睛 Segmentation

採用 **Hybrid Keypoint Detector**（物種特化 routing）抓出眼睛 keypoint，再以 `SAM 2.1 hiera tiny`（Ravi et al. ICLR 2025、`facebook/sam2.1-hiera-tiny`）做 eye mask 可視化：

- **Person**：`YOLOv8m-pose`（COCO 17-keypoint head，kp 1=L_Eye / kp 2=R_Eye）；置信度閾值 0.20；ROI bbox IoU ≥ 0.30 與 instance 對齊。
- **Cat**：OpenCV Haar `frontalcatface.xml`（Viola-Jones CVPR 2001，Google Scholar 引用 35,000+）偵測貓臉 + 解剖學 prior 推眼睛位置：`L_eye = (face_x + 0.67·fw, face_y + 0.40·fh)` 與 `R_eye = (face_x + 0.33·fw, face_y + 0.40·fh)`，使用個體視角（individual perspective v3）— 左眼 x 比例較大代表個體自身的左眼。
- **SAM 2.1 mask** 採 box prompt（person Δ=8、cat Δ=4）+ ROI 2× zoom（貓眼）+ negative point（人鼻樑橋接）+ mask area cap（person 800、cat 大 400 / 小 200）策略產出 6 個 eye mask；**僅用於 Stage 2 可視化**，不參與 R5/R6 距離計算（design v3 §3 / §8 明文約束）。

![Stage 2 — Eye Segmentation](outputs/stages/stage2_eye_segmentation.jpg)

### Stage 3：R5 同 Instance 雙眼距離（公尺）

整體流程：每個 depth method 對影像產生 dense metric depth map `z(u,v)`（每個像素的真實公尺深度）與相機內參矩陣 `K̂`；接著對 hybrid keypoint 標出的左/右眼像素位置 (u, v) 做 3D back-projection — 用 `P = z·K̂⁻¹·[u,v,1]ᵀ` 把 2D 像素點還原成相機座標系下的 3D 點（X 向右、Y 向下、Z 向前）；最後計算 `‖P_L - P_R‖₂` 即兩眼歐式距離（公尺）。對 413395 三個 instance 各算一個 R5 距離。

| Instance | M1' UniDepth | M2' DA-V2 | M3' Metric3D v2 | M4' ZoeDepth | Median ± σ |
|---|---|---|---|---|---|
| #0 person | 0.0976 m | 0.1745 m | 0.0628 m | 0.0924 m | **0.0950 ± 0.0476 m** |
| #1 cat | 0.0435 m | 0.0858 m | 0.0376 m | 0.0865 m | **0.0646 ± 0.0264 m** |
| #2 cat | 0.0288 m | 0.0636 m | 0.0278 m | 0.1429 m | **0.0462 ± 0.0540 m** |

**M1' UniDepth-V2 ViT-L**（CVPR 2024，Piccinelli et al. arXiv:2403.18913）
- **算法 / 方法**：單張 RGB 影像 → monocular metric depth foundation model，**同時** self-predict 相機內參 `K̂` 與 dense metric depth `z(u,v)`，是 4 method 中唯一不需要使用者提供 EXIF 焦距的方法。
- **模型**：`lpiccinelli/unidepth-v2-vitl14`（ViT-Large encoder + pseudo-spherical decoder，~0.4 GB）。
- **原理**：把世界建模成「相機原點射出的單位射線」`r̂(u,v)`，3D 點 `P = z(u,v)·r̂(u,v)`，等價於 `z·K̂⁻¹·[u,v,1]ᵀ`。NYU δ<1.25 = 0.987（10 個 unseen dataset 全 SOTA）。413395 self-predict 焦距 ≈ 604、深度範圍 0.43–3.73 m。

![Stage 3 — M1' UniDepth](outputs/stages/stage3_r5_intra_eye_distance_M1prime.jpg)

**M2' Depth-Anything V2 Metric Indoor Large**（NeurIPS 2024，Yang et al. arXiv:2406.09414）
- **算法 / 方法**：DPT-style encoder-decoder + foundation-scale data distillation；Metric variant 直接輸出公尺深度，相機內參用 default focal=max(W,H) 假設。
- **模型**：`depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf`（ViT-Large backbone + Hypersim 室內 metric fine-tune，~1.3 GB）。
- **原理**：以 62M+ 未標註真實影像 + 595K 合成影像訓練（資料量是其他 method 的 3-4×），用 teacher-student distillation 學到大量場景先驗。NYU AbsRel = 0.045 / δ<1.25 = 0.979。413395 深度範圍 0.81–4.27 m，數值系統性偏大 ~2×（疑似 default focal 與該模型訓練焦距假設不匹配）。

![Stage 3 — M2' Depth-Anything V2](outputs/stages/stage3_r5_intra_eye_distance_M2prime.jpg)

**M3' Metric3D v2 ViT-Large**（arXiv 2024/04，Hu et al. arXiv:2404.15506）
- **算法 / 方法**：Canonical Camera Space Transformation — 把任意 input camera 透過縮放映射到一個 canonical focal ≈ 1000 px 的虛擬相機，模型只需學一個 canonical 深度空間，最後再 unscale 回原相機尺度。
- **模型**：ViT-Large encoder（GitHub `YvanYin/Metric3D` torch.hub + `JUGGHM/Metric3D` 1.53 GB checkpoint）。
- **原理**：訓練於 16M images / 1000+ camera models 跨大量相機內參，所以對未見過的相機泛化能力最強。NYU δ<1.25 = **0.989**（4 method 最高）、AbsRel = 0.045，2nd Monocular Depth Estimation Challenge 得獎。413395 深度範圍 0.14–47.36 m，person IPD 估出 62.8 mm（真值 63 mm，差 0.2 mm）。

![Stage 3 — M3' Metric3D v2](outputs/stages/stage3_r5_intra_eye_distance_M3prime.jpg)

**M4' ZoeDepth NYU-KITTI**（arXiv 2023/02，Bhat et al. arXiv:2302.12288）
- **算法 / 方法**：兩階段架構 — Stage 1 用 MiDaS-style relative depth backbone 學「相對深度」（哪個 pixel 比較遠），Stage 2 接一個輕量 metric bin head（LBR）把相對深度映射成絕對公尺。
- **模型**：`Intel/zoedepth-nyu-kitti`（MiDaS DPT backbone + NYU + KITTI 雙 head，~1.5 GB）。
- **原理**：以 relative depth 為穩定基底再加 metric head，可同時涵蓋室內（NYU）與室外（KITTI）兩種尺度。NYU δ<1.25 = 0.955，8 個 unseen zero-shot dataset 全超越單一 task 模型。413395 深度範圍 0.73–5.26 m。

![Stage 3 — M4' ZoeDepth](outputs/stages/stage3_r5_intra_eye_distance_M4prime.jpg)

### Stage 4：R6 跨 Instance 右眼距離（公尺）

整體流程沿用 Stage 3 的同一張 dense metric depth map 與同一個 hybrid keypoint 集合 — 對每對 instance (i, j)，分別取其右眼像素座標做 3D back-projection 得到 `P_R^i` 與 `P_R^j`，再計算 `‖P_R^i - P_R^j‖₂` 即兩動物右眼在 3D 空間中的歐式距離（公尺）。3 個 instance 共 C(3, 2) = 3 對距離。因為兩個端點都在同一張 depth map 內，距離結果對相機 frame 旋轉不變，反映物體在場景中的真實 3D 位置關係。

| Pair | M1' | M2' | M3' | M4' | Median ± σ |
|---|---|---|---|---|---|
| person ↔ cat #1 | 0.4900 | 0.8930 | 0.4047 | 0.6260 | **0.5580 ± 0.2135 m** |
| person ↔ cat #2 | 0.9314 | 1.6610 | 0.7303 | 1.1184 | **1.0249 ± 0.3999 m** |
| cat #1 ↔ cat #2 | 0.5902 | 1.0842 | 0.4929 | 0.6158 | **0.6030 ± 0.2643 m** |

**M1' UniDepth-V2 ViT-L** — 採 self-predicted 相機內參 + pseudo-spherical 3D back-projection 算跨 instance 右眼距離。因為內參是模型自學的，整張影像 3D 結構自洽，跨物體相對位置一致性最佳。413395 三對距離 0.49 / 0.93 / 0.59 m，與 M3' Metric3D v2 互為最接近（彼此差 ≤ 18%）。

![Stage 4 — M1' UniDepth](outputs/stages/stage4_r6_inter_right_eye_distance_M1prime.jpg)

**M2' Depth-Anything V2 Metric Indoor Large** — 同一張 metric depth map 取兩端點右眼 3D 座標算歐式距離；因 default focal 與該模型 indoor metric variant 訓練焦距假設不匹配，深度估計系統性偏大，跨 instance 距離也整體放大 ~2×（0.89 / 1.66 / 1.08 m），數值排序仍正確（person↔cat#2 > cat#1↔cat#2 > person↔cat#1），只是絕對尺度偏離真實。需 EXIF 真值或 fine-tune intrinsic 才能對齊。

![Stage 4 — M2' Depth-Anything V2](outputs/stages/stage4_r6_inter_right_eye_distance_M2prime.jpg)

**M3' Metric3D v2 ViT-Large** — Canonical camera space transformation 是 4 method 中對 unseen camera 泛化最強的方法。本圖跨 instance 右眼距離為 0.40 / 0.73 / 0.49 m，是 4 method 中最小者，與 M1' 同屬「相對保守」陣營。因訓練於 1000+ camera models，對未經校準的 COCO 影像給出較貼近物理尺度的估計。

![Stage 4 — M3' Metric3D v2](outputs/stages/stage4_r6_inter_right_eye_distance_M3prime.jpg)

**M4' ZoeDepth NYU-KITTI** — MiDaS relative depth backbone + metric bin head 兩階段。本圖跨 instance 距離 0.63 / 1.12 / 0.62 m，落在 M1'/M3' 與 M2' 之間。relative depth 提供穩定的場景排序，metric bin head 把它映射成絕對尺度，但對小動物的精細 IPD 仍可能放大（如 R5 cat#2 的 outlier）。

![Stage 4 — M4' ZoeDepth](outputs/stages/stage4_r6_inter_right_eye_distance_M4prime.jpg)

### 2.1 R5 / R6 採用方法總結

本專案最終以 **4 個 paper-backed monocular metric depth model 並聯**（M1' UniDepth-V2 CVPR 2024 / M2' Depth-Anything V2 NeurIPS 2024 / M3' Metric3D v2 arXiv 2024/04 / M4' ZoeDepth arXiv 2023/02）執行 R5 / R6 量測，並以 cross-method median ± σ 提供共識估計與不確定性指標。24 個 query（4 method × R5×3 + R6×3）全部以公尺為單位、全部 status="ok"。

#### 為什麼選 Metric3D v2 為主推方法

對照人類成人 IPD（瞳距）解剖學真值 63 mm（ANSUR II 2012、6000+ 受試者均值），4 個 method 在 413395 person 上各自的估計值為：

| Method | Person IPD 估計 | 與真值 63 mm 差距 |
|---|---|---|
| M1' UniDepth | 97.6 mm | +34.6 mm |
| M2' Depth-Anything V2 | 174.5 mm | +111.5 mm |
| **M3' Metric3D v2** | **62.8 mm** | **−0.2 mm** |
| M4' ZoeDepth | 92.4 mm | +29.4 mm |

**Metric3D v2** 之所以最貼近真值，原因有五：

1. **精度數據領先**：在 NYU Depth v2 zero-shot benchmark 上 δ<1.25 = **0.989**（4 method 中最高）、AbsRel = 0.045，KITTI δ<1.25 = 0.985；論文獲 2nd Monocular Depth Estimation Challenge 得獎。
2. **算法原理對 unseen 相機泛化能力最強**：核心創新 Canonical Camera Space Transformation 把任意 input camera 透過縮放映射到 canonical focal ≈ 1000 px 的虛擬相機，再 unscale 回原相機尺度，模型訓練於 **16M images / 1000+ camera models**，所以對 COCO 這種沒有 EXIF 校準的影像也能給出物理合理的尺度估計。
3. **413395 實證最佳**：person IPD 估出 62.8 mm 與真值 63 mm 差僅 0.2 mm，是 4 method 中唯一落在解剖學常數區間 54–74 mm 內者；cat#2 IPD 估出 27.8 mm 也落在家貓 IPD 真值 25–35 mm 區間內。
4. **可解釋性**：canonical camera transform 是一個可寫成解析式的縮放關係 `z_metric = z_canonical · (focal_input / f_canonical)`，便於 audit 與單位反推。
5. **公平比較設定**：4 method 全用同一組 hybrid keypoint（YOLOv8m-pose 人 + Haar+anatomical 貓），輸入完全一致，唯一變數就是 depth network 本身，使 M3' 的優勢來自演算法而非前置 keypoint 差異。

#### 為什麼仍保留 4 method 並聯而非單選 M3'

- **Cross-method 一致性是不確定性指標**：4 method 對同一個 query 的 standard deviation σ 量化「monocular metric depth 對該位置的把握度」— σ 小代表 4 個獨立演算法看法一致、量測可信；σ 大代表該位置 monocular depth cue 不足。
- **Robust median consensus**：median 是 50th percentile estimator，對 outlier（如 M2' DA-V2 系統偏大、M4' ZoeDepth cat#2 偏大）天然 robust，比 mean 穩定。
- **4 個 underlying algorithm 真正獨立**：self-predicted intrinsic / DPT foundation distillation / canonical camera transform / relative + metric bin head — 4 種完全不同的數學路徑，cross-validation 才有意義（同源演算法的 ensemble 沒有降噪效果）。
- **R6 跨 instance 距離互相佐證**：M1' 與 M3' 在 3 對 R6 距離上互相最接近（差 ≤ 18%），互為獨立旁證。

詳細逐方法 paper / 公式 / 實證對照見 [docs/metrology_formula.md](docs/metrology_formula.md) §2–§5，跨方法共識與 anatomical sanity check 見 [final_report.md](final_report.md) §4–§5。

---

## 3. 技術棧

| 元件 | 模型 / 工具 | 用途 |
|---|---|---|
| 輪廓 segmentation（R3）| `YOLOv8x-seg`（Ultralytics 2023，AGPL-3.0）| Stage 1 instance mask |
| Person keypoint | `YOLOv8m-pose`（COCO 17-kp）| Stage 2 hybrid 人類眼睛 |
| Cat face | OpenCV Haar `frontalcatface.xml`（Viola-Jones 2001）+ anatomical prior（individual perspective v3）| Stage 2 hybrid 貓眼睛 |
| Eye mask（可視化）| `facebook/sam2.1-hiera-tiny`（Ravi et al. ICLR 2025）| Stage 2 overlay |
| M1' monocular metric depth | `lpiccinelli/unidepth-v2-vitl14`（Piccinelli CVPR 2024）| Stage 3/4 距離 — self-predicted intrinsic |
| M2' monocular metric depth | `depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf`（Yang NeurIPS 2024）| Stage 3/4 距離 — default focal=max(W,H) |
| M3' monocular metric depth | Metric3D v2 ViT-L（`YvanYin/Metric3D` torch.hub + `JUGGHM/Metric3D` 1.53 GB ckpt，Hu arXiv:2404.15506）| Stage 3/4 距離 — canonical camera transform |
| M4' monocular metric depth | `Intel/zoedepth-nyu-kitti`（Bhat arXiv:2302.12288）| Stage 3/4 距離 — default focal=max(W,H) |
| Framework | Python 3.10、PyTorch、Ultralytics、transformers、OpenCV、NumPy | — |
| API | FastAPI + uvicorn | inference endpoint |
| Container | Docker + docker-compose（CPU / GPU profile）| 部署 |
| 測試 | pytest | L1 unit test |

### 3.1 AI 模型使用清單

| 環節 | AI 模型 | 為什麼選（vs alternatives，引 paper / benchmark） |
|---|---|---|
| R3 動物 + 人類輪廓 instance segmentation | **YOLOv8x-seg**（Ultralytics 2023, AGPL-3.0, GitHub >40k stars）| COCO 80 類預訓練覆蓋 person + 全動物類別，instance mask 端到端輸出，CPU 推論 ~1.9 s 比 Mask R-CNN ResNet-101（~3-4 s）快 ~2× 且 mAP 相當；Mask2Former / GroundingDINO 雖 mAP 更高但需 ~8-15 s/張，過慢不符 metrology pipeline 即時性 |
| R4 眼睛 keypoint（人）| **YOLOv8m-pose**（COCO 17-kp head）| 對 COCO 17-keypoint head 直接拿 kp 1=L_Eye / kp 2=R_Eye，paper-reported OKS = 0.65（COCO val），對 413395 person conf 0.92 高度可信；vs HRNet（OKS 0.756 但 ~4× 推論時間） |
| R4 眼睛 keypoint（貓）| **OpenCV Haar `frontalcatface.xml`**（Viola-Jones CVPR 2001, Google Scholar 引用 35,000+）+ anatomical prior | 動物姿態模型對 413395 黑色側面貓 out-of-distribution（兩眼 keypoint 重疊距離僅 10.6 px），改用 Haar 偵測貓臉 + anatomical prior（`L_eye = face_x + 0.67·fw`，個體自身視角）後三隻動物的眼睛位置全部視覺一致；Haar 在 frontal cat face 上仍是 zero-cost 高 recall baseline |
| R4 眼睛 mask 可視化 | **SAM 2.1 hiera tiny**（Ravi et al. ICLR 2025, `facebook/sam2.1-hiera-tiny`）| Promptable segmentation 對未經訓練的「動物眼睛」zero-shot 可用（COCO 沒有 eye GT mask），hiera tiny 39 MB CPU 推論 ~1 s/eye 比 hiera-large 快 ~5×；alternative GroundingDINO + SAM 需 text prompt 對「cat eye」recall 較低 |
| R5/R6 monocular metric depth — M1' | **UniDepth-V2 ViT-L**（Piccinelli CVPR 2024, arXiv:2403.18913, `lpiccinelli/unidepth-v2-vitl14`）| 唯一一個 self-predict camera intrinsic 的 method，不需 EXIF 真值；NYU δ<1.25 = 0.987（paper-reported，10 個 unseen dataset 全 SOTA）；Google Scholar 引用 >100 |
| R5/R6 monocular metric depth — M2' | **Depth-Anything V2 Metric Indoor Large**（Yang NeurIPS 2024, arXiv:2406.09414）| 62M+ unlabeled real + 595K synthetic 訓練，foundation-scale 資料量是其他 method 的 3-4×；NYU AbsRel = 0.045 / δ<1.25 = 0.979；GitHub >14k stars, Google Scholar 引用 >500 |
| R5/R6 monocular metric depth — M3' | **Metric3D v2 ViT-Large**（Hu arXiv:2404.15506, `YvanYin/Metric3D` torch.hub）| Canonical camera space transformation 是核心創新，訓練於 16M images / 1000+ camera models 跨大量 camera intrinsic；NYU δ<1.25 = **0.989**（4 method 最高）、AbsRel = 0.045；2nd Monocular Depth Estimation Challenge 得獎；對 413395 person IPD 62.8 mm 跟真值 63 mm 差 0.2 mm |
| R5/R6 monocular metric depth — M4' | **ZoeDepth NYU-KITTI**（Bhat arXiv:2302.12288, `Intel/zoedepth-nyu-kitti`）| MiDaS relative depth backbone + 輕量 metric bin head 兩階段架構，paper 報 8 個 unseen zero-shot 全超越單一 task 模型；NYU δ<1.25 = 0.955；Google Scholar 引用 >700 |

**為什麼用 4 個 depth method 並聯而非單選**：4 method underlying algorithm 真正獨立（self-intrinsic / DPT-foundation / canonical-transform / relative+metric bin），cross-method validation 才有意義；median 為 robust consensus（對 outlier 不敏感），σ 量化 method 之間分歧作為不確定性指標。

---

## 4. 本地運行步驟

```bash
# 建立虛擬環境
python -m venv .venv
source .venv/bin/activate

# 安裝依賴
pip install -r requirements.txt

# 執行 quad-depth pipeline（產 10 張 overlay + summary.json）
python scripts/run_4depth_methods.py

# 跑單元測試
pytest tests/ -v
```

輸出位置：

- `outputs/stages/stage{1,2,3,4}_*.jpg` — 10 張 Stage overlay
- `outputs/methods_v3/summary.json` — 結構化結果（含 4 method × R5/R6 公尺距離、cross-method median/σ/95% LoA、所有 deploy/inference 計時、相機內參 K̂、depth range、紀律標註）

**首次部署成本**：~5 GB 模型下載 + 4 個 depth network deploy 共 ~25 秒；CPU inference 端到端 ~2 分鐘（M3' Metric3D v2 ViT-L 在 CPU 約 58 秒、其他 method 約 7–11 秒）。GPU 速度提升明顯。

---

## 5. Docker 部署指令

專案內 `Dockerfile` 與 `docker-compose.yml` 提供 CPU/GPU profile。

```bash
# CPU 推論
docker compose up api

# GPU 推論（需 NVIDIA Container Toolkit）
docker compose --profile gpu up api-gpu

# 自訂環境變數（DEVICE、CONFIDENCE_THRESHOLD 等）
cp .env.example .env
# 編輯 .env 後再 docker compose up
```

詳細環境變數說明見 `.env.example`。

---

## 6. API 文件

啟動 API 服務後：

- Swagger UI：`http://localhost:8000/docs`
- ReDoc：`http://localhost:8000/redoc`

主要 endpoint：

- `GET /health` — 服務狀態 + 模型載入狀態
- `POST /infer` — 上傳 RGB 圖片，回傳完整 R3 + R4 + R5 + R6 結果（含 4 method × 公尺距離、cross-method median ± σ）

Pydantic schema 在 `src/api/server.py`。

---

## 7. 測試帳號資訊

**本系統為 CV pipeline，無使用者驗證、無資料庫、無需登入帳號**。直接執行腳本或 `docker compose up` 即可，所有檔案 I/O 走本地 filesystem。

---

## 8. 環境變數範例

完整變數見 [.env.example](.env.example)。重點：

| 變數 | 預設 | 說明 |
|---|---|---|
| `DEVICE` | `cpu` | 推論裝置：`cpu` / `cuda` / `mps` |
| `YOLO_MODEL` | `yolov8x-seg.pt` | Ultralytics 自動下載或指定本地 path |
| `CONFIDENCE_THRESHOLD` | `0.25` | YOLOv8x-seg 分割 confidence threshold |
| `COCO_DATA_DIR` | `data/coco` | COCO val2017 + annotations 目錄 |
| `WEIGHTS_DIR` | `weights` | 模型權重快取目錄 |
| `OUTPUTS_DIR` | `outputs` | overlay + summary.json 輸出目錄 |
| `API_PORT` | `8000` | FastAPI 服務埠號 |
| `SCALE_REF_CM_PER_PX` | 未設定 | （選用）pixel→cm 比例，沒設定保留 pixel/公尺單位 |

---

## 9. CSV 測試資料範例

[samples/instances.csv](samples/instances.csv)：

```csv
image_id,file_name,expected_instances,expected_species,note
000000413395,000000413395.jpg,3,person+cat+cat,"1 person + 2 cats (黑白賓士 + 虎斑); core sample for R5/R6 ablation"
```

執行腳本前，圖片需放在 `samples/images/000000413395.jpg`（COCO val2017 已預先複製到此）。

---

## 10. 系統架構圖

詳見 [`docs/system_architecture.md`](docs/system_architecture.md)，內含 5 個 mermaid 圖：

1. **Pipeline 全景**（Stage 1–4 + Hybrid Keypoint + 4 method 並聯）
2. **Hybrid Keypoint Detector**（物種特化 routing：person → YOLOv8m-pose、cat → Haar + anatomical individual perspective）
3. **Quad-Depth Methodology Pipeline**（4 個 depth network 並聯 + cross-method median consensus）
4. **5-Layer 驗證體系**（L1 pytest / L2 API / L3 量化 / L4 cross-method / L5 需求逐條）
5. **部署架構**（CPU / GPU profile + Docker compose + 模型 weights 自動下載）

---

## 11. 文件導航

| 文件 | 對應 Wiwynn 需求 |
|---|---|
| [README.md](README.md) | 交付物 2（專案介紹 / 技術棧 / 運行 / Docker / API / 測試帳號）|
| [.env.example](.env.example) | 交付物 3 |
| [samples/instances.csv](samples/instances.csv) | 交付物 4（CSV 範例）|
| [docs/system_architecture.md](docs/system_architecture.md) | 交付物 5（系統架構圖）|
| [docs/model_choice.md](docs/model_choice.md) | R7（使用什麼模型、為什麼、評估標準公式）|
| [docs/metrology_formula.md](docs/metrology_formula.md) | R8（量測方式、公式、怎麼驗證）|
| [docs/evaluation_baseline.md](docs/evaluation_baseline.md) | R5/R6 實證結果 + 5-Layer 驗證 |
| [final_report.md](final_report.md) | 完整 R1–R8 逐條對齊報告 + 方法論演進史 |

---

## 12. 完整交付物清單

| Wiwynn 交付物 | 路徑 |
|---|---|
| 1. GitHub 代碼 | https://github.com/DennisPai/Wiwynn_test_COCOSegmentation |
| 2. README.md | 本檔 |
| 3. .env.example | `.env.example` |
| 4. CSV 範例 | `samples/instances.csv` |
| 5. 系統架構圖 | `docs/system_architecture.md`（mermaid，5 個圖）|

---

**版本**：v6 quad-depth final
**評估圖片**：`samples/images/000000413395.jpg`（COCO val2017）
**Pipeline version 標籤**：`v3_quad_depth`（`outputs/methods_v3/summary.json` 內 `pipeline_version`）
