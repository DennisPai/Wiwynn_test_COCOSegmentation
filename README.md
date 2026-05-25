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

每個 depth method 對影像生 dense metric depth `z(u,v)` + 相機內參 `K̂`，再對 hybrid keypoint 位置做 3D back-projection `P = z·K̂⁻¹·[u,v,1]ᵀ`，最後計算 `‖P_L - P_R‖₂`。對 413395 三個 instance 各算一個 R5 距離。

| Instance | M1' UniDepth | M2' DA-V2 | M3' Metric3D v2 | M4' ZoeDepth | Median ± σ |
|---|---|---|---|---|---|
| #0 person | 0.0976 m | 0.1745 m | 0.0628 m | 0.0924 m | **0.0950 ± 0.0476 m** |
| #1 cat | 0.0435 m | 0.0858 m | 0.0376 m | 0.0865 m | **0.0646 ± 0.0264 m** |
| #2 cat | 0.0288 m | 0.0636 m | 0.0278 m | 0.1429 m | **0.0462 ± 0.0540 m** |

![Stage 3 — M1' UniDepth](outputs/stages/stage3_r5_intra_eye_distance_M1prime.jpg)
![Stage 3 — M2' Depth-Anything V2](outputs/stages/stage3_r5_intra_eye_distance_M2prime.jpg)
![Stage 3 — M3' Metric3D v2](outputs/stages/stage3_r5_intra_eye_distance_M3prime.jpg)
![Stage 3 — M4' ZoeDepth](outputs/stages/stage3_r5_intra_eye_distance_M4prime.jpg)

### Stage 4：R6 跨 Instance 右眼距離（公尺）

對每對 instance (i, j)，用 3D back-projected 右眼座標算 `‖P_R^i - P_R^j‖₂`，共 C(3, 2) = 3 對。

| Pair | M1' | M2' | M3' | M4' | Median ± σ |
|---|---|---|---|---|---|
| person ↔ cat #1 | 0.4900 | 0.8930 | 0.4047 | 0.6260 | **0.5580 ± 0.2135 m** |
| person ↔ cat #2 | 0.9314 | 1.6610 | 0.7303 | 1.1184 | **1.0249 ± 0.3999 m** |
| cat #1 ↔ cat #2 | 0.5902 | 1.0842 | 0.4929 | 0.6158 | **0.6030 ± 0.2643 m** |

![Stage 4 — M1' UniDepth](outputs/stages/stage4_r6_inter_right_eye_distance_M1prime.jpg)
![Stage 4 — M2' Depth-Anything V2](outputs/stages/stage4_r6_inter_right_eye_distance_M2prime.jpg)
![Stage 4 — M3' Metric3D v2](outputs/stages/stage4_r6_inter_right_eye_distance_M3prime.jpg)
![Stage 4 — M4' ZoeDepth](outputs/stages/stage4_r6_inter_right_eye_distance_M4prime.jpg)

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

**版本**：v6 quad-depth final（2026-05-25）
**評估圖片**：`samples/images/000000413395.jpg`（COCO val2017）
**Pipeline version 標籤**：`v3_quad_depth`（`outputs/methods_v3/summary.json` 內 `pipeline_version`）
