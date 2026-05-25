# COCO Animal Eye Metrology

> 將圖像分割（Image Segmentation）模型的輸出應用於量測學（Metrology）任務 — 動物 + 人類雙眼距離量測。
> **Wiwynn 面試題目（1）完整 deliverable**，聚焦單張代表性圖片 `413395.jpg`（1 person + 2 cats）。

---

## 1. 專案介紹

本專案實作一條完整 pipeline，將 COCO val2017 影像中的 instance segmentation 結果應用於以下量測：

- **R3**：用 segmentation 模型框出每隻動物（及人類）的輪廓
- **R4**：用 segmentation 模型框出每隻 instance 的眼睛
- **R5**：量測每隻 instance 雙眼之間的距離（intra-instance interocular distance）
- **R6**：量測任意兩個 instance 右眼之間的距離（inter-instance right-eye distance）

採用 **5 套獨立量測方法**（M1-M5）進行 ablation，每套各有獨立的：
- 量測公式
- 評估標準公式
- 驗證方式

最終以 **盲評資料驅動** 選定最佳方法（不預設結論）。

---

## 2. 技術棧

| 元件 | 模型 / 工具 | 用途 |
|---|---|---|
| Animal/Person Segmentation | **YOLOv8x-seg**（Ultralytics, COCO 80 類）+ class-specific NMS | R3 輪廓 segmentation |
| Person eye keypoint | **YOLOv8m-pose**（COCO human pose, kp[1]=L_Eye, kp[2]=R_Eye）| R4 人類眼睛 |
| Cat face detection | **OpenCV Haar `frontalcatface.xml`** | R4 貓臉偵測 |
| Dog face detection | **Florence-2 `"dog face"` phrase grounding**（fallback animal bbox 上半 50%）| R4 狗臉偵測 |
| Eye position from face | **解剖學 prior**（face bbox 的 33%/67%×40% 推估雙眼）| R4 從臉部 crop 推眼睛 |
| Eye mask | **SAM 2.1 hiera tiny** point prompt | R4 眼睛 mask |
| Distance measurement | **5 套方法 M1-M5** （pixel-based）| R5/R6 量測 |
| Framework | Python 3.10, PyTorch 2.12+, transformers 5.0, OpenCV 4.9 | — |
| Tests | pytest 114 cases | L1 驗證 |
| API | FastAPI + uvicorn | inference endpoint |
| Container | Docker + docker-compose | CPU/GPU profile |

---

## 3. 本地運行步驟

```bash
# 建立虛擬環境
python -m venv .venv && source .venv/bin/activate

# 安裝依賴
pip install -r requirements.txt

# 一步跑完 final pipeline（含 R3 + R4 + R5 + R6）
PYTHONPATH=. python scripts/run_final_pipeline.py

# 跑 5 量測方法 ablation（產出 5 個 method overlay）
PYTHONPATH=. python scripts/run_5methods.py

# 跑單元測試
pytest tests/ -v
```

輸出位置：
- `outputs/final_pipeline/000000413395.jpg` — 統一輸出 overlay
- `outputs/methods/413395_M1.jpg` ~ `413395_M5.jpg` — 5 方法 overlay
- `outputs/methods/summary.json` — 完整量測結果 + Bland-Altman

---

## 4. Docker 部署指令

```bash
# CPU
docker compose up api

# GPU（需 NVIDIA Container Toolkit）
docker compose --profile gpu up api-gpu

# 自訂環境變數
cp .env.example .env
# 編輯 .env 後再 docker compose up
```

---

## 5. API 文件連結

啟動服務後：
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

主要 endpoint：
- `GET /health` — 模型載入狀態
- `POST /infer` — 上傳圖片，回傳完整 R3 + R4 + R5 + R6 結果

完整 schema 見 `src/api/server.py` Pydantic models。

---

## 6. 測試帳號資訊

**本系統為 CV pipeline，無使用者驗證、無資料庫、無需登入帳號**。
直接執行 `python scripts/run_final_pipeline.py` 或啟動 API 即可。

---

## 7. 系統架構

詳見 [docs/system_architecture.md](docs/system_architecture.md)（含 4 個 mermaid 圖：pipeline 全景 / 物種特化 routing / 5 方法 ensemble / 部署架構）。

---

## 8. 量測方法說明

詳見：
- [docs/model_choice.md](docs/model_choice.md) — 每個 AI 模型的選擇理由 + 評估公式
- [docs/metrology_formula.md](docs/metrology_formula.md) — 5 套量測方法（M1-M5）公式 + 驗證
- [docs/evaluation_baseline.md](docs/evaluation_baseline.md) — 413395 完整實證結果 + 盲評排名

---

## 9. 重要實證（413395 單張代表性圖片）

YOLOv8x-seg 偵測 **3 個 instance**（class NMS dedup 後）：
- person × 1（YOLOv8m-pose 取雙眼）
- cat × 2（Haar face + anatomical 取雙眼）

3/3 instances 全部成功標出雙眼 keypoint，並透過 SAM 2.1 切出眼睛 mask。

**5 方法盲評排名**（5 軸 × 0/1/2 = 10 分制，**獨立 Opus 4.7 sub-agent 不知方法名稱**）：

| 排名 | 方法 | 分數 | 判定 |
|---|---|---|---|
| 🥇 | **M2 Mask Centroid Euclidean** | **9/10** | **PASS** |
| 🥈 | M4 Anatomical Sanity Weighted | 8/10 | PASS |
| 🥉 | M5 Multi-Method Ensemble | 7/10 | MARGINAL |
| 4 | M3 Mask Bbox-Center | 5/10 | MARGINAL |
| 5 | M1 Keypoint Euclidean | 3/10 | FAIL |

**Production 推薦：M2 Mask Centroid Euclidean**（基於 SAM mask 的質心，視覺與量測精度最佳）。

⚠️ **N=1 樣本限制**：本盲評在 1 張代表圖片上進行，統計顯著性有限。完整 GT-based MAE/RMSE 評估需更大樣本 + 人工標註。詳見 `docs/evaluation_baseline.md`。

---

## 10. 完整測試

```bash
pytest tests/ -v   # 114 passed
```

---

## 11. 交付物

| Wiwynn 交付物 | 路徑 |
|---|---|
| 1. GitHub 代碼 | https://github.com/DennisPai/Wiwynn_test_COCOSegmentation |
| 2. README.md | 本檔 |
| 3. .env.example | `.env.example` |
| 4. CSV 範例 | `samples/instances.csv`（image_id + 預期 instance count）|
| 5. 系統架構圖 | `docs/system_architecture.md`（mermaid）|

---

**Version**: v5 final (2026-05-25)
**Focused image**: `samples/images/000000413395.jpg`（COCO val2017）
