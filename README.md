# COCO Animal Eye Metrology

基於 COCO 2017 資料集的動物實例分割與雙眼距離量測工具。
透過 YOLOv8x-seg 偵測動物輪廓，再以混合策略定位雙眼，計算同動物左右眼距離與跨動物右眼距離。

## 功能特色

- **實例分割**：YOLOv8x-seg 偵測 10 類 COCO 動物（鳥/貓/狗/馬/羊/牛/象/熊/斑馬/長頸鹿）
- **眼睛定位**：混合策略（Haar cascade 貓狗眼 + heuristic fallback），每點標記 confidence / method
- **距離量測**：同一動物雙眼距離 + 任兩動物右眼間距，支援 pixel 或真實 cm 換算
- **解剖學驗證**：自動 sanity check（對稱性 / 解剖學比例 / 跨方法一致性）
- **視覺化**：半透明 mask + bbox + 眼睛標點 + 量測線段
- **報告**：每次執行自動產生 Markdown 報告
- **API**：FastAPI 推論端點（`POST /infer`）
- **CLI**：typer 指令介面（`run` / `count-check` / `evaluate-segmentation` / `download-coco` / `serve`）

## 技術棧

| 元件 | 技術 |
|---|---|
| 分割模型 | Ultralytics YOLOv8x-seg（COCO 80 類預訓練）|
| 眼睛偵測 | OpenCV Haar cascade + heuristic |
| 資料集 | COCO val2017（5GB），附 8 張 sample 可立刻執行 |
| API 框架 | FastAPI + uvicorn |
| CLI | typer |
| 設定管理 | pydantic-settings |
| 容器化 | Docker 多階段建置，GPU/CPU 雙 profile |
| Python 版本 | 3.10 |

## 快速開始（本地執行）

### 1. 建立虛擬環境

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows
```

### 2. 安裝依賴

```bash
pip install -r requirements.txt
```

### 3. 執行 8 張 sample 圖片

repo 內已附 8 張含多動物的 COCO val2017 圖片（`samples/images/`），涵蓋 5 個物種（bird / cow / dog / horse / sheep），可立刻執行：

```bash
python -m src.cli run --images samples/images/
```

執行後：
- `outputs/overlay_*.jpg` — 視覺化結果
- `reports/report_*.md` — 量測報告

### 4. 下載完整 COCO val2017（可選，約 5GB）

```bash
python -m src.cli download-coco --data-dir data/coco
```

下載完成後可用完整資料集評估：

```bash
python -m src.cli run --images data/coco/val2017/
```

### 5. 執行評估

系統提供兩個評估命令，功能不同：

**count-check**（快速，只統計偵測數量比例）：

```bash
python -m src.cli count-check \
    --annotation data/coco/annotations/instances_val2017.json \
    --images-dir data/coco/val2017/ \
    --n-samples 50
```

> 注意：此命令計算的是「偵測到幾隻 vs GT 幾隻」的比例，**不等同於 mIoU 或 mAP**。

**evaluate-segmentation**（完整，計算真實 mIoU + mAP）：

```bash
python -m src.cli evaluate-segmentation \
    --annotation data/coco/annotations/instances_val2017.json \
    --images-dir data/coco/val2017/ \
    --n-samples 30 \
    --output-baseline docs/evaluation_baseline.md
```

輸出 mIoU + mAP@0.5 / mAP@0.75 / mAP@[.5:.95]，並將結果寫入 `docs/evaluation_baseline.md`。

## Docker 部署

### CPU 版本

```bash
docker compose up api
```

### GPU 版本（需 NVIDIA Container Toolkit）

```bash
docker compose --profile gpu up api-gpu
```

### 客製設定

複製 `.env.example` 為 `.env` 並修改：

```bash
cp .env.example .env
# 編輯 .env：DEVICE=cuda、CONFIDENCE_THRESHOLD=0.3 等
```

## API 文件

啟動服務後瀏覽：`http://localhost:8000/docs`

### GET /health

```json
{
  "status": "ok",
  "device": "cpu",
  "confidence_threshold": 0.25,
  "model": "yolov8x-seg.pt"
}
```

### POST /infer

上傳圖片，回傳完整量測結果：

```bash
curl -X POST http://localhost:8000/infer \
  -F "file=@samples/images/000000001.jpg" \
  -F "scale_ref_cm_per_px=0.05"
```

回應結構：

```json
{
  "image_name": "000000001.jpg",
  "inference_time_ms": 1234.5,
  "n_animals": 2,
  "detections": [
    {
      "idx": 0,
      "class_name": "dog",
      "confidence": 0.92,
      "bbox": [100, 80, 350, 420],
      "head_bbox": [100, 80, 350, 193]
    }
  ],
  "eye_results": [
    {
      "animal_idx": 0,
      "class_name": "dog",
      "left_eye": {"x": 175.0, "y": 130.0, "confidence": 0.75, "method": "haar_cascade", "side": "left"},
      "right_eye": {"x": 275.0, "y": 128.0, "confidence": 0.75, "method": "haar_cascade", "side": "right"},
      "method": "haar_cascade",
      "warnings": []
    }
  ],
  "distances": [
    {"type": "intra", "distance_px": 100.2, "distance_cm": 5.01, "unit": "cm"},
    {"type": "inter", "distance_px": 456.7, "distance_cm": 22.84, "unit": "cm"}
  ],
  "validations": [
    {"animal_idx": 0, "class_name": "dog", "anatomical_ok": true, "symmetry_ok": true, "is_valid": true, "warnings": []}
  ]
}
```

## 量測公式

### 同一動物雙眼距離

```
d = sqrt((xL - xR)² + (yL - yR)²)
```

### 跨動物右眼距離

```
d_ij = sqrt((xRi - xRj)² + (yRi - yRj)²)    ∀ i < j
```

### 真實世界換算

```
d_cm = d_px × s    其中 s = known_length_cm / known_length_px
```

詳見 [docs/metrology_formula.md](docs/metrology_formula.md)

## 解剖學驗證規則

1. **解剖學比例**：雙眼距離 < 0.5 × 頭部 bbox 對角線
2. **對稱性**：左右眼 y 座標差 < 0.1 × bbox 高度
3. **跨方法一致性**：cascade 與 heuristic 差 < 20% bbox 寬

## 關於 Haar cascade 的覆蓋限制

OpenCV 內建的 Haar cascade 對動物眼睛的支援有限：
- `haarcascade_frontalcatface.xml` 針對「貓臉」（非單獨眼睛），需正面近拍才能觸發
- `haarcascade_eye.xml` 訓練於人類眼睛資料，對動物眼睛召回率低
- 其他物種（dog / horse / sheep / cow / bird / zebra / giraffe / elephant / bear）OpenCV 沒有公開的眼睛 cascade

因此在大多數真實場景下，眼睛定位會 fallback 到 heuristic 路徑（從 instance mask 推估 head region，並在 (1/3, 1/2) 與 (2/3, 1/2) 位置標記左右眼）。每個 `EyeKeypoint` 都帶 `method` 與 `confidence` 欄位讓下游判斷是否採信。

若要進一步提升動物眼睛偵測精度，建議升級到 AP-10K 訓練的 keypoint 模型（YOLOv8-pose custom weights）或 GroundingDINO + SAM2 prompt 方案。

## 執行測試

```bash
pytest tests/ -v
```

## 系統架構

詳見 [docs/architecture.md](docs/architecture.md)

## 模型選擇說明

詳見 [docs/model_choice.md](docs/model_choice.md)

## Sample Outputs

`docs/sample_outputs/` 目錄已預先放入 3 張示範視覺化結果與 1 份完整報告：

| 檔案 | 說明 |
|---|---|
| [overlay_000000269113.jpg](docs/sample_outputs/overlay_000000269113.jpg) | 3 隻 dog，mask + bbox + 雙眼標點 + 量測線段 |
| [overlay_000000534394.jpg](docs/sample_outputs/overlay_000000534394.jpg) | 15 隻 sheep，密集場景 overlay |
| [overlay_000000209613.jpg](docs/sample_outputs/overlay_000000209613.jpg) | 8 sheep + 1 dog，跨物種混合場景 |
| [report_sample.md](docs/sample_outputs/report_sample.md) | 8 張圖片完整量測報告（含摘要 / 距離表 / 驗證結果 / 注意事項）|

> 注意：`outputs/` 與 `reports/` 目錄已在 `.gitignore` 中排除（每次執行會重新產生）。
> `docs/sample_outputs/` 是手動挑選的代表性輸出，入版控供直接預覽。

## 本系統說明

本系統為 CV pipeline，無使用者驗證、無資料庫，**無需登入帳號**。
直接執行 `python -m src.cli run --images samples/images/` 即可。

## Samples 目錄

```
samples/
├── images/          # 8 張 COCO val2017 多動物圖片（可立刻執行）
├── selected_images.csv  # 篩選結果（image_id / 動物類別 / 數量）
└── expected_output.csv  # 對應的量測預期輸出（heuristic 自動量測，非 GT）
```
