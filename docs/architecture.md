# 系統架構

## 端對端資料流

```mermaid
flowchart TD
    A[圖片輸入<br/>jpg/png] --> B[coco_loader<br/>filter_multi_animal_images]
    B --> C[AnimalSegmenter<br/>YOLOv8x-seg]
    C --> D[AnimalDetection 列表<br/>mask / bbox / class]
    D --> E[EyeDetector<br/>Haar cascade + heuristic]
    E --> F[AnimalEyeResult 列表<br/>left_eye / right_eye / method]
    F --> G[distance.py<br/>intra + inter]
    G --> H[量測結果<br/>distance_px / distance_cm]
    H --> I[validator.py<br/>解剖學 sanity check]
    I --> J[ValidationResult 列表]
    D --> K[viz/overlay.py<br/>mask + bbox + 眼睛 + 量測線]
    F --> K
    H --> K
    K --> L[outputs/ 視覺化圖片]
    H --> M[report/generator.py<br/>Markdown 報告]
    J --> M
    M --> N[reports/ 報告]
```

## 模組結構

```
src/
├── config.py              # pydantic-settings 全域設定
├── cli.py                 # typer CLI 入口
├── data/
│   ├── coco_loader.py     # COCO 資料下載與篩選
│   └── animal_categories.py  # ANIMAL_IDS / YOLO_ANIMAL_CLASS_IDS
├── models/
│   ├── segmenter.py       # YOLOv8x-seg 封裝
│   └── eye_detector.py    # Haar + heuristic 眼睛定位
├── metrology/
│   ├── distance.py        # 雙眼距離計算
│   └── validator.py       # 解剖學驗證
├── eval/
│   ├── segmentation_metrics.py  # mIoU / COCO mAP
│   └── keypoint_metrics.py      # OKS + pixel error
├── viz/
│   └── overlay.py         # 視覺化疊加
├── report/
│   └── generator.py       # Markdown 報告
└── api/
    └── server.py          # FastAPI 推論端點
```

## 元件說明

### coco_loader

- `download_val2017()` — 自動下載 COCO val2017（5GB）
- `filter_multi_animal_images(min_count=2)` — 篩選多動物圖片
- `download_sample_images(n=5)` — 下載 sample 供快速驗證

### AnimalSegmenter（models/segmenter.py）

- 封裝 Ultralytics YOLO，延遲載入（避免啟動時觸發下載）
- `infer(image_path)` → `List[AnimalDetection]`
- 過濾 YOLO class 14-23（動物）
- 計算 head_bbox（mask 上方 1/3）

### EyeDetector（models/eye_detector.py）

- 策略 1：Haar cascade eye（貓狗，信心 0.75-0.85）
- 策略 2：heuristic fallback（所有動物，信心 0.35）
- 輸出 EyeKeypoint（x/y/confidence/method/side）
- 對稱性自動驗證

### distance.py

- `intra_animal_eye_distance(eye_result)` → intra 記錄
- `inter_animal_right_eye_distances(eye_results)` → List[inter 記錄]
- 支援 scale_ref_cm_per_px 換算

### validator.py

- 解剖學：intra distance < 0.5 × head bbox 對角線
- 對稱性：dy < 0.1 × bbox 高度
- 跨方法一致性：cascade vs heuristic 差 < 20% bbox 寬

## FastAPI 端點

```
GET  /health   → 健康檢查
POST /infer    → 圖片上傳，回傳完整量測 JSON
```

## 部署架構

```mermaid
graph LR
    Client -->|HTTP POST /infer| FastAPI
    FastAPI --> YOLO[YOLOv8x-seg<br/>weights/]
    FastAPI --> Haar[OpenCV Haar<br/>cascade]
    FastAPI --> Metrology[distance +<br/>validator]
    FastAPI -->|JSON| Client
    FastAPI -->|overlay| outputs/
    FastAPI -->|report| reports/
```
