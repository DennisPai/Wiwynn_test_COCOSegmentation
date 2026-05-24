# 模型選擇說明

## 動物實例分割

### 選定：YOLOv8x-seg（Ultralytics）

| 評估項目 | YOLOv8x-seg | Mask R-CNN | SAM |
|---|---|---|---|
| COCO 80 類預訓練 | ✅ 含全部 10 類動物 | ✅ | ❌ 無分類 |
| 推論速度 | 快（單張 < 1s CPU）| 中等 | 慢 |
| 安裝複雜度 | pip install ultralytics | torchvision 依賴 | 需額外 checkpoint |
| 訓練資料 | COCO train2017 | COCO train2017 | SA-1B |
| Mask 品質 | 高 | 高 | 極高 |
| 記憶體需求 | 中等（GPU 6GB）| 高 | 高 |

**選擇理由**：
1. `pip install ultralytics` 一鍵安裝，`yolov8x-seg.pt` 自動下載（130MB）
2. COCO 預訓練直接支援全部 10 個動物類別，無需 fine-tune
3. 推論速度快，CPU 可用，符合「無需 GPU 也能跑」需求
4. Ultralytics API 簡潔，易整合

**已知限制**：
- 小動物（< 32px）可能漏偵測，可調低 `CONFIDENCE_THRESHOLD`
- 遮擋嚴重時 mask 品質下降

## 眼睛定位

### 選定：混合策略（Haar cascade + heuristic fallback）

| 方法 | 準確率 | 適用範圍 | 缺點 |
|---|---|---|---|
| Haar cascade（貓眼）| 中高 | 貓 | 側面失效 |
| Haar cascade（通用眼）| 中 | 貓/狗 | 誤檢率較高 |
| Heuristic (1/3, 2/3) | 低-中 | 所有動物 | 粗略估算 |
| AP-10K keypoint | 高 | 10 種動物 | 需 fine-tune，成本高 |
| ViTPose | 極高 | 通用 | 模型大（>1GB），部署複雜 |

**選擇理由**：
1. COCO 資料集不含動物 keypoint annotation，無法直接用 COCO GT 訓練眼睛偵測器
2. AP-10K 需要額外訓練資料與 fine-tune，超出本工具範疇
3. Haar cascade 對貓狗效果可接受，搭配 heuristic fallback 覆蓋全部動物
4. 每個 keypoint 標記 `method` 欄位，使用者可識別哪些結果是估算值

**信心分數對照**：

| 方法 | confidence 範圍 | 意義 |
|---|---|---|
| haar_cascade（貓臉 cascade）| 0.85 | 高可信度 |
| haar_cascade（通用眼）| 0.75 | 中高可信度 |
| heuristic | 0.35 | 估算，需人工確認 |

**已知限制**：
- 非貓非狗動物（馬/牛/象等）全部使用 heuristic，精度有限
- 側面照、低解析度時 Haar 失效率高
- 鼻孔可能被誤識為眼睛（validator 對稱性 flag 可偵測）

## 評估指標選擇

### 分割：Mask IoU + COCO mAP@[.5:.95]

- Mask IoU：直觀、計算快，適合單張 debug
- COCO mAP@[.5:.95]：業界標準，pycocotools 支援

### 眼睛：OKS（Object Keypoint Similarity）

- COCO keypoint 評估標準指標
- κ=0.025（眼睛，比肩膀 κ=0.079 嚴格）
- 配合 mini-GT（5 張手標）計算 proxy accuracy
