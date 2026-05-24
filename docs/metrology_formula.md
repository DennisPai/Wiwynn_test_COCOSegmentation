# 量測公式說明

## 1. 眼睛位置座標系

所有座標以影像左上角為原點（0, 0），x 向右為正，y 向下為正。
單位預設為 **pixel（px）**，可透過 `--scale-ref` 換算為公分（cm）。

```
(0,0) ────────────────────────► x
  │
  │    ● left_eye (xL, yL)       ● right_eye (xR, yR)
  │
  ▼ y
```

注意：「左眼」指影像中 x 座標較小者（不一定是動物的解剖學左側）。

---

## 2. 同一動物雙眼距離（Intra-animal）

### 公式

```
d = √((xL - xR)² + (yL - yR)²)
```

### 符號說明

| 符號 | 意義 |
|---|---|
| xL, yL | 左眼中心座標（px）|
| xR, yR | 右眼中心座標（px）|
| d | 雙眼距離（px）|

### 範例

```
左眼：(100, 150)
右眼：(180, 148)
d = √((100-180)² + (150-148)²) = √(6400 + 4) ≈ 80.02 px
```

---

## 3. 跨動物右眼距離（Inter-animal）

### 公式

對所有動物配對 i < j：

```
d_ij = √((xRi - xRj)² + (yRi - yRj)²)
```

### 符號說明

| 符號 | 意義 |
|---|---|
| xRi, yRi | 動物 i 的右眼座標（px）|
| xRj, yRj | 動物 j 的右眼座標（px）|
| d_ij | 兩動物右眼距離（px）|

---

## 4. 真實世界換算

### 公式

```
d_cm = d_px × s
```

其中：

```
s = known_length_cm / known_length_px
```

### 使用方式

透過 `--scale-ref` 指定換算比例：

```bash
# 已知參考物長 30cm，在圖中測量為 600px
# s = 30 / 600 = 0.05 cm/px
python -m src.cli run --images samples/images/ --scale-ref 0.05
```

### 已知限制

- COCO 資料集不含 camera intrinsics（焦距、感測器尺寸），無法自動算出 s
- 不同拍攝距離的圖片，s 值不同，需逐張標定
- 建議在同一批照片中放入已知尺寸的參考物（如標準 A4 紙 21cm × 29.7cm）

---

## 5. OKS（Object Keypoint Similarity）

### 公式

```
OKS = Σ exp(-d²/(2s²κ²)) δ(v>0) / Σ δ(v>0)
```

### 符號說明

| 符號 | 意義 |
|---|---|
| d | 預測與 GT keypoint 的歐氏距離（px）|
| s | 物件尺寸 = √(bbox_area)（px）|
| κ | 關鍵點常數（眼睛 κ=0.025）|
| v | GT visibility（v=0 不可見，v=1 遮擋，v=2 清晰）|
| δ(v>0) | 指示函數（v>0 時為 1，否則為 0）|

### κ 值來源

COCO 官方定義眼睛 κ=0.025（比肩膀 0.079 嚴格，因眼睛定位需更精確）。

---

## 6. 解剖學驗證規則

### 規則 1：雙眼距離上限

```
d_intra < 0.5 × diag(head_bbox)
```

head_bbox 定義為 mask 的上方 1/3 bounding box。

### 規則 2：對稱性

```
|yL - yR| < 0.1 × bbox_height
```

左右眼 y 座標差應小於 bbox 高度的 10%。

### 規則 3：跨方法一致性（混用時）

```
|xL - xR| > 0.2 × bbox_width
```

若左右眼使用不同方法偵測，兩眼 x 距離應超過 bbox 寬的 20%（確認非同側誤偵測）。

---

## 7. Mask IoU

### 公式

```
IoU = |M_pred ∩ M_gt| / |M_pred ∪ M_gt|
```

| 符號 | 意義 |
|---|---|
| M_pred | 預測 binary mask |
| M_gt | GT binary mask |
| ∩ | 邏輯 AND（交集像素數）|
| ∪ | 邏輯 OR（聯集像素數）|

特殊情況：若 union = 0（兩 mask 均空），定義 IoU = 1.0。

---

## 8. mAP@[.5:.95]

COCO 標準評估指標，使用 pycocotools 計算：
- IoU threshold 範圍：0.50 → 0.95，步長 0.05（共 10 個閾值）
- 10 個 AP 的算術平均值

```
mAP = (1/10) × Σ AP@IoU_t    t ∈ {0.50, 0.55, ..., 0.95}
```
