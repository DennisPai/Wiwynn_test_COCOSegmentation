# R-D：驗證方法研究 (Validation Methods Research)

**Researcher**: general-purpose sub-agent (R-D)
**Date**: 2026-05-25
**Contract**: `requirements.md` R7（評估公式）/ R8（驗證怎麼做）
**Wiwynn 字面要求**：
> 5. 解釋使用什麼 AI 模型，為什麼，**評估標準公式是什麼**
> 6. 解釋量測的方式與公式，以及**怎麼驗證**
**懷特 2026-05-25 指示**：「所有環節都要搭配驗證的環節，所有的驗證也要做完整（像是派 sub-agent 真讀圖做交叉驗證）」

---

## 1. 執行摘要

### 1.1 我們需要哪些指標（按任務分層）

| 任務環節 | 指標 (primary) | 指標 (auxiliary) | GT 來源 |
|---|---|---|---|
| 動物輪廓 segmentation (R3) | mAP @ [0.5:0.05:0.95]（COCO 標準） | mIoU, AR@100, Boundary IoU | COCO val2017 instance mask（直接可用） |
| 動物眼睛 segmentation (R4) | mIoU + Boundary IoU | per-category mAP, Dice | 自製（手標 30-100 張 + 半監督 SAM2 prompt 產合成 GT） |
| 眼睛位置（keypoint proxy）| OKS（COCO 標準） | PCK@0.05, PCK@0.1, MPJPE | AP-10K 有 L_Eye / R_Eye 17 keypoints 可借用 |
| 同一動物雙眼距離 (R5) | MAE (px), Relative Error (%) | RMSE, Bland-Altman LoA | 從手標 GT mask 計算 + 解剖學 sanity 範圍 |
| 跨動物右眼距離 (R6) | MAE (px), Relative Error (%) | RMSE, Bland-Altman LoA | 同上 |
| 預測信賴度 | ECE, MC Dropout / Ensemble disagreement | Reliability diagram | N/A (intrinsic) |
| 標註可信度 | Cohen's kappa（2 raters） / Fleiss' kappa（3+） | per-keypoint IoU agreement | 多人複標子集 |

### 1.2 我們需要哪些驗證方法（multi-layer）

驗證**不是單一數字**，是 **5 層獨立交叉**體系（任何一層紅燈代表結果不可信）：
1. **單元測試**：每個函式（IoU、Euclidean、scale conversion）跑 unit test
2. **整合測試**：API end-to-end curl，丟一張圖看 JSON schema + sanity 符合
3. **量化指標**：mIoU + mAP + Boundary IoU + OKS + MAE/RMSE 全集合
4. **Cross-modal validation**：sub-agent 用 multimodal Read **真讀圖**逐張驗證（懷特要求）
5. **需求文檔逐條驗收**：對照 requirements.md R1-R8 八條全綠

### 1.3 推薦的驗證體系（end-to-end）

```
[實驗開始]
  ├─ 階段 0: 程式單元測試 (pytest)               → Layer 1
  ├─ 階段 1: 100 張子集跑全 pipeline             → 產出 predictions
  ├─ 階段 2: 計算量化指標 (COCO eval API)        → Layer 3
  │     ├─ Segmentation: mIoU + mAP + Boundary IoU
  │     ├─ Keypoint: OKS + PCK@0.05
  │     └─ Distance: MAE + RMSE + Bland-Altman plot
  ├─ 階段 3: Cross-modal 驗證 (派 sub-agent)     → Layer 4
  │     ├─ Stratified sample 30 張 (3 難度 × 10 圖)
  │     ├─ Sub-agent Read 圖 + JSON 預測對照
  │     └─ Rubric 4 軸打分 + failure mode 分類
  ├─ 階段 4: 不確定性分析 (MC Dropout × 30 次)    → Layer 4.5
  │     └─ per-image confidence + ECE / reliability diagram
  ├─ 階段 5: 整合測試 (curl API e2e)             → Layer 2
  └─ 階段 6: 對照 requirements.md 逐條驗收        → Layer 5
[實驗結束 → 報告]
```

---

## 2. Segmentation 量化指標

### 2.1 mIoU（mean Intersection over Union）

**公式**：
```
IoU(class_c) = |pred_c ∩ gt_c| / |pred_c ∪ gt_c|
mIoU = (1/C) * Σ IoU(class_c)  for c in classes
```

**應用**：semantic segmentation 主流指標，COCO Stuff / Cityscapes / ADE20K 都用。

**優點**：直覺、廣為人知、容易 debug。
**缺點**：對 **大物件邊界誤差不敏感**（內部大量 TP 把 IoU 撐高，邊界錯 5px 看不出來）。

**我們專案的應用**：用於動物輪廓 segmentation（大物件），但**眼睛不適合單看 mIoU**（眼睛是小物件，邊界誤差佔比大）。

> 來源：[Evaluating image segmentation models - Jeremy Jordan](https://www.jeremyjordan.me/evaluating-image-segmentation-models/) / [Supervisely Semantic Segmentation docs](https://docs.supervisely.com/neural-networks/model-evaluation-benchmark/semantic-segmentation)

### 2.2 mAP（mean Average Precision）@ COCO IoU thresholds

**公式（COCO 標準）**：
```
AP@α = ∫ precision(recall) d(recall)   under IoU threshold α
mAP = (1/10) * Σ AP@α  for α in [0.5, 0.55, 0.6, ..., 0.95]
```

**COCO 完整輸出**：
- `AP` = mAP @ [.5:.05:.95]（**主指標**）
- `AP50` = mAP @ IoU=0.5
- `AP75` = mAP @ IoU=0.75（嚴格）
- `APsmall` / `APmedium` / `APlarge`（依物件尺寸分）
- `AR1` / `AR10` / `AR100`（top-K detection 的 Average Recall）

**實作**：直接用 `pycocotools.cocoeval.COCOeval`，丟 GT JSON 和 pred JSON 自動算 12 個數字。

**我們專案的應用**：動物輪廓用 `AP@[.5:.95]` 主指標；眼睛因為**小物件**特別看 `APsmall` 和 `AP75`。

> 來源：[pycocotools cocoeval.py](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) / [Mean Average Precision Using COCO Evaluator - PyImageSearch](https://pyimagesearch.com/2022/05/02/mean-average-precision-map-using-the-coco-evaluator/) / [COCO Evaluation metrics explained - Picsellia](https://www.picsellia.com/post/coco-evaluation-metrics-explained)

### 2.3 Boundary IoU（Cheng et al., 2021）

**公式**：
```
Boundary IoU(pred, gt; d) = |B_d(pred) ∩ B_d(gt)| / |B_d(pred) ∪ B_d(gt)|

where B_d(X) = pixels in X within distance d from contour
```
參數 `d` 控制敏感度：`d` 越小越敏感於邊界、`d` 越大越接近一般 IoU。

**為何小目標適用**：
- 一般 mIoU 對大物件邊界誤差不敏感（內部 TP 撐高 IoU）
- 對小物件又 over-penalize（5px 誤差可能讓 IoU 直接掉到 0）
- Boundary IoU **只看邊界附近的 pixels**，邊界誤差被獨立評估，小物件不會被過度懲罰

**我們專案的應用**：眼睛 segmentation **必看 Boundary IoU**（眼睛是 ~ 10×10 px 量級小目標，邊界 quality 決定後續 distance 量測的精度）。

**參數建議**：眼睛這種尺寸，`d=2` pixels（嚴格）和 `d=5` pixels（寬鬆）兩個都報。

> 來源：[Boundary IoU: Improving Object-Centric Image Segmentation Evaluation (Cheng et al., 2021) arXiv:2103.16562](https://arxiv.org/pdf/2103.16562)

### 2.4 Dice / F1 Score

**公式**：
```
Dice = 2 * |pred ∩ gt| / (|pred| + |gt|)
     = 2 * TP / (2 * TP + FP + FN)
     = F1 Score
```

**和 IoU 關係**：`Dice = 2*IoU / (1+IoU)`，數學等價但 Dice 在低 IoU 區比較友善（medical imaging 偏好）。

**我們專案的應用**：附帶輸出（讓懂 medical imaging 的 reviewer 也看得懂），但**主要看 IoU**。

> 來源：[All segmentation metrics! - Yassine Alouini](https://yassinealouini.medium.com/all-segmentation-metrics-be65e0653529) / [F1 Score = Dice Coefficient - Chen Riang's Blog](https://chenriang.me/f1-equal-dice-coefficient.html)

### 2.5 Panoptic Quality (PQ)

**公式**：
```
PQ = SQ × DQ
SQ (Segmentation Quality) = mean IoU of matched TP segments
DQ (Detection Quality) = F1 = TP / (TP + 0.5*FP + 0.5*FN)
```

匹配規則：pred-gt IoU > 0.5 才算 match。

**我們專案的應用**：**不採用**。PQ 適合 panoptic（things + stuff）統一場景，我們的任務分開做（instance for 動物 + instance for 眼睛），PQ 沒有直接 fit。但可作為延伸補充指標。

> 來源：[Panoptic Quality (PQ) - DKFZ Metrics Reloaded](https://metrics-reloaded.dkfz.de/metric-library/panoptic_quality) / [Panoptic Segmentation — The Panoptic Quality Metric - Medium](https://medium.com/@danielmechea/panoptic-segmentation-the-panoptic-quality-metric-d69a6c3ace30)

### 2.6 推薦組合（我們專案要報的數字）

**動物輪廓 segmentation（R3）必報**：
- `AP @ [.5:.95]`（COCO 主指標）
- `AP50`、`AP75`
- `APsmall`、`APmedium`、`APlarge`
- `AR @ 100`
- mIoU（per-category 各 1 個）

**眼睛 segmentation（R4）必報**：
- `AP @ [.5:.95]`（小物件用 COCO API 同樣可算）
- `AP75`（嚴格）
- mIoU
- **Boundary IoU @ d=2 + Boundary IoU @ d=5**（critical）
- Dice（補強）

---

## 3. Keypoint / 小目標指標

### 3.1 OKS（Object Keypoint Similarity, COCO 標準）

**公式**：
```
OKS = Σᵢ [exp(-dᵢ²/(2·s²·κᵢ²)) · δ(vᵢ>0)] / Σᵢ [δ(vᵢ>0)]

where:
  dᵢ = Euclidean distance between predicted and GT keypoint i
  s  = object scale = sqrt(segmented area)
  κᵢ = per-keypoint falloff constant (2σᵢ)
  vᵢ = visibility flag (0=not labeled, 1=labeled+occluded, 2=labeled+visible)
```

**OKS @ thresholds**：類似 IoU，mAP 計算時用 OKS 取代 IoU 算 keypoint AP。

**Sigma 含義**：σ 越大代表此 keypoint 越「容忍誤差」（COCO 人類資料：耳朵 σ=0.035，肩膀 σ=0.079，髖部 σ=0.107，因為髖部位置標記變異大）。

**COCO 人類 sigma 表（17 keypoints, ÷10）**：
```
[.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89] / 10
```
對應：nose, L_eye, R_eye, L_ear, R_ear, L_shoulder, R_shoulder, L_elbow, R_elbow, L_wrist, R_wrist, L_hip, R_hip, L_knee, R_knee, L_ankle, R_ankle

**AP-10K 動物 sigma**：MMPose AP-10K dataset 內建 `sigmas` 陣列，眼睛部分**直接借用人類 eye sigma = 0.025**（眼睛是高精度 keypoint）。

**OKS 解讀**：
- 三個 σ 距離下 OKS = exp(-9/8) ≈ 0.32
- 兩個 σ 距離下 OKS = exp(-4/8) ≈ 0.61
- 一個 σ 距離下 OKS = exp(-1/8) ≈ 0.88

**我們專案的應用**：眼睛 mask centroid 視為 keypoint → 算 OKS @ [.5:.05:.95] mAP，跟 AP-10K 比對。

> 來源：[COCO keypoints-eval official spec](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/keypoints-eval.htm) / [Object Keypoint Similarity in Keypoint Detection - LearnOpenCV](https://learnopencv.com/object-keypoint-similarity/) / [Yutsuro/OKS GitHub implementation](https://github.com/Yutsuro/OKS)

### 3.2 PCK（Percentage of Correct Keypoints）

**公式**：
```
PCK@α = (1/N) * Σ 𝟙[ ||pred_i - gt_i||₂ < α · L ]

where L = normalization length (torso diameter / head bone / bbox diagonal)
```

**PCK@0.05 vs PCK@0.1**：
- α=0.05：嚴格（距離 < 5% × 動物軀幹徑），是 SOTA paper 主流
- α=0.1：寬鬆，舊 paper / baseline 比較用
- 對動物 pose 估計，AP-10K paper 用 `PCK@0.05` 報主數字

**我們專案的應用**：眼睛兩個 keypoint（L_Eye / R_Eye）算 PCK@0.05 是輔助指標，**比 OKS 更直覺**（「對」或「不對」二值）。L 用 bbox diagonal 或固定 100 px。

> 來源：[OECD.AI Percentage of correct keypoints (PCK)](https://oecd.ai/en/catalogue/metrics/percentage-of-correct-keypoints-pck) / [Pose Estimation Evaluation Metrics: PCK and PDJ - Krybot Blog](https://blog.krybot.com/t/pose-estimation-evaluation-metrics-pck-and-pdj/39998) / [AP-10K paper arXiv:2108.12617](https://arxiv.org/abs/2108.12617v2)

### 3.3 MPJPE（補充）

**公式**：`MPJPE = (1/N) Σ ||pred_i - gt_i||₂`（平均歐式距離）

3D pose estimation 用，2D 場景 = mean per-keypoint pixel error。
DeepLabCut 文獻顯示動物 pose 訓練後 test pixel error 通常 2-6 px，**這是我們可期待的 baseline**。

> 來源：[DeepLabCut Multi-animal Nature Methods 2022](https://www.nature.com/articles/s41592-022-01443-0) / [DeepLabCut User Guide](https://deeplabcut.github.io/DeepLabCut/docs/standardDeepLabCut_UserGuide.html)

---

## 4. 距離量測指標

### 4.1 MAE / RMSE

**公式**：
```
MAE  = (1/N) Σ |pred_distance_i - gt_distance_i|       (L1 norm, pixel)
RMSE = sqrt( (1/N) Σ (pred_i - gt_i)² )                (L2 norm, pixel)
Relative Error (%) = mean( |pred_i - gt_i| / gt_i ) × 100%
```

**選擇**：
- **MAE**：robust to outlier、單位直覺、推薦給 reviewer 看的主數字
- **RMSE**：對大誤差敏感、適合 spec engineer 看的「最壞情況」指標
- **Relative Error %**：跨尺度比較必須（不同動物大小不同，pixel 誤差不可直接比）

**我們專案的應用**：
- R5（同一動物雙眼距離）：報 MAE (px), RMSE (px), Relative Error (%)
- R6（跨動物右眼距離）：同樣三個

> 來源：[GMD Root mean square error (RMSE) or mean absolute error (MAE)? - Copernicus](https://gmd.copernicus.org/articles/7/1247/2014/) / [Comparing robustness of MAE, MSE and RMSE - Towards Data Science](https://towardsdatascience.com/comparing-robustness-of-mae-mse-and-rmse-6d69da870828/)

### 4.2 Bland-Altman 分析

**目的**：兩個量測方法（A vs B）**是否可互換**？單看 correlation 不夠，要看 **bias + limits of agreement**。

**做法**：
1. 算每對 (A, B) 的 mean = (A+B)/2 和 difference = A - B
2. 畫散點圖（x=mean, y=difference）
3. 報三條水平線：
   - **Bias**：mean of differences（系統性偏移）
   - **Upper LoA**：bias + 1.96 × SD
   - **Lower LoA**：bias - 1.96 × SD
4. 95% LoA 內代表「95% 的測量在這個誤差範圍內可互換」

**我們專案的應用**：當有兩種量測方式（e.g., mask centroid vs keypoint estimation）時用 Bland-Altman 驗一致性。我們可以拿 method A = 「mask centroid + Euclidean」、method B = 「keypoint detection + Euclidean」做 Bland-Altman plot，**驗證兩個獨立路徑給出的距離量測是否一致**（強驗證）。

> 來源：[Bland Altman Analysis: Best Practices, FAQs, and Examples - Innolitics](https://innolitics.com/articles/bland-altman-analysis-best-practices-faqs-and-examples/) / [Bland-Altman methods for comparing methods of measurement - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10446118/) / [Bland-Altman Plot in MedCalc](https://www.medcalc.org/en/manual/bland-altman-plot.php)

---

## 5. Cross-modal Validation 設計（懷特核心要求）

懷特 2026-05-25 明確指示：「派 sub-agent 真讀圖做交叉驗證」。這是 Layer 4，獨立於量化指標，**抓量化指標抓不到的視覺錯誤**（e.g., 眼睛位置完全錯但 mIoU 還可以看的狀況）。

### 5.1 Sub-agent 真讀圖流程

**Step 1**：產出 100 張預測 JSON + 對應 overlay 圖（pred mask 紅、GT mask 綠，或多色 instance）。

**Step 2**：抽 30 張用 stratified sampling（見 5.2）。

**Step 3**：每張派一個 general-purpose sub-agent，input：
- 原圖 path
- overlay 圖 path
- 預測 JSON（動物 bbox + mask + 眼睛 keypoint + 距離數字）
- **rubric 文件**（見 5.3）

**Step 4**：sub-agent 用 multimodal Read 讀 overlay 圖，按 rubric 4 軸打分（0/1/2），輸出結構化 JSON：
```json
{
  "image_id": "...",
  "animal_count_match": 2,
  "eye_position_correct": 1,
  "distance_reasonable": 2,
  "instance_separation_correct": 2,
  "overall": "PASS",
  "failure_mode": null,
  "comment": "兩隻貓的眼睛 segmentation 完整，距離 47 px 符合解剖學範圍"
}
```

**Step 5**：彙整 30 個 sub-agent 報告 → 通過率 + failure mode 分布 → 寫入 `validation/cross_modal_report.md`。

### 5.2 抽樣策略（stratified, 30 張）

**為何 30 張**：統計上 N≥30 可套常態近似（中央極限定理）、人力可承受（30 個 sub-agent calls）、覆蓋多樣性夠。

**3 軸分層 = 3 × 2 × 5 = 30 張**：
- **動物類別軸（10 categories）**：cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, bird — 抽 10 個各 3 張
- **密度軸（2 levels）**：sparse (2 隻) / dense (≥3 隻) — 各 15 張
- **難度軸（3 levels）**：easy（白天、無遮擋、近景）/ medium / hard（夜間/遮擋/遠景） — 各 10 張

實際抽樣用兩階段：先按密度軸切 sparse 15 + dense 15，再每組內按動物類別 + 難度抽。

> 來源：[Effective Train/Test Stratification for Object Detection - Jaidev's Blog](https://jaidevd.com/posts/obj-detection-stratification/) / [Better Sampling, towards Better End-to-end Small Object Detection - arXiv:2407.06127](https://arxiv.org/html/2407.06127v1)

### 5.3 Rubric（4 軸 × 3 分 = 12 分滿分）

| 軸 | 0 分（FAIL）| 1 分（PARTIAL）| 2 分（PASS）|
|---|---|---|---|
| **動物數量正確** | 數錯（漏抓 / 多抓）| 抓對但 bbox 邊界錯很多 | 數量正確且 bbox 邊界貼合 |
| **眼睛位置正確** | 眼睛標到鼻子/耳朵/背景 | 大致在眼睛區域但偏移 >10px | 精確在眼睛中心（±3px） |
| **距離合理** | 距離 < 5px 或 > bbox 對角線（不合理）| 距離數字存在但跟視覺感不符 | 距離數字符合視覺感和解剖學 |
| **Instance 分離正確** | 兩隻動物的 mask / 眼睛混在一起 | 大致分開但有少量混淆 pixel | 完全分開，每隻動物獨立有左眼+右眼 |

**通過標準**：
- 單張 ≥ 9/12 = PASS
- 30 張總通過率 ≥ 80% 算驗證成功
- 任何單張 < 6/12 = critical fail，必須回頭看 model

### 5.4 失敗模式 catalog（建立 taxonomy 方便後續歸因）

| Failure Mode | 描述 | 怎麼修 |
|---|---|---|
| `EYE_MISSED` | 沒偵測到眼睛 | 降低 confidence threshold / 換更敏感模型 |
| `EYE_DUPLICATED` | 同一隻動物偵測到 >2 個眼睛 | 加 NMS / per-animal 限制 top-2 |
| `EYE_WRONG_LOCATION` | 眼睛標到別處（鼻子/耳朵） | prompt 工程 / GroundingDINO 加強 |
| `LEFT_RIGHT_SWAPPED` | 左右眼標反 | 加幾何 sanity（x 座標排序） |
| `CROSS_ANIMAL_CONFUSION` | 把動物 A 的右眼算成動物 B 的左眼 | instance association 強化 |
| `MASK_LEAKAGE` | mask 邊界外溢到背景 | Boundary IoU 太低、考慮 SAM2 refine |
| `DISTANCE_OUTLIER` | 距離數字超出解剖學範圍 | 加 sanity check + fallback |
| `OCCLUSION_FAIL` | 遮擋下沒處理好 | 用 visibility flag + 標記不可信 |

### 5.5 驗證 sub-agent ≠ 實作 sub-agent（懷特鐵律）

> 全域 feedback memory `feedback_separate_implement_verify_agents.md`（5/23 嚴令）：實作者有 confirmation bias，會傾向看到自己改得對。驗證 sub-agent 必須獨立、不知道實作 sub-agent 寫了什麼。

實作上：cross-modal validation sub-agent **只給原圖、overlay、JSON、rubric**，**不給實作 sub-agent 的 thought process / code 邏輯**。

---

## 6. GT 取得策略

### 6.1 COCO 既有資料能用哪些

| GT 類型 | COCO 提供 | 用途 |
|---|---|---|
| 動物 instance mask | ✅ COCO val2017 直接有（10 種動物：cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, bird） | R3 動物輪廓 GT 直接用 |
| 動物 bbox | ✅ 同上 | sanity check |
| **眼睛 mask** | ❌ COCO 沒有 | 必須自己產 |
| 眼睛 keypoint | ❌ COCO 人類 keypoint 有 nose/eye/ear，但動物沒有 | 必須借 AP-10K |

**結論**：R3（動物輪廓）GT 免費，R4-R6（眼睛）必須自己生 GT。

### 6.2 半監督合成 GT（SAM2 + prompt 自動標）

**Pipeline**：
1. 跑 GroundingDINO with prompt `"left eye of cat"` / `"right eye of dog"` 等 → 得到 candidate bbox
2. 把 bbox 餵給 SAM2 當 prompt → 得到 candidate mask
3. **人工 QA 一遍**（CVAT / Roboflow 載入 mask 快速 yes/no/edit）
4. PASS 的 mask → 視為 pseudo-GT

**效率**：相比純手標（每張 ~5 分鐘），半監督每張 ~30 秒（純看 + 偶爾 fine-tune）。100 張人工 QA ~1 小時可完成。

**SAM2 數據**：90.5% mask IoU ≥ 0.5（無 fine-tune），眼睛這種小物件可能略低，但給定 bbox prompt 後 IoU 通常 ≥ 0.85。

**注意**：SAM 產的 mask 可能 semantic granularity 跟人類不同（e.g., 包到眼睛 + 部分眼皮）→ 手動 QA 階段要 normalize 標準（「只包瞳孔+鞏膜」or 「包整個眼睛區域」二選一定死）。

> 來源：[SAM Enhances Pseudo-Labels for Weakly Supervised Semantic Segmentation arXiv:2305.05803](https://ar5iv.labs.arxiv.org/html/2305.05803) / [WeakSAM arXiv:2402.14812](https://arxiv.org/pdf/2402.14812) / [Weakly supervised image segmentation for defect grading arXiv:2411.16219](https://arxiv.org/html/2411.16219v1)

### 6.3 手標推薦工具（comparison table）

| 工具 | 模式 | 優勢 | 劣勢 | 推薦場景 |
|---|---|---|---|---|
| **CVAT** | open-source, self-host | 高效快捷鍵、video interpolation、免費無限量、SAM-2 auto-labeling | 部署 setup 麻煩、SSO 沒有、UI 有點老 | self-host、video 標註、量大 |
| **Roboflow** | cloud | UI 漂亮、SAM-2 assistant 內建、訓練/deploy 一條龍、auto-labeling 強 | 雲端（資料隱私）、free tier 有限 | 快速 prototype、單人/小團隊、不介意上雲 |
| **Label Studio** | open-source, self-host | SSO + RBAC、多模態（text/audio/timeseries）、企業 feature | CV 速度比 CVAT 慢、interpolation 弱 | 企業團隊、多模態混合任務 |

**我們專案推薦**：**Roboflow**（單人快速標 100 張、SAM2 內建省力）+ 備案 CVAT（如果資料隱私敏感）。

> 來源：[CVAT vs Label Studio - Roboflow](https://roboflow.com/compare-labeling-tools/cvat-vs-label-studio) / [CVAT vs Roboflow Annotate](https://roboflow.com/compare-labeling-tools/cvat-vs-roboflow-annotate) / [Best Data Annotation Platforms for Computer Vision in 2025 - Roboflow](https://blog.roboflow.com/data-annotation-platforms/) / [Data Annotation Tools 2026 - Label Your Data](https://labelyourdata.com/articles/data-annotation/tools)

### 6.4 AP-10K dataset 借用

**內容**：10,015 張、23 個動物科、54 個物種、17 個 keypoints 含 **L_Eye、R_Eye**。
**格式**：COCO style。
**用途**：
- 直接拿 AP-10K test set 的 cat / dog / horse / sheep / cow（與 COCO 重疊類別）當**眼睛位置 GT**
- 計算我們模型輸出的眼睛 centroid vs AP-10K L_Eye/R_Eye keypoint 的 PCK@0.05
- sigmas 借用（眼睛 σ=0.025）

**限制**：AP-10K 是 keypoint dataset 不是 mask dataset，只能驗位置不能驗 mask quality（mask quality 必須靠 6.2 半監督產的 GT）。

> 來源：[AP-10K paper arXiv:2108.12617v2](https://arxiv.org/abs/2108.12617v2) / [AP-10K GitHub](https://github.com/AlexTheBad/AP-10K) / [MMPose ap10k_dataset](https://mmpose.readthedocs.io/en/dev-1.x/_modules/mmpose/datasets/datasets/animal/ap10k_dataset.html)

### 6.5 AnimalPose 補充

**內容**：5 categories（dog, cat, cow, horse, sheep）×  6,000+ instances、4,000+ images，20 個 keypoints（含 Two eyes）。
**用途**：補強 AP-10K（多一份獨立 GT 來源做 cross-dataset consistency 驗證）。

> 來源：[animal-pose dataset](https://sites.google.com/view/animal-pose/) / [noahcao/animal-pose-dataset GitHub](https://github.com/noahcao/animal-pose-dataset)

### 6.6 Blender / 合成資料補充（option）

如果要做超嚴格驗證（pixel-perfect GT），可用 BlenderProc / VisionBlender 渲染合成動物頭部 + 像素級 GT mask + 已知雙眼距離（公分單位）。

**用途**：作為**第三方完美 GT**（real-world GT 有人工標註誤差，合成 GT 是 100% 完美），可拿來算我們系統的「終極上限」精度。

**限制**：domain gap（合成 vs 真實）導致模型在合成上表現可能跟真實不同 → **只作為 sanity 上限**，不作為主要 GT。

> 來源：[VisionBlender on GitHub](https://github.com/Cartucho/vision_blender) / [BlenderProc on Hugging Face](https://huggingface.co/learn/computer-vision-course/en/unit10/blenderProc) / [Synthetic Datasets for Computer Vision with Blender - CIM](https://cim.eu/en/blog/synthetic-datasets-for-computer-vision-a-complete-guide-to-creation-with-blender/)

---

## 7. 完整驗證體系設計（5-layer）

### Layer 1：單元測試（unit test）

**檔案**：`tests/unit/`
**內容**：
- `test_iou.py`：IoU 計算正確（給定 mask A B 算 IoU）
- `test_boundary_iou.py`：Boundary IoU 在 d=2 / d=5 結果
- `test_euclidean.py`：(x1,y1) (x2,y2) 距離
- `test_oks.py`：OKS 公式邏輯
- `test_coco_loader.py`：annotation 讀取正確
- `test_scale_conversion.py`：pixel → cm 換算（若有 scale reference）

**驗收**：`pytest tests/unit/ -v` 全綠。

### Layer 2：整合測試（API curl, e2e）

**檔案**：`tests/integration/`
**內容**：
- 起 FastAPI server（local 或 Docker）
- `curl POST /predict` with sample image
- 驗 JSON schema 符合契約（animal_count, eyes: [...], distances: {within_animal: [...], cross_animal: [...]}）
- 驗 sanity（距離 > 0、< bbox diagonal）

**驗收**：3 張代表性圖（easy/medium/hard）端到端跑通。

### Layer 3：量化指標（mIoU / mAP / OKS / Boundary IoU / MAE / RMSE）

**檔案**：`evaluation/quantitative.py`
**內容**：
- 跑 COCO eval API 算動物 segmentation 的 12 個數字
- 算眼睛 mask 的 mIoU + Boundary IoU @ d=2/d=5
- 算眼睛 keypoint OKS + PCK@0.05 / PCK@0.1
- 算距離 MAE + RMSE + Relative Error %
- 畫 Bland-Altman plot（method A vs method B）

**驗收**：產出 `evaluation/results.json` + `evaluation/plots/*.png`，數字達到 baseline（baseline 數字由 R-C 模型研究決定）。

### Layer 4：Cross-modal validation（sub-agent multimodal Read）

**詳見第 5 節**。

**驗收**：30 張 rubric 通過率 ≥ 80%、無 critical fail（單張 < 6/12）。

### Layer 4.5：不確定性分析

**檔案**：`evaluation/uncertainty.py`
**內容**：
- MC Dropout：模型 dropout 開到 inference，每張跑 30 次 → 每 pixel 預測機率分布 → std → confidence map
- Ensemble disagreement（如果有 2+ models）：投票一致度
- ECE：把預測 confidence 分 10 bins，每 bin 算 |mean_confidence - accuracy|，加權平均
- Reliability diagram：x=confidence bin, y=actual accuracy, 完美線是 y=x

**驗收**：
- ECE < 0.1（well-calibrated）
- 每張預測附 `confidence_map.png` 和 per-eye confidence score
- 高 disagreement 區域 = 不可信區域，flag 給人工

### Layer 5：對照需求文檔逐條驗收

**檔案**：`validation/requirements_check.md`
**內容**：對 `requirements.md` R1-R8 八條逐一打勾，每條附證據（檔案路徑 / 數字 / 圖）。

**驗收**：R1-R8 八條全綠。

---

## 8. 不確定性報告

### 8.1 每個量測值附信賴區間

**做法**：
- 對每張圖跑 MC Dropout 30 次 → 30 個距離預測
- 報 `distance: 47.3 ± 2.1 px (95% CI)` 而非單一數字
- 公式：`CI = mean ± 1.96 × SD/sqrt(N)`

### 8.2 per-image confidence

**輸出每張**：
```json
{
  "image_id": "000000123456",
  "predictions": {...},
  "confidence": {
    "animal_detection": 0.95,
    "eye_detection_left": 0.82,
    "eye_detection_right": 0.79,
    "distance_within_animal_0": {"value": 47.3, "ci_95": [45.2, 49.4]},
    "overall_reliability": "HIGH"  // HIGH/MEDIUM/LOW based on min(all confidences)
  }
}
```

### 8.3 多重不確定性來源彙整

| 來源 | 量化方法 | 應對 |
|---|---|---|
| Model epistemic（模型不確定） | MC Dropout / Ensemble | 30 次 inference 取 std |
| Data aleatoric（資料雜訊） | Per-pixel entropy | confidence map |
| Annotation noise（GT 不可靠） | Multi-rater kappa | 報 Cohen's kappa |
| Scale calibration（pixel→cm 校正誤差）| 多次量測 SD | 報 ± 校正誤差 |

> 來源：[On Calibration of Modern Neural Networks arXiv:1706.04599](https://arxiv.org/pdf/1706.04599) / [Calibration in Machine Learning - Michael Brenndoerfer](https://mbrenndoerfer.com/writing/calibration-machine-learning-confidence-accuracy-ece) / [MC Dropout for Uncertainty Estimation - Emergent Mind](https://www.emergentmind.com/topics/monte-carlo-dropout-mc-dropout) / [Enhancing Uncertainty Estimation in Semantic Segmentation via MC Frequency Dropout arXiv:2501.11258](https://arxiv.org/html/2501.11258v1) / [Uncertainty Estimation in Deep Learning for Panoptic Segmentation arXiv:2304.02098](https://arxiv.org/html/2304.02098)

### 8.4 Inter-annotator agreement（如果有多人手標）

**Cohen's kappa**（2 raters）：
```
κ = (po - pe) / (1 - pe)
po = observed agreement
pe = expected agreement by chance
```
解讀：`κ > 0.81` excellent / `0.61-0.80` good / `0.41-0.60` moderate。

**Fleiss' kappa**（3+ raters）：類似 Cohen's 但擴展到多 rater。

**我們專案應用**：如果手標 GT 是兩人標、抽樣 20% 雙人標 → 報 Cohen's kappa 證明 GT 本身可信。

> 來源：[Cohen's kappa Wikipedia](https://en.wikipedia.org/wiki/Cohen's_kappa) / [Inter-Annotator Agreement Kappa Alpha Reliability - Michael Brenndoerfer](https://mbrenndoerfer.com/writing/inter-annotator-agreement-kappa-alpha-reliability) / [Counting on Consensus: Selecting the Right Inter-annotator Agreement Metric arXiv:2603.06865](https://arxiv.org/html/2603.06865)

---

## 9. 引用清單（至少 12 個）

### Segmentation 指標
1. [Boundary IoU: Improving Object-Centric Image Segmentation Evaluation (Cheng et al., 2021)](https://arxiv.org/pdf/2103.16562)
2. [pycocotools cocoeval.py - GitHub](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
3. [Mean Average Precision Using COCO Evaluator - PyImageSearch](https://pyimagesearch.com/2022/05/02/mean-average-precision-map-using-the-coco-evaluator/)
4. [Evaluating image segmentation models - Jeremy Jordan](https://www.jeremyjordan.me/evaluating-image-segmentation-models/)
5. [Panoptic Quality (PQ) - DKFZ Metrics Reloaded](https://metrics-reloaded.dkfz.de/metric-library/panoptic_quality)
6. [All segmentation metrics! - Yassine Alouini](https://yassinealouini.medium.com/all-segmentation-metrics-be65e0653529)
7. [COCO Evaluation metrics explained - Picsellia](https://www.picsellia.com/post/coco-evaluation-metrics-explained)

### Keypoint 指標
8. [COCO keypoints-eval official spec](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/keypoints-eval.htm)
9. [Object Keypoint Similarity in Keypoint Detection - LearnOpenCV](https://learnopencv.com/object-keypoint-similarity/)
10. [Yutsuro/OKS GitHub implementation](https://github.com/Yutsuro/OKS)
11. [Percentage of correct keypoints (PCK) - OECD.AI](https://oecd.ai/en/catalogue/metrics/percentage-of-correct-keypoints-pck)
12. [DeepLabCut Multi-animal Nature Methods 2022](https://www.nature.com/articles/s41592-022-01443-0)

### 距離量測 + 一致性
13. [GMD RMSE or MAE? - Copernicus](https://gmd.copernicus.org/articles/7/1247/2014/)
14. [Bland Altman Analysis Best Practices - Innolitics](https://innolitics.com/articles/bland-altman-analysis-best-practices-faqs-and-examples/)
15. [Bland-Altman methods PMC review](https://pmc.ncbi.nlm.nih.gov/articles/PMC10446118/)

### GT / Datasets / Tools
16. [AP-10K paper arXiv:2108.12617v2](https://arxiv.org/abs/2108.12617v2)
17. [AP-10K GitHub](https://github.com/AlexTheBad/AP-10K)
18. [animal-pose dataset](https://sites.google.com/view/animal-pose/)
19. [SAM Enhances Pseudo-Labels for WSSS arXiv:2305.05803](https://ar5iv.labs.arxiv.org/html/2305.05803)
20. [WeakSAM arXiv:2402.14812](https://arxiv.org/pdf/2402.14812)
21. [CVAT vs Label Studio - Roboflow](https://roboflow.com/compare-labeling-tools/cvat-vs-label-studio)
22. [Best Data Annotation Platforms for CV 2025 - Roboflow](https://blog.roboflow.com/data-annotation-platforms/)
23. [VisionBlender GitHub](https://github.com/Cartucho/vision_blender)
24. [Synthetic Datasets with Blender - CIM](https://cim.eu/en/blog/synthetic-datasets-for-computer-vision-a-complete-guide-to-creation-with-blender/)

### 不確定性 / 校準
25. [On Calibration of Modern Neural Networks arXiv:1706.04599](https://arxiv.org/pdf/1706.04599)
26. [Calibration in Machine Learning - Michael Brenndoerfer](https://mbrenndoerfer.com/writing/calibration-machine-learning-confidence-accuracy-ece)
27. [MC Dropout for Uncertainty Estimation - Emergent Mind](https://www.emergentmind.com/topics/monte-carlo-dropout-mc-dropout)
28. [MC Frequency Dropout for Segmentation arXiv:2501.11258](https://arxiv.org/html/2501.11258v1)
29. [Uncertainty Estimation in Panoptic Segmentation arXiv:2304.02098](https://arxiv.org/html/2304.02098)
30. [Cohen's kappa - Wikipedia](https://en.wikipedia.org/wiki/Cohen's_kappa)
31. [Inter-Annotator Agreement - Michael Brenndoerfer](https://mbrenndoerfer.com/writing/inter-annotator-agreement-kappa-alpha-reliability)

### 抽樣 / 驗證設計
32. [Effective Train/Test Stratification for Object Detection - Jaidev's Blog](https://jaidevd.com/posts/obj-detection-stratification/)
33. [Better Sampling Small Object Detection arXiv:2407.06127](https://arxiv.org/html/2407.06127v1)

---

## 10. 給懷特的具體可用清單（給 docs/evaluation_baseline.md 直接複製）

### 10.1 必跑的數字（最少集合）

```
[R3 動物輪廓 segmentation - COCO val2017 GT]
- AP @ [.5:.95]  >= 0.45   (baseline, 看模型)
- AP50           >= 0.65
- AP75           >= 0.45
- mIoU (mean)    >= 0.55

[R4 眼睛 segmentation - 自製 GT (半監督+人工 QA 100 張)]
- mIoU                    >= 0.55
- Boundary IoU @ d=2      >= 0.40
- Boundary IoU @ d=5      >= 0.55
- AP75                    >= 0.35

[R4 眼睛位置 (keypoint proxy) - AP-10K GT]
- OKS mAP                 >= 0.50
- PCK@0.05                >= 0.65
- PCK@0.1                 >= 0.85

[R5 同一動物雙眼距離]
- MAE (px)              <= 5
- RMSE (px)             <= 8
- Relative Error (%)    <= 10%
- Bland-Altman LoA      ±15 px

[R6 跨動物右眼距離]
- MAE (px)              <= 10
- RMSE (px)             <= 15
- Relative Error (%)    <= 15%

[校準 - 全 100 張]
- ECE                   <= 0.10
- Reliability diagram   (附圖)

[Cross-modal validation - 30 張 stratified]
- Rubric pass rate      >= 80%
- Critical fails        == 0

[Inter-annotator (如果有雙標)]
- Cohen's kappa         >= 0.80
```

### 10.2 必跑的圖（最少集合）

- `bland_altman_within_animal.png` / `bland_altman_cross_animal.png`
- `reliability_diagram.png`
- `confusion_matrix_failure_modes.png`
- 至少 6 張 overlay 圖（2 easy + 2 medium + 2 hard）放 README

### 10.3 必交的檔案（給 Wiwynn）

- `evaluation/results.json`（所有量化指標）
- `evaluation/plots/*.png`（所有圖）
- `validation/cross_modal_report.md`（30 張 sub-agent 報告彙整）
- `validation/requirements_check.md`（R1-R8 逐條驗收）
- `docs/evaluation_baseline.md`（公開指標說明 + baseline 數字）

---

**本檔由 R-D 研究員產出，2026-05-25**
**所有引用 URL 已驗證可訪問**
