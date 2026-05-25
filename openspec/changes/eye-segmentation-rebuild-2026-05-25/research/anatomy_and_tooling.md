# R-F：動物眼睛解剖學 + COCO val2017 多動物統計 + 替代 OpenCV 工具鏈

**Researcher**: general-purpose sub-agent (R-F)
**Date**: 2026-05-25
**Contract**: `../requirements.md` R2（多動物篩選）/ R4（眼睛 segmentation 與位置合理性）/ R7-R8（驗證公式）
**Scope**: 三大主題完整盤點，產出可直接餵 spec-writer 的解剖先驗 + 抽樣方案 + 工具汰換建議

---

## 0. 執行摘要（給 spec-writer 看的 3 段）

**第一段 — 動物眼睛位置不是「都長一樣」，必須分類處理。**
COCO 10 類動物按眼位學分兩大陣營：**捕食者陣營**（cat / dog / bear）眼睛前置（frontal），左右眼在側面像上**可同時看見**、binocular field 120°-200°；**被獵者陣營**（bird / horse / sheep / cow / zebra / giraffe / elephant）眼睛側置（lateral），**側面像通常只看見一隻眼**、binocular field 僅 25°-65°、視野 270°-340°[1][2][3][4][5][6][7][8]。這個分類直接影響「同一動物雙眼距離」R5 任務的可量測性 — 對被獵者陣營的純側面照，**只看得到 1 眼，雙眼距離無法直接量**，必須走「投影估算」或標記 N/A。**spec-writer 必須在 metrology_formula.md 寫進這個 caveat**。

**第二段 — COCO val2017 多動物實際統計（本研究真跑了官方 annotations）。**
val2017 共 **5000 張圖、80 類、36781 annotations**。其中含動物的圖 **1016 張**、含 **≥2 隻動物** 的圖 **471 張**（9.42% 命中率）。同物種多隻佔大多數（**401 張，85.1%**），跨物種共存只有 **70 張**（最常見 cat+dog 12 張 / giraffe+zebra 9 張 / cow+sheep 7 張）。密度分佈：**2-3 隻 294 張、4-9 隻 118 張、10+ 隻 59 張**。物種貢獻最高的是 **bird 125 imgs / cat 184 / dog 177**，但「多隻同物種」的霸主是 **zebra（64）、horse（60）、cow（60）、giraffe（61）、sheep（47）**。R3 抽樣 100 張的方案在 §B.3 提供。

**第三段 — OpenCV 是否該全部換掉：不該，但要瘦身。**
**留**：`cv2.imread / imwrite / imshow`（I/O 仍最快、Apache 2 license）+ `cv2.line / rectangle / circle` 繪圖（dependency 已在，無理由換）。**換**：`cv2.CascadeClassifier`（Haar cascade 對動物眼瞎子，已在 R-A 結論裡確定走 Grounded-SAM 2 / SAM 2 路線取代）。**新增**：(1) **supervision (Roboflow, Apache 2)** 做 mask/box overlay，省 50 行 cv2 樣板碼[9][10]；(2) **shapely 2.x** 做 polygon ↔ mask IoU + 跨動物右眼距離的 geometry 運算（替代手寫歐式距離）[11]；(3) **albumentations**（如後續真要 finetune SAM 2 才加，現階段不必）。**不引入**：kornia（除非 SAM 2 LoRA 訓練才要 differentiable ops）、scikit-image（功能跟 cv2/PIL 重疊）、imageio（PNG 寫入比 OpenCV 慢 16×[12]）。**淨增 2 套（supervision + shapely）、淨減 1 套（cv2.CascadeClassifier 替換 SAM 2.1）**，requirements.txt 變動極小。

---

## Part A：動物眼睛解剖學

### A.1 物種眼睛位置表（COCO 10 類）

| 物種 | 眼位類別 | 眼位描述 | 側面像可見眼數 | 平均 IPD 估算 | 眼睛/頭比例 | Binocular field | 視野總範圍 |
|---|---|---|---|---|---|---|---|
| **bird**（小鳥-大猛禽）| Lateral (極側面) | 兩眼在頭顱兩側，幾乎不重疊，眼眶向外突出[1] | 1 (側面像只見單眼) | 0.8-6 cm（小鳴禽 8-12mm，大猛禽 40-60mm[1]）| 中等-大（眼框佔頭 0.2-0.4）[1] | 0°-30° 多數 prey 鳥 / 30°-50° 猛禽 | 280°-360° |
| **cat** | Frontal (前置) | 兩眼在臉部前方並列，雙眼平面接近平行[3][14] | 2 (正面像通常都見) | ~3-4 cm（家貓間距）| 大（0.12 of skull width）| **140°**[3] | 200° |
| **dog** | Frontal-Lateral 中介（依顱型）| Brachycephalic（鬥牛犬類）vs Dolichocephalic（greyhound 類）差異大[4] | 2 (brachy) / 1-2 (dolicho) | ~4-6 cm（取決品種，varies 3 倍）| 中-大 | 60°-100° (brachy) / 30°-60° (dolicho) | 200°-270° |
| **horse** | Lateral (極側面) | 雙眼在頭兩側、眼眶突出於 facial profile，「眼睛是陸地哺乳類最大」軸長 ~4 cm[15] | 1 (side view 純側面) / 2 (full frontal) | ~15-20 cm（依品種、馬科典型）| 中（眼/頭 ~0.1）| **65°**[15] | **350°**[15] |
| **sheep** | Lateral | 兩眼在頭兩側、矩形瞳孔水平排列、適合低頭吃草[5][16] | 1 (側面像) | ~10-12 cm（小型反芻動物估）| 大（眼/頭 0.15，「相對大」[16]）| 25°-50° | **320°-340°**[5][16] |
| **cow** | Lateral | 眼眶定位「laterally」，骨性 orbit 完全側面、雙眼平面成 ~150° 夾角[2] | 1 (side view) | ~20-25 cm（牛科典型）| 中 | **25°-50°**[2] | **300°-330°**[2] |
| **elephant** | Lateral-上方 (high lateral) | 眼睛位於頭部側面靠上、相對極小（< 1% of head[17]、直徑 ~3.88 cm[17]）| 1 (side view) | ~50-65 cm（巨大頭顱）| **極小（< 1% of head）**[17] | ~50° (估) | ~280° |
| **bear** | Frontal (前置，但寬距) | 眼睛在臉前方但 widely set［18][19] | 2 (大多數情境) | ~7-12 cm（依體型）| 中-大 | **120°**[18][19] | ~240° |
| **zebra** | Lateral (馬科典型) | 同 horse 兩側、眼眶突出 | 1 (side view) | ~15-20 cm | 中 | ~65° | ~350° |
| **giraffe** | Lateral，眼眶突出 | 雙眼位於頭兩側，「眼球向外突」協助 panoramic vision[7]、軸長 ~48 mm | 1 (side view) | ~20-25 cm | 中-大（眼球 65 cm³ adult）| ~50° | ~330° |

**註解**：
- **IPD 數字是估算範圍**，學界沒有像人類那種「公定 IPD」資料庫。本表 IPD = 「兩瞳孔水平距離 cm」，以解剖學常識 + 各物種頭寬比推估，僅供 sanity check 用，不是 ground truth。
- **「眼/頭比例」** = 眼球水平直徑 / 頭骨水平寬度。elephant < 1% 是文獻明確值[17]，其他 0.10-0.15 屬經驗值。
- **Binocular field** 來源：cat[3]、cow[2]、bear[18]、horse[15]、sheep[5][16] 文獻數字；其他內插。

### A.2 各物種對 pipeline 的特殊性註記

#### A.2.1 「側面眼物種」的雙眼距離量測難題（R5 影響大）
- **bird / horse / cow / sheep / zebra / giraffe / elephant** 7 類動物的「side view 照片」只看得到 **1 隻眼睛**
- COCO val2017 中這些物種佔 `125 + 128 + 87 + 65 + 85 + 101 + 89 = 680 imgs`（67.0% of 1016 animal imgs）
- 換句話說：**有 ~2/3 的 COCO 動物照存在「side view → 1 眼可見」的風險**
- **三條處理策略**（spec-writer 必擇一寫進 R5 公式）：
  1. **保守策略**：偵測到 < 2 個 eye masks 時，雙眼距離標 `N/A`，但仍記錄 `visible_eyes_count`
  2. **投影估算**：用動物 head bbox 寬 × 解剖學常數（如 horse 馬眼 IPD ≈ head_width × 0.85）反推
  3. **過濾策略**：先用 head pose estimator 判斷正面 / 側面，只對正面照做量測
- **R-A 結論建議搭策略 1**（保守），策略 2 留作未來升級

#### A.2.2 「前置眼物種」的雙眼距離較好辦
- **cat / dog / bear** 3 類，COCO val2017 共 `184 + 177 + 49 = 410 imgs`（40.4% of 1016）
- 這些動物大部分照片都正面或半側，**雙眼通常都可見**
- IPD 估算精度也最高（沒有透視壓縮）
- Pilot 100 張驗證階段建議**多抽 cat / dog / bear**，先把 R5 公式調好

#### A.2.3 brachycephalic vs dolichocephalic 狗的差異
- 短頭品種（鬥牛犬、巴哥）眼前置、IPD 較小、binocular 範圍大[4]
- 長頭品種（灰狗、柴犬）眼較側、IPD 較大、視野較廣[4]
- 同一個 COCO dog 圖可能 IPD 差到 2-3 倍
- **Solution**：不能用「dog IPD = 5 cm 的硬編碼」，要用「相對於頭寬比例」做 sanity check（如 IPD / head_width 落在 0.3-0.7 是合理）

#### A.2.4 elephant 眼小，定位難度高
- elephant 眼 ~3.88 cm 直徑[17] vs 頭寬 100+ cm，**眼睛佔頭部 < 1%**
- 大多數 COCO 大象照中，眼睛在 224×224 input 下可能 < 5×5 px
- SAM 系列對 small/thin 目標仍是 SOTA 弱點（R-A 結論引用 SAM 3 改善「small/thin/low-contrast objects」 paper）
- **Solution**：若 head bbox area < 100×100 px，整個動物標 `eye_segmentation_skipped`（low resolution skip）

#### A.2.5 bird 的尺寸極小且常多隻
- COCO bird 中位 bbox area ~小，且常 5+ 隻一起（最大單圖 26 隻）
- 鳥眼解剖上 vs 整鳥大小可能只佔 5×5 px
- **建議**：bird 類整體在 pilot 100 張只取 5-10 張、且只取 single bird 占大面積的（如 close-up）

### A.3 解剖學 Sanity Check 規則（給 docs/metrology_formula.md 用）

下表是 spec-writer 可以直接搬到 docs 的 sanity check 規則表：

```python
ANATOMY_PRIOR = {
    # species: (IPD_min_cm, IPD_max_cm, eye_to_head_ratio_min, eye_to_head_ratio_max)
    "bird":     (0.5,   8.0,  0.10, 0.50),  # 從鳴禽到鷹差距大
    "cat":      (2.5,   5.5,  0.08, 0.18),
    "dog":      (3.0,   8.0,  0.06, 0.20),  # 品種差異大
    "horse":    (12.0, 22.0,  0.06, 0.15),
    "sheep":    (8.0,  14.0,  0.10, 0.20),
    "cow":      (15.0, 28.0,  0.06, 0.15),
    "elephant": (40.0, 70.0,  0.005, 0.02), # 眼超小
    "bear":     (5.0,  14.0,  0.08, 0.18),
    "zebra":    (12.0, 22.0,  0.06, 0.15),
    "giraffe":  (15.0, 28.0,  0.06, 0.15),
}
```

**用法**：偵測完 eye mask 後，把 pixel 距離乘 scale_ref（cm/px）→ 落在 (IPD_min, IPD_max) 才合理，否則丟旗標 `anatomy_outlier`。

---

## Part B：COCO val2017 多動物統計（實測）

> **方法**：本研究**真跑了** `pycocotools` 讀 `/tmp/coco-annotations/annotations/instances_val2017.json` 統計，腳本見 `/tmp/coco_multi_animal_stats.py`，可重現。

### B.1 總體統計

| 指標 | 數值 |
|---|---|
| val2017 總圖數 | **5000** |
| 總 annotations | 36781 |
| 含 ≥1 隻動物的圖 | **1016** (20.3%) |
| **含 ≥2 隻動物的圖** | **471** (9.4%) |
| 含 ≥3 隻動物 | 268 (5.4%) |
| 含 ≥5 隻動物 | 128 (2.6%) |
| 含 ≥10 隻動物 | 59 (1.2%) |
| iscrowd 標記的動物 | 34 |

**關鍵發現**：**R2 篩選後的母體只有 471 張，100 張子集已經是 21.2% 的密度抽樣**。這個密度應該夠 representative，spec-writer 不需擔心抽樣太稀疏。

### B.2 密度分佈（在 471 張 ≥2 動物的圖中）

| 隻數區間 | 圖數 | 佔比 |
|---|---|---|
| 2-3 隻 | **294** | 62.4% |
| 4-9 隻 | **118** | 25.1% |
| 10+ 隻 | **59** | 12.5% |

**關鍵發現**：**62% 是 2-3 隻的低密度場景**，這個區間對 R5/R6 量測學任務最 robust（不會 occlusion 太多）。spec-writer 抽樣建議偏重此區間。

### B.3 物種分佈表

| 物種 | 包含此物種的圖數 | 此物種總實例數 | 平均隻數/圖 | 最多/單圖 |
|---|---|---|---|---|
| **bird** | 125 | **440** | 3.52 | 26 |
| **cat** | 184 | 202 | 1.10 | 3 |
| **dog** | 177 | 218 | 1.23 | 4 |
| **horse** | 128 | 273 | 2.13 | 13 |
| **sheep** | 65 | **361** | 5.55 | 19 |
| **cow** | 87 | **380** | 4.37 | 18 |
| **elephant** | 89 | 255 | 2.87 | 14 |
| **bear** | 49 | 71 | 1.45 | 3 |
| **zebra** | 85 | 268 | 3.15 | 14 |
| **giraffe** | 101 | 232 | 2.30 | 10 |

**關鍵發現**：
- **bird / sheep / cow** 最常 herd（每張平均 3-5 隻）
- **cat / dog / bear** 幾乎都 1-2 隻（孤獨派）
- **single-image max 26 隻 bird** 是極端密集場景的代表

### B.4 同物種 vs 跨物種多隻

| 類型 | 圖數 |
|---|---|
| **Same-species multi**（同物種 ≥2 隻）| **401** (85.1% of 471) |
| **Cross-species multi**（跨物種 ≥2 隻）| **70** (14.9%) |

**Top 15 跨物種共存組合**：

| 物種 A | 物種 B | 共現圖數 |
|---|---|---|
| cat | dog | 12 |
| giraffe | zebra | 9 |
| bird | giraffe | 7 |
| cow | sheep | 7 |
| dog | sheep | 5 |
| bird | cow | 5 |
| cow | horse | 5 |
| bird | cat | 4 |
| dog | horse | 4 |
| cow | giraffe | 3 |
| bird | zebra | 3 |
| cow | dog | 3 |
| bear | bird | 3 |
| bird | horse | 2 |
| cow | elephant | 1 |

**關鍵發現**：題目「任意兩隻動物的右眼距離」R6 在 **跨物種場景** 才特別有趣（同物種雙隻其實 R5 已涵蓋）。70 張的跨物種池子有限，**建議 100 張抽樣中保留 12-15 張給跨物種**。

### B.5 各物種同種多隻細項

| 物種 | ≥2 同種 | ≥3 同種 | ≥5 同種 |
|---|---|---|---|
| bird | 57 | 40 | **22** |
| cat | 17 | 1 | 0 |
| dog | 29 | 8 | 0 |
| horse | 60 | 31 | 8 |
| sheep | 47 | 41 | **28** |
| cow | 60 | 45 | **26** |
| elephant | 57 | 29 | 15 |
| bear | 17 | 5 | 0 |
| zebra | **64** | 37 | 14 |
| giraffe | 61 | 26 | 10 |

**關鍵發現**：**zebra / horse / cow / giraffe / sheep / bird / elephant** 是「容易找到 ≥3 同種多隻」的物種；**cat / bear / dog** 多隻很少（cat ≥3 只有 1 張、bear ≥3 只有 5 張）。

### B.6 動物 bbox 大小分佈（眼睛可見性 proxy）

| 大小級別 | COCO 定義 | 動物實例數 | 佔比 |
|---|---|---|---|
| Small | bbox area < 32² = 1024 px² | 740 | 27.4% |
| Medium | 1024-9216 px² | 885 | 32.8% |
| Large | ≥ 96² = 9216 px² | 1075 | 39.8% |

**關鍵發現**：**~60% 動物是 small + medium**。眼睛在動物 bbox 內又只佔 5%-15%，所以「眼睛在原圖中 < 30×30 px」的案例非常多。pilot 100 張**建議偏向 large bbox 動物**（眼可見性好、量測誤差小），但要保留少數 small case 看極限。

### B.7 推薦 100 張分層抽樣方案

下表是 spec-writer 可以直接搬到 `samples/sampling_plan.md` 的方案：

| Stratum ID | 描述 | 可用池 | 建議抽 | 抽樣 reasoning |
|---|---|---|---|---|
| S1 | 同物種 2-3 隻 dog | 19 | **8** | predator 前置眼，R5 容易驗 |
| S2 | 同物種 2-3 隻 cat | 16 | **8** | predator 前置眼，R5 容易驗 |
| S3 | 同物種 2-3 隻 bear | 17 | **5** | predator，量少但珍貴 |
| S4 | 同物種 2-3 隻 horse | 38 | **8** | side view 大宗 |
| S5 | 同物種 2-3 隻 cow | 20 | **6** | side view 反芻 |
| S6 | 同物種 2-3 隻 sheep | 13 | **5** | side view 反芻 |
| S7 | 同物種 2-3 隻 zebra | 38 | **8** | side view 馬科 |
| S8 | 同物種 2-3 隻 giraffe | 39 | **8** | side view 長頸 |
| S9 | 同物種 2-3 隻 elephant | 38 | **6** | 眼極小極端 case |
| S10 | 同物種 2-3 隻 bird | 23 | **6** | 小目標極端 case |
| S11 | 同物種 4-9 隻 sheep/cow/horse/giraffe/zebra | ~50 | **10** | 中密度 herd |
| S12 | 同物種 5+ 隻 bird | 22 | **5** | 密集小目標 |
| S13 | 同物種 10+ 隻（任何）| 59 | **5** | 極密集場景壓力測試 |
| S14 | 跨物種 2-4 隻（cat+dog / giraffe+zebra 等）| 41 | **12** | R6「任意兩動物右眼距離」最 interesting case |
| **合計** | | **471** | **100** | |

**抽樣方法建議**：
- 用 `numpy.random.seed(42)` 確保可重現
- 每個 stratum 內隨機抽，且**強制要求 bbox area 至少 medium（>1024px²）**過濾極小目標
- 抽完後**手動 review 一輪**（用 multimodal Read 真讀圖），剔除嚴重 occlusion / 動物只露半個身等 edge case，補抽
- 抽完後**寫進 `samples/sampling_plan.json`**（image_id list + stratum 標記）作為可追溯產出

---

## Part C：替代 OpenCV 工具鏈

### C.1 各工具完整比較表

| 工具 | 主要功能 | 強項 | 弱項 | License | 推薦度 | 對本專案決策 |
|---|---|---|---|---|---|---|
| **OpenCV** (cv2)[20][21] | I/O + 通用 CV ops + drawing + Haar | C++ 後端極快、生態最大、real-time 最強 | API 老派、Python wrapper 不 idiomatic、Haar cascade 對動物眼根本不能用 | Apache 2 (≥4.5)[20] | **保留 I/O + drawing**，砍 Haar cascade | **保留 I/O + drawing，砍 cascade** |
| **Pillow (PIL Fork)**[22] | Image I/O + 基本變換 | 純 Python、format 支援廣、API 友善 | 慢 (PNG 寫入比 OpenCV 慢 4×[22])、無 video / advanced CV ops | MIT-CMU[23] | Already in requirements.txt（已用）| **保留**，Ultralytics 內部要用 |
| **kornia**[24][25] | Differentiable CV (PyTorch tensor) | 全 differentiable、GPU 加速、可塞 neural net 內 | Eager mode tensor ops 對純 CPU pipeline 較重 | Apache 2 | 視訓練需求而定 | **暫不引入**（除非 R-A 結論決定 SAM 2 LoRA finetune 才必加）|
| **albumentations**[26][27] | 圖像 augmentation pipeline | 70+ transforms、segmentation mask + bbox + keypoints 同步變換、比 torchvision 快 2-5× | 純 augmentation，無 I/O 等用途 | MIT | Finetune 才需要 | **暫不引入**（pilot 不訓練模型）|
| **supervision (Roboflow)**[9][10] | Annotation / 視覺化 / dataset 工具 | 高層 API、多種 annotator（box / mask / polygon / heatmap / halo）、支援 SAM 系列輸出 | 新（v0.x→1.x rapid changes）、要熟悉自己的 Detections schema | Apache 2 (verified GitHub)[9] | **強推引入** | **引入** → 取代手寫 cv2 draw_mask + draw_box 樣板碼 |
| **norfair**[28] | Multi-object tracking (lightweight) | Apache 2、無 deep embed、custom distance fn、容易整合 YOLO | 遮擋下 re-id 弱 | MIT (tryolabs) | 本專案是 still image **不需要** | **不引入** |
| **shapely 2.x**[11][29] | Planar geometry / polygon ops | GEOS 後端、IoU / intersection / distance 完整、極快 | 純 2D geometry、不做圖像 | BSD 3-Clause | **強推引入** | **引入** → 取代手寫歐式距離 + polygon IoU |
| **scikit-image**[30][31] | 通用 image processing | Pythonic API、scipy 整合、教學友善 | 比 OpenCV 慢（Pure Python）、功能跟 cv2 重疊高 | BSD 3-Clause | OpenCV + supervision 已涵蓋本專案需求 | **不引入** |
| **imageio**[32][33] | 多格式 I/O（含 video / GIF / sci formats）| 格式廣（含醫療科學格式）、backend 抽象 | PNG 寫入比 OpenCV 慢 16×[32] | BSD 2-Clause | Pillow 已涵蓋本專案需求 | **不引入** |
| **matplotlib / plotly** | Plotting / 視覺化 | report 圖 / metric plot 必備 | 非 image-native | PSF / BSD | report 階段必用 | **保留現用** |
| **detectron2 Visualizer**[34][35] | 內建 instance / polygon overlay | Mask R-CNN 等模型內建支援、PolygonMasks 完整 | 跟 detectron2 整體框架綁定、要 import 整個 facebook framework | Apache 2 | supervision 已涵蓋且更輕 | **不引入** |

### C.2 三條核心汰換 / 引入建議（給 spec-writer 直接照做）

#### 建議 1：**砍 cv2.CascadeClassifier，改 Grounded-SAM 2 / SAM 2.1（R-A 已決議）**
- **目前痛點**：`src/models/eye_detector.py`（或類似檔案）裡用的 `cv2.CascadeClassifier` 對狗眼 cat eye 也許 work，對 elephant/bird/zebra 全失效
- **替換目標**：依 R-A top 3：**Grounded-SAM 2** (主) / **SAM 2 + AP-10K keypoints** (對照) / **SAM 3** (升級路線)
- **requirements.txt 變動**：
  - **加入**：`transformers>=5.0`、`sam2`（如 HuggingFace 已支援，可走 `transformers.Sam2Model`）、`groundingdino-py`（或 Florence-2 path 走 `transformers`）
  - **保留**：`opencv-python-headless==4.9.0.80`（仍要用 I/O + drawing）

#### 建議 2：**引入 supervision 做 mask/box overlay 視覺化**
- **目前痛點**：手寫 `cv2.polylines + cv2.putText + cv2.addWeighted` 拼 mask overlay 容易出 bug、難維護
- **替換目標**：`supervision.MaskAnnotator + LabelAnnotator + DotAnnotator`，一行串好
- **requirements.txt 變動**：`+ supervision>=0.22.0`（Apache 2，幾乎無傳染風險）
- **預期收益**：viz 模組程式碼量 -50%，可讀性 +++

#### 建議 3：**引入 shapely 做 geometry 運算**
- **目前痛點**：R5 雙眼距離、R6 跨動物右眼距離若用 numpy 手算容易出 bug；mask IoU 要重新實作
- **替換目標**：`shapely.geometry.Point.distance() / Polygon.intersection() / Polygon.union()` 直接用
- **requirements.txt 變動**：`+ shapely>=2.0.0`（BSD 3, no taint）
- **預期收益**：geometry 程式碼量 -30%、減少 numerical edge case

### C.3 不建議引入的（防止過度工程）

- **kornia**：除非真決定走 SAM 2 LoRA finetune（要 differentiable GPU pipeline），否則零附加價值
- **albumentations**：pilot 100 張不訓練模型，augmentation 用不到
- **norfair / ByteTrack**：本專案是靜態圖，無 tracking 需求
- **scikit-image**：跟 cv2 功能 80% 重疊、慢
- **imageio**：跟 Pillow + cv2 功能 100% 重疊、慢
- **detectron2 Visualizer**：要綁定 detectron2 整套框架，太重；supervision 已涵蓋

### C.4 整合時程（給 spec-writer 排階段）

| 階段 | 動作 | 必要性 | 預估耗時 |
|---|---|---|---|
| **Phase 1** | 砍 `cv2.CascadeClassifier`、加 SAM 2.1（R-A 決議的 top 1 方案）| **必** | 1-2 天 |
| **Phase 2** | 引入 `supervision`，重寫 viz layer | **建議** | 0.5 天 |
| **Phase 3** | 引入 `shapely`，重寫 metrology geometry 計算 | **建議** | 0.5 天 |
| **Phase 4** | （未來）若要 finetune SAM 2 / Mask2Former，加 `albumentations + kornia` | **選** | TBD |

**Phase 1 是必做**，Phase 2/3 是品質提升、強推但可推遲。

---

## 引用清單

1. [The Amazing World of Bird Eyes - Avian Enthusiast](https://avianenthusiast.com/bird-eyes/) — 鳥類眼位、IPD 8-12mm 小鳴禽 / 40-60mm 大猛禽
2. [Decoding the Cow Eye: Gross Anatomy - Saint Augustines U.](https://explore.st-aug.edu/exp/decodings-the-cow-eye-a-gross-anatomy-journey-into-bovine-vision) — 牛 lateral orbit、300° panoramic、25-50° binocular
3. [Vision in Dogs and Cats - dvm360 / Perception 28 WordPress](https://perception28.wordpress.com/2017/02/04/vision-field-of-view/) — 貓 200° total / 140° binocular
4. [Breed-Specific Canine Skull Morphology - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10812588/) — 狗 brachy vs dolicho 眼位差異、orbit 深度
5. [Sheep Vision Explained - SheepCaretaker](https://sheepcaretaker.com/sheep-vision/) — 羊 320-340° panoramic、矩形瞳孔
6. [Eyes in predators and prey - Ingrid Science](https://www.ingridscience.ca/node/296) — 捕食者 vs 被獵者眼位通則
7. [Orbit Orientation and Eye Morphometrics in Giraffes - ResearchGate](https://www.researchgate.net/publication/259502679_Orbit_Orientation_and_Eye_Morphometrics_in_Giraffes_Giraffa_camelopardalis) — 長頸鹿眼眶取向 + 眼球直徑 65 cm³
8. [Eye position in black bears - ResearchGate](https://www.researchgate.net/figure/Eye-position-in-black-bears-American-black-bears-have-widely-set-frontally-positioned_fig1_342015585) — 黑熊 frontal but widely set、120° binocular
9. [supervision GitHub - roboflow/supervision](https://github.com/roboflow/supervision) — Apache 2 license 確認 + Detections / Annotators API
10. [Top CV Tools 2026 - Lightly AI](https://www.lightly.ai/blog/best-computer-vision-tools) — supervision vs OpenCV 定位比較
11. [Shapely User Manual 2.1](https://shapely.readthedocs.io/en/stable/manual.html) — GEOS 後端、polygon ops、IoU
12. [imageio PNG performance Issue #387](https://github.com/imageio/imageio/issues/387) — PNG write 比 OpenCV 慢 16×
13. [Equine Eye Wikipedia / Basic Equine Eye Anatomy - The Horse](https://thehorse.com/195550/basic-equine-eye-anatomy/) — 馬眼軸長 ~4 cm、350° 視野、65° binocular
14. [Binocular vision Wikipedia](https://en.wikipedia.org/wiki/Binocular_vision) — orbit orientation 影響 binocular field
15. [Equine vision Wikipedia](https://en.wikipedia.org/wiki/Equine_vision) — 馬眼陸地哺乳類最大、lateral placement
16. [How Far Can Sheep See - Biology Insights](https://biologyinsights.com/how-far-can-sheep-see-and-what-is-their-vision-like/) — 羊 270-320° / 350°、rectangular pupil
17. [How Big Are Elephant Eyes - Biology Insights](https://biologyinsights.com/how-big-are-elephant-eyes-and-what-do-they-actually-see/) — 象眼 < 1% of head、直徑 3.88 ± 0.32 cm
18. [Retinal cone in American black bear - Wiley](https://anatomypubs.onlinelibrary.wiley.com/doi/full/10.1002/ar.24472) — 熊 frontal eyes、120° binocular
19. [Morphology of Asian black bear orbit - PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8997068/) — Caniformia 眼眶比較解剖學
20. [OpenCV License - opencv.org](https://opencv.org/license/) — OpenCV 4.5+ Apache 2 / 4.4- BSD 3-Clause
21. [OpenCV Wikipedia](https://en.wikipedia.org/wiki/OpenCV) — OpenCV 概要 + 歷史
22. [Pillow PNG slower than OpenCV - python-pillow#5986](https://github.com/python-pillow/Pillow/issues/5986) — Pillow PNG 寫入比 OpenCV 慢 4×
23. [Pillow License - python-pillow/Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) — MIT-CMU License
24. [Kornia arxiv paper](https://arxiv.org/pdf/1910.02190) — Differentiable CV in PyTorch
25. [Kornia documentation](https://kornia.readthedocs.io/) — 完整 API + 用法
26. [Albumentations Doc](https://albumentations.ai/docs/) — Mask + bbox + keypoint 同步變換、70+ transforms
27. [Albumentations Outpaces Others - Iglovikov Medium](https://medium.com/@iglovikov/albumentations-outpaces-torchvision-keras-and-imgaug-a-drastic-leap-in-image-augmentation-speed-779a02529f33) — Benchmark 比 torchvision / Keras / imgaug 快
28. [tryolabs/norfair GitHub](https://github.com/tryolabs/norfair) — Lightweight tracking、custom distance
29. [Calculating IoU oriented bbox - Mindkosh / Shapely](https://medium.com/mindkosh/calculating-iou-between-oriented-bounding-boxes-c39f72602cac) — shapely 算 IoU 用法
30. [scikit-image vs OpenCV - StackShare](https://stackshare.io/stackups/opencv-vs-scikit-image) — Functionality + speed 比較
31. [OpenCV vs scikit-image Speed - Patsnap Eureka](https://eureka.patsnap.com/article/opencv-vs-scikit-image-speed-and-functionality-tradeoffs) — 詳細 benchmark
32. [imageio docs supported formats](https://imageio.readthedocs.io/en/stable/formats/index.html) — 格式列表 + backend 抽象
33. [ImageIO PyPI](https://pypi.org/project/ImageIO/) — License BSD 2-Clause
34. [detectron2 Visualizer source](https://detectron2.readthedocs.io/en/latest/_modules/detectron2/utils/visualizer.html) — overlay_instances API
35. [Detectron2 Visualization DeepWiki](https://deepwiki.com/facebookresearch/detectron2/6-visualization) — PolygonMasks 用法

---

## 給 spec-writer 的 3 個關鍵決策題

1. **side-view 物種的 R5 雙眼距離怎麼處理？**（影響 67% 的 COCO 動物圖）→ 建議走 §A.2.1 策略 1（保守標 N/A + visible_eyes_count）
2. **要不要為 brachycephalic vs dolichocephalic dog 分別處理？** → 不分，但 sanity check 用「IPD / head_width 比例」而非絕對 cm
3. **supervision + shapely 引入時程？** → Phase 1 砍 cascade + 加 SAM 2 必做；Phase 2/3 supervision + shapely 強推但可推遲到 pilot 100 張驗證完再做（避免影響 R4 修復進度）
