# Round 2 Report — Hybrid Keypoint 切換結果

**狀態**：完成
**Sub-agent agentId**：a1d60ea0079254601
**完成時間**：2026-05-25 03:18（UTC+8）

## 1. 變動點總覽

| 項目 | round 1（NG） | round 2（hybrid）|
|---|---|---|
| Person keypoint | ViTPose++ COCO head | **YOLOv8m-pose** 整圖 inference，IoU 配對 YOLOv8x-seg bbox |
| Cat keypoint | ViTPose++ AP-10K head | **Haar `haarcascade_frontalcatface.xml`** 對 cat bbox crop + 解剖學 prior（L=33% / R=67% × Y=40%）|
| Haar 失敗 fallback | — | cat_bbox 上半 50% 當 face 近似（**僅 keypoint 來源 fallback，非 M2'/M3' fallback**）|
| M2'/M3' keypoint 輸入 | ViTPose++ | **Hybrid keypoint**（其餘邏輯不變） |
| Summary key | `M1prime_vitpose_keypoint` | `M1prime_hybrid_keypoint` |
| Paper sources | TPAMI 2023 + NeurIPS 2021 | **YOLOv8 (Ultralytics 2023) + Viola-Jones CVPR 2001 + Peterson Anatomy** |

## 2. R5（同 instance 雙眼）round 1 vs round 2

| Instance | M1' R1 → R2 | M2' R1 → R2 | M3' R1 → R2 |
|---|---|---|---|
| #0 person | 35.0 px → **35.65 px** OK | FAIL → FAIL | 異常 → **0.0976 m** OK |
| #1 cat | 10.6 px(碎) → **19.72 px** OK | FAIL → **29.66 px** OK | 0.475 m(異常) → **0.0435 m** OK |
| #2 cat | — → **23.46 px** OK | FAIL → FAIL（眼太小 ~5×5 px）| — → **0.0288 m** OK |

**改善**：
- M1' cat#1 從兩眼幾乎重疊（10.6 px）拉到合理 19.72 px
- M2' cat#1 從全 FAIL 變 success — Haar 抓對 face crop → SAM point prompt 精準
- M3' 全 6 entries success；cat IPD 0.043 / 0.029 m 仍比真貓 IPD（2-3 cm）大，UniDepth 對近景小物件 depth over-estimate，但**遠優於 round 1 的 0.475 m**

**仍 fail（誠實標 `mask_segmentation_failed`，禁 fallback）**：
- M2' #0 person — 兩眼 mask collapse 到眼鏡圈，被 cross-eye collapse sanity 擋下（與 keypoint 來源無關）
- M2' #2 cat — 眼太小 SAM mask 漂全臉

## 3. R6（跨 instance 右眼）

| Pair | M1' (hybrid) | M2' (mask) | M3' (UniDepth) |
|---|---|---|---|
| 0↔1 person/cat | 203.54 px | FAIL（端點 0 fail）| 0.4585 m |
| 0↔2 person/cat | 411.69 px | FAIL（兩端皆 fail）| 0.9121 m |
| 1↔2 cat/cat | 220.92 px | FAIL（端點 2 fail）| 0.6045 m |

## 4. 整體可用度

- **Round 1**：18 個 R5+R6 entry 中嚴格全綠 < 2
- **Round 2**：M1' 6/6 全綠 + M3' 6/6 全綠 + M2' 1/6 → **13/18 strict OK**

## 5. 路徑

- 改寫的腳本：`scripts/run_3methods_v2.py`
- 8 張 overlay（覆寫）：`outputs/stages/stage{1,2,3,4}_*.jpg`
- Summary JSON：`outputs/methods_v2/summary.json`

## 6. 部署備註

無部署問題。YOLOv8m-pose ~0.3 s、Haar ~10 ms × 2、SAM2 ~30 s、UniDepth ~10 s，全 pipeline 端到端 ~50 s。所有 weight 已 cached。兩隻貓都走 `haar_frontalcatface_anatomical`（非 fallback）。

## 7. 主要實作差異 vs 原 round 1 腳本

- 移除 `ViTPosePlusMulti` 整個 class + `transformers.AutoProcessor / VitPoseForPoseEstimation` import 路徑
- 新增 `HybridKeypointDetector` class（YOLOv8m-pose person 走整圖 inference + IoU 配對 / Haar+anatomical cat 走 bbox crop）
- `summary.json` 的 `methods` dict key `M1prime_vitpose_keypoint` → `M1prime_hybrid_keypoint`，新增 `paper_sources` array（3 篇）+ `detector_for_person` / `detector_for_animal` / `anatomical_prior` 細節
- Overlay 標題從 "ViTPose++ Keypoint" → "Hybrid Keypoint Euclidean"；Stage 2 標題從 "point-prompted by ViTPose++" → "point-prompted by Hybrid Keypoint"
- 每個 instance 的 `M1prime_keypoints` dict 新增 `detector` 與 `cat_face_source` 欄位讓下游 audit 看得到實際走哪條路
