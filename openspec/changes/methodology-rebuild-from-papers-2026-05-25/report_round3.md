# Round 3 Report — L/R 對齊個體視角 + SAM box/ROI prompt 升級

**狀態**：完成
**完成時間**：2026-05-25（UTC+8）
**前置**：`report_round2.md`（兩件 NG：貓 L/R 對調 + M2' SAM 5/6 fail）

## 1. 變動點

| 修法 | round 2（NG） | round 3（修） |
|---|---|---|
| Cat anatomical L/R | observer-perspective（L=33% / R=67%）→ 與 COCO 個體視角相反 | **individual-perspective**（L=67% / R=33%）；影像左小 x = 個體 R，影像右大 x = 個體 L；person YOLOv8m-pose 維持原樣（本就個體視角） |
| Person SAM prompt | point only @ kp | **box (kp ± 8 px) + multi-point**（positive @ kp + negative @ bridge = midpoint − 10 px Y）|
| Cat SAM prompt | point only @ kp（眼太小 ~5×5 px） | **ROI crop（face_bbox ± 20% margin）→ 2× cubic upscale → box (kp ± 4 px → ± 8 px 在 2×) + positive point** → 切完 downscale 嵌回 |
| Mask 篩選 | smallest non-empty ≤ 15% animal area | **multi-mask area cap**：person ≤ 800 px²、cat big ≤ 400 px²、cat small ≤ 200 px²；取 cap 內最小 |
| Cross-eye collapse / drift sanity | 保留 | 保留 |

## 2. R5/R6 結果（vs round 2）

| Instance | M1' R2 → R3 | M2' R2 → R3 | M3' R2 → R3 |
|---|---|---|---|
| #0 person | 35.65 → **35.65 px** OK（YOLOv8m-pose 未動） | FAIL → **35.02 px OK** ✨ | 0.0976 → **0.0976 m** OK |
| #1 cat | 19.72 → **19.72 px** OK（face_bbox 同，L/R label 對調，距離不變） | 29.66 → **20.66 px OK** ✨（mask 更貼眼） | 0.0435 → **0.0435 m** OK |
| #2 cat | 23.46 → **23.46 px** OK | FAIL → **22.26 px OK** ✨（ROI 2× zoom 救活） | 0.0288 → **0.0288 m** OK |

| R6 pair | M1' R2 → R3 | M2' R2 → R3 | M3' R2 → R3 |
|---|---|---|---|
| 0↔1 | 203.54 → 217.95 px | FAIL → **217.10 px OK** | 0.4585 → 0.49 m |
| 0↔2 | 411.69 → 432.13 px | FAIL → **431.74 px OK** | 0.9121 → 0.9314 m |
| 1↔2 | 220.92 → 224.51 px | FAIL → **224.45 px OK** | 0.6045 → 0.5902 m |

> R6 距離 round 3 vs round 2 差 ≤ ±20 px = 純粹 L/R 對調身分換邊所致；M1' point 沒換、face_bbox 沒換，只是改用真正的個體 R 點計算對齊個體視角。

## 3. 整體可用度

- Round 1：18 entries strict OK 不足 2
- Round 2：13/18 strict OK（M1' 6/6 + M3' 6/6 + M2' 1/6）
- **Round 3：18/18 strict OK**（M1' 6/6 + M2' 6/6 + M3' 6/6）✨

## 4. SAM mask 面積健康度

| Instance × side | area_px² | area_cap_px² | 狀態 |
|---|---|---|---|
| person #0 L | 263 | 800 | ✓ in cap |
| person #0 R | 229 | 800 | ✓ in cap |
| cat #1 L | 34 | 400 | ✓ |
| cat #1 R | 37 | 400 | ✓ |
| cat #2 L | 34 | 200 | ✓ |
| cat #2 R | 25 | 200 | ✓ |

person 兩眼 ~250 px²（鏡片內眼球區）、cat 兩眼 ~30 px² — 都在合理眼球範圍，沒有 collapse 到眼鏡圈/全臉。

## 5. 仍 fail（誠實標示）

無。本輪 18/18 全綠。

## 6. 路徑

- 修改腳本：`scripts/run_3methods_v2.py`（M2' SAM 流程重寫 + cat anatomical L/R 對調 + summary 註記）
- 8 張 overlay（覆寫）：`outputs/stages/stage{1,2,3,4}_*.jpg`
- Summary JSON：`outputs/methods_v2/summary.json`
  - 每 instance 新增 `M1prime_keypoints.keypoint_anatomical_fix = "individual_perspective_v3"`（僅 cat）
  - 每 instance 新增 `M2prime_mask_centroids.prompt_strategy`（person="box+negative" / cat="ROI2x+box"）+ `area_cap_px2`
  - methods.M1prime_hybrid_keypoint.anatomical_prior 加 `perspective` + `version`
  - methods.M2prime_sam_centroid 加 `prompt_strategy_round3` 與 `area_caps_px2`

## 7. 部署備註

無新增依賴。SAM2 處理時間略增（cat 需多跑 ROI 2× 一次 forward），整體端到端 pipeline ~60 s（vs round 2 ~50 s）。Person box+negative point 與 round 2 同樣 1 個 forward 不增成本。M3' UniDepth 路徑完全未動。
