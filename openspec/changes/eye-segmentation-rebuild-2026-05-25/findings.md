# Implementation Validator Findings — Eye Segmentation Rebuild

**Date**: 2026-05-25
**Validator**: implementation-validator (opus, READ-ONLY) sub-agent + main agent verification
**Source**: requirements.md R1-R8 + brief.md + cross_modal_report_E1.md

---

## 1. 總體驗收結論

**部分 PASS — 5 個 Critical Gap 需修補才能交付**：核心 R5/R6 pipeline 可跑且 E1 距離有輸出，但 docs/ 三份是 v1 舊版未對齊新 ablation，`.git/config` 含 GitHub PAT 明文，E3 未跑完。Contour 4 方案已跑（validator 因 timing 誤判為 0%）。

---

## 2. R1-R8 逐條驗證

### R1: COCO 資料集 ✅ 完整
- `samples/sanity_100/images/` 100 張 + `image_ids.csv` 100 筆
- `samples/validation_30/images/` 30 張 + `image_ids.csv`
- `data/coco/annotations/instances_val2017.json` 已下載

### R2: 多動物（≥2）篩選 ✅ 完整
- `scripts/filter_sanity_100.py` 14 stratum 分層抽樣 seed=42 可重現
- 471 張母體中抽 100 張

### R3: 動物輪廓 segmentation ✅ **更正：實際完整**（validator 因 timing 誤判）
- C1 YOLOv8x-seg: 100/100, 1.9s/張, 341 動物
- C2 YOLO11x-seg: 100/100, 3.6s/張, 334 動物
- C3 Mask2Former Swin-L: 100/100, 4.1s/張, 366 動物
- C4 Mask R-CNN R50: 100/100, 3.9s/張, 557 動物
- comparison report: `outputs/ablation/contour_comparison.md`

### R4: 動物眼睛 segmentation ⚠️ 部分（E3 未跑完）
- E1 ViTPose++→SAM2: 100/100, 23s/張, 661 eye results (98% mask)
- E2 Florence-2→SAM2: 100/100, 40s/張, 341 eye results (0% mask — 完全 fallback)
- E3 VLPart fallback: 5/100 only (被 kill — Florence-2 species prompt 預期同 E2 失敗)
- E4 Haar baseline: 100/100, 1.9s/張, 682 results (heuristic 無 mask)
- **Cross-modal validation 10/30: VALIDATION_FAIL** — 0% PASS, 30% MARGINAL, 70% FAIL（已誠實在 cross_modal_report_E1.md disclose）

### R5: 同動物雙眼距離 ✅ 完整
- `src/metrology/distance.py:intra_animal_eye_distance` 公式正確
- `outputs/metrology/E1_M3/distances.json` 320/341 measurable (93.8%)
- 中位數 16.3 px

### R6: 跨動物右眼距離 ✅ 完整
- `inter_animal_right_eye_distances` C(N,2) 配對正確
- 952/1058 measurable (90%)
- 中位數 165.9 px

### R7: 模型解釋 + 評估公式 ❌ **Critical Gap**
- `docs/model_choice.md` 是 v1 舊版（寫「Haar+heuristic 主路線」「不採用 ViTPose」）跟 README 主路線 + brief 直接矛盾
- `docs/evaluation_baseline.md` 是 v1 舊版（30 張舊評估、無 ablation 比較）

### R8: 量測方式 + 驗證 ⚠️ 部分
- `docs/metrology_formula.md` 沒提 M3 ensemble / Depth Anything V2 / Criminisi 2000 disclose
- L4 cross-modal validation 只跑 10/30（誠實 disclose）
- L4.5 不確定性量化 ECE 未實作（標 v2 roadmap 即可）

---

## 3. Wiwynn 交付物清單 5 項

### 1. 完整 GitHub 代碼 ⚠️ **Security**
- `.git/config` line 8 含 GitHub PAT 明文 — Critical security gap
- 修補: 改用 git credential helper / 移除 token

### 2. README.md ✅ 完整
- 6 個子項目（介紹/技術棧/本地/Docker/API/測試帳號）全到位
- 已含 cross-modal validation 限制誠實 disclose

### 3. .env.example ✅
### 4. CSV 範例 ✅（4 個 csv）
### 5. 系統架構圖 ✅（5 個 mermaid）

---

## 4. Critical Gap 清單（5 項，按優先級）

| # | Gap | 修補成本 |
|---|---|---|
| 1 | 🔴 `.git/config` GitHub PAT 明文 | 30 sec（git remote set-url）|
| 2 | 🔴 `docs/model_choice.md` v1 舊版 | 30 min（重寫含 8 方案 ablation） |
| 3 | 🔴 `docs/evaluation_baseline.md` v1 舊版 | 30 min（重寫含 per-method 比較）|
| 4 | 🔴 `docs/metrology_formula.md` 沒 M3 ensemble | 20 min（補 M1/M2/M3 段） |
| 5 | 🟡 `outputs/ablation/eye_E3/` 未跑完 | 文檔承認 + README 改「3+1 方案」即可 |

## 5. Important Gap（建議補）

- Cross-modal validation 只跑 10/30（誠實 disclose 已寫入 cross_modal_report_E1.md）
- E2 / E4 沒 cross-modal report（可選）
- L4.5 不確定性量化未實作（標 v2 roadmap）
- `samples/expected_output.csv` 是 v1 heuristic 結果（可補新 csv）

## 6. 推薦交付前必修

1. **修 .git/config PAT**（security ship blocker）
2. **重寫三份 docs/**（R7/R8 契約核心）
3. **README + system_architecture 改「3+1 方案」並標 E3 kill 原因**

---

**Findings 版本**：v1（2026-05-25）
**Validator agent ID**: a4362674eb2b246a5
