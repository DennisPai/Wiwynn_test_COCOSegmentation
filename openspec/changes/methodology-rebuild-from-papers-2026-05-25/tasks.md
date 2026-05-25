# Tasks — Methodology Rebuild from Papers

> **Status**：Phase 0-5 完成（含 round 1-4 演進）。Phase 6 進行中。
> **真實實作版本**：Round 4 = 4 個 monocular metric depth methods（UniDepth / DA-V2 / Metric3D v2 / ZoeDepth），詳見 `design_v3_quad_depth_addendum.md`。原 tasks.md 寫的「3 方法 / `scripts/run_3methods_v2.py`」是 round 1-3 中間版本，最終是 4 method / `scripts/run_4depth_methods.py`。

## Phase 0: 規劃
- [x] T0.1 建 OpenSpec change 目錄
- [x] T0.2 寫 proposal.md
- [x] T0.3 寫 tasks.md（本檔）
- [x] T0.4 Discord 推 plan

## Phase 1: 研究（並行）
- [x] T1.1 派 research-agent-A：findings_A.md 完成
- [x] T1.2 派 research-agent-B：findings_B.md 完成
- [x] T1.3 兩 agent 各寫 findings（10 + 16 candidates）

## Phase 2: 綜整選方法
- [x] T2.1 main 讀兩份 findings 篩選
- [x] T2.2 寫 design.md（v1 三 paper-backed method）
- [x] T2.3 [v2 hybrid] 寫 design_v2_hybrid_addendum.md
- [x] T2.4 [v3 quad-depth] 寫 design_v3_quad_depth_addendum.md（最終 spec）

## Phase 3: 實作 + 跑 413395（round 1-4 迭代）

最終 stage overlay 規格（10 張）：
- `stage1_contour_segmentation.jpg`（R3）
- `stage2_eye_segmentation.jpg`（R4，SAM 2.1 box prompt + ROI zoom）
- `stage3_r5_intra_eye_distance_M{1,2,3,4}prime.jpg`（R5）
- `stage4_r6_inter_right_eye_distance_M{1,2,3,4}prime.jpg`（R6）

- [x] T3.1 round 1: ViTPose++ cascade（NG — 懷特 2026-05-25 03:11）
- [x] T3.2 round 2: 切混合 keypoint（YOLOv8m-pose + Haar+anatomical）
- [x] T3.3 round 3: 修貓 L/R 個體視角 + SAM box prompt + ROI 2× zoom + negative point
- [x] T3.4 round 4: 全換 4 metric depth methods，scripts/run_4depth_methods.py，summary 在 outputs/methods_v3/
- [x] T3.5 unit test（既有 tests/ 涵蓋 YOLO seg + depth + e2e）
- [x] T3.6 禁 fallback 黑魔法（all 24 status=ok，no fallback patch）

## Phase 4: 全 repo 重寫
- [x] T4.1 派研究生 persona sub-agent
- [x] T4.2 重寫 README.md（v6 quad-depth）
- [x] T4.3 重寫 docs/model_choice.md
- [x] T4.4 重寫 docs/metrology_formula.md
- [x] T4.5 重寫 docs/evaluation_baseline.md
- [x] T4.6 重寫 docs/system_architecture.md（5 mermaid 圖）
- [x] T4.7 寫 final_report.md
- [x] T4.8 清除舊 M1-M5 殘留 scripts（run_5methods.py / run_3methods_v2.py / run_final_pipeline.py / outputs/methods_v2/ / outputs/eye_exp_v3/ / outputs/overlay_*.jpg 全砍）
- [x] T4.9 README + docs 全引用 outputs/stages/*.jpg

## Phase 5: 雙重驗證（6 agent 並行）
- [x] T5.1 implementation-validator：PASS_WITH_MINOR_GAPS（8/8 R + 5/5 交付物 + 6/6 數字 spot check）
- [x] T5.2 4 個獨立盲評 reviewer：M1' 8/PASS、M2' 7/MARGINAL、M3' 9/PASS、M4' 10/PASS（平均 8.5/10）
- [x] T5.3 codebase-researcher：殘留掃描通過，列 4 個應清項目（已於 T4.8 處理）
- [x] T5.4 修 3 個 minor gap（mermaid 圖數量 4→5、舊腳本清除、final_report §2.2 audit trail note）
- [x] T5.5 無需第二輪（gap 都 minor、不阻 ship）

## Phase 6: commit + push + 回報
- [ ] T6.1 git status + git diff 檢查
- [ ] T6.2 commit（descriptive message）
- [ ] T6.3 push DennisPai/Wiwynn_test_COCOSegmentation main
- [ ] T6.4 推 5 docs 到 CC 儀表板
- [ ] T6.5 Discord 完成回報 + overlays + GitHub URL
