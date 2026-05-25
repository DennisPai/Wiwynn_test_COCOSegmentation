# Methodology Rebuild from Papers — 2026-05-25

**狀態**：drafting
**Owner**：大總管（白）
**建立時間**：2026-05-25 02:30 UTC+8
**取代**：`eye-segmentation-rebuild-2026-05-25/`（M1-M5 全廢）

---

## 1. 為什麼要做

懷特 2026-05-25 18:26 Discord 嚴令重做。原因：

1. **舊 M1-M5 完全沒 paper/project 來源** — 都是大總管自己想出來的算法（pure keypoint Euclidean / mask centroid / bbox center / anatomical sanity / ensemble），任何審查者都會問「這從哪來的」答不出來
2. **Wiwynn 第 6 條需求**：「解釋量測的方式與公式，以及怎麼驗證」 — 「怎麼驗證」必須是該方法**在學術或業界已被驗證有效**，不是自己跑 unit test 就算驗證
3. **盲評 9/10 的 M2 Mask Centroid Euclidean 也只是 N=1 的視覺判斷**，沒有任何外部驗證證據

→ 整套方法論換成「**3 個有 paper/project 來源**」的方法。

---

## 2. 約束條件

| 約束 | 內容 |
|---|---|
| **輸入** | 單張未校準 RGB 圖（413395.jpg, COCO val2017）|
| **內容** | 1 person + 2 cats（多 instance、多 class）|
| **無 GT** | 沒有眼睛位置 / 距離 ground truth |
| **無相機參數** | 沒有 focal length / sensor size / 校準板 |
| **任務 R5** | 每個 instance 雙眼距離（intra-instance interocular distance）|
| **任務 R6** | 任意兩 instance 右眼距離（inter-instance right-eye distance）|

---

## 3. 三方法的選擇條件

每個方法**必須**滿足：

1. **來源**：至少 1 篇 paper 或 1 個 open-source project，可引用標題/作者/年份/DOI 或 URL
2. **適用性**：能跑在「單張未校準 RGB + 無 GT + 多 instance」場景
3. **三要素完備**：
   - **量測公式**：完整數學表達 + 變數定義
   - **評估標準公式**：MAE / RMSE / AbsRel / IoU / OKS / Bland-Altman 等其中一個或多個，含公式
   - **驗證證據**：原始 paper / project 用什麼資料集驗證、結果 metric 是多少
4. **方法獨立性**：3 個方法的 underlying principle 必須不同（不能都是 keypoint Euclidean 的變種）

---

## 4. 範圍

**包含**：
- 新方法論 ×3（M1'/M2'/M3'）的研究、實作、跑 413395、文件化
- 全 repo 重寫（README + docs/* + final report + scripts）
- 移除舊 M1-M5 全部痕跡
- 多 agent 交叉驗證

**不包含**：
- COCO 大規模評估（30+ 張）— 本次依需求只跑 413395
- 多語言文件
- CI/CD pipeline

---

## 5. 多 phase 計畫（自驅，每階段推 CC + Discord）

| Phase | 內容 | Agent | 預估 |
|---|---|---|---|
| 0 | OpenSpec skeleton + 規劃 | main | 5 min |
| 1 | 並行調研論文/專案（2 個 sub-agent）| general-purpose ×2 | 10-15 min |
| 2 | 綜整 → 選 3 方法 → 寫 design.md | main + spec-writer | 5-10 min |
| 3 | 實作 + 跑 413395 | 資料科學家 sub-agent | 15-20 min |
| 4 | 全 repo 重寫 | 研究生 persona sub-agent | 15-20 min |
| 5 | 雙重驗證（4 個獨立 agent）| validator + 3 reviewer + researcher | 10-15 min |
| 6 | commit + push + 回報 | main | 5 min |

**總預估**：65-90 分鐘

---

## 6. 風險

- **R1**：3 個 paper-backed 方法可能都需要 calibration 或 stereo，那本任務（單張 uncalibrated）會卡死 → 緩解：研究階段同時找 single-image 適配版本
- **R2**：研究結果可能告訴我們「沒有 GT 就沒辦法真正驗證」→ 接受，誠實標註，但仍給出該方法在文獻內的驗證證據
- **R3**：跑 413395 後某方法明顯失敗 → 接受，誠實標註限制；不掩飾、不替方法找藉口

---

**版本**：v1 (2026-05-25 02:30)
