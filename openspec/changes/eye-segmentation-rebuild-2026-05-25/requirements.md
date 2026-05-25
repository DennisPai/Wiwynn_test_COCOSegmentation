# Wiwynn 題目（1）— 需求契約

**來源**：懷特 2026-05-24 19:02 Discord 傳的 Wiwynn 面試題目 docx（`~/.claude/channels/discord/inbox/1779649343977-1508183354124537886.docx`）
**契約地位**：本份 = 最終任務目標。所有 phase 必回頭對照此檔。所有需求必滿足，缺一不可。

---

## 交付物清單

1. 完整的專案代碼（上傳至 GitHub）
2. README.md 包含但不限於：
   - 專案介紹
   - 技術棧說明
   - 本地運行步驟
   - Docker 部署指令
   - API 文件連結
   - 測試帳號資訊
3. `.env.example` 文件
4. 至少一個測試資料的 CSV 範例
5. 系統架構圖

---

## 題目（1）原文

> 這是一題關於將圖像分割 (Image Segmentation) 模型的輸出應用於實際測量學 (Metrology) 任務的題目。
>
> 1. 請用 COCO 資料集，挑出有兩隻動物（含或以上）的圖片，動物任選
> 2. 請用 Segmentation 模型將動物的輪廓 / 動物的眼睛 個別框出
> 3. 請量測每隻動物，雙眼的距離
> 4. 請量測任意兩隻動物，右眼的距離
> 5. 解釋使用甚麼 AI 模型，為什麼，評估標準公式是甚麼
> 6. 解釋量測的方式與公式，以及怎麼驗證

---

## 需求拆解（每條對應一個驗收 checkpoint）

### R1：資料集
- **要求**：用 COCO 資料集
- **驗收**：使用 COCO val2017（或 train2017），可重現
- **目前狀態**：✅ samples/ 8 張 + download-coco CLI

### R2：圖片篩選
- **要求**：挑出有 ≥2 隻動物的圖片，動物任選
- **驗收**：明確篩選邏輯（讀 COCO annotations、count animals >= 2、產出 image_id 清單）
- **目前狀態**：⚠️ samples/ 8 張是手挑，無自動篩選腳本 → 需補

### R3：動物輪廓 segmentation
- **要求**：Segmentation 模型將動物輪廓框出
- **驗收**：每張圖每隻動物有 instance mask（不是只有 bbox），可序列化、可視覺化
- **目前狀態**：✅ YOLOv8x-seg

### R4：動物眼睛 segmentation 🔴
- **要求**：Segmentation 模型將動物的眼睛框出
- **驗收**：每隻動物的左右眼有各自的 mask（不是 keypoint 估點），可序列化、可視覺化
- **目前狀態**：❌ 只有 Haar cascade + heuristic 估點，**完全沒做 segmentation** → 必須重做

### R5：同一動物雙眼距離
- **要求**：量測每隻動物雙眼的距離
- **驗收**：對每隻偵測到的動物，回傳左眼 ↔ 右眼距離（單位明確）+ 公式說明
- **目前狀態**：⚠️ 數字算得出，但 R4 沒做的話精度低 → 等 R4 做完才能驗

### R6：跨動物右眼距離
- **要求**：量測任意兩隻動物，右眼的距離
- **驗收**：N 隻動物給 C(N,2) 對右眼距離 + 公式說明
- **目前狀態**：⚠️ 同 R5

### R7：模型選擇解釋
- **要求**：解釋使用什麼 AI 模型、為什麼、評估標準公式是什麼
- **驗收**：docs/model_choice.md 寫清楚：
  - 選了哪些模型（segmentation / eye / 其他）
  - 為什麼選（vs 其他候選 — Mask R-CNN、SAM、SAM2、GroundingDINO、Mask2Former、Florence-2、YOLO-World、AP-10K pose 等）
  - 評估標準（mIoU / mAP / OKS / boundary IoU 等）公式
- **目前狀態**：⚠️ docs/model_choice.md 有但需重寫（含多方案比較）

### R8：量測方式 + 驗證
- **要求**：解釋量測方式與公式，以及怎麼驗證
- **驗收**：docs/metrology_formula.md 寫清楚：
  - 像素距離公式（歐式距離）
  - pixel → cm 換算（scale reference）
  - 解剖學 sanity check 規則
  - 驗證方法（GT 比對 / cross-modal 視覺驗 / 跨方法一致性）
- **目前狀態**：⚠️ 有 docs 但驗證方法只有解剖學 sanity check，缺 GT 比對 + cross-modal

---

## 評估規模（懷特 2026-05-25 指示）

- **100 張子集**：先做 sanity check、調參、驗證程式正確
- 100 張結果完全滿足需求文檔後，再跟懷特討論是否進入全量
- 100 張選法：分層抽樣，涵蓋 COCO 10 類動物多樣性、密度多樣性（少數 vs 密集場景）、難度多樣性

---

## 驗證要求（懷特 2026-05-25 指示）

- 所有環節都必須搭配驗證
- Cross-modal validation：派 sub-agent 用 multimodal Read 真讀圖，逐圖驗證
- 對照需求文檔逐條驗收

---

## 設計原則（懷特 2026-05-25 指示）

- 廣泛蒐集 + 深度研究：其他人怎麼做、什麼模型、什麼方法
- 各環節（模型、算法）嘗試多種方案 ablation
- 找出最佳方案再採用
- 計畫要完整、做大、做仔細

---

## 已知限制（須在 docs 明說）

- COCO 沒有眼睛 GT mask（需要自己定義 / 合成 / 人標）
- 動物眼睛 segmentation 在學術上不是常見任務（不像人臉），需用 zero-shot/promptable 模型補
- Pixel → cm 換算需要 scale reference，否則只能給 pixel 單位

---

**本檔版本**：v1（2026-05-25 17:00 由大總管建立）
**最後修改**：2026-05-25
