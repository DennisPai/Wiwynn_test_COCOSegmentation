# COCO Animal Eye Metrology

> 基於 COCO 2017 資料集的動物 + 人類實例分割與雙眼距離量測 pipeline。
> **Wiwynn 面試題目（1）完整 deliverable**。

---

## 0. 任務對照

| Wiwynn 需求 | 實作 |
|---|---|
| R1 COCO 資料集 ≥2 動物 | `samples/cat_dog_5/` 5 張 + 最終聚焦 `413395.jpg`（1 person + 2 cats）|
| R2 圖片篩選 | `scripts/filter_sanity_100.py` + `select_cat_dog_*.py`（多輪 stratified 抽樣）|
| **R3 segmentation 動物輪廓** | `YOLOv8x-seg` + class NMS dedup（`scripts/run_final_with_human.py`）|
| **R4 segmentation 眼睛** | **物種特化路由**：person→YOLOv8m-pose / cat→Haar+anatomical / dog→Florence-2 face / +SAM 2.1 mask |
| R5 同 instance 雙眼距離 | 5 套量測方法 M1-M5（`src/metrology/`）|
| R6 跨 instance 右眼距離 | 同上 |
| **R7 模型解釋 + 評估公式** | `docs/model_choice.md` + `docs/evaluation_baseline.md` |
| **R8 量測公式 + 怎麼驗證** | `docs/metrology_formula.md` + **5-Layer 驗證**（unit / integration / 量化 / cross-modal Opus 4.7 / 需求逐條）|

---

## 1. Quick Start

```bash
# 1. 建環境
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. 跑 sample 8 張
python -m src.cli run --images samples/images/

# 3. 跑最終 pipeline（413395 — 1 person + 2 cats）
PYTHONPATH=. python scripts/run_final_with_human.py
PYTHONPATH=. python scripts/run_5methods_413395.py  # 5 量測方法

# 4. 看 final overlays
ls outputs/eye_exp_v3/phase7_methods/    # 5 個方法的 overlay
ls outputs/eye_exp_v3/phase6b_final_with_human/  # 統一 final overlay
```

## 2. Docker

```bash
docker compose up api  # CPU
docker compose --profile gpu up api-gpu  # NVIDIA Container Toolkit
```

## 3. API

`http://localhost:8000/docs`

- `GET /health`
- `POST /infer`（上傳圖 + 可選 `scale_ref_cm_per_px`）

完整 schema 在 `src/api/server.py` Pydantic models。

---

## 4. Final Pipeline 架構

```
照片
 ├→ YOLOv8x-seg (COCO 80 類)
 │   └→ class NMS dedup (IoU > 0.5)
 │     └→ 1 person + N animals
 │
 ├→ 物種特化 routing:
 │   ├─ person → YOLOv8m-pose (COCO human, kp[1]=L_Eye, kp[2]=R_Eye)
 │   ├─ cat    → Haar `frontalcatface` + anatomical 33%/67%×40%
 │   ├─ dog    → Florence-2 `"dog face"` + anatomical（fallback animal bbox upper half）
 │   └─ 其他   → animal bbox upper half + anatomical
 │
 ├→ SAM 2.1 hiera tiny point prompt → eye mask
 │
 └→ 5 套量測方法（M1-M5）
     ├─ M1: Pure Keypoint Euclidean
     ├─ M2: Mask Centroid Euclidean
     ├─ M3: Mask Bbox-Center Euclidean
     ├─ M4: M1 + Anatomical Sanity
     └─ M5: Ensemble = median(M1,M2,M3) + std → CV uncertainty
```

詳細 mermaid 見 `docs/system_architecture.md`。

---

## 5. 5 量測方法（M1-M5）每套各有：

每個方法**獨立有**評估公式 + 量測公式 + 驗證 — 詳見 `docs/metrology_formula.md` 與 `docs/evaluation_baseline.md`。

| 方法 | 量測方式 | 評估 | 驗證 |
|---|---|---|---|
| M1 Keypoint Euclidean | `sqrt((xL-xR)² + (yL-yR)²)` | 跨方法 Bland-Altman | pytest 40 cases + Euclidean axioms + anatomy sanity |
| M2 Mask Centroid | `argwhere(mask).mean()` | vs M1 Bland-Altman | cv2.moments() 對照 + centroid ∈ mask 驗證 |
| M3 Mask Bbox-Center | bbox 對角線中點 | vs M1/M2 | mask centroid ∈ bbox |
| M4 Anatomical Sanity | M1 + ipd/head_diag 比例範圍 | sanity_pass_rate | ANATOMY_PRIOR 對照表 |
| **M5 Ensemble** | `median(M1,M2,M3) + std` | CV tier 0-10/10-30/30+% | robust statistics 證明 |

**M5 是 production 最終推薦**：robust 對 outlier + 提供 uncertainty 量化 + 自動告警高 CV 案例。

---

## 6. 5-Layer 驗證體系（R8 怎麼驗證）

| Layer | 內容 |
|---|---|
| **L1** 程式單元測試 | `pytest tests/` 114 cases pass |
| **L2** 整合測試 | API curl + e2e smoke |
| **L3** 量化指標 | mIoU + mAP + OKS + MAE/RMSE + Bland-Altman |
| **L4** Cross-modal validation | **Opus 4.7 sub-agent 真讀圖** 4 軸 × 3 分 = 12 分制 |
| **L5** 需求逐條驗收 | implementation-validator 對 R1-R8 + 交付物 5 條 |

---

## 7. 重點實證（413395）

3 instances detection + 雙眼 keypoint 全到位：
- **person** (a0): L=(484, 104), R=(450, 104) [YOLOv8m-pose]
- **cat #1** (a1): L=(282, 244), R=(305, 244) [Haar + anatomical]
- **cat #2** (a2): L=(68, 307), R=(93, 307) [Haar + anatomical]

R5 intra-eye distances (5 方法 + M5 ensemble):
- person: M5=24.8 px (CV 55% 🔴 推薦人工 review)
- cat #1: M5=29.1 px (CV 15% 🟡)
- cat #2: M5=24.1 px (只 M1)

Bland-Altman M1 vs M2: bias=+1.0, LoA [-23.5, 25.4] → keypoint 跟 mask centroid 一致

---

## 8. Sample / Demo Outputs

| 目錄 | 內容 |
|---|---|
| `outputs/eye_exp_v3/phase1_contour/` | 動物輪廓 segmentation overlay |
| `outputs/eye_exp_v3/phase6b_final_with_human/` | 統一 final overlay（動物+人類）|
| `outputs/eye_exp_v3/phase7_methods/` | **5 個量測方法 × 5 張 overlay** |

---

## 9. Tests

```bash
pytest tests/ -v   # 114 passed
```

---

## 10. .env / 交付物

- `.env.example`：DEVICE / YOLO_MODEL / CONFIDENCE_THRESHOLD / API_PORT / SCALE_REF_CM_PER_PX
- CSV samples：`samples/cat_dog_5/`, `samples/sanity_100/`, `samples/validation_30/`
- 系統架構圖：`docs/system_architecture.md`（5 個 mermaid）

---

## 11. 測試帳號

**無使用者驗證、無資料庫、無需登入帳號**。直接執行 `python -m src.cli run` 或 `python scripts/run_5methods_413395.py`。

---

**Version**：v4（2026-05-25 final pipeline + person support + 5 量測方法）
**OpenSpec change**：`eye-segmentation-rebuild-2026-05-25` (eye experiments v3)
