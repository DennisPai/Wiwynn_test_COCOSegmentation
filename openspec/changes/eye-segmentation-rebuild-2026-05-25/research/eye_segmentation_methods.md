# R-A：動物眼睛 Segmentation 方法 SOTA 研究

**Researcher**: general-purpose sub-agent (R-A)
**Date**: 2026-05-25
**Contract**: `../requirements.md` R4（每隻動物的左右眼有各自的 mask，不是 keypoint 估點）
**Scope**: 12+ 候選方案完整盤點，產出 top 3 推薦給 spec-writer

---

## 1. 執行摘要

### 1.1 學術現狀（給懷特看的 3 段）

**第一段 — 「動物眼睛 segmentation」在學術上是冷門題目。**
專門的「動物眼睛 mask」公開資料集**幾乎不存在**。學術界對眼睛 segmentation 的研究 99% 集中在**人類眼睛 / 醫學眼底**（OpenEDS 11K 張人眼遮罩、Open-Source Periorbital Dataset 醫療眼周、OPTED 沙眼資料集等[1][2][3]）。對動物則只有：
- **AP-10K**（CVPR 2021 / 2024 active）給「兩眼 keypoint」（2 個點），不給 mask[4]
- **DogFLW**（2024）46 個狗臉 landmarks（含眼），**還是 landmarks 不是 mask**[5]
- **Cat Facial Landmarks 48 點**（Front. Vet. Sci. 2024）同樣是 landmark[6]
- **PartImageNet**（24K 張 158 類 ImageNet 動物 part 標註）有部分動物頭部 part，但「眼睛」不是其標準 part 類別[7]
- **VLPart 訓練資料**（ICCV 2023）含 cat/cow/horse/sheep 的 eye/nose 等細部 part 標註[8]
- **SA-FARI**（Nov 2025）94 萬野生動物 mask，但是**整隻動物**不是部位[9]

**Wiwynn 題目沒給 GT eye mask，COCO 也沒有眼睛標註**，所以我們勢必要靠：
1. promptable foundation models（SAM 系列）+ 動物-臉部 prior（landmark detector 或 bbox 估點）給 prompt
2. open-vocabulary 模型（GroundingDINO / SAM 3 / Florence-2 / VLPart）用文字 prompt 直接抽
3. 自己手標 GT（成本 ~50-100 張）+ finetune SAM 2

**第二段 — 可行方案分三類。**

| 類別 | 代表方案 | 核心邏輯 | 對動物眼適用度 |
|---|---|---|---|
| (A) Text-prompted open-vocab segmentation | **SAM 3**（Nov 2025）/ Grounded-SAM 2 + Florence-2 / Grounding DINO + SAM 2 / VLPart | 文字 "dog eye" → mask | 中-高，動物頭部小目標仍是 SOTA 弱點 |
| (B) Promptable segmentation 配 landmark/keypoint 給座標 prompt | **SAM 2 + AP-10K-trained YOLO pose / DogFLW-trained detector** | 兩階段：keypoint detector 給 (x, y) → SAM 2 point prompt → mask | 高，但對 AP-10K 沒涵蓋的物種會 fail |
| (C) Finetune segmentation model 在自標 GT 上 | **SAM 2 LoRA** / Mask2Former finetune | 50-100 張手標 → 訓練 | 最高精度但工作量大 |

**第三段 — 我的推薦（top 3 排序）。**

1. **Grounded-SAM 2（Grounding DINO + SAM 2.1，加 Florence-2 refine）做主 pipeline 的 zero-shot 路線**，搭配 Hungarian 演算法把每個 eye mask 對應到先前 R3 抽到的動物實例。理由：Apache 2.0 license、HuggingFace transformers 5.0 已原生支援 SAM 2、開源最完整、可商用、文字 prompt 可動物分類靈活。
2. **SAM 2 + 兩階段 keypoint-prompted（用 AP-10K pre-trained Ultralytics YOLO11-pose）**作為輔助 / 對照組。理由：精度可控、不靠文字理解能力，對小目標穩定，可作 zero-shot 失敗時的 fallback。
3. **SAM 3 zero-shot 直接 text concept "left eye of cat"** 做最終升級路線（若硬體允許 ~3GB VRAM）。理由：Nov 2025 釋出，PCS 任務雙倍精度提升，文獻明確報告「small/thin/low-contrast objects 大幅改善」，是當前 SOTA。**風險**：weights 需 HuggingFace 申請、3.45GB 模型、單張 ~3 秒 RTX PRO 6000、CPU 推論不可行[10]。

> ⚠️ **重要硬體現實**：SAM 2 base 在 CPU 上 **28.8 秒/張**、SAM 2 tiny **23.4 秒/張**[11]。題目評估 100 張，若沒有 GPU，光 segmentation eye 一輪就要 38-48 分鐘。**spec-writer 階段必須決定硬體前提**（CPU only？colab GPU？工作站 GPU？），否則 top 3 的選擇會被推翻。

### 1.2 給 spec-writer 的 3 個關鍵決策題

1. **硬體前提是什麼？** CPU only → 必須選 EfficientSAM/MobileSAM；有 GPU → SAM 2/3 全開。
2. **要 zero-shot 還是允許手標 50 張 GT？** Zero-shot → 走 Grounded-SAM 2；允許手標 → finetune SAM 2 精度跳升。
3. **量測精度的最低門檻？** 像素誤差 ≤ 3 px / IoU ≥ 0.7 / 主觀「看起來合理」？這直接決定要不要進 Top 3 對照組。

---

## 2. 候選方案完整盤點（12 個方案逐一）

### 2.1 SAM 2（Meta, Aug 2024）

| 面向 | 內容 |
|---|---|
| URL | Paper: https://arxiv.org/html/2408.00714v1 · GitHub: https://github.com/facebookresearch/sam2 · HF: https://huggingface.co/facebook/sam2.1-hiera-large |
| 訓練資料 | SA-1B（11M 圖、1.1B mask）+ SA-V（51K 影片、600K masklet）。**不含動物眼睛特定標註**。 |
| 推論方式 | Point / Box / Mask prompt（**沒有 text 原生**） |
| 真 segmentation mask | ✅ Yes，逐像素 mask + IoU score |
| 動物眼 zero-shot | 間接：arXiv 2410.08926 報告 SAM 2 在「**14M 張人眼 / 動物眼 pupil**」zero-shot 93% mIoU（用 point prompt）[12]，但需要先抽出眼睛 ROI 或 keypoint 給 prompt |
| 推論速度 | **GPU A100**: tiny 91 FPS / large 39 FPS · **CPU**: SAM2-tiny **23,430 ms/張**、SAM2-base **28,867 ms/張**[11] |
| 模型大小 | tiny 38.9M / small 46M / base+ 80.8M / large 224.4M params · weights ~150-900 MB |
| 整合難度 | **1（極簡）** — `pip install transformers>=5.0` 後 `Sam2Model.from_pretrained("facebook/sam2.1-hiera-large")` 直接用，HF 範例支援 batch + bbox prompt |
| License | **Apache 2.0**（商用 OK） |
| 跟現有 YOLOv8x-seg pipeline 整合難度 | **1**（YOLO 給 animal bbox → SAM 2 給 eye mask 接力很自然） |

**關鍵 insight**: SAM 2 本身**沒有 text prompt**。要做「dog eye → mask」必須外掛 detector（Grounding DINO / Florence-2 / VLPart / 自訓 keypoint）。這就是為什麼 Grounded-SAM 2 是主要路線。

### 2.2 SAM 3（Meta, Nov 19 2025）

| 面向 | 內容 |
|---|---|
| URL | Paper: https://arxiv.org/abs/2511.16719 · Blog: https://ai.meta.com/blog/segment-anything-model-3/ · Ultralytics docs: https://docs.ultralytics.com/models/sam-3 |
| 訓練資料 | SA-Co benchmark + 4M unique concept labels across images & videos |
| 推論方式 | **Promptable Concept Segmentation (PCS)** — 文字 noun phrase（"yellow school bus"）+ image exemplars + point/box/mask 全包 |
| 真 segmentation mask | ✅ Yes，新「presence head」分離 recognition + localization |
| 動物眼 zero-shot | 文獻聲稱「**small / thin / low-contrast / occluded objects 大幅改善**」相對 SAM 2；針對「dog eye / cat eye」這類細部 noun phrase 沒有獨立 benchmark 數字，但 SA-Co 訓練資料 4M concepts 涵蓋極廣 |
| 推論速度 | **30 ms/image on H200 GPU** (handling 100+ objects) · Ultralytics 報「2,921 ms on RTX PRO 6000」（複雜場景）· **CPU 不可行** |
| 模型大小 | **~840M params, 3.45 GB**（比 SAM 2 large 大 4x） |
| 整合難度 | **2** — Ultralytics 8.3.237 已整合 `SAM3SemanticPredictor`；但 weights 需 HF 申請（非完全開放） |
| License | Weights 申請制，未明確 Apache（**商用前要查**） |
| 整合難度（YOLOv8x-seg） | **2**（取代 GroundingDINO + SAM 2 兩段為單一 model，更乾淨） |

**關鍵 insight**: SAM 3 是 2025 年最新 SOTA，但「眼睛」這種 sub-anatomical noun 在 SA-Co 中是否有足夠樣本不明，需在 ablation 階段實測。**3.45GB 模型 + GPU 必須**是限制。

### 2.3 Grounding DINO + SAM (Grounded-SAM v1, Apr 2023)

| 面向 | 內容 |
|---|---|
| URL | https://github.com/IDEA-Research/Grounded-Segment-Anything · Paper: https://arxiv.org/abs/2401.14159 |
| 訓練資料 | Grounding DINO: Objects365 + GoldG + OpenImages + CC + COYO + 11M 圖（>10M images detection data） · SAM: SA-1B |
| 推論方式 | Text → Grounding DINO bbox → SAM mask |
| 真 segmentation mask | ✅ Yes |
| 動物眼 zero-shot | Grounding DINO 在 COCO zero-shot 52.5 AP / LVIS long-tail 28.7 mAP[13]。對「dog eye」這種**part-level small object 沒有專門 benchmark**，社群實測 part-level 召回偏低（< 50%），但對「明顯」動物眼（如貓特寫）可工作 |
| 推論速度 | Grounding DINO Swin-T edge + TensorRT 在 Orin NX 上 > 10 FPS @ 640 input · GPU 一般 ~100ms/image · CPU 慢 |
| 模型大小 | Grounding DINO Swin-T 172M + SAM ViT-H 632M ≈ **800M total**（~3GB weights 合計） |
| 整合難度 | **2** — IDEA-Research repo 提供 demo，但需 CUDA、依賴重 |
| License | **Apache 2.0**（商用 OK） |
| 整合難度（YOLOv8x-seg） | **2** |

### 2.4 Grounded-SAM 2 + Florence-2（IDEA, 2024+）

| 面向 | 內容 |
|---|---|
| URL | https://github.com/IDEA-Research/Grounded-SAM-2 · Demo: `grounded_sam2_florence2_image_demo.py` |
| 訓練資料 | Florence-2: FLD-5B (5.4B annotations on 126M images) + SAM 2 SA-1B/SA-V |
| 推論方式 | Florence-2 給 `<CAPTION_TO_PHRASE_GROUNDING>` bbox / 多 class 用 `<and>` 分隔 → SAM 2 mask |
| 真 segmentation mask | ✅ Yes（Florence-2 自己也能 polygon 但不精準，所以接 SAM 2） |
| 動物眼 zero-shot | Florence-2 在 fine-grained 物體（"golden retriever"）有明確聲明能 handle[14]，referring expression 任務有原生支援。動物眼需實測 |
| 推論速度 | Florence-2 0.77B 比 Grounding DINO Swin-L 快 · 整合速度近似 Grounded-SAM 2 |
| 模型大小 | Florence-2-large 770M params (~1.5GB) + SAM 2 large 224M ≈ **1B params (~3GB)** |
| 整合難度 | **2** — IDEA-Research 已給整合 demo，code 100 行內可跑通 |
| License | Florence-2 **MIT** + SAM 2 **Apache 2.0**（商用 OK） |
| 整合難度（YOLOv8x-seg） | **2** |

### 2.5 Florence-2（Microsoft, June 2024）

| 面向 | 內容 |
|---|---|
| URL | https://huggingface.co/microsoft/Florence-2-large · Paper: https://arxiv.org/abs/2311.06242 |
| 訓練資料 | FLD-5B（5.4B annotations / 126M images），包含 segmentation polygon |
| 推論方式 | Text token: `<OD>` / `<DENSE_REGION_CAPTION>` / `<CAPTION_TO_PHRASE_GROUNDING>` / `<REFERRING_EXPRESSION_SEGMENTATION>` |
| 真 segmentation mask | **半 Yes** — 輸出 polygon vertex sequence（不是 dense mask），需 rasterize；論文聲明 referring expression segmentation 任務支援，但 HF model card 沒列 |
| 動物眼 zero-shot | 「fine-grained details」官方範例特意強調，但動物**眼睛**這種 sub-part 沒實測 |
| 推論速度 | 0.77B model fp16 GPU ~200ms 一個 task；CPU 可跑（fp32）但慢 |
| 模型大小 | base 0.23B / large 0.77B params (~1.5GB) |
| 整合難度 | **1** — HF transformers 原生，`AutoModelForCausalLM` 就能用 |
| License | **MIT**（商用 OK） |
| 整合難度（YOLOv8x-seg） | **3** — 需 polygon→mask 轉換、需測試動物眼 referring 效果 |

### 2.6 YOLO-World v2 (Tencent AI Lab, CVPR 2024)

| 面向 | 內容 |
|---|---|
| URL | https://github.com/AILab-CVC/YOLO-World · Paper: https://arxiv.org/html/2401.17270v3 |
| 訓練資料 | Objects365 + GoldG + CC3M |
| 推論方式 | "prompt-then-detect" — offline vocabulary 預編碼，runtime detection 極快 |
| 真 segmentation mask | **僅 bbox 為主**，2024-03 後支援 segmentation head finetune 才能輸出 mask AP（**zero-shot mask 不支援**） |
| 動物眼 zero-shot | YOLO-World 的長處是 real-time open-vocab **detection**，對「dog eye」會給 bbox 但不給 mask；要 mask 必須再串 SAM |
| 推論速度 | **52 FPS V100** (Real-time SOTA) |
| 模型大小 | small ~50M / large ~110M params |
| 整合難度 | **2** — Ultralytics 整合 |
| License | GPL-3.0 開源，**商用需注意 GPL 傳染性** |
| 整合難度（YOLOv8x-seg） | **3** — 因為還是要外掛 SAM；CPU 推論的速度優勢被 SAM 抵銷 |

### 2.7 OWLv2（Google, NeurIPS 2023）

| 面向 | 內容 |
|---|---|
| URL | Paper: https://arxiv.org/abs/2306.09683 · HF: https://huggingface.co/docs/transformers/model_doc/owlv2 |
| 訓練資料 | 1B+ images via OWL-ST self-training |
| 推論方式 | Text-conditioned **detection**（bbox only） + zero-shot classification |
| 真 segmentation mask | ❌ No — 純 detection，要 mask 接 SAM |
| 動物眼 zero-shot | LVIS rare classes AP 44.6（很強），但 part-level 沒專門 benchmark |
| 推論速度 | base 比 OWL-ViT 快 50% FLOPs |
| 模型大小 | ~150M params |
| 整合難度 | **1** — HF transformers 原生 |
| License | Apache 2.0 |
| 整合難度（YOLOv8x-seg） | **3** — 仍要外掛 SAM 才有 mask |

### 2.8 SAM-HQ（NeurIPS 2023, SysCV）

| 面向 | 內容 |
|---|---|
| URL | Paper: https://arxiv.org/abs/2306.01567 · GitHub: https://github.com/SysCV/sam-hq |
| 訓練資料 | SA-1B + 44K 高品質精細物件 mask (HQSeg-44K) |
| 推論方式 | 同 SAM (point/box/mask)；加 HQ output token |
| 真 segmentation mask | ✅ Yes — **精細物件 / 小物件 / 細結構特優** |
| 動物眼 zero-shot | 設計目標就是 SAM 在「intricate structures」上的弱點；對小目標如眼睛、髮絲、葉脈邊緣品質提升明確 |
| 推論速度 | 比 SAM 增加 < 0.5% 參數，速度幾乎沒變 |
| 模型大小 | 基礎 SAM + 微小 HQ adapter |
| 整合難度 | **2** — code 跟 SAM 相容 |
| License | Apache 2.0 |
| 整合難度（YOLOv8x-seg） | **2** — SAM-HQ 可直接取代 SAM 1，但與 SAM 2 體系切換需研究 |

**關鍵 insight**: SAM-HQ 是「眼睛這種小目標」要追求最後一公里精度時的 boost。但**它是 SAM 1 的 adapter，沒有 SAM 2 版本**（截至 2024）。

### 2.9 FastSAM（CASIA, 2023）

| 面向 | 內容 |
|---|---|
| URL | Paper: https://arxiv.org/abs/2306.12156 · GitHub: https://github.com/CASIA-IVA-Lab/FastSAM |
| 推論方式 | YOLOv8-seg + CLIP prompt（不是 transformer mask decoder） |
| 真 segmentation mask | ✅ Yes |
| 動物眼 zero-shot | 跟 SAM 比 mAP 低 ~3%；對小目標弱（YOLOv8 backbone 對 ≤ 32×32 弱） |
| 推論速度 | **40 ms/image GPU**（比 SAM 50x 快）；CPU 可跑 |
| 模型大小 | 68M params |
| 整合難度 | **1** — Ultralytics 整合 |
| License | AGPL-3.0（**商用要注意**） |
| 整合難度（YOLOv8x-seg） | **1** |

### 2.10 MobileSAM（KAIST, 2023）

| 面向 | 內容 |
|---|---|
| URL | https://github.com/ChaoningZhang/MobileSAM · Paper: arXiv 2306.14289 |
| 推論方式 | SAM 蒸餾到輕量 image encoder（TinyViT） |
| 真 segmentation mask | ✅ Yes |
| 動物眼 zero-shot | mIoU 接近原 SAM 1，但對「intricate structures」弱於 SAM-HQ |
| 推論速度 | **GPU 10 ms/image** (8ms encoder + 2ms decoder)；**CPU 可順暢跑**（沒有官方數字但 "smooth" 用詞[15]） |
| 模型大小 | ~10M params，**比 FastSAM 小 7x、快 5x** |
| 整合難度 | **1** — Ultralytics 整合 |
| License | Apache 2.0 |
| 整合難度（YOLOv8x-seg） | **1** |

**關鍵 insight**: **如果是 CPU 部署 hard constraint，MobileSAM 是唯一可接受方案。**

### 2.11 EfficientSAM（Meta, 2023）

| 面向 | 內容 |
|---|---|
| URL | Paper: arXiv 2312.00863 · GitHub: https://github.com/yformer/EfficientSAM |
| 推論方式 | Masked image pretraining (SAMI) + SAM 蒸餾 |
| 真 segmentation mask | ✅ Yes |
| 動物眼 zero-shot | mIoU 接近 SAM，介於 FastSAM 與 SAM 之間 |
| 推論速度 | **10-20 images/sec GPU**（比 MobileSAM 慢，差不多 image encoder） |
| 模型大小 | Ti 6M / S 26M params |
| 整合難度 | 2 |
| License | Apache 2.0 |
| 整合難度（YOLOv8x-seg） | 2 |

### 2.12 Semantic-SAM（UX-Decoder, ECCV 2024）

| 面向 | 內容 |
|---|---|
| URL | https://github.com/UX-Decoder/Semantic-SAM · Paper: https://arxiv.org/abs/2307.04767 |
| 訓練資料 | SA-1B + COCO panoptic + PartImageNet + Pascal Part |
| 推論方式 | Click prompt → 多個 granularity 的 mask（object / part / sub-part）+ semantic label |
| 真 segmentation mask | ✅ Yes，**multi-granularity** |
| 動物眼 zero-shot | 訓練資料含 PartImageNet（cat/dog 等動物 part 標註）+ Pascal Part；**理論上對「眼睛」這種 part-level mask 比純 SAM 強** |
| 推論速度 | 比 SAM 1 慢 ~20%（多 head） |
| 模型大小 | 跟 SAM 1 同級 |
| 整合難度 | **3** — Code 是 research 級，沒 HF 整合 |
| License | Apache 2.0 |
| 整合難度（YOLOv8x-seg） | 3 |

**關鍵 insight**: Semantic-SAM 是**設計上**最對眼睛 segmentation 友善的（part-level granularity 是它的賣點），但工程整合性差。

### 2.13 VLPart（FacebookAI, ICCV 2023）

| 面向 | 內容 |
|---|---|
| URL | https://github.com/facebookresearch/VLPart · Paper: https://arxiv.org/abs/2305.11173 |
| 訓練資料 | LVIS + PartImageNet + Pascal Part + PACO (含 cat/cow/horse/sheep eye/nose/leg/tail) |
| 推論方式 | Detector 風格，輸出 mask + label，open-vocab text prompt |
| 真 segmentation mask | ✅ Yes — 直接訓練在 **part-level mask** 上 |
| 動物眼 zero-shot | **🌟 最直接相關方案** — 訓練集明確含動物 eye 類別，跨類別泛化（cow eye → dog eye）已在論文驗證[8] |
| 推論速度 | 中等，Detectron2 base |
| 模型大小 | ~300M params |
| 整合難度 | **3** — Repo 在 2024 年 11 月 archived（read-only），無持續維護 |
| License | MIT |
| 整合難度（YOLOv8x-seg） | 3 |

**關鍵 insight**: 這是**唯一一個訓練資料明確含動物眼 mask 的開源方案**。雖然 repo 已 archived，但 weights 還在，是 ablation 必加的對照組。

### 2.14 CLIPSeg（CVPR 2022）

| 面向 | 內容 |
|---|---|
| URL | https://github.com/timojl/clipseg · HF: https://huggingface.co/docs/transformers/model_doc/clipseg |
| 訓練資料 | PhraseCut + PASCAL VOC |
| 推論方式 | Text prompt / image prompt → dense mask |
| 真 segmentation mask | ✅ Yes（**只輸出 352×352 低解析度**，動物眼像素粒度過粗） |
| 動物眼 zero-shot | 文字 "dog eye" 可給粗略熱度圖，**對精細測量任務精度太差** |
| 推論速度 | 很快，CLIP 級 |
| 模型大小 | ~200M params (CLIP frozen + small decoder) |
| 整合難度 | 1 |
| License | Apache 2.0 |
| 整合難度（YOLOv8x-seg） | 3（精度限制） |

### 2.15 DINOv2 + linear head（Meta, ICLR 2024）

| 面向 | 內容 |
|---|---|
| URL | https://arxiv.org/abs/2304.07193 · Blog: https://ai.meta.com/blog/dino-v2-computer-vision-self-supervised-learning/ |
| 推論方式 | Frozen DINOv2 features + linear / decoder head |
| 真 segmentation mask | ✅ Yes（需自訓 head） |
| 動物眼 zero-shot | 純 frozen feature 不能 zero-shot 出眼睛 mask，**必須給少量 GT finetune linear head**（5-10 張就可以工作）；DINOSim 2025 在顯微鏡 zero-shot segmentation 已展示[16] |
| 推論速度 | DINOv2 ViT-L 中等 |
| 模型大小 | base 86M / large 304M / giant 1.1B |
| 整合難度 | 3（需自寫 head） |
| License | Apache 2.0（DINOv2）/ CC-BY-NC（DINOv3） |
| 整合難度（YOLOv8x-seg） | 4 |

### 2.16 EVA-02 + Mask2Former / UperNet（BAAI, 2023）

| 面向 | 內容 |
|---|---|
| URL | Paper: https://arxiv.org/pdf/2303.11331 |
| 推論方式 | EVA-02 backbone + 任意 segmentation head |
| 真 segmentation mask | ✅ Yes |
| 動物眼 zero-shot | SOTA on COCO instance seg 55.8 AP / COCO-stuff 53.7 mIoU，但**不會 zero-shot 認動物眼，要 finetune** |
| 推論速度 | 大模型，需 GPU |
| 模型大小 | 304M (large) |
| 整合難度 | 4 — 訓練 stack 重 |
| License | MIT |
| 整合難度（YOLOv8x-seg） | 4 |

### 2.17 Mask2Former（FAIR, CVPR 2022）

| 面向 | 內容 |
|---|---|
| URL | https://github.com/facebookresearch/Mask2Former · Paper: arXiv 2112.01527 |
| 推論方式 | Universal segmentation transformer，semantic + instance + panoptic 統一 |
| 真 segmentation mask | ✅ Yes |
| 動物眼 zero-shot | ❌ 純 closed-vocab，不會「眼睛」這個 class，**必須自訓** |
| 推論速度 | 中等，GPU 需求高 |
| 模型大小 | Swin-Large backbone ~200M |
| 整合難度 | 4 — 訓練 pipeline 完整但需 GT |
| License | MIT |
| 整合難度（YOLOv8x-seg） | 4 |

### 2.18 兩階段：YOLO11-pose (AP-10K) + SAM 2

| 面向 | 內容 |
|---|---|
| URL | Ultralytics 文檔 + AP-10K dataset https://github.com/AlexTheBad/AP-10K |
| 推論方式 | YOLO11-pose 訓練在 AP-10K（17 keypoint 含左右眼）→ 抽到 2 個 eye 座標 → 用 ±5px 小 bbox 包起來當 SAM 2 input_boxes → 出 mask |
| 真 segmentation mask | ✅ Yes |
| 動物眼適用 | **高** — AP-10K 涵蓋 23 個科別 54 物種（含 COCO 10 類動物的 cat/dog/horse/cow/sheep/elephant/bear/giraffe/zebra），eye keypoint mAP 在原論文 ~0.7+ |
| 推論速度 | YOLO11-pose GPU ~5ms + SAM 2 GPU ~30ms ≈ **35ms/image GPU 整體** |
| 模型大小 | YOLO11-pose ~30M + SAM 2 ~225M |
| 整合難度 | **2**（成熟 Ultralytics + HF SAM 2） |
| License | Ultralytics AGPL-3.0（pose model）+ SAM 2 Apache 2.0（pose 商用需注意 AGPL） |
| 整合難度（YOLOv8x-seg） | **1** — YOLO11 跟現有 pipeline 同家族 |

**關鍵 insight**: 這是**最穩、最可控、精度可被 AP-10K eye keypoint mAP 上界** bound 的方案。**強烈建議納入 ablation 作為 Top 3 的對照組或主方案**。

---

## 3. 多方案比較表

| # | 方案 | 真 seg mask? | zero-shot 動物眼適用? | 推論速度 (GPU) | 推論速度 (CPU) | 模型大小 | 整合難度 | License | 推薦度 |
|---|---|---|---|---|---|---|---|---|---|
| 2.1 | SAM 2 (large) | ✅ | ⚠️ 需 prompt 外掛 | 39 FPS / ~25 ms | **28.8 s/張** ❌ | 224M, 900MB | 1 | Apache 2.0 | ★★★★★ |
| 2.2 | SAM 3 | ✅ | ✅ text concept | 30 ms (H200) | ❌ | 840M, 3.45GB | 2 | 申請制 | ★★★★ |
| 2.3 | Grounded-SAM v1 | ✅ | ⚠️ part-level 弱 | ~150 ms | 慢 | 800M | 2 | Apache 2.0 | ★★★ |
| 2.4 | **Grounded-SAM 2 + Florence-2** | ✅ | ✅ text | ~80 ms | 慢 | 1B, 3GB | 2 | MIT+Apache | **★★★★★** |
| 2.5 | Florence-2 alone | polygon only | ⚠️ 解析度限 | ~200 ms | OK | 770M | 1 | MIT | ★★★ |
| 2.6 | YOLO-World v2 | bbox only ❌ | bbox 可，mask 不可 | 18 ms | 快 | 110M | 2 | GPL-3.0 ⚠ | ★★ |
| 2.7 | OWLv2 | ❌ detection only | bbox 可 | 中 | 中 | 150M | 1 | Apache 2.0 | ★★ |
| 2.8 | SAM-HQ | ✅ 精細 SOTA | 同 SAM 1 | ~25 ms | 慢 | 632M+adapter | 2 | Apache 2.0 | ★★★ |
| 2.9 | FastSAM | ✅ | 小目標弱 | **40 ms** | 中 | 68M | 1 | AGPL-3.0 ⚠ | ★★ |
| 2.10 | **MobileSAM** | ✅ | 中 | 10 ms | **CPU OK** ✅ | 10M | 1 | Apache 2.0 | **★★★★（CPU only 情境）** |
| 2.11 | EfficientSAM | ✅ | 中 | 50-100 ms | 中 | 26M | 2 | Apache 2.0 | ★★★ |
| 2.12 | Semantic-SAM | ✅ part-level | ✅ 設計對部位 | 中 | 慢 | 632M+ | 3 | Apache 2.0 | ★★★ |
| 2.13 | **VLPart** | ✅ part-level | ✅ **直接訓練在動物 eye** | 中 | 慢 | 300M | 3 (archived) | MIT | **★★★★** |
| 2.14 | CLIPSeg | low-res | 文字可，精度差 | 快 | 快 | 200M | 1 | Apache 2.0 | ★ |
| 2.15 | DINOv2 + head | 需 finetune | 需 GT | 中 | 中 | 86M-1.1B | 3 | Apache 2.0 | ★★ |
| 2.16 | EVA-02 + M2F | 需 finetune | 需 GT | 慢 | 慢 | 304M+ | 4 | MIT | ★ |
| 2.17 | Mask2Former | 需 finetune | 需 GT | 中 | 慢 | 200M+ | 4 | MIT | ★ |
| 2.18 | **YOLO11-pose (AP-10K) + SAM 2** | ✅ | ✅ AP-10K 涵蓋 COCO 9 類 | **35 ms 整體** | SAM 2 是瓶頸 | 30M+225M | **2** | AGPL+Apache | **★★★★★** |

> 標 ★★★★★ 是建議進 Top 3；★★★★ 是強烈考慮 ablation；★★★ 是參考組；★★ 以下不建議。

---

## 4. Top 3 推薦組合（細節）

### 推薦 #1: **Grounded-SAM 2 + Florence-2**（Zero-shot 主路線）

**架構**:
```
Image
  ├─→ YOLOv8x-seg (R3 已有)                      → animal instance masks + bboxes
  └─→ Florence-2 <CAPTION_TO_PHRASE_GROUNDING>   → eye bboxes (text: "dog eye <and> cat eye <and> horse eye ...")
       └─→ SAM 2.1-hiera-large (input_boxes)     → eye instance masks
       └─→ Hungarian assign eye→animal           → 左右眼指派
```

**理由**:
- **最完整的開源 + Apache/MIT license 組合**，IDEA-Research 已給 100 行內整合 demo
- HuggingFace transformers 5.0 起 SAM 2 原生支援，bbox prompt 例範完整
- Florence-2 大量訓練在 fine-grained 物件，動物 eye 在 fine-grained 範圍內
- COCO 動物 10 類都是常見物件，Florence-2 / SAM 2 訓練資料涵蓋

**預期精度**:
- Detection recall（"dog eye" 找到右眼）：60-75%（保守估計，需 ablation 驗證）
- Mask IoU（找到後 mask 品質）：0.6-0.85（眼睛 < 32×32 的小目標 segmentation 上限）
- 對「明顯」case（正面拍、特寫）精度可達 0.85+；對遠距、側臉、模糊 case 可能 < 0.5

**整合方式**:
- Phase 1: `pip install transformers>=5.0` + `git clone Grounded-SAM-2`
- Phase 2: 替換現有 src/models/yolo_eye.py 為 grounded_sam2_florence2.py
- Phase 3: 加 Hungarian eye-to-animal assignment

**風險**:
- ⚠️ **小目標 recall 低**：COCO 圖片動物眼 < 20×20 px 是常態，foundation model 在此尺寸召回會掉
- ⚠️ **CPU 不可行**：本方案 GPU only，CPU 100 張要跑 ~1 小時
- ⚠️ Florence-2 多 class 用 `<and>` 分隔的 phrase grounding 對 part-level 沒專門 benchmark

### 推薦 #2: **YOLO11-pose (AP-10K finetune) + SAM 2.1**（Keypoint-prompted 對照組）

**架構**:
```
Image
  ├─→ YOLOv8x-seg                                   → animal masks + bboxes
  └─→ YOLO11-pose (AP-10K pre-trained)             → 17 keypoints per animal（含 left_eye, right_eye）
       └─→ extract eye (x, y) → ±5 px tight bbox
       └─→ SAM 2.1 input_boxes                      → eye instance masks
```

**理由**:
- **精度可控且 bounded**：AP-10K eye keypoint mAP@OKS 已知（論文報 ~0.7+），落地後可預測
- **不依賴文字理解能力**：避免 "dog eye" 在 phrase grounding 的不確定性
- **整合最簡單**：兩個 model 都在 Ultralytics + HF 體系，code 50 行
- **可作為其他方案的 ground truth proxy**：keypoint 找到的點配合 SAM 2 是「最樸實」做法
- AP-10K 涵蓋 COCO 動物 10 類中的 9 類（COCO 的 bird 不在 AP-10K 但 CUB Bird pose model 有）

**預期精度**:
- Keypoint detection recall：80-90%（AP-10K 涵蓋類別）
- Mask IoU：0.7-0.9（point prompt 給 SAM 2 對小目標效果好）
- 整體 end-to-end success rate：65-80%

**整合方式**:
- Phase 1: 下載 AP-10K weights from Ultralytics hub (或 MMPose)
- Phase 2: 寫 `src/models/pose_eye.py`：YOLO11-pose → 抽 eye keypoint → bbox padding → SAM 2
- Phase 3: 直接用 R3 已有的 animal mask 把 eye 對應回去

**風險**:
- ⚠️ AP-10K 沒涵蓋 bird/giraffe 等，需 fallback（用 Grounded-SAM 2 補）
- ⚠️ Ultralytics 是 AGPL-3.0，**商用時要注意**（Wiwynn 內部 PoC 沒關係，但發 GitHub 開源需要授權聲明）
- ⚠️ Keypoint 是「點」不是「mask」，要假定 eye 附近一小區域是 SAM seed，eye 形狀大小靠 SAM 推

### 推薦 #3: **SAM 3 直接 text concept "left eye of cat"**（升級路線 / 對照組）

**架構**:
```
Image
  └─→ SAM 3 PCS prompt: "cat eye", "dog eye", "horse eye", ...
       → multiple eye mask instances per image
       → Hungarian assign → 左右眼指派回 R3 animal masks
```

**理由**:
- Nov 2025 最新 SOTA，PCS 任務雙倍精度提升 vs SAM 2
- 文獻明確聲明「small / thin / low-contrast objects 大幅改善」，正是動物眼的挑戰
- 單一 model 完成 detection + segmentation，無 cross-model error compound
- Ultralytics 8.3.237 已整合，使用流程跟 SAM 2 一致

**預期精度**:
- 樂觀估：detection recall 75-85%（"cat eye" noun phrase 在 SA-Co 4M concept 中可能有）
- 樂觀估：Mask IoU 0.75-0.9
- **未知數**：SA-Co benchmark 沒公開細到 "animal part" 層級，必須 ablation 實測

**整合方式**:
- Phase 1: HuggingFace 申請 SAM 3 weights access
- Phase 2: `pip install ultralytics>=8.3.237`
- Phase 3: 替換 SAM 2.1 為 SAM 3 + 重新跑 100 張對照

**風險**:
- ⚠️ **Weights 申請制 license 不明**：商用前必須確認
- ⚠️ **3.45GB 模型 + GPU only**：CPU 不可行，3 秒/張在 RTX PRO 6000，普通 GPU 更慢
- ⚠️ **"animal eye" 在 SA-Co 是否覆蓋良好未知**：可能對「cat eye / dog eye」表現 50% 也可能 90%，需實測

---

## 5. 風險與不確定性

### 5.1 共通風險

1. **動物眼睛在 COCO 圖片中常常 < 20×20 pixels**
   - COCO 將 < 32×32 定義為「small」物件[17]，top instance seg 模型對 small 物件 AP 平均掉 2-3 倍
   - 解析度限制下，任何方案的 mask 邊界誤差 ±2-3 px 是物理下限
   - **緩解**：對 R3 的 animal bbox 區域做 ROI crop & upsample 後再 segment eye

2. **沒有公開動物眼 mask GT**
   - 驗證方法只能靠：① cross-modal vision read（GPT-4V/Claude/multimodal Read 主觀驗證）② 自標 50-100 張 GT
   - 推薦：sub-agent 派去手標 50 張 GT 作為 evaluation set
   - **緩解**：用 SAM 2 自動生成 candidate mask → 人工 30 分鐘修正 = pseudo-GT

3. **跨方案結果不可比 ground truth**
   - 三個方案都會出 mask，但「對不對」沒 oracle
   - **緩解**：做 cross-method 一致性分析（兩個方案 IoU ≥ 0.7 視為信任）

4. **CPU 推論幾乎不可行**
   - SAM 2-large 28.8 s/張 × 100 張 = 48 分鐘
   - SAM 3 更慢
   - **緩解**：spec-writer 要先跟懷特確認硬體（Wiwynn 給的環境？colab？）

### 5.2 方案特定風險

- **Grounded-SAM 2 路線**：Florence-2 對 "dog eye" 召回未經驗證，可能要降到「dog face」級別再從 face 區域用 SAM 2 點按
- **YOLO11-pose 路線**：AP-10K 沒 bird/giraffe；ZebraFinch / 小型動物 keypoint mAP 大幅掉落
- **SAM 3 路線**：商用 license 不明確，weights 需申請

### 5.3 評估標準的不確定性

| 評估指標 | 適用度 | 數據來源 |
|---|---|---|
| **mIoU**（mask 對 GT） | 高，但需要自標 GT | 50 張手標 |
| **OKS**（keypoint） | 中，AP-10K 已有 baseline | AP-10K eval |
| **End-to-end pixel distance error** | 高，量測任務的最終 metric | 自標 GT pair |
| **Cross-method agreement** | 中，無 GT 時的 proxy | 兩方案 mask IoU |
| **Detection recall** | 高，看抓不抓得到眼睛 | 50 張手挑場景 |

---

## 6. 推薦下一步（給 spec-writer 接力）

### 6.1 進 ablation 的方案數：**3 個主方案 + 1 個對照**

| 進 ablation 編號 | 方案 | 角色 |
|---|---|---|
| A | Grounded-SAM 2 + Florence-2 | Top 3 #1，zero-shot 主路線 |
| B | YOLO11-pose (AP-10K) + SAM 2 | Top 3 #2，keypoint 對照 |
| C | SAM 3 PCS text "cat/dog/... eye" | Top 3 #3，升級路線 |
| D（對照） | VLPart（archived but weights ok） | 對照：唯一明確訓練過動物 eye mask 的開源模型 |

> 不進 ablation：CLIPSeg（精度太差）、Mask2Former / EVA-02 / DINOv2 finetune（要訓練且 GT 不足）、YOLO-World / OWLv2（只給 bbox 還要外掛 SAM 抵銷優勢）、FastSAM（小目標弱）、Semantic-SAM（research-grade integration）。

### 6.2 各方案 ablation 預估工作量

| 方案 | 整合 | 跑 100 張 | 評估 | 合計 |
|---|---|---|---|---|
| A | 0.5d | 0.2d (GPU) | 0.3d | **1d** |
| B | 0.5d | 0.2d | 0.3d | **1d** |
| C | 0.5d（含申請 weights） | 0.3d | 0.3d | **1.1d** |
| D | 1d（archived repo 還原） | 0.3d | 0.3d | **1.6d** |

合計 **~5 工作日**做完 4 方案 ablation。

### 6.3 需要的 GT 標註量

- **50 張手標 GT**作 evaluation：每張 2-6 隻動物 × 2 眼 = ~200-600 mask
- **預估標註時間**：用 SAM 2 互動式半自動（1 分鐘/眼）= 4-10 小時人工
- **替代方案**：找 1 個 sub-agent 用 multimodal Read + Claude 視覺判讀做近似 GT（精度較差但快）

### 6.4 spec-writer 必須決定的事

1. **硬體**：CPU only / GPU available / cloud GPU？（決定能否上 SAM 2/3）
2. **GT 策略**：要不要花 ~8 小時標 50 張 GT？沒有 GT 則只能 cross-method agreement
3. **商用要求**：若 Wiwynn 要求商用 license 純淨，**避開 GPL/AGPL 路線**（FastSAM, YOLO-World, Ultralytics pose model）
4. **「眼睛」定義**：是 visible iris+pupil 區？是 eyelid 外框？是整個 eye socket？這影響 prompt 措辭 + GT 標註規格

---

## 7. 引用清單

[1] OpenEDS Eye Dataset — Garbin et al., Facebook Reality Labs · https://research.facebook.com/file/385969078921049/OpenEDS_A-Large-Scale-Open-Eye-Dataset.pdf

[2] Open-Source Periorbital Segmentation Dataset for Ophthalmic Applications — arXiv 2409.20407 · https://arxiv.org/pdf/2409.20407

[3] OPTED: Open Preprocessed Trachoma Eye Dataset Using Zero-Shot SAM 3 — arXiv 2603.06885 · https://arxiv.org/pdf/2603.06885

[4] AP-10K: A Benchmark for Animal Pose Estimation in the Wild — Yu et al., NeurIPS 2021 · https://github.com/AlexTheBad/AP-10K

[5] DogFLW: Dog Facial Landmarks in the Wild — arXiv 2405.11501 · https://arxiv.org/html/2405.11501v1

[6] Automated landmark-based cat facial analysis — Frontiers in Veterinary Science 2024 · https://www.frontiersin.org/journals/veterinary-science/articles/10.3389/fvets.2024.1442634/full

[7] PartImageNet: A Large, High-Quality Dataset of Parts — arXiv 2112.00933 · https://arxiv.org/abs/2112.00933

[8] VLPart: Going Denser with Open-Vocabulary Part Segmentation — Sun et al., ICCV 2023 · https://github.com/facebookresearch/VLPart

[9] SA-FARI Dataset: Segment Anything in Footage of Animals — arXiv 2511.15622 · https://arxiv.org/pdf/2511.15622

[10] SAM 3: Segment Anything with Concepts — Meta AI, arXiv 2511.16719 · https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/

[11] SAM 2 Ultralytics docs CPU benchmark — https://docs.ultralytics.com/models/sam-2

[12] Zero-Shot Pupil Segmentation with SAM 2: A Case Study of Over 14 Million Images — arXiv 2410.08926 · https://arxiv.org/pdf/2410.08926

[13] Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection — ECCV 2024 · https://github.com/IDEA-Research/GroundingDINO

[14] Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks — Microsoft CVPR 2024 · https://huggingface.co/microsoft/Florence-2-large

[15] MobileSAM: Faster Segment Anything for Mobile Applications — arXiv 2306.14289 · https://github.com/ChaoningZhang/MobileSAM

[16] DINOSim: Zero-Shot Object Detection and Semantic Segmentation on Microscopy Images — bioRxiv 2025 · https://www.biorxiv.org/content/10.1101/2025.03.09.642092.full.pdf

[17] COCO small object definition + Small Objects Matter in Semantic Segmentation — WACV 2024 · https://openaccess.thecvf.com/content/WACV2024/papers/Mun_Small_Objects_Matters_in_Weakly-Supervised_Semantic_Segmentation_WACV_2024_paper.pdf

[18] Grounded-SAM-2 (IDEA-Research) — https://github.com/IDEA-Research/Grounded-SAM-2

[19] SAM 2: Segment Anything in Images and Videos — Meta AI 2024 · https://arxiv.org/html/2408.00714v1 · https://github.com/facebookresearch/sam2

[20] HuggingFace Transformers SAM 2 integration — https://huggingface.co/docs/transformers/model_doc/sam2

[21] HQ-SAM: Segment Anything in High Quality — NeurIPS 2023 · https://arxiv.org/abs/2306.01567

[22] Semantic-SAM: Segment and Recognize Anything at Any Granularity — ECCV 2024 · https://github.com/UX-Decoder/Semantic-SAM

[23] Mask2Former: Masked-attention Mask Transformer for Universal Image Segmentation — CVPR 2022 · https://github.com/facebookresearch/Mask2Former

[24] Florence-2 VLM vs YOLO — Ultralytics blog · https://www.ultralytics.com/blog/florence-2-microsofts-latest-vision-language-model

[25] SAM 3 / SAM 3.1 announcement — Meta AI · https://ai.meta.com/blog/segment-anything-model-3/

[26] Roboflow: What is SAM 3 · https://blog.roboflow.com/what-is-sam3/

[27] Fine-Tuning SAM 2 on a Custom Dataset — DataCamp tutorial · https://www.datacamp.com/tutorial/sam2-fine-tuning

[28] Zero-Shot and Supervised Bird Image Segmentation with Grounding DINO 1.5 + YOLOv11 + SAM 2.1 — arXiv 2603.00184 · https://arxiv.org/pdf/2603.00184

[29] YOLO-World: Real-Time Open-Vocabulary Object Detection — CVPR 2024 · https://github.com/AILab-CVC/YOLO-World

[30] OWLv2: Scaling Open-Vocabulary Object Detection — NeurIPS 2023 · https://arxiv.org/abs/2306.09683

[31] DINOv2: Learning Robust Visual Features without Supervision — Meta AI ICLR 2024 · https://arxiv.org/html/2304.07193v2

[32] EVA-02: A Visual Representation for Neon Genesis — arXiv 2303.11331 · https://arxiv.org/pdf/2303.11331

[33] CLIPSeg: Image Segmentation Using Text and Image Prompts — CVPR 2022 · https://github.com/timojl/clipseg

[34] FastSAM: Fast Segment Anything — CASIA 2023 · https://github.com/CASIA-IVA-Lab/FastSAM

[35] EfficientSAM: Leveraged Masked Image Pretraining — Meta 2023 · https://github.com/yformer/EfficientSAM

[36] PartGLEE: A Foundation Model for Recognizing and Parsing Any Objects — ECCV 2024 · https://arxiv.org/abs/2407.16696

[37] SAM 2 PyTorch acceleration blog — https://pytorch.org/blog/accelerating-generative-ai-segment-anything-2/

---

**本檔版本**：v1（2026-05-25 由 R-A sub-agent 建立）
**接力對象**：spec-writer（將本研究 + R-B（量測方法）研究結合後產出 design.md + tasks.md）
