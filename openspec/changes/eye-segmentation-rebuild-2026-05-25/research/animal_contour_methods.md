# R-B：動物輪廓 Instance Segmentation 方法 SOTA 研究

**Researcher**: general-purpose sub-agent (R-B)
**Date**: 2026-05-25
**Contract**: requirements.md R3（動物輪廓 segmentation）
**Scope**: COCO 10 類動物（bird/cat/dog/horse/sheep/cow/elephant/bear/zebra/giraffe）的 instance segmentation SOTA 全景

---

## 1. 執行摘要

### 1.1 COCO Instance Seg 2024-2025 SOTA 全景

COCO instance segmentation 過去 8 年走過三大世代：

| 世代 | 代表 | mask AP 範圍 | 特徵 |
|---|---|---|---|
| 一代（CNN-based, 2017-2020）| Mask R-CNN / Cascade Mask R-CNN / PointRend / SOLOv2 / CondInst | 35-44 AP | ResNet/FPN backbone，two-stage 或 single-stage CNN |
| 二代（Real-time YOLO-style, 2020-2024）| YOLACT / YOLOv5-seg / YOLOv7-seg / YOLOv8-seg / YOLO11-seg / YOLO26-seg | 30-47 AP | Anchor-free，prototype masks，CPU-friendly |
| 三代（Transformer-based, 2021-2025）| Mask2Former / OneFormer / Mask DINO / EVA-02 / Co-DETR ViT-L / InternImage-H | 50-58 mask AP（COCO test-dev）| DETR-style query，masked attention，大 backbone |
| 三代+（Promptable / Foundation, 2023-2025）| SAM / SAM 2 / SAM 3 | 不直接報 COCO AP（zero-shot, 不訓於 COCO 80 類）| 通用、無需 fine-tune、需要 prompt 或 automatic mode |

**2025 年 SOTA 點位**（COCO test-dev mask AP）：
- **Co-DETR ViT-L**：66.0 mask AP（Sense-X, 2024 中）— 業界天花板
- **EVA-02 + Cascade Mask R-CNN**：55.8 mask AP（304M params）
- **Mask DINO Swin-L**：54.7 mask AP（CVPR 2023）
- **Mask2Former Swin-L**：50.1 mask AP（CVPR 2022）
- **YOLOv8x-seg**：43.4 mask AP（已部署）
- **YOLO11x-seg**：43.8 mask AP（小幅進步）

### 1.2 主要技術路線分類

```
COCO Instance Seg 方法樹
├── CNN-based (proposal/anchor)
│   ├── Mask R-CNN（baseline）— 35.7 mask AP
│   ├── Cascade Mask R-CNN — ~37 mask AP
│   ├── Mask Scoring R-CNN — +1.5 AP over Mask R-CNN
│   ├── Hybrid Task Cascade — 38.4 mask AP
│   └── PointRend — boundary 提升，+1-2 AP
├── CNN-based (anchor-free)
│   ├── SOLOv2 — dynamic mask kernel
│   └── CondInst — 條件式卷積
├── YOLO-family (real-time)
│   ├── YOLOv8-seg — 30.5-43.4 mask AP
│   ├── YOLOv9-seg — 與 v8 近似
│   ├── YOLO11-seg — 32.0-43.8 mask AP
│   ├── YOLO12-seg — attention-centric，+0.5-1 AP
│   └── YOLO26-seg — 33.9-47.0 mask AP（最新）
├── DETR-based transformer
│   ├── Mask2Former — masked attention，50.1 AP
│   ├── OneFormer — 多任務統一，57.0 PQ
│   ├── Mask DINO — 54.7 mask AP
│   ├── RF-DETR Seg — 44.3 mAP @ 170 FPS
│   └── Co-DETR ViT-L — 66.0 mask AP（SOTA）
├── Foundation backbone + seg head
│   ├── EVA-02 + Cascade Mask R-CNN — 55.8 mask AP
│   ├── InternImage-H — 65.4 box mAP
│   └── ViT-Adapter-L + HTC++ — 60.1 box / 52.1 mask AP
└── Promptable foundation models (zero-shot)
    ├── SAM (ViT-H) — 不報 COCO 80 類 AP
    ├── SAM 2 (Hiera) — 4 variants 38M-224M params
    └── SAM 3 — 2025 新（少量公開資訊）
```

### 1.3 是否需要替換 YOLOv8x-seg？我的推薦排序

**結論：不需要全面替換，但強烈建議跑 ablation 比較**。理由：

1. **YOLOv8x-seg 43.4 mask AP 在 COCO 80 類算合理 baseline**，但跟 SOTA Mask DINO 差 11.3 AP、跟 Co-DETR ViT-L 差 22.6 AP — 精度差距明顯
2. **Wiwynn 題目要的是「框出動物輪廓」**，COCO 10 類動物中大型動物（giraffe/elephant/zebra/horse）一般好做，YOLOv8x 已足；難的是 dense scene（多 sheep / cow 群體）和小 bird，這裡 SOTA 模型優勢明顯
3. **題目沒指定推論速度限制**（這是離線分析任務，非即時系統），所以可以用 transformer-based 重模型

**Top 3 推薦（ablation candidates）**：

1. **保留 YOLOv8x-seg 作 baseline** — 既有 pipeline 直接用，AGPL/商用清楚
2. **Mask2Former Swin-L (HF transformers, AP 50.1)** — pip 即裝、原廠 HF 預訓 COCO 權重、+6.7 AP over YOLOv8x，整合難度低（最佳 challenger）
3. **YOLO11x-seg 或 YOLO26x-seg** — Ultralytics 同家換版，pipeline 程式只需改 model name，做版本 ablation 證明你看過新版（YOLO11x-seg +0.4 / YOLO26x-seg +3.6 mask AP）

---

## 2. 候選方案完整盤點

### 2.1 YOLOv8-seg（現用 baseline）

| 欄位 | 內容 |
|---|---|
| 論文 / 來源 | Ultralytics, 2023-01；無正式論文，文件 https://docs.ultralytics.com/models/yolov8/ |
| COCO val2017 mask AP | n=30.5 / s=36.8 / m=40.8 / l=42.6 / **x=43.4** |
| COCO box AP | n=36.7 / s=44.6 / m=49.9 / l=52.3 / x=53.4 |
| 訓練資料 | COCO 80 類（包含 10 類動物）|
| 推論速度（CPU ONNX）| 96-712 ms（n→x）|
| 推論速度（A100 TensorRT）| 1.21-4.02 ms（n→x）|
| 模型大小 | 3.4M-71.8M params / 12.6-344 GFLOPs |
| Batch inference | 完整支援 |
| Python 整合 | `pip install ultralytics`，2 行可跑 |
| License | AGPL-3.0（OSS）/ Enterprise（商用要 license）|
| Dense scene 表現 | 中等。Prototype mask 在密集擁擠場景容易合併 |
| 整合難度 | 1（已部署）|

### 2.2 YOLOv9-seg

| 欄位 | 內容 |
|---|---|
| 論文 | Wang et al., "YOLOv9: Programmable Gradient Information", 2024，arXiv 2402.13616 |
| GitHub | https://github.com/WongKinYiu/yolov9（原作）/ Ultralytics 整合中 |
| COCO box AP | YOLOv9c 53.0 / YOLOv9e 55.6 |
| mask AP | 與 v8 相近，**官方沒釋出全套 *-seg 表**；社群普遍報 +0.5~1 AP over YOLOv8x-seg |
| 訓練資料 | COCO 80 類 |
| 推論速度 | 與 v8 同量級 |
| 模型大小 | YOLOv9c 25.3M params；YOLOv9e ~58M |
| 整合 | Ultralytics 已支援 detection；seg 變體尚未 fully 釋出 |
| License | GPL-3.0 |
| 跟現有 pipeline 整合難度 | 2-3（seg 變體不像 v8 那樣 first-class）|
| 建議 | 不推薦做 challenger，因為 seg 變體支援度不如 v8/v11 |

### 2.3 YOLO11-seg

| 欄位 | 內容 |
|---|---|
| 來源 | Ultralytics, 2024-09; https://docs.ultralytics.com/models/yolo11/ |
| COCO val2017 mask AP | n=32.0 / s=37.8 / m=41.5 / l=42.9 / **x=43.8** |
| COCO box AP | n=38.9 / s=46.6 / m=51.5 / l=53.4 / x=54.7 |
| 訓練資料 | COCO 80 類 |
| 推論速度（CPU ONNX）| 65.9-664.5 ms（n→x）|
| 推論速度（T4 TensorRT10）| 1.8-15.8 ms |
| 模型大小 | 2.9M-62.1M params（比 v8 小 22%）|
| Batch | 完整支援 |
| Python 整合 | `pip install ultralytics`，model='yolo11x-seg.pt'，0 改動成本 |
| License | AGPL-3.0 / Enterprise |
| Dense scene | 與 v8 相當（同 prototype mask 機制）|
| 整合難度 | 1（同 Ultralytics 家族，僅換 model 字串）|

### 2.4 YOLO12-seg

| 欄位 | 內容 |
|---|---|
| 論文 | Tian et al., "YOLOv12: Attention-Centric Object Detection", 2025-02 |
| 文件 | https://docs.ultralytics.com/models/yolo12 |
| COCO box AP | YOLO12n=40.6 / YOLO12-N +2.1% over YOLOv10n / +1.2% over YOLO11n |
| mask AP | 官方 seg 表尚未完整公開（2025-Q1 釋出後資料零散）|
| 速度 | YOLOv12-N 比 YOLOv10-N 慢 9%；YOLOv12-M 比 YOLO11-M 慢 3%（attention 開銷）|
| 整合 | Ultralytics framework，與 YOLO11 完全相容 |
| License | AGPL-3.0 / Enterprise |
| 建議 | 可選 ablation，但 v11 已足夠，v12 帶來的提升不顯著 |

### 2.5 YOLO26-seg（最新 Ultralytics）

| 欄位 | 內容 |
|---|---|
| 來源 | Ultralytics, 2025；https://docs.ultralytics.com/tasks/segment/ |
| COCO val2017 mask AP | n=33.9 / s=40.0 / m=44.1 / l=45.5 / **x=47.0** |
| COCO box AP | n=39.6 / s=47.3 / m=52.5 / l=54.4 / **x=56.5** |
| 推論速度（CPU）| 53-787 ms（n→x）|
| 推論速度（T4 TensorRT）| 2.1-16.4 ms |
| 模型大小 | 2.7M-62.8M params |
| 整合難度 | 1（Ultralytics framework）|
| License | AGPL-3.0 / Enterprise |
| 建議度 | **★★★★☆**：純換版本得 +3.6 mask AP（43.4 → 47.0），cost 為零 |

### 2.6 Mask R-CNN（經典 baseline）

| 欄位 | 內容 |
|---|---|
| 論文 | He et al., "Mask R-CNN", ICCV 2017, arXiv 1703.06870 |
| 來源 | Detectron2 / torchvision |
| COCO test-dev mask AP | R50-FPN ~37.5 / R101-FPN ~38.8 / X101-FPN ~39.7 |
| 推論速度 | R50-FPN ~5 FPS（V100）|
| 模型大小 | R50 ~44M / R101 ~63M params |
| Python 整合 | torchvision: `torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT")`，1 行載入；Detectron2: pip install + config yaml |
| License | Apache 2.0（Detectron2 + torchvision）|
| Dense scene | 中等；two-stage 對 dense object 較強 |
| 整合難度 | 2（torchvision 內建）/ 3（Detectron2 需 config）|
| 建議度 | **★★★☆☆**：經典 baseline，論文比較必備但精度不高 |

### 2.7 Mask Scoring R-CNN (MS R-CNN)

| 欄位 | 內容 |
|---|---|
| 論文 | Huang et al., "Mask Scoring R-CNN", CVPR 2019, arXiv 1903.00241 |
| GitHub | https://github.com/zjhuang22/maskscoring_rcnn |
| COCO mask AP | Mask R-CNN baseline + ~1.5 AP（如 R50 38.2, R101 39.3）|
| 核心創新 | MaskIoU head 學習 mask 品質，校準 classification confidence |
| Python 整合 | 需 mmdetection / 改寫；非 mainstream |
| License | Apache 2.0 |
| 整合難度 | 4 |
| 建議度 | **★★☆☆☆**：教科書級改進，但無 PyTorch 官方支援 |

### 2.8 Cascade Mask R-CNN + Hybrid Task Cascade (HTC)

| 欄位 | 內容 |
|---|---|
| 論文 | Cai & Vasconcelos, "Cascade R-CNN", TPAMI 2019；Chen et al., "Hybrid Task Cascade", CVPR 2019, arXiv 1901.07518 |
| COCO test-dev mask AP | Cascade Mask R-CNN ~37 / HTC 38.4 |
| 來源 | mmdetection / Detectron2 |
| License | Apache 2.0 |
| 整合難度 | 3-4（要 mmdetection）|
| 建議度 | **★★★☆☆**：對 boundary 細緻度有幫助，但精度已被 Mask2Former 超越 |

### 2.9 PointRend

| 欄位 | 內容 |
|---|---|
| 論文 | Kirillov et al., "PointRend: Image Segmentation as Rendering", CVPR 2020 |
| GitHub | https://github.com/facebookresearch/detectron2/tree/main/projects/PointRend |
| COCO mask AP | Mask R-CNN R50 + PointRend: +1.1 AP（36.3 vs 35.2）；LVIS +2.1 AP |
| 核心優勢 | 自適應採樣高解析度點，**邊界品質大幅提升**（boundary AP+5-7）|
| 推論速度 | 比 Mask R-CNN 慢 ~10% |
| Python 整合 | Detectron2 內建 project |
| License | Apache 2.0 |
| Dense scene | 邊界品質佳，但對重疊還是受 box NMS 限制 |
| 整合難度 | 3 |
| 建議度 | **★★★★☆**：如果重視 **mask 邊界精度**（測量量學任務的 critical factor）|

### 2.10 SOLOv2

| 欄位 | 內容 |
|---|---|
| 論文 | Wang et al., "SOLOv2: Dynamic and Fast Instance Segmentation", NeurIPS 2020, arXiv 2003.10152 |
| GitHub | https://github.com/WXinlong/SOLO |
| COCO test-dev mask AP | 41.7（R101-FPN）/ 42.4（X101）|
| 核心創新 | Dynamic mask kernel + Matrix NMS，無 box dependence |
| Python 整合 | mmdetection / 原作 repo |
| License | 非商業（原 repo CC-BY-NC）|
| 整合難度 | 3-4 |
| 建議度 | **★★☆☆☆**：精度已被 Mask2Former 超越，License 對商用不友善 |

### 2.11 CondInst

| 欄位 | 內容 |
|---|---|
| 論文 | Tian et al., "Conditional Convolutions for Instance Segmentation", ECCV 2020 |
| GitHub | https://github.com/aim-uofa/AdelaiDet |
| COCO mask AP | ~37.5 (R50) / ~39 (R101) |
| 核心 | 條件式卷積，無 mask cropping |
| 整合難度 | 3 |
| 建議度 | **★★☆☆☆**：方法新穎但精度落後現代 transformer |

### 2.12 Mask2Former 🌟

| 欄位 | 內容 |
|---|---|
| 論文 | Cheng et al., "Masked-attention Mask Transformer for Universal Image Segmentation", CVPR 2022, arXiv 2112.01527 |
| GitHub | https://github.com/facebookresearch/Mask2Former |
| HF Hub | `facebook/mask2former-swin-large-coco-instance` |
| COCO val mask AP | Swin-T 45.4 / Swin-S 47.1 / Swin-B 47.7 / **Swin-L 50.1** |
| 訓練資料 | COCO 80 類 instance + panoptic |
| 推論速度 | Swin-L ~5 FPS V100 / Swin-T ~15 FPS |
| 模型大小 | Swin-L ~216M params |
| Batch inference | HF transformers 完整支援 |
| Python 整合 | 5 行 HF transformers：`AutoModelForUniversalSegmentation.from_pretrained(...)` |
| License | Apache 2.0（程式碼）/ 模型權重 CC-BY-NC 4.0（**注意：非商業**）|
| Dense scene | **強**：masked attention 對 query 解耦，dense 多實體場景表現顯著好過 CNN |
| 整合難度 | 2（HF transformers）|
| 建議度 | **★★★★★**：相對 YOLOv8x-seg **+6.7 mask AP**，pip install 即用，HF 預訓 80 類 COCO 直接 inference |

### 2.13 OneFormer

| 欄位 | 內容 |
|---|---|
| 論文 | Jain et al., "OneFormer: One Transformer to Rule Universal Image Segmentation", CVPR 2023, arXiv 2211.06220 |
| GitHub | https://github.com/SHI-Labs/OneFormer |
| HF Hub | `shi-labs/oneformer_coco_swin_large` |
| COCO val | 49.0 mask AP / **58.0 PQ**（panoptic SOTA）|
| 核心優勢 | 一個模型同時做 semantic / instance / panoptic |
| 模型大小 | Swin-L ~250M params |
| Python 整合 | HF transformers `AutoModelForUniversalSegmentation` |
| License | MIT（程式碼）/ 模型權重 CC-BY-NC（非商業）|
| Dense scene | 與 Mask2Former 相當 |
| 整合難度 | 2 |
| 建議度 | **★★★★☆**：mask AP 49.0 比 Mask2Former 略低，但同模型可給 panoptic（為將來擴充舖路）|

### 2.14 SegFormer

| 欄位 | 內容 |
|---|---|
| 論文 | Xie et al., "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers", NeurIPS 2021, arXiv 2105.15203 |
| 任務類型 | **Semantic segmentation only**（不是 instance）|
| COCO benchmark | 不在 COCO instance leaderboard；ADE20K 51.8 mIoU |
| 建議度 | **★☆☆☆☆**：**不適用本任務**（只做 semantic，不分 instance；無法區分「兩隻 sheep」）|

### 2.15 Mask DINO 🌟

| 欄位 | 內容 |
|---|---|
| 論文 | Li et al., "Mask DINO: Towards A Unified Transformer-based Framework for Object Detection and Segmentation", CVPR 2023, arXiv 2206.02777 |
| GitHub | https://github.com/IDEA-Research/MaskDINO |
| COCO test-dev mask AP | **54.7** (Swin-L) |
| COCO box AP | 59.0 |
| 模型大小 | Swin-L backbone ~220M params |
| Python 整合 | Detrex / IDEA detrex framework（非 HF）|
| License | Apache 2.0 |
| Dense scene | 強 |
| 整合難度 | 3-4（detrex framework 較重）|
| 建議度 | **★★★★☆**：精度比 Mask2Former 高 4.6 AP，但整合難度高，作為 high-precision target |

### 2.16 EVA-02

| 欄位 | 內容 |
|---|---|
| 論文 | Fang et al., "EVA-02: A Visual Representation for Neon Genesis", arXiv 2303.11331 |
| GitHub | https://github.com/baaivision/EVA |
| COCO test-dev mask AP | **55.8** (EVA-02 + Cascade Mask R-CNN, 304M params) |
| 核心 | MIM 預訓 ViT-L 強 backbone |
| 模型大小 | 304M params |
| Python 整合 | timm + Detectron2 自組（不簡單）|
| License | MIT（程式碼）|
| 整合難度 | 4 |
| 建議度 | **★★★☆☆**：精度頂尖，但整合成本高，比較適合學術 ablation |

### 2.17 InternImage

| 欄位 | 內容 |
|---|---|
| 論文 | Wang et al., "InternImage: Exploring Large-Scale Vision Foundation Models with Deformable Convolutions", CVPR 2023, arXiv 2211.05778 |
| GitHub | https://github.com/OpenGVLab/InternImage |
| COCO test-dev | **65.4 box mAP** (InternImage-H)；mask AP 約 ~54-56 |
| 核心 | Deformable convolution v3 大 backbone |
| 模型大小 | InternImage-H ~1B params（很重）|
| Python 整合 | mmdetection 自組 |
| License | MIT |
| 整合難度 | 4-5 |
| 建議度 | **★★☆☆☆**：精度頂尖，但 1B 參數對單機推論不友善 |

### 2.18 Co-DETR (Co-DINO)

| 欄位 | 內容 |
|---|---|
| 論文 | Zong et al., "DETRs with Collaborative Hybrid Assignments Training", ICCV 2023 |
| GitHub | https://github.com/Sense-X/Co-DETR |
| HF Hub | `zongzhuofan/co-detr-vit-large-coco-instance` |
| COCO test-dev | **66.0 mask AP**（ViT-L, 304M params）— **業界天花板** |
| Python 整合 | mmdetection 自組（mmcv 版本依賴複雜）|
| License | MIT |
| 整合難度 | 4 |
| 建議度 | **★★★☆☆**：天花板模型，HF 有 checkpoint 可直接 inference；如果追求極致精度可加入 ablation |

### 2.19 ViT-Adapter

| 欄位 | 內容 |
|---|---|
| 論文 | Chen et al., "Vision Transformer Adapter for Dense Predictions", ICLR 2023, arXiv 2205.08534 |
| COCO test-dev | ViT-Adapter-L + HTC++: 60.1 box AP / 52.1 mask AP |
| 模型大小 | 304M params |
| 整合難度 | 4 |
| 建議度 | **★★★☆☆**：通用 plain ViT adapter，但 mask AP 不如 Mask DINO |

### 2.20 SAM 2 (automatic mask generation)

| 欄位 | 內容 |
|---|---|
| 論文 | Ravi et al., "SAM 2: Segment Anything in Images and Videos", Meta, 2024 |
| GitHub | https://github.com/facebookresearch/sam2 |
| HF Hub | `facebook/sam2-hiera-large` |
| COCO mAP | **不報 COCO 80 類 AP**（zero-shot, 不訓於 COCO 80 類；automatic mode 給「全部 mask」不含類別標籤）|
| 推論速度 | tiny 47 FPS / large 30 FPS (A100)；CPU sam2-b ~28s/image |
| 模型大小 | tiny 38.9M / large 224.4M params |
| Python 整合 | pip 可裝；HF transformers 支援；Ultralytics 也整合 `model=sam2_b.pt` |
| License | Apache 2.0 |
| Dense scene | Automatic mode 給全部 mask（不分動物 / 非動物），需要二次篩選 |
| 整合難度 | 2-3（automatic mode 容易但**沒有類別標籤**，需配合 detector 給 prompt 才能對應到「動物」類別）|
| 建議度 | **★★★☆☆**：作為 zero-shot fallback / boundary 提升輔助（給 YOLOv8x box → SAM 2 mask refine）|

### 2.21 RF-DETR Seg

| 欄位 | 內容 |
|---|---|
| 來源 | Roboflow, 2025；https://blog.roboflow.com/rf-detr-segmentation-preview/ |
| GitHub | https://github.com/roboflow/rf-detr |
| COCO val mask AP | **44.3**（基於 DINOv2 ViT backbone + MaskDINO head）|
| 推論速度 | **170 FPS T4 GPU**（5.6 ms latency）— DETR-based 第一個超 30 FPS |
| 模型大小 | 較小（具體未公開）|
| Python 整合 | `pip install rfdetr` |
| License | Apache 2.0（OSS）|
| 整合難度 | 2 |
| 建議度 | **★★★★☆**：唯一 real-time DETR seg，比 YOLO11x-seg +0.5 mask AP 且快 3x；但 2025 才出，社群驗證樣本不多 |

---

## 3. COCO Instance Seg SOTA Leaderboard 摘要（mask AP, test-dev）

| Rank | Model | mask AP | 訓練資料 | 模型大小 | 年份 | License |
|---|---|---|---|---|---|---|
| 1 | Co-DETR (ViT-L) | **66.0** | COCO + extra | 304M | 2024 | MIT |
| 2 | InternImage-H | ~56-58 (mask) / 65.4 (box) | COCO + 大規模預訓 | 1B | 2023 | MIT |
| 3 | EVA-02 + Cascade Mask R-CNN | 55.8 | IN21K+CC12M+COCO+多源 | 304M | 2023 | MIT |
| 4 | Mask DINO Swin-L | 54.7 | COCO | 220M | 2023 | Apache 2.0 |
| 5 | ViT-Adapter-L + HTC++ | 52.1 | COCO | 304M | 2023 | Apache 2.0 |
| 6 | Mask2Former Swin-L | 50.1 | COCO | 216M | 2022 | Apache 2.0 程式 / CC-BY-NC 權重 |
| 7 | OneFormer Swin-L | 49.0 | COCO | 250M | 2023 | MIT 程式 / CC-BY-NC 權重 |
| 8 | YOLO26x-seg | 47.0 | COCO | 62.8M | 2025 | AGPL-3.0 |
| 9 | RF-DETR Seg | 44.3 | COCO | 中型 | 2025 | Apache 2.0 |
| 10 | YOLO11x-seg | 43.8 | COCO | 62.1M | 2024 | AGPL-3.0 |
| 11 | YOLOv8x-seg | **43.4** | COCO | 71.8M | 2023 | AGPL-3.0 |
| 12 | SOLOv2 X101 | 42.4 | COCO | ~80M | 2020 | CC-BY-NC |
| 13 | HTC R101 | 38.4 | COCO | 70M | 2019 | Apache 2.0 |
| 14 | Mask R-CNN X101-FPN | 39.7 | COCO | ~110M | 2017 | Apache 2.0 |
| 15 | Mask R-CNN R50-FPN | 37.5 | COCO | 44M | 2017 | Apache 2.0 |

---

## 4. 多方案比較表（focused on this Wiwynn project）

評分標準：
- **COCO 動物 mAP**：基於整體 mask AP 推估動物類別表現（大部分模型 per-category 報告少）
- **推論速度**：100 張圖片 batch inference 預估時間（離線分析任務 = 不必 real-time）
- **整合難度**：1=pip 直裝、5=需要重寫 framework
- **Dense scene 表現**：在 ≥5 隻動物同框時的 instance 分離能力
- **推薦度**：考慮（精度提升 / 整合成本 / License）綜合評分

| 方案 | COCO mask AP | 推論速度 (100 img) | 模型大小 | 整合難度 | License | Dense scene | 推薦度 |
|---|---|---|---|---|---|---|---|
| **YOLOv8x-seg**（baseline）| 43.4 | ~30s | 71.8M | 1 | AGPL/Ent | 中 | ★★★ baseline |
| YOLO11x-seg | 43.8 (+0.4) | ~26s | 62.1M | 1 | AGPL/Ent | 中 | ★★★★ 純換版本 |
| YOLO26x-seg | 47.0 (+3.6) | ~30s | 62.8M | 1 | AGPL/Ent | 中 | ★★★★ 同家最新 |
| **Mask2Former Swin-L** | 50.1 (+6.7) | ~2-3 min | 216M | 2 | Apache/CC-BY-NC | **強** | **★★★★★** 最佳 challenger |
| OneFormer Swin-L | 49.0 (+5.6) | ~3 min | 250M | 2 | MIT/CC-BY-NC | 強 | ★★★★ |
| Mask DINO Swin-L | 54.7 (+11.3) | ~3-5 min | 220M | 3-4 | Apache 2.0 | 強 | ★★★★ high-precision target |
| Co-DETR ViT-L | 66.0 (+22.6) | ~5 min | 304M | 4 | MIT | 強 | ★★★ 天花板，但整合難 |
| EVA-02 | 55.8 (+12.4) | ~5 min | 304M | 4 | MIT | 強 | ★★★ |
| RF-DETR Seg | 44.3 (+0.9) | **超快** | 中 | 2 | Apache 2.0 | 中 | ★★★★ 唯一 DETR 即時 |
| Mask R-CNN R101 | 38.8 (-4.6) | ~1 min | 63M | 2 | Apache 2.0 | 中 | ★★★ 經典 baseline |
| Mask R-CNN + PointRend | ~40 (+ boundary +5-7) | ~1.5 min | ~50M | 3 | Apache 2.0 | 中（**邊界強**）| ★★★★ 邊界品質提升 |
| Cascade Mask R-CNN | ~40 (-3.4) | ~1.5 min | 77M | 3 | Apache 2.0 | 中 | ★★ |
| HTC | 38.4 (-5) | ~2 min | 70M | 4 | Apache 2.0 | 中 | ★★ |
| MS R-CNN | ~39 (-4.4) | ~1 min | 63M | 4 | Apache 2.0 | 中 | ★ |
| SOLOv2 | 42.4 (-1) | ~1 min | 80M | 3 | CC-BY-NC | 中 | ★★ License 問題 |
| CondInst | 39 (-4.4) | ~1 min | 60M | 3 | non-commercial | 中 | ★ License 問題 |
| **SAM 2 large (auto)** | **無類別**（需配對 detector）| ~10s/img CPU / fast GPU | 224M | 3 | Apache 2.0 | 強（zero-shot 細）| ★★★★ 作 boundary refine 輔助 |
| SegFormer | **不適用**（semantic only）| - | - | - | - | - | × |
| ViT-Adapter-L + HTC++ | 52.1 (+8.7) | ~5 min | 304M | 4 | Apache 2.0 | 強 | ★★★ |

---

## 5. Top 3 推薦方案

### 推薦 #1：Mask2Former Swin-L（最佳 challenger）

**為什麼**：
- COCO val mask AP **50.1（+6.7 over YOLOv8x-seg）**，是「整合難度低 × 精度提升大」的最佳折衷
- HF transformers 5 行 Python 即可載入預訓 COCO 80 類權重，與既有 pipeline 整合無痛
- 在 dense multi-animal 場景表現顯著好過 prototype-mask-based YOLO（masked attention 機制解耦每個 query）
- 對 mask 邊界品質好（測量學任務 critical），雖然不如 PointRend 細，但比 YOLOv8x 明顯細
- **License 注意**：程式碼 Apache 2.0；模型權重 CC-BY-NC 4.0（非商業；學術評估 + 本面試題 OK，產品上線要重訓或洽 Meta）

**預期精度提升**：
- 大型動物（giraffe/elephant/zebra/horse）：YOLOv8x-seg 已飽和，預期 Mask2Former +1-3 AP
- 中型（cat/dog/cow/sheep）：預期 +5-8 AP
- 小型 / 密集（bird, dense sheep/cow groups）：預期 +8-12 AP

**整合作法**：
```python
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
proc = AutoImageProcessor.from_pretrained("facebook/mask2former-swin-large-coco-instance")
model = Mask2FormerForUniversalSegmentation.from_pretrained("facebook/mask2former-swin-large-coco-instance")
# 80 類含 10 類動物，class id 對 COCO 標準
```

### 推薦 #2：YOLO26x-seg（同家族升級）

**為什麼**：
- 與 YOLOv8x-seg 完全相容的 Ultralytics framework，**程式碼幾乎零改動**（只改 `model='yolo26x-seg.pt'`）
- COCO mask AP **47.0（+3.6 over YOLOv8x-seg）**，是 YOLO 家族最新
- 同樣 AGPL-3.0 / Enterprise license，與既有專案 license stance 一致
- 跑速度 = baseline，但精度提升 8.3%
- **不需要改動 baseline pipeline 架構**，最低風險的升級

**整合作法**：
```python
from ultralytics import YOLO
model = YOLO('yolo26x-seg.pt')  # 只改這一行
```

### 推薦 #3：Mask R-CNN R101-FPN + PointRend（邊界品質 baseline）

**為什麼**：
- 提供「**教科書級**」baseline，論文必引；Wiwynn 題目要解釋為什麼選某模型，Mask R-CNN 比較不可缺
- PointRend 加強邊界品質，對「眼睛之間距離量測」有間接幫助（精確 mask → 精確 keypoint 位置）
- Apache 2.0 license 完全乾淨
- Detectron2 框架成熟，pip 即裝
- mask AP 不高（~38-40）但 **邊界 AP +5-7**（測量學任務重視這個）

**用途定位**：作為**對照組**，證明「為什麼用 YOLO/transformer 而不是 Mask R-CNN」+ 順便給「高邊界精度」備案

---

## 6. 是否需要替換現有 YOLOv8x-seg？

### 6.1 替換成本 vs 收益

| 方案 | 替換成本 | 收益（mask AP）| 推論時間影響 | 整合風險 |
|---|---|---|---|---|
| 不換 YOLOv8x-seg | 0 | baseline | 不變 | 0 |
| 換 YOLO11x-seg | 5 分鐘改字串 | +0.4 | -10% | 極低 |
| 換 YOLO26x-seg | 5 分鐘改字串 | +3.6 | 相同 | 極低 |
| 加 Mask2Former Swin-L 作 ablation | 1-2 小時整合 | +6.7 | +3-5x | 低 |
| 換到 Mask DINO Swin-L | 半天到 1 天 | +11.3 | +3-5x | 中 |
| 換到 Co-DETR ViT-L | 1-2 天 | +22.6 | +5-10x | 高 |

### 6.2 建議 ablation 策略

**保留 YOLOv8x-seg 作 baseline + 跑 3 個 challenger**：

```
Ablation 計畫（給 100 張 COCO 子集）：
├── Baseline: YOLOv8x-seg                          [已有]
├── Challenger A: YOLO26x-seg                       [同家最新, +3.6 AP, 0 整合成本]
├── Challenger B: Mask2Former Swin-L (HF)           [最佳精度/整合比, +6.7 AP]
└── Challenger C: Mask R-CNN R50-FPN (torchvision)  [教科書 baseline, 必須有對照]

可選 stretch goal:
├── SAM 2 large automatic mask + 配 YOLOv8x box 做 mask refine（boundary 提升）
└── Mask DINO Swin-L（如時間允許，+11.3 AP 上限驗證）
```

### 6.3 量化指標建議

每個 challenger 在 100 張子集跑完後比較：
1. **mask AP**（per-category 動物 10 類分別報）
2. **boundary AP**（mask 邊界品質，對眼距量測 critical）
3. **detection rate**（每張圖偵測到的動物數 vs GT 動物數）
4. **dense scene 子集表現**（≥5 隻動物的圖另外切出來看）
5. **inference time / image**（CPU + GPU 都報）
6. **mask 視覺品質**（cross-modal validation 派 sub-agent 真讀圖）

### 6.4 我的最終建議

**不全面替換 YOLOv8x-seg**，理由：
- 它在 baseline 已合理（43.4 mask AP COCO 80 類）
- 已有 pipeline 投入，砍掉重來成本不小
- AGPL/Enterprise license 已確認可商用路徑

**但強烈建議補做 ablation**，理由：
- Wiwynn 題目第 5 條明確要求「為什麼選某模型 + 評估標準公式」— 沒有比較就沒有「為什麼」
- Mask2Former 提供「**換成本低 / 收益顯著**」的 challenger
- 留 Mask R-CNN 作對照，符合學術 + 工業界對 baseline 的雙重期待

---

## 7. 引用清單

1. Cheng et al., "Masked-attention Mask Transformer for Universal Image Segmentation", CVPR 2022 — https://arxiv.org/abs/2112.01527
2. He et al., "Mask R-CNN", ICCV 2017 — https://arxiv.org/abs/1703.06870
3. Li et al., "Mask DINO: Towards A Unified Transformer-based Framework for Object Detection and Segmentation", CVPR 2023 — https://arxiv.org/abs/2206.02777
4. Fang et al., "EVA-02: A Visual Representation for Neon Genesis", arXiv 2303.11331 — https://arxiv.org/abs/2303.11331
5. Wang et al., "InternImage: Exploring Large-Scale Vision Foundation Models with Deformable Convolutions", CVPR 2023 — https://arxiv.org/abs/2211.05778
6. Jain et al., "OneFormer: One Transformer to Rule Universal Image Segmentation", CVPR 2023 — https://arxiv.org/abs/2211.06220
7. Zong et al., "DETRs with Collaborative Hybrid Assignments Training" (Co-DETR), ICCV 2023 — https://github.com/Sense-X/Co-DETR
8. Chen et al., "Vision Transformer Adapter for Dense Predictions", ICLR 2023 — https://arxiv.org/abs/2205.08534
9. Kirillov et al., "PointRend: Image Segmentation as Rendering", CVPR 2020 — https://github.com/facebookresearch/detectron2/tree/main/projects/PointRend
10. Wang et al., "SOLOv2: Dynamic and Fast Instance Segmentation", NeurIPS 2020 — https://arxiv.org/abs/2003.10152
11. Tian et al., "Conditional Convolutions for Instance Segmentation" (CondInst), ECCV 2020 — https://github.com/aim-uofa/AdelaiDet
12. Huang et al., "Mask Scoring R-CNN", CVPR 2019 — https://arxiv.org/abs/1903.00241
13. Cai & Vasconcelos, "Cascade R-CNN: High Quality Object Detection and Instance Segmentation", TPAMI 2019 — http://svcl.ucsd.edu/publications/journal/2019/cascadercnn_pami.pdf
14. Chen et al., "Hybrid Task Cascade for Instance Segmentation", CVPR 2019 — https://arxiv.org/abs/1901.07518
15. Xie et al., "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers", NeurIPS 2021 — https://arxiv.org/abs/2105.15203
16. Ravi et al., "SAM 2: Segment Anything in Images and Videos", Meta AI, 2024 — https://github.com/facebookresearch/sam2
17. Tian et al., "YOLOv12: Attention-Centric Object Detection", arXiv 2502.12524 — https://docs.ultralytics.com/models/yolo12
18. Wang et al., "YOLOv9: Programmable Gradient Information", arXiv 2402.13616 — https://github.com/WongKinYiu/yolov9
19. Ultralytics YOLOv8 official docs — https://docs.ultralytics.com/models/yolov8/
20. Ultralytics YOLO11 official docs — https://docs.ultralytics.com/models/yolo11/
21. Ultralytics YOLO26 segmentation benchmark — https://docs.ultralytics.com/tasks/segment/
22. Roboflow RF-DETR Segmentation announcement — https://blog.roboflow.com/rf-detr-segmentation-preview/
23. HF Mask2Former Swin-L COCO instance card — https://huggingface.co/facebook/mask2former-swin-large-coco-instance
24. HF OneFormer COCO Swin-L card — https://huggingface.co/shi-labs/oneformer_coco_swin_large
25. Mask DINO official GitHub — https://github.com/IDEA-Research/MaskDINO
26. Ikomia "Top Instance Segmentation Models of 2024" — https://www.ikomia.ai/blog/top-instance-segmentation-models
27. Label Your Data "Image Segmentation Models: Top Picks for ML Engineers in 2026" — https://labelyourdata.com/articles/best-image-segmentation-models
28. Papers With Code COCO Instance Segmentation Leaderboard (via Hyper.ai mirror) — https://hyper.ai/en/sota/tasks/instance-segmentation/benchmark/instance-segmentation-on-coco-test-dev
29. CodeSOTA COCO Dataset Leaderboard — https://www.codesota.com/browse/computer-vision/object-detection/coco
30. Synced Review "New SOTA on Instance Segmentation: Mask Scoring R-CNN" — https://medium.com/syncedreview/new-sota-on-instance-segmentation-mask-scoring-r-cnn-tops-mask-r-cnn-on-coco-84362d252bdf

---

**本檔版本**：v1（2026-05-25 由 R-B 建立）
**最後修改**：2026-05-25
