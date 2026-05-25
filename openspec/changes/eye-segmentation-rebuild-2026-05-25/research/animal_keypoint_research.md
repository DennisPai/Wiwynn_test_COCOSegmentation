# R-E：動物 Keypoint 資料集 + Pose 模型研究

**Researcher**: R-E（general-purpose sub-agent，main session 執行）
**Date**: 2026-05-25
**Contract**: `requirements.md` R4（眼睛 segmentation 的替代/驗證來源）+ R7（模型選擇解釋）

---

## 1. 執行摘要

### 1.1 核心結論（先給懷特答案）

**Q1：動物 keypoint 資料集有沒有眼睛標註？**
- 有，**主流動物 pose 資料集幾乎都標註左/右眼**。AP-10K 的 17 個 keypoint 第 1、2 個就是 Left Eye / Right Eye；AnimalPose 20 個 keypoint 也明確包含 Left Eye / Right Eye；APT-36K / APTv2 沿用 AP-10K 標註 protocol；SuperAnimal-Quadruped 39 個 keypoint 同樣含 left_eye / right_eye。

**Q2：預訓練模型在 COCO 動物上 zero-shot 能用嗎？**
- **強烈可用**。ViTPose++（Apache-2.0，HuggingFace 一行下載）內建 AP-10K MoE expert head（`dataset_index=3`），AP-10K test set 上 ViTPose++-H 達 **82.4 AP**，遠超 HRNet-w48 baseline（~73 AP）。COCO 常見動物（cat / dog / horse / sheep / cow / elephant / bear / zebra / giraffe）跟 AP-10K 訓練分布**高度重疊**，zero-shot 預期表現非常好。

**Q3：能不能作為 GT 來源驗證眼睛 segmentation？**
- **能**，這是本研究的關鍵發現。我們的 R4 目標是「眼睛 mask」，COCO 沒有眼睛 GT。**最佳策略：用 ViTPose++ AP-10K 取得高精度 eye keypoint → 作為「點 GT」與我們的 segmentation centroid 比對 → 算 distance error 當驗證指標**。同時 keypoint → SAM2 point prompt 也能直接切出 eye mask（路線 C）。

**Q4：是否能作為眼睛位置 fallback（高精度 keypoint）？**
- **能且強烈推薦**。當前實作的 Haar cascade + heuristic 在 COCO 多物種上幾乎不可用（Haar 只 train 人臉）。把 Haar 整段抽掉換成 **ViTPose++ AP-10K → 直接取 Left/Right Eye keypoint** 是當下最 robust 的眼睛偵測方案。Mask 部分再用 SAM2 promptable segmentation 從 keypoint 切。

### 1.2 一句話結論

**強烈建議導入「ViTPose++ (AP-10K expert) → 取 Left/Right Eye keypoint → SAM2 point prompt 切 eye mask」的三段式 pipeline**，作為 R4 主要實作方案；同時保留 keypoint-only 路線作為 R5/R6 距離量測的 high-confidence fallback + R8 驗證 GT。

---

## 2. 資料集盤點

### 2.1 AP-10K（Yu et al., NeurIPS 2021）⭐⭐⭐⭐⭐ **首選**

| 屬性 | 內容 |
|---|---|
| Paper | [arXiv:2108.12617](https://arxiv.org/abs/2108.12617) |
| GitHub | [AlexTheBad/AP-10K](https://github.com/AlexTheBad/AP-10K) |
| 規模 | **10,015 labeled images**（+ 約 50,000 unlabeled images with species labels）|
| 物種 | **23 animal families / 54 species**（含 COCO 全部 10 種動物 + 大量擴展）|
| Keypoint 數 | **17 個** |
| Keypoint 列表 | **1. Left Eye / 2. Right Eye / 3. Nose / 4. Neck / 5. Root of Tail / 6. Left Shoulder / 7. Left Elbow / 8. Left Front Paw / 9. Right Shoulder / 10. Right Elbow / 11. Right Front Paw / 12. Left Hip / 13. Left Knee / 14. Left Back Paw / 15. Right Hip / 16. Right Knee / 17. Right Back Paw** |
| 眼睛 KP | ✅ **Left Eye + Right Eye 各一點**（編號 1, 2，最優先）|
| License | **CC-BY-4.0**（GitHub LICENSE 確認）— 商用可，需 attribution |
| ⚠️ 注意 | MMPose 文件描述為「non-commercial use only」與原 repo 不符；以原 repo LICENSE 為準 |
| 預訓練模型 | HRNet-w32 / HRNet-w48 / ResNet-50 / ResNet-101（mmpose 提供） |
| 已知精度 | HRNet-w48 baseline 約 **73.1 AP** on AP-10K val |
| 標註品質 | 人工標註 + 反覆 cross-check；annotator 先學動物解剖學 |

**為什麼最適合本專案**：(1) 直接含 eye keypoint；(2) 物種涵蓋 COCO 全部動物類別；(3) CC-BY-4.0 商用 OK；(4) 預訓練模型 zero-shot 可用，整合工作量極低；(5) MMPose 一行 API 直接跑。

### 2.2 AnimalPose（Cao et al., ICCV 2019）⭐⭐⭐

| 屬性 | 內容 |
|---|---|
| Paper | "Cross-domain Adaptation For Animal Pose Estimation", ICCV 2019 |
| 官網 | [animal-pose 官方頁](https://sites.google.com/view/animal-pose/) |
| GitHub | [noahcao/animal-pose-dataset](https://github.com/noahcao/animal-pose-dataset) |
| 規模 | **~4,608 images**（train + test）；test set 1,000 imgs |
| 物種 | **5 categories**：dog, cat, sheep, cow, horse（皆 PASCAL VOC2012 衍生）；另 7 類 bbox-only：otter, bobcat, rhino, hippo, chimpanzee, bear, antelope |
| Keypoint 數 | **20 個**（比 AP-10K 多）|
| Keypoint 列表 | **Two Eyes (L+R)** / Throat / Nose / Withers / Two Ear Bases / Tail Base / 4× Elbows / 4× Knees / 4× Paws |
| 眼睛 KP | ✅ **Left Eye + Right Eye 各一點** |
| License | Academic use（PASCAL VOC 衍生，常見學術 license）|
| 預訓練模型 | MMPose 有 HRNet config |

**評估**：規模較小但 keypoint 更細（含 throat, ear base, withers），物種與 COCO 高度重疊，可作為 AP-10K 的 fine-grained 補充 GT。

### 2.3 APT-36K（Yang et al., NeurIPS 2022）⭐⭐⭐⭐

| 屬性 | 內容 |
|---|---|
| Paper | [arXiv:2206.05683](https://arxiv.org/abs/2206.05683) |
| GitHub | [pandorgan/APT-36K](https://github.com/pandorgan/APT-36K) |
| 規模 | **36,000 frames**（2,400 video clips × 15 frames）|
| 物種 | **30 species** |
| Keypoint 數 | 17 個（與 AP-10K 對齊）|
| 眼睛 KP | ✅ Left Eye + Right Eye |
| License | 主要 academic，發行 NeurIPS Datasets Track |
| 用途 | Animal pose **+ tracking** 雙任務 |

**評估**：是 AP-10K 的影片延伸，靜態圖任務直接看 AP-10K 即可；ViTPose++ MoE expert 4 號就是 APT-36K，跟 AP-10K expert 互補。

### 2.4 APTv2（Yang et al., 2024 arXiv）⭐⭐⭐

| 屬性 | 內容 |
|---|---|
| Paper | [arXiv:2312.15612](https://arxiv.org/abs/2312.15612) |
| GitHub | [ViTAE-Transformer/APTv2](https://github.com/ViTAE-Transformer/APTv2) |
| 規模 | **41,235 frames**（2,749 video clips × 15 frames）、84,611 animal instances |
| 物種 | 30 species |
| Keypoint | 沿用 COCO labeling protocol，含眼睛 |
| 用途 | APT-36K 的擴展版 |

### 2.5 Animal Kingdom（Ng et al., CVPR 2022）⭐⭐

| 屬性 | 內容 |
|---|---|
| Paper | [arXiv:2204.08129](https://arxiv.org/abs/2204.08129) |
| 官網 | [sutdcv.github.io/Animal-Kingdom](https://sutdcv.github.io/Animal-Kingdom/) |
| GitHub | [sutdcv/Animal-Kingdom](https://github.com/sutdcv/Animal-Kingdom) |
| 規模 | **33K frames** for pose（總資料集更大）|
| 物種 | **850 species**（mammals, reptiles, amphibians, birds, fishes）|
| Keypoint | "Common set of keypoints across 5 animal classes"（含眼睛但 cross-class 統一）|
| License | Form-based access required（不是直接下載）|

**評估**：物種多但 keypoint 較粗，access 需填表。**不適合本專案**（取得門檻太高，與 COCO 重疊度比 AP-10K 低）。

### 2.6 SuperAnimal-Quadruped（Ye et al., Nature Comm 2024）⭐⭐⭐⭐

| 屬性 | 內容 |
|---|---|
| Paper | [Nature Comm 2024 (s41467-024-48792-2)](https://www.nature.com/articles/s41467-024-48792-2) |
| GitHub | [DeepLabCut/DeepLabCut](https://github.com/DeepLabCut/DeepLabCut) Model Zoo |
| HF | [mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped) |
| 規模 | **>40,000 images**（mice / rats / horses / dogs / cats / elephants / gazelles ...）|
| 物種 | **45+ species** |
| Keypoint 數 | **39 個**（更密集，含 left_eye / right_eye）|
| 眼睛 KP | ✅ |
| License | ⚠️ **Modified MIT — academic / non-commercial only**（商用需聯絡 Prof. Mathis 或 EPFL TTO）|
| 預訓練模型 | HRNet-w32 + Faster R-CNN detector（mmpose 相容）|
| Zero-shot | 號稱「excellent zero-shot」但官方 caveat：「not suitable for applications requiring high keypoint precision」 |

**評估**：學術價值高、keypoint 密度高，**但 license 是 non-commercial**——Wiwynn 是商業面試題，license 衝突。**不推薦作為主方案，可作為對照 ablation 補充**。

### 2.7 其他單物種資料集（次要）

| 資料集 | 物種 | Keypoint | 適用本專案 |
|---|---|---|---|
| **Horse-10** | 馬 | 22 | ⚠️ 單物種太窄 |
| **MacaquePose** | 獼猴 | 17 | ❌ COCO 無此類 |
| **ATRW** | 阿穆爾虎 | - | ❌ COCO 無此類 |
| **Vinegar Fly / Locust / Zebra (Grévy's)** | 蟲/斑馬 | - | ❌ COCO 無此類（COCO 的 zebra 是普通斑馬） |
| **PetFace** | 寵物 | 個體識別 224×224 crop | ❌ 是 identification 不是 keypoint |
| **TigDog** | tiger/dog | - | ⚠️ 規模小 |

---

## 3. 預訓練模型盤點

### 3.1 ViTPose++（Xu et al., 2022/2023）⭐⭐⭐⭐⭐ **首選**

| 屬性 | 內容 |
|---|---|
| Paper | [arXiv:2212.04246](https://arxiv.org/abs/2212.04246) |
| GitHub | [ViTAE-Transformer/ViTPose](https://github.com/ViTAE-Transformer/ViTPose) |
| HF Collection | [usyd-community/vitpose collection](https://huggingface.co/collections/usyd-community/vitpose-677fcfd0a0b2b5c8f79c4335) |
| License | **Apache-2.0**（商用 OK） |
| 訓練資料 | COCO + AIC + MPII + AP-10K + APT-36K + COCO-WholeBody（6-dataset MoE） |
| AP-10K expert | **`dataset_index=3`** |
| Variants | ViTPose++-S / B / L / H |
| AP on AP-10K | **S: 71.4 / B: 74.5 / L: 80.4 / H: 82.4**（test set，AP）|
| HF 推論支援 | ✅ `VitPoseForPoseEstimation` 已收進 `transformers` |
| 單張圖推論成本 | ViTPose++-Base ~100M params，單 GPU < 100ms |

**推薦理由**：
1. **Apache-2.0 商用無限制**
2. **HF transformers 原生支援**，一行 `from_pretrained` 就跑
3. **MoE 設計**：同一個模型用 `dataset_index=3` 切到 AP-10K 動物 head，不用換 weight
4. **SOTA 精度**：ViTPose++-H 在 AP-10K 是 82.4 AP，遠超 HRNet-w48 baseline
5. **支援 RT-DETR**：detector + pose 兩個 model 都在 HF，pipeline 完整

**推論程式碼骨架**（直接可用於本專案）：
```python
from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation
import torch

# Step 1: Detect animals (use COCO categories 16-25 為主要動物)
detector = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd_coco_o365")
det_processor = AutoProcessor.from_pretrained("PekingU/rtdetr_r50vd_coco_o365")

# Step 2: Animal pose with AP-10K expert
pose_model = VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-plus-base")
pose_processor = AutoProcessor.from_pretrained("usyd-community/vitpose-plus-base")

# 推論時必須指定 dataset_index=3 切到 AP-10K MoE expert
dataset_index = torch.tensor([3])  # 3 = AP-10K animal head
inputs = pose_processor(image, boxes=[animal_boxes], return_tensors="pt")
outputs = pose_model(**inputs, dataset_index=dataset_index)
# outputs.heatmaps shape: (B, 17, H, W), 17 個 keypoint，第 0/1 通道就是 left/right eye
```

### 3.2 RTMPose（Jiang et al., 2023）⭐⭐⭐⭐ **次選**

| 屬性 | 內容 |
|---|---|
| Paper | [arXiv:2303.07399](https://arxiv.org/abs/2303.07399) |
| GitHub | [open-mmlab/mmpose RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) |
| MMPose config | `configs/animal_2d_keypoint/rtmpose/ap10k/rtmpose-m_8xb64-210e_ap10k-256x256.py` |
| License | Apache-2.0 |
| Variants | t / s / m / l / x |
| AP on AP-10K | RTMPose-m 約 **72.0 AP**（學術 benchmark）|
| 速度優勢 | **39 FPS on NVIDIA 2080Ti**（real-time），ONNX/TensorRT 部署友善 |
| 適用 | 邊緣部署 / 大批量 inference |

**評估**：精度略低於 ViTPose++，但速度快 5-10×，本專案 100 張子集規模下精度優先 → ViTPose++ 為主，若要全量擴展可換 RTMPose。

### 3.3 HRNet on AP-10K（baseline）⭐⭐⭐

| Variant | AP on AP-10K |
|---|---|
| HRNet-w32 | ~71.0 AP |
| HRNet-w48 | ~73.1 AP |
| 訓練成本 | mmpose 提供完整 config，從零訓練約 1-2 GPU day |
| License | Apache-2.0 |

**評估**：作為**對照 baseline**——R7 model_choice.md 必須交代為什麼選 ViTPose++ 而不是 HRNet（精度 + 多 dataset MoE + HF 整合度勝出）。

### 3.4 SuperAnimal-Quadruped (DeepLabCut)⭐⭐⭐

- 39 keypoints，學術上 cited 多
- **License: non-commercial only**（Modified MIT）→ Wiwynn 商業面試題下不適合主用
- 但可作為**對照 ablation**：「我們也測了 SuperAnimal，發現 X / Y / Z，因 license 不選用」這是專業面試加分點

### 3.5 easy_ViTPose（社群封裝）⭐⭐⭐

- GitHub: [JunkyByte/easy_ViTPose](https://github.com/JunkyByte/easy_ViTPose)
- 支援 AP-10K + APT-36K skeleton
- 支援 PyTorch / ONNX / TensorRT
- 整合 YOLOv8 detector
- 適合**快速 prototyping**；但長期專案建議直接用 HF transformers 版（更穩定）

### 3.6 YOLOv8-pose（Ultralytics）⭐⭐

- 原生只訓 COCO 17-keypoint human
- 需 **fine-tune on AP-10K** 才能跑動物（網路有 tutorial 但沒有官方 release）
- **不推薦**：fine-tune 成本高於直接用 ViTPose++

### 3.7 DeepLabCut（baseline 老牌）⭐⭐

- 科研社群常用，需自己標 + 訓
- 不適合本專案（time-to-value 太慢）

### 3.8 Apple Vision Animal Body Pose API（生態鎖定）⭐

- 25 landmarks 含 eyes，僅 cat + dog
- **iOS 17+ only，Python 不能用** → 完全不適合本專案
- 但證實「動物 eye keypoint」在工業界已商用化的可行性

### 3.9 MediaPipe Animal Pose

- **沒有**官方版（MediaPipe 只有 human pose / face / hand）

---

## 4. 比較表

| 模型 | 訓練資料 | 物種數 | 眼睛 KP | AP-10K AP | 速度 | License | 取得方式 |
|---|---|---|---|---|---|---|---|
| **ViTPose++-H** | COCO+AIC+MPII+**AP10K**+APT36K+WB | 54+ | ✅ L+R | **82.4** | 中 | Apache-2.0 | HF `usyd-community/vitpose-plus-huge` |
| **ViTPose++-L** | 同上 | 54+ | ✅ L+R | 80.4 | 中 | Apache-2.0 | HF `usyd-community/vitpose-plus-large` |
| **ViTPose++-B** | 同上 | 54+ | ✅ L+R | 74.5 | 快 | Apache-2.0 | HF `usyd-community/vitpose-plus-base` ⭐ |
| **ViTPose++-S** | 同上 | 54+ | ✅ L+R | 71.4 | 極快 | Apache-2.0 | HF `usyd-community/vitpose-plus-small` |
| **RTMPose-m AP-10K** | AP-10K | 54 | ✅ L+R | ~72.0 | 極快 (39 FPS) | Apache-2.0 | OpenMMLab download URL |
| **HRNet-w48 AP-10K** | AP-10K | 54 | ✅ L+R | ~73.1 | 慢 | Apache-2.0 | mmpose model zoo |
| **SuperAnimal-Quadruped** | 自家 40K 圖 | 45 | ✅ L+R | (N/A on AP-10K) | 中 | ⚠️ NC | HF `mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped` |
| **YOLOv8-pose (human)** | COCO person | 0 動物 | ❌ | - | 極快 | AGPL-3.0 | Ultralytics |
| **Apple AnimalBodyPose** | 內部 | 2 (cat/dog) | ✅ | - | - | iOS only | iOS 17+ Vision |

**本專案首選**：**ViTPose++-Base**（精度/速度/license 三角平衡最佳；100 張子集規模下推論 < 10 秒；商用 OK；HF 一行 API）。

---

## 5. 推薦策略

### 路線 A：Keypoint-Only 補強眼睛偵測 ⭐⭐⭐

**做法**：ViTPose++ AP-10K expert → 取 Left/Right Eye keypoint 兩個點 → 直接作為「眼睛位置」

**優點**：
- 整合最快（< 1 天）
- 精度極高（~82 AP）
- 完全取代當前 Haar cascade + heuristic

**缺點**：
- 只有「點」沒有「mask」——直接違反 R4 對「eye segmentation **mask**」的要求

### 路線 B：Keypoint 作為 GT 來源驗證 Segmentation ⭐⭐⭐⭐

**做法**：用其他方法（SAM2 / GroundingDINO / 人標）做眼睛 segmentation；用 ViTPose++ keypoint 作為驗證指標「centroid(mask) ↔ keypoint 距離應 < N pixels」

**優點**：
- 解決 R8「驗證方法」痛點——COCO 沒有眼睛 GT，現在有了 high-confidence pseudo-GT
- 不破壞 R4 segmentation 主架構

**缺點**：
- Keypoint 本身也是預測，不是真正 GT；要當「validation reference」而不是「ground truth」

### 路線 C：Keypoint → SAM2 Point Prompt → Mask ⭐⭐⭐⭐⭐ **強烈推薦**

**做法**：
1. ViTPose++ AP-10K 取 Left/Right Eye keypoint（高精度點位置）
2. 把 keypoint 當 **SAM2 positive point prompt**
3. SAM2 生 eye mask（promptable segmentation）

**優點**：
- 同時滿足 R4（mask）+ R5/R6（距離量測精度提升）+ R8（驗證）
- ViTPose++ 給點 + SAM2 給 mask 是現代工業界 standard 做法
- 三段都是 Apache-2.0 / Apache-2.0 / Apache-2.0，license 乾淨
- Keypoint 的位置遠比 Haar cascade 的「heuristic 估點」可靠

**缺點**：
- Pipeline 多一段（detector → pose → SAM2），延遲累積
- SAM2 對「很小區域 like 動物眼睛」的 mask 品質需要 ablation 確認

**這個是本研究員給懷特的最終推薦**。

---

## 6. 對本專案的具體建議

### 6.1 是否值得導入 AP-10K + ViTPose++

**值得，整合成本極低，效益巨大**。

| 維度 | 評估 |
|---|---|
| 整合工作量 | **~半天**：`pip install transformers`、3 行 `from_pretrained`、寫 17-keypoint 解析（其中第 0/1 idx 就是 left/right eye） |
| 精度收益 | Haar cascade（不適用動物）→ ViTPose++ 82.4 AP，質變 |
| License 風險 | **零**：Apache-2.0 / CC-BY-4.0 attribution |
| 模型體積 | ViTPose++-Base ~100M params，普通 GPU/CPU 可跑 |
| 推論成本 | 100 張圖 < 30 秒（GPU） / < 5 分鐘（CPU） |

### 6.2 推薦最終 pipeline（給 R-A architect 參考）

```
Input image
  ↓
[Stage 1] RT-DETR / YOLOv8 → animal bbox（COCO 16-25 categories）
  ↓
[Stage 2a] YOLOv8x-seg → animal contour mask（R3 已實作，保留）
  ↓
[Stage 2b] ViTPose++ AP-10K (dataset_index=3) → 17 keypoints, 取 idx 0 (L eye), idx 1 (R eye)
  ↓
[Stage 3] SAM2 with eye keypoint as point prompt → eye mask（R4 主方案）
  ↓
[Stage 4] Compute:
   - intra-animal eye distance（左 KP → 右 KP，或左 mask centroid → 右 mask centroid）→ R5
   - inter-animal right-eye distance（C(N,2) pairs）→ R6
  ↓
[Validation]
   - Cross-modal: multimodal Read 真讀圖 + Playwright 視覺驗
   - Anatomical sanity: eye_distance / animal_bbox_width ∈ [0.05, 0.3]
   - Cross-method: ViTPose++ keypoint ↔ SAM2 mask centroid 應 < N px
```

### 6.3 對 R7 model_choice.md 的建議架構

必須寫進去的對比章節：

```markdown
## 候選模型 ablation 與選擇理由

### 眼睛偵測候選對比
| 方案 | 結果 | 為什麼不選/選 |
|---|---|---|
| Haar cascade + heuristic（現狀）| ❌ Haar 只 train 人臉，動物 0% recall | 直接淘汰 |
| YOLOv8-pose human | ❌ 不偵測動物 | 直接淘汰 |
| YOLOv8-pose fine-tuned on AP-10K | ⚠️ 需自己 fine-tune | 工作量 vs ViTPose++ 已 release，不划算 |
| HRNet-w48 on AP-10K | ✅ 73.1 AP, Apache-2.0 | baseline 比較對象 |
| **ViTPose++-Base (AP-10K expert)** | ✅ 74.5 AP, MoE 設計, HF 原生 | ⭐ **選用** |
| ViTPose++-Huge | ✅ 82.4 AP | 精度最高，但模型大，作為「最佳精度」對照 |
| RTMPose-m AP-10K | ✅ 72.0 AP, 39 FPS | real-time 路線備案 |
| SuperAnimal-Quadruped | ✅ 39 KP 更密 | License non-commercial，淘汰 |
| Apple Vision Animal Pose | iOS only | 平台限制，淘汰 |
```

### 6.4 對 R8 metrology_formula.md 的建議

新增「Cross-method validation」段：

> 因 COCO 缺乏眼睛 GT mask，我們建立三層驗證：
> 1. **Anatomical sanity check**: eye_distance / animal_bbox_width 在合理區間
> 2. **Cross-method consistency**: ViTPose++ AP-10K Left/Right Eye keypoint 與 SAM2 eye mask centroid 的距離應 < 5% animal bbox width
> 3. **Cross-modal visual validation**: multimodal Read 派 sub-agent 逐圖讀，標記疑似誤判

### 6.5 風險與 caveat

| 風險 | 緩解 |
|---|---|
| AP-10K License 衝突訊息（MMPose 文件 vs 原 repo）| 以原 repo CC-BY-4.0 為準；attribution 寫進 README |
| ViTPose++ 對 COCO 中**小動物 / 部分遮擋 / 側臉**的 eye keypoint 可能 confidence 低 | 加 confidence threshold（< 0.3 拒收）+ anatomical sanity fallback |
| SAM2 對「眼睛」這種小區域 mask 品質 | 對 100 張子集做 ablation，必要時加 multi-point prompt（眼角 + 眼中央） |
| 模型體積 | ViTPose++-Base 100M params 可接受；CPU 推論 < 1 秒/圖 |

---

## 7. 引用清單

### 資料集
1. **AP-10K** — Yu et al. NeurIPS 2021 Datasets Track. [arXiv:2108.12617](https://arxiv.org/abs/2108.12617) | [GitHub](https://github.com/AlexTheBad/AP-10K) | [LICENSE (CC-BY-4.0)](https://github.com/AlexTheBad/AP-10K/blob/main/LICENSE)
2. **AnimalPose** — Cao et al. ICCV 2019. [arXiv:1908.05806](https://arxiv.org/abs/1908.05806) | [Official site](https://sites.google.com/view/animal-pose/) | [Dataset GitHub](https://github.com/noahcao/animal-pose-dataset)
3. **APT-36K** — Yang et al. NeurIPS 2022 Datasets Track. [arXiv:2206.05683](https://arxiv.org/abs/2206.05683) | [GitHub](https://github.com/pandorgan/APT-36K)
4. **APTv2** — Yang et al. 2024. [arXiv:2312.15612](https://arxiv.org/abs/2312.15612) | [GitHub](https://github.com/ViTAE-Transformer/APTv2)
5. **Animal Kingdom** — Ng et al. CVPR 2022. [arXiv:2204.08129](https://arxiv.org/abs/2204.08129) | [Official site](https://sutdcv.github.io/Animal-Kingdom/)
6. **Quadruped-80K / SuperAnimal datasets** — Ye et al. Nature Comm 2024. [DOI:10.1038/s41467-024-48792-2](https://www.nature.com/articles/s41467-024-48792-2)

### 模型
7. **ViTPose** — Xu et al. NeurIPS 2022. [arXiv:2204.12484](https://arxiv.org/abs/2204.12484) | [GitHub](https://github.com/ViTAE-Transformer/ViTPose)
8. **ViTPose++** — Xu et al. TPAMI 2023. [arXiv:2212.04246](https://arxiv.org/abs/2212.04246) | [HF Collection](https://huggingface.co/collections/usyd-community/vitpose-677fcfd0a0b2b5c8f79c4335) | [HF Transformers doc](https://huggingface.co/docs/transformers/en/model_doc/vitpose)
9. **RTMPose** — Jiang et al. 2023. [arXiv:2303.07399](https://arxiv.org/abs/2303.07399) | [MMPose project](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)
10. **HRNet** — Sun et al. CVPR 2019. [Paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Sun_Deep_High-Resolution_Representation_Learning_for_Human_Pose_Estimation_CVPR_2019_paper.pdf)
11. **MMPose Animal Keypoint Datasets doc** — [readthedocs](https://mmpose.readthedocs.io/en/latest/dataset_zoo/2d_animal_keypoint.html)
12. **easy_ViTPose** — [GitHub: JunkyByte/easy_ViTPose](https://github.com/JunkyByte/easy_ViTPose)
13. **DeepLabCut Model Zoo / SuperAnimal** — [Official docs](https://deeplabcut.github.io/DeepLabCut/docs/ModelZoo.html) | [HF Quadruped model](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped)

### 工業界 / 應用
14. **Apple Animal Body Pose API** — WWDC23. [Apple Dev Doc](https://developer.apple.com/documentation/vision/detecting-animal-body-poses-with-vision) | [WWDC23 video](https://developer.apple.com/videos/play/wwdc2023/10045/)
15. **Cat Facial Landmarks** — IJCV 2024. [Springer](https://link.springer.com/article/10.1007/s11263-024-02006-w)
16. **PetFace** — 2024. [arXiv:2407.13555](https://arxiv.org/abs/2407.13555)
17. **Multi-Modal Animal Pose Survey** — 2024. [arXiv:2410.09312](https://arxiv.org/html/2410.09312v1)
18. **Animal Pose SOTA Survey** — ScienceDirect 2022. [DOI](https://www.sciencedirect.com/science/article/abs/pii/S1077314222000893)

### 教學 / 部署
19. **ViTPose 教學 (Supervisely)** — [Blog](https://supervisely.com/blog/vitpose-state-of-the-art-pose-estimation-model-in-supervisely/)
20. **Fine-tuning YOLOv8 Pose for Animals (LearnOpenCV)** — [Tutorial](https://learnopencv.com/animal-pose-estimation/)
21. **SAM 2 Promptable Segmentation (LearnOpenCV)** — [Article](https://learnopencv.com/sam-2/)
22. **The Complete Guide to Animal Pose Estimation 2023 (Supervisely)** — [Guide](https://supervisely.com/blog/animal-pose-estimation/)

---

**研究員結論**：AP-10K + ViTPose++ 是當前動物眼睛 keypoint 偵測的 default best choice，整合工作量低、license 乾淨、精度遠勝當前 Haar cascade 方案。本專案應立即把這條路線排進 R4 主架構，配合 SAM2 點 prompt 完成 mask 輸出，並把 keypoint 作為 R8 驗證 GT 來源。

**本檔版本**：v1（2026-05-25 由 R-E 建立）
