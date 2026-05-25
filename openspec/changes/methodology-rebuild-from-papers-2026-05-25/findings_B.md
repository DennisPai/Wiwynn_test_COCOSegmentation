# Findings B — 現代 DL 與替代方案：圖片中物體距離量測方法論

> **作者組別**：B 組（Modern DL / Alternative Methods）
> **任務情境**：COCO val2017 `413395.jpg`（1 人 + 2 cats，居家單張未校準 RGB），無 GT、無 camera intrinsics。
> **目標**：R5（同一 instance 雙眼像素距離）、R6（跨 instance 右眼像素距離）。
> **撰寫日**：2026-05-25

---

## 方法總覽（16 個方法）

研究軸線覆蓋：
- **Monocular Depth Estimation（MDE）**：M1 MiDaS / M2 DPT / M3 Depth-Anything V2 / M4 ZoeDepth / M5 Marigold / M6 Metric3D v2 / M7 UniDepth
- **Pose 2D Keypoint**：M8 OpenPose / M9 HRNet / M10 ViTPose & ViTPose++
- **Animal Pose**：M12 DeepLabCut / M10 ViTPose++（AP-10K head）
- **Single-Image 3D Reconstruction**：M13 PIFu / ECON + SMPL
- **Face / Bio-anchor**：M11 MediaPipe FaceMesh / M14 InsightFace 106-pt
- **Crowd / Social Distancing**：M15 Perceiving Humans + Monitoring Social Distancing
- **Neural Implicit / Multi-View**：M16 NeRF / 3D Gaussian Splatting（誠實標 ❌）

---

### M1: MiDaS（Robust Monocular Depth Estimation）

**來源 paper / project**
- 論文：*Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer*, René Ranftl, Katrin Lasinger, David Hafner, Konrad Schindler, Vladlen Koltun, **TPAMI 2022**（初版 arXiv 2019/07）。arXiv:1907.01341 — https://arxiv.org/abs/1907.01341
- Project：isl-org/MiDaS — https://github.com/isl-org/MiDaS（>4.7k stars, 引用 >2500）

**量測公式（完整數學表達）**
MiDaS 預測 **affine-invariant inverse depth** `d* = 1/z`。對單張影像 I，模型輸出 disparity map `D(u,v)`。實際 inverse depth 與 `D` 之間僅相差 unknown affine 變換 `(s,t)`：
`d(u,v) = s * D(u,v) + t,  z(u,v) = 1/d(u,v)`

兩 keypoint p₁=(u₁,v₁), p₂=(u₂,v₂) 的 3D 距離（需 intrinsics K）：
`P_i = z(p_i) * K^{-1} [u_i, v_i, 1]^T,  dist_3D = ||P_1 - P_2||_2`

不知 (s,t) 時，**只能算 ratio**（兩 dist 相除消掉 affine 模糊）。

**評估標準公式**
- **AbsRel**：`(1/N) * Σ |z_pred - z_gt| / z_gt`
- **δ < 1.25**：`max(z_pred/z_gt, z_gt/z_pred) < 1.25` 的 pixel 比例
- **RMSE / RMSE_log**

**驗證證據**
- Trained on 12 datasets（ReDWeb, MegaDepth, WSVD, KITTI, NYU Depth V2 etc.）
- Zero-shot KITTI: AbsRel 0.236（MiDaS v3.1 large）
- Zero-shot NYU: δ<1.25 = 0.885
- 引用 >2500，後續 DPT / ZoeDepth / Depth-Anything 全部建在 MiDaS pipeline 上

**適用我們任務（413395）的判斷 — 適用度 3/5**
- 單張未校準 RGB ✅ / 無 GT ✅ / 多 instance ✅（depth map 是 dense）/ 動物+人 ✅（class-agnostic）
- ❌ **affine ambiguity**：無 GT 或 reference object 校準無法得到 metric scale
- ❌ 對 R5（**雙眼像素距離**）價值低 — 雙眼距離本身是 2D 像素量，不需 depth
- ⚠️ 對 R6（跨 instance 右眼像素距離）若改成「3D 距離」可用（但題目仍是 pixel）；如要 3D，可搭配 IPD-anchor（見 M11）反推 metric scale
- **adapt**：搭 M11 MediaPipe FaceMesh 抓人的 IPD（標準 63 mm）→ 算 s,t → 把 depth map 轉 metric → 算 3D 距離

**Pros / Cons**
- Pros：穩定 zero-shot、模型小（v2.1 small ~110MB）、開源
- Cons：affine-invariant 限制大；單算 pixel 距離（R5/R6 字面要求）用不到 depth

---

### M2: DPT（Dense Prediction Transformer）

**來源 paper / project**
- 論文：*Vision Transformers for Dense Prediction*, René Ranftl, Alexey Bochkovskiy, Vladlen Koltun, **ICCV 2021**。arXiv:2103.13413 — https://arxiv.org/abs/2103.13413
- Project：isl-org/DPT — https://github.com/isl-org/DPT

**量測公式**
與 M1 同（DPT 是 MiDaS 的 backbone 升級版，ViT replace ResNet）。輸出 affine-invariant disparity。

**評估標準公式**
與 M1 同。額外比較 fully-convolutional baseline 在 **NYU v2 提升 28% relative RMSE**。

**驗證證據**
- NYU Depth v2: AbsRel 0.110（DPT-Large）vs 之前 SOTA 0.124
- KITTI: SILog 11.04（state-of-the-art 當時）
- ADE20K 語意分割：mIoU 49.02%

**適用我們任務（413395）的判斷 — 適用度 3/5**
- 跟 M1 同等限制（affine-invariant，多 instance 不分類）
- 對 R5 字面（pixel 距離）不需要，對 R6 若 lift 到 3D 才用得到
- **比 M1 強的是 fine detail**（眼睛附近邊界），但對「眼睛 keypoint」沒幫助（需 pose model）

**Pros / Cons**
- Pros：ViT global receptive field，邊界銳利
- Cons：仍 affine-invariant；模型較大（DPT-Large ~344MB）

---

### M3: Depth-Anything V2

**來源 paper / project**
- 論文：*Depth Anything V2*, Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, Hengshuang Zhao, **NeurIPS 2024**。arXiv:2406.09414 — https://arxiv.org/abs/2406.09414
- Project：DepthAnything/Depth-Anything-V2 — https://github.com/DepthAnything/Depth-Anything-V2（>14k stars at 2024）
- V1：arXiv:2401.10891 — https://arxiv.org/abs/2401.10891

**量測公式**
- 預設模型：**affine-invariant disparity**（同 M1）
- Metric variant（NYU / KITTI 微調過的 checkpoint）：直接輸出 **metric depth `z` 公尺**
- 像素距離 → 3D 距離（metric variant + intrinsics）：
  `P_i = z(u_i,v_i) * K^{-1}[u_i,v_i,1]^T,  d = ||P_1 - P_2||`

**評估標準公式**
與 M1 同（AbsRel / δ<1.25 / RMSE）。

**驗證證據**
- 訓練：62M+ unlabeled real images + 595K synthetic images
- 模型 scale：25M（small）→ 1.3B params（giant）
- **超越 Marigold 10x 速度，準確度更好**（paper claim）
- Zero-shot NYU: AbsRel 0.045（giant model），δ<1.25 = 0.979
- Zero-shot KITTI: AbsRel 0.074

**適用我們任務（413395）的判斷 — 適用度 4/5**
- ✅ Zero-shot 強、室內居家照分布在訓練資料內
- ✅ 有 metric variant（NYU 微調），居家室內 depth 直接給公尺
- ✅ Dense depth → 任何 instance 任何 keypoint 都查得到 z
- ⚠️ R5（雙眼 pixel 距離）字面用不到，但「估『眼睛在 3D 中真實間距』約 60-63mm」可拿 depth × IPD 公式驗證
- ⚠️ R6（跨 instance 眼睛距離）若 lift 到 3D，可直接算公尺
- **首選 MDE 模型** — 比 M1/M2 新，比 M5 快 10x，比 M6/M7 易部署

**Pros / Cons**
- Pros：SOTA zero-shot、有 metric checkpoint、社群活躍、HF demo 易跑
- Cons：metric variant 仍依賴 intrinsic 假設（焦距）；室內室外 metric 表現有差

---

### M4: ZoeDepth

**來源 paper / project**
- 論文：*ZoeDepth: Zero-shot Transfer by Combining Relative and Metric Depth*, Shariq Farooq Bhat, Reiner Birkl, Diana Wofk, Peter Wonka, Matthias Müller, **arXiv 2023/02**。arXiv:2302.12288 — https://arxiv.org/abs/2302.12288
- Project：isl-org/ZoeDepth — https://github.com/isl-org/ZoeDepth（>2k stars）

**量測公式**
- 兩階段：(1) MiDaS-style relative depth → (2) lightweight metric bins module 直接輸出 metric depth `z (m)`
- ZoeD-M12-NK head：同時支援室內 NYU + 室外 KITTI

兩 keypoint 3D 距離與 M3 公式相同。

**評估標準公式**
與 M1 同。額外報 **室內 / 室外混合 zero-shot generalization**。

**驗證證據**
- NYU Depth v2 fine-tune: AbsRel 0.075（21% improvement over MiDaS）
- KITTI: AbsRel 0.057
- 8 個 unseen dataset zero-shot：全部超越單一 task 模型

**適用我們任務（413395）的判斷 — 適用度 4/5**
- ✅ **室內居家照（NYU 分布）強項**
- ✅ Metric depth 直接公尺
- ✅ ZoeD-NK head 不知道室內/室外都自動處理
- ⚠️ R5 字面用不到（pixel 距離），但用 depth 反推 metric scale 後可驗證
- ⚠️ R6 lift 3D 後可直接算距離公尺
- 比 M3 略弱（V2 較新），但 ZoeDepth 推理快、易部署

**Pros / Cons**
- Pros：metric 直接出公尺、有室內 head fine-tuned for NYU
- Cons：被 Depth-Anything V2 取代；對 unseen camera intrinsic 仍有 bias

---

### M5: Marigold（Diffusion-Based MDE）

**來源 paper / project**
- 論文：*Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation*, Bingxin Ke, Anton Obukhov, Shengyu Huang, Nando Metzger, Rodrigo Caye Daudt, Konrad Schindler, **CVPR 2024（Oral, Best Paper Award Candidate）**。arXiv:2312.02145 — https://arxiv.org/abs/2312.02145
- Project：prs-eth/Marigold — https://github.com/prs-eth/Marigold（>2.5k stars）

**量測公式**
- 基於 Stable Diffusion 微調的 affine-invariant disparity（同 MiDaS 形式）
- 多次 inference 取 ensemble → 算 mean + variance map（不確定性估計加值）

**評估標準公式**
- 與 M1 同 metric 體系
- 額外：**ensemble variance** 作為 reliability 指標

**驗證證據**
- NYU Depth v2 zero-shot: AbsRel 0.055（最佳 affine-invariant 之一）
- KITTI: AbsRel 0.099
- ETH3D / ScanNet / DIODE 全方位 SOTA
- 只用合成資料 fine-tune（Hypersim + Virtual KITTI），泛化超強

**適用我們任務（413395）的判斷 — 適用度 3/5**
- ✅ 室內居家照（合成資料分布包含 indoor）強
- ⚠️ **慢**（per-image diffusion 多次 forward），單張要 ~10 秒
- ❌ 仍 affine-invariant（無 metric scale）
- ⚠️ R5 / R6 字面是 pixel，affine-invariant 仍可拿 ratio 算 R6（兩個眼睛 depth ratio）
- 適合 **驗證集 benchmark**，不適合即時 / batch

**Pros / Cons**
- Pros：細節極佳、有不確定性 map（uncertainty）
- Cons：速度慢、需要 GPU、affine-invariant；被 Depth-Anything V2 在準確度+速度雙超車

---

### M6: Metric3D v2

**來源 paper / project**
- 論文 v1：*Metric3D: Towards Zero-shot Metric 3D Prediction from A Single Image*, Wei Yin, Chi Zhang, Hao Chen, Zhipeng Cai, Gang Yu, Kaixuan Wang, Xiaozhi Chen, Chunhua Shen, **ICCV 2023**。arXiv:2307.10984 — https://arxiv.org/abs/2307.10984
- 論文 v2：*Metric3D v2: A Versatile Monocular Geometric Foundation Model for Zero-shot Metric Depth and Surface Normal Estimation*, Mu Hu, Wei Yin, Chi Zhang, Zhipeng Cai, Xiaoxiao Long, Hao Chen, Kaixuan Wang, Gang Yu, Chunhua Shen, Shaojie Shen, **2024/04**。arXiv:2404.15506 — https://arxiv.org/abs/2404.15506
- Project：YvanYin/Metric3D — https://github.com/YvanYin/Metric3D（>1.7k stars）

**量測公式**
核心創新：**canonical camera space transformation**。給定 input image + camera intrinsic `(f_x, f_y)`，先 rescale 影像到「canonical focal length f_can」，預測 depth z_can，再 rescale 回原 camera：
`z_real(u,v) = z_can(u',v') * (f_real / f_can)`
→ 即使 unseen camera 也能輸出 **metric depth（公尺）**。

**評估標準公式**
- AbsRel / δ<1.25 / RMSE
- v2 額外 surface normal `mean angular error`

**驗證證據**
- Trained on 16M images, 1000+ camera models
- Won **2nd Monocular Depth Estimation Challenge**
- 7 個 zero-shot benchmark 第一
- KITTI: AbsRel 0.058（Metric3D v2 giant）
- NYU: AbsRel 0.045
- 真實 in-the-wild：reported 95%+ images depth error < 5%

**適用我們任務（413395）的判斷 — 適用度 4/5**
- ✅ Metric depth zero-shot（公尺直出）
- ✅ Robust 到 unknown intrinsic（**但仍需粗估 intrinsic**；可用 EXIF / 預設 50mm 假設）
- ✅ Dense depth → 任何 keypoint 可查
- ⚠️ R5 字面用不到 depth；但作為 metric scale anchor 很強
- ✅ R6 lift 到 3D 直接算公尺距離
- **無 intrinsic 時的最佳選擇**（比 ZoeDepth / Depth-Anything 對 unknown camera robust）

**Pros / Cons**
- Pros：unknown intrinsic friendly、metric 直出、surface normal 加值
- Cons：模型大（giant ~1.3B params）、需要 GPU；intrinsic 完全未知時仍要假設

---

### M7: UniDepth

**來源 paper / project**
- 論文：*UniDepth: Universal Monocular Metric Depth Estimation*, Luigi Piccinelli, Yung-Hsu Yang, Christos Sakaridis, Mattia Segu, Siyuan Li, Luc Van Gool, Fisher Yu, **CVPR 2024**。arXiv:2403.18913 — https://arxiv.org/abs/2403.18913
- V2：arXiv:2502.20110 — https://arxiv.org/abs/2502.20110
- Project：lpiccinelli-eth/UniDepth — https://github.com/lpiccinelli-eth/UniDepth（>1.3k stars）

**量測公式**
最大特色：**self-promptable camera module** — 模型 **同時預測 dense camera representation 與 metric depth**，無需 intrinsic 輸入。Pseudo-spherical 輸出表示，把 camera ray direction 與 depth 分離學習：
`P(u,v) = z(u,v) * r(u,v)`
其中 `r(u,v)` 是 unit ray direction（由模型 self-predict 的 camera module 給出）。

**評估標準公式**
- AbsRel / δ<1.25 / RMSE / RMSE_log
- 額外：**focal length F1**（model 預測 intrinsic 的精度）

**驗證證據**
- Zero-shot NYU: δ<1.25 = 0.987
- Zero-shot KITTI: δ<1.25 = 0.972
- 10 個 unseen dataset 全部 SOTA

**適用我們任務（413395）的判斷 — 適用度 5/5**
- ✅ **完全不需要 intrinsic**（self-predict）— 完美對應「無 camera intrinsic」任務條件
- ✅ Metric depth + 3D point cloud zero-shot
- ✅ 居家室內分布內
- ⚠️ R5 字面（pixel 距離）用不到
- ✅ R6 lift 3D 直接算公尺距離（**且不需任何 reference object**）
- **B 組首選**：唯一在「完全未知 intrinsic + 居家室內 + zero-shot metric」場景同時打勾的方法

**Pros / Cons**
- Pros：完全無需 intrinsic、metric 直出、有 3D point cloud
- Cons：模型較新（2024 CVPR），社群部署資源比 Depth-Anything 少

---

### M8: OpenPose（PAF-based 2D Pose）

**來源 paper / project**
- 論文：*Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields*, Zhe Cao, Tomas Simon, Shih-En Wei, Yaser Sheikh, **CVPR 2017**。arXiv:1611.08050 — https://arxiv.org/abs/1611.08050
- 擴展版（含 face/hand/foot）：arXiv:1812.08008 — https://arxiv.org/abs/1812.08008
- Project：CMU-Perceptual-Computing-Lab/openpose — https://github.com/CMU-Perceptual-Computing-Lab/openpose（>31k stars）

**量測公式**
偵測 K 個 body keypoints 加上 5 個 face keypoints（COCO 17 keypoints + 70 face mesh）。每 keypoint 為 (uᵢ, vᵢ) 像素座標。

雙眼像素距離：
`d_eyes = sqrt((u_L_eye - u_R_eye)^2 + (v_L_eye - v_R_eye)^2)`

跨 instance 右眼距離：
`d_R6 = sqrt((u_R_eye_i - u_R_eye_j)^2 + (v_R_eye_i - v_R_eye_j)^2)`

**評估標準公式**
- **OKS（Object Keypoint Similarity）**：
  `OKS = Σ_i [exp(-d_i^2 / (2 s^2 k_i^2)) * δ(v_i > 0)] / Σ_i δ(v_i > 0)`
  - dᵢ：predicted vs GT keypoint 像素距離
  - s：bbox area scale
  - kᵢ：keypoint-specific constant（COCO 預設）
- **mAP（OKS-based）**：COCO Keypoint AP @ OKS=0.50, 0.75, 0.50:0.95
- **PCK**：predicted keypoint 落在 GT ±α·head_size 內的比例

**驗證證據**
- COCO Keypoint 2016 challenge: AP 0.610（當時 SOTA）
- COCO Keypoint 2017 test-dev: AP 0.642（OpenPose full model）
- MPII Multi-Person: mAP 0.756
- 引用 >12000，是後續所有 multi-person pose 工作的 baseline

**適用我們任務（413395）的判斷 — 適用度 4/5（R5/R6 人類部分）**
- ✅ 直接給出 left_eye / right_eye 像素座標（COCO format keypoint 0=nose, 1=left_eye, 2=right_eye）
- ✅ Multi-person 支持（雖然 413395 只 1 人）
- ❌ **不偵測動物 keypoint**（只 human）— R5/R6 對 cat 失效
- ✅ R5 對人類：直接給雙眼像素距離
- ✅ R6（人 vs 人）OK；R6（人 vs cat）失效（cat 沒 keypoint）
- ⚠️ 必須搭 animal pose model（M10/M12）處理 cat

**Pros / Cons**
- Pros：穩定、即時、被廣泛驗證、有 face 70 點細部
- Cons：CMU 自家 caffe-based 部署痛苦；只給 human keypoint；準確度被 HRNet / ViTPose 超越

---

### M9: HRNet（High-Resolution Pose）

**來源 paper / project**
- 論文：*Deep High-Resolution Representation Learning for Human Pose Estimation*, Ke Sun, Bin Xiao, Dong Liu, Jingdong Wang, **CVPR 2019**。 — https://openaccess.thecvf.com/content_CVPR_2019/papers/Sun_Deep_High-Resolution_Representation_Learning_for_Human_Pose_Estimation_CVPR_2019_paper.pdf
- 擴展版：*Deep High-Resolution Representation Learning for Visual Recognition*, arXiv:1908.07919 — https://arxiv.org/abs/1908.07919
- Project：leoxiaobin/deep-high-resolution-net.pytorch — https://github.com/leoxiaobin/deep-high-resolution-net.pytorch（>4.4k stars）

**量測公式**
與 M8 同 — top-down 偵測 person bbox 後，每 bbox 出 17 個 COCO keypoint 的 heatmap，argmax 取 (u,v)。

雙眼距離 / 跨 instance 距離公式同 M8。

**評估標準公式**
與 M8 同（OKS / AP@OKS）。

**驗證證據**
- **COCO val: AP 76.5（HRNet-W48）**
- COCO test-dev: AP 75.5
- MPII val: PCKh@0.5 = 92.3
- 引用 >5000，是 mmpose 預設 backbone

**適用我們任務（413395）的判斷 — 適用度 4/5（R5/R6 人類部分）**
- ✅ 高解析度 heatmap → eye keypoint 像素精度高
- ✅ MS COCO 上 nose / left_eye / right_eye 都直接出來
- ❌ 同 M8，不偵測動物
- ✅ R5 對人類精度比 OpenPose 高（5-10% AP）
- ✅ R6 對人 vs 人準確；人 vs cat 失效
- ⚠️ 需 person detector（top-down pipeline）

**Pros / Cons**
- Pros：高解析度 keypoint heatmap、精度高、mmpose 整合好
- Cons：top-down 速度 < bottom-up；只 human

---

### M10: ViTPose / ViTPose++（Universal Body Pose）

**來源 paper / project**
- 論文 v1：*ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation*, Yufei Xu, Jing Zhang, Qiming Zhang, Dacheng Tao, **NeurIPS 2022**。arXiv:2204.12484 — https://arxiv.org/abs/2204.12484
- 論文 v2：*ViTPose++: Vision Transformer for Generic Body Pose Estimation*, Yufei Xu, Jing Zhang, Qiming Zhang, Dacheng Tao, **TPAMI 2023**。arXiv:2212.04246 — https://arxiv.org/abs/2212.04246
- AP-10K paper：*AP-10K: A Benchmark for Animal Pose Estimation in the Wild*, Hang Yu, Yufei Xu, Jing Zhang, Wei Zhao, Ziyu Guan, Dacheng Tao, **NeurIPS 2021 Datasets & Benchmarks**。arXiv:2108.12617 — https://arxiv.org/abs/2108.12617
- Project：ViTAE-Transformer/ViTPose — https://github.com/ViTAE-Transformer/ViTPose（>1.5k stars）

**量測公式**
與 M8/M9 同（keypoint regression / heatmap argmax），但 ViTPose++ 用 **MoE（Mixture of Experts）head** 同時支援：
- Human：COCO 17 keypoints / MPII / OCHuman / AI Challenger
- Animal：**AP-10K 17 keypoints**（含貓眼睛！）/ APT-36K
- Whole-body：COCO-Wholebody 133 keypoints（含 5 face + 68 face landmarks）

雙眼距離公式同 M8。對 cat：AP-10K 定義 keypoint #0=L_Eye, #1=R_Eye → **可直接抓貓的雙眼**。

**評估標準公式**
與 M8 同（OKS / mAP），但對 AP-10K 用獨立 sigma 常數 kᵢ。

**驗證證據**
- COCO test-dev: **AP 81.1**（ViTPose-G 1B params）— 當時 SOTA
- AP-10K val: AP 78.4（ViTPose++ 動物）
- APT-36K val: AP 81.5
- 引用 >700

**適用我們任務（413395）的判斷 — 適用度 5/5**
- ✅ **同時偵測人 + 貓的眼睛 keypoint**（用 MoE 切換 head）
- ✅ AP-10K 已含貓（cat family）訓練
- ✅ R5（同一 instance 雙眼）：人類 head 給 left/right eye；動物 head 給 L_Eye/R_Eye → 同公式
- ✅ R6（跨 instance 右眼）：人 right_eye + 貓 R_Eye 都拿得到 → **完美匹配任務需求**
- ⚠️ Animal head 不含「double pupil」級細節，眼睛 keypoint 是「眼睛中心」非「瞳孔中心」（合理近似）
- **B 組對 R5/R6 字面需求的 #1 推薦**

**Pros / Cons**
- Pros：唯一同時 cover 人+貓 keypoint 的 SOTA 模型；MoE head 設計優雅
- Cons：模型大（Large/Huge ~640MB-1.3GB）；mmpose 部署需配合

---

### M11: MediaPipe FaceMesh（468 3D Face Landmarks）

**來源 paper / project**
- 論文：*Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs*, Yury Kartynnik, Artsiom Ablavatski, Ivan Grishchenko, Matthias Grundmann（Google Research）, **CVF CV4ARVR Workshop 2019**。arXiv:1907.06724 — https://arxiv.org/abs/1907.06724
- Project：google-ai-edge/mediapipe — https://github.com/google-ai-edge/mediapipe（>26k stars）

**量測公式**
偵測 468 個 3D face landmarks（x, y normalized to image, z relative to head center）。眼睛中心：
- Left eye iris center idx = 468（iris model 啟用後）/ left eye outer corner 33 / inner corner 133
- Right eye iris center idx = 473 / right eye outer corner 263 / inner corner 362
- 純眼球中心估計：左眼 (33+133)/2、右眼 (263+362)/2

雙眼像素距離：
`d_eye = ||landmark_R_eye_center - landmark_L_eye_center||_2`

**IPD-anchor 反推 metric scale**（M11 的核心優勢）：
- 已知人類成人平均 IPD ≈ **63 mm（成人男）/ 61 mm（成人女）**, σ≈4mm
- Pixel IPD 偵測值 = `d_eye_pixel`
- 假設 frontal face + 已知 effective focal length f（pixel 單位）：
  `z_face = (f * IPD_real) / d_eye_pixel`
- 若 f 未知，用 EXIF 或 default sensor 假設（手機 ≈ 26mm equiv → f_pixel ≈ image_width × 0.86）

**評估標準公式**
- **NME（Normalized Mean Error）**：`NME = (1/N) * Σ_i ||p_i_pred - p_i_gt|| / d_norm`
  - d_norm = inter-ocular distance
- **AUC@α**（cumulative error curve area below threshold α）

**驗證證據**
- Mobile GPU realtime（30+ FPS Android Pixel）
- IoU on facial mesh region: 0.945
- 引用 >600，工業界廣泛部署（Snapchat 等 filters）

**適用我們任務（413395）的判斷 — 適用度 5/5（R5 人類）**
- ✅ R5（人類雙眼像素距離）：468 landmark 中眼睛精度極高，且有 iris model（5 額外點）
- ✅ R6 部分：人類右眼像素位置精確
- ❌ 不支援 cat（face model 只訓人臉）
- ✅ Bonus：**IPD-anchor 反推 metric scale**，可解決 MDE 的 affine ambiguity
- **R5 人類部分的 #1 推薦**；與 M10 ViTPose++（處理 cat）互補組合

**Pros / Cons**
- Pros：sub-pixel iris 精度、即時、開源 SDK、可加 iris model
- Cons：只 human face；近距離臉部裁剪外的偵測會 drop；無 cat

---

### M12: DeepLabCut（Animal Pose）

**來源 paper / project**
- 論文：*DeepLabCut: markerless pose estimation of user-defined body parts with deep learning*, Alexander Mathis, Pranav Mamidanna, Kevin M. Cury, Taiga Abe, Venkatesh N. Murthy, Mackenzie Weygandt Mathis, Matthias Bethge, **Nature Neuroscience 2018**, 21:1281-1289。DOI: 10.1038/s41593-018-0209-y — https://www.nature.com/articles/s41593-018-0209-y
- Project：DeepLabCut/DeepLabCut — https://github.com/DeepLabCut/DeepLabCut（>4.5k stars）

**量測公式**
ResNet-based heatmap → custom-defined keypoints per species。使用者標 ~200 frames 即可訓出特定動物 keypoint detector。

雙眼像素距離公式同 M8（前提是使用者標了 L_eye / R_eye）。

**評估標準公式**
- **RMSE（pixel）**：predicted vs labeled keypoint
- **PCK@α·bbox_diag**：類似 OKS 但用 bbox 對角線 normalize
- **% trials with RMSE < threshold**

**驗證證據**
- Trail tracking mouse / horse / fly：human-level accuracy with 200 frames
- 引用 >4500（行為神經科學的標配工具）
- Nature Protocols 2019 follow-up: 3D markerless pose

**適用我們任務（413395）的判斷 — 適用度 2/5**
- ❌ **需要使用者自己標訓練資料**（200 frames）— 對 zero-shot 單張任務不適用
- ⚠️ 有 pretrained model for common animals（mouse, fly），但 **cat 不在預設**
- ✅ 若可 fine-tune（標 200 隻 cat 雙眼）則精度極高
- 對 413395 **不切實際**（單張無 GT 任務）；除非整合到既有 cat pose pretrained model

**Pros / Cons**
- Pros：客製化最強、神經科學標配
- Cons：需訓練、非 zero-shot；建議改用 M10 ViTPose++ AP-10K

---

### M13: PIFu / ECON（Single-Image 3D Human Reconstruction）

**來源 paper / project**
- PIFu：*PIFu: Pixel-Aligned Implicit Function for High-Resolution Clothed Human Digitization*, Shunsuke Saito, Zeng Huang, Ryota Natsume, Shigeo Morishima, Angjoo Kanazawa, Hao Li, **ICCV 2019**。arXiv:1905.05172 — https://arxiv.org/abs/1905.05172 — https://github.com/shunsukesaito/PIFu
- ECON：*ECON: Explicit Clothed humans Optimized via Normal integration*, Yuliang Xiu, Jinlong Yang, Xu Cao, Dimitris Tzionas, Michael J. Black, **CVPR 2023 Highlight**。arXiv:2212.07422 — https://arxiv.org/abs/2212.07422 — https://github.com/YuliangXiu/ECON
- SMPL：*SMPL: A Skinned Multi-Person Linear Model*, Matthew Loper, Naureen Mahmood, Javier Romero, Gerard Pons-Moll, Michael J. Black, **SIGGRAPH Asia 2015**。DOI: 10.1145/2816795.2818013 — https://smpl.is.tue.mpg.de/

**量測公式**
1. 從單張 image 估 3D mesh `M = {V, F}`（V 為 vertex 3D 座標 in 自定義 normalized space）
2. SMPL fit 後可得 metric scale（基於 SMPL canonical 身高假設或 user input height）
3. 雙眼 3D 距離：找 mesh 上眼睛對應 vertex `v_L, v_R` → `d = ||v_L - v_R||`

**評估標準公式**
- **Chamfer Distance**：reconstructed mesh vs GT scan
- **P2S（Point-to-Surface）**
- **Normal Consistency**（surface normal cosine similarity）

**驗證證據**
- PIFu RenderPeople benchmark: Chamfer 1.46cm（PIFu）/ 1.34cm（PIFuHD）
- ECON THUman2.0: Chamfer 1.401, P2S 1.422, NC 0.768（SOTA among single-image）
- 引用 PIFu >1500, ECON >250

**適用我們任務（413395）的判斷 — 適用度 2/5**
- ⚠️ ECON 需要前置 SMPL fit，僅支援 human（不含 cat）
- ✅ 重建後可 query 任何 3D keypoint（含眼睛）
- ❌ 殺雞用牛刀 — 為了雙眼距離不需要全身 mesh
- ❌ Cat 沒有對應 pretrained 3D recon 模型
- ⚠️ 對 R5 人類部分有效；R6 跨 instance（含 cat）失效

**Pros / Cons**
- Pros：完整 3D mesh、可量任何兩點距離
- Cons：計算昂貴、僅 human、不適合 R5/R6 字面 pixel 量測

---

### M14: InsightFace（106-pt Face Landmark）

**來源 paper / project**
- 論文（106-pt challenge）：*Grand Challenge of 106-Point Facial Landmark Localization*, Yinglu Liu, Hailin Shi, Yue Si, Hao Shen, Xiaobo Wang, Tao Mei, **ICME 2019 Workshop**。arXiv:1905.03469 — https://arxiv.org/abs/1905.03469
- ArcFace（face recognition）：*ArcFace: Additive Angular Margin Loss for Deep Face Recognition*, Jiankang Deng, Jia Guo, Niannan Xue, Stefanos Zafeiriou, **CVPR 2019**。arXiv:1801.07698
- Project：deepinsight/insightface — https://github.com/deepinsight/insightface（>22k stars）

**量測公式**
2D 模型輸出 **106 face landmarks**（其中左眼周圍 8 點、右眼周圍 8 點）。眼睛中心估計：
`p_L_eye = (1/8) * Σ_{i ∈ L_eye_idx} landmark_i`
`p_R_eye = (1/8) * Σ_{i ∈ R_eye_idx} landmark_i`

雙眼距離公式同 M11。

**評估標準公式**
- **NME**（IPD-normalized）
- **FR（Failure Rate @ NME > threshold）**
- **AUC**

**驗證證據**
- JDlandmark dataset（106-pt）: NME ~3-5%
- 工業界：阿里、騰訊、京東使用
- ArcFace 在 IJB-C 1:1: TAR@FAR=1e-4 = 96.0%

**適用我們任務（413395）的判斷 — 適用度 4/5（R5 人類）**
- ✅ R5 人類雙眼距離精準
- ✅ R6 人類右眼像素位置精準
- ❌ Cat 不支援
- 比 M11 MediaPipe FaceMesh **少 z 軸**（2D only），但 2D 像素更精確（106 比 468 對眼睛 region 更密集）
- **與 M11 互補；如果只要 2D pixel R5/R6，M14 是更精準選擇**

**Pros / Cons**
- Pros：2D 眼睛 keypoint 極精準、工業驗證、開源 SDK
- Cons：只人臉、無深度（2D only）

---

### M15: Perceiving Humans 3D + Social Distancing

**來源 paper / project**
- 論文 A：*Perceiving Humans: from Monocular 3D Localization to Social Distancing*, Lorenzo Bertoni, Sven Kreiss, Alexandre Alahi, **IEEE T-ITS 2021**。arXiv:2009.00984 — https://arxiv.org/abs/2009.00984
- 論文 B：*Monitoring social distancing with single image depth estimation*, Alessio Mertan, Filippo Aleotti, Pierluigi Zama Ramirez, Matteo Poggi, Fabio Tosi, Stefano Mattoccia, **arXiv 2022/04**。arXiv:2204.01693 — https://arxiv.org/pdf/2204.01693
- 論文 C：*A Vision-based Social Distancing and Critical Density Detection System for COVID-19*, Dongfang Yang, Ekim Yurtsever, Vishnu Renganathan, Keith A. Redmill, Ümit Özgüner, **arXiv 2020/07**。arXiv:2007.03578 — https://arxiv.org/pdf/2007.03578

**量測公式**
論文 A pipeline：
1. 2D pose detector（OpenPifPaf）→ keypoints
2. MonoLoco model 預測每 person 3D location `(X, Y, Z)` with confidence interval
3. Pairwise 3D distance：`d_ij = ||P_i - P_j||`

論文 B：
1. MiDaS-style depth
2. 用 image 中已知尺度物體 / human height prior 校正 affine ambiguity
3. 算 pedestrian 之間 metric distance

**評估標準公式**
- **ALE（Average Localization Error）公尺**：3D 距離 GT vs pred
- **Distance recall @ threshold（e.g., 1m, 2m）**

**驗證證據**
- KITTI 3D pedestrian: ALE 0.85m at 25m distance
- nuScenes / KITTI / JTA dataset 驗證

**適用我們任務（413395）的判斷 — 適用度 3/5**
- ✅ 設計就是「無 stereo、無 LiDAR、單張估 3D 位置 + pairwise 距離」
- ✅ 處理 multi-instance 距離（R6 的概念延伸）
- ❌ Pedestrian-focused，cat 不支援
- ⚠️ R5（同一 instance 雙眼）不適用（這方法是粒度 person，不是 keypoint pair）
- ✅ R6 改成「人 vs 貓的 3D 距離」可借鑑方法論（depth + IPD anchor）
- **是 R6 跨 instance 距離的 conceptual baseline**

**Pros / Cons**
- Pros：明確 3D distance with uncertainty、為 social distancing 設計
- Cons：person-only；對 keypoint-level 距離（R5）粒度太粗

---

### M16: NeRF / 3D Gaussian Splatting（多視角神經 implicit）

**來源 paper / project**
- NeRF：*NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*, Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng, **ECCV 2020 (Best Paper Honorable Mention)**。arXiv:2003.08934 — https://arxiv.org/abs/2003.08934 — https://github.com/bmild/nerf
- 3DGS：*3D Gaussian Splatting for Real-Time Radiance Field Rendering*, Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis, **SIGGRAPH 2023**。arXiv:2308.04079 — https://arxiv.org/abs/2308.04079 — https://github.com/graphdeco-inria/gaussian-splatting

**量測公式**
- 輸入：**多視角（N≥20）images + COLMAP poses**
- 輸出：implicit 3D scene representation（NeRF: MLP / 3DGS: anisotropic 3D Gaussians）
- 任兩 3D point 距離可直接量

**評估標準公式**
- **PSNR**（reconstruction quality）
- **SSIM** / **LPIPS**

**驗證證據**
- NeRF: PSNR 30+ on synthetic scenes
- 3DGS: PSNR 28+ at 100+ FPS

**適用我們任務（413395）的判斷 — 適用度 1/5 ❌**
- ❌ **要求多視角影像**，413395 是單張 RGB → 完全不適用
- 寫出來是為了「研究廣度誠實標 ❌」
- 例外：single-view NeRF 變體（如 PixelNeRF）存在但室內人+貓場景效果差，仍不適用

**Pros / Cons**
- Pros：精確 3D scene 量測（多視角時）
- Cons：單張不可用；不在任務範圍

---

## 總結 Summary Table

| 編號 | 方法 | 來源 / 年份 | R5 適用度 | R6 適用度 | 是否推薦進 final 3 |
|---|---|---|---|---|---|
| M1 | MiDaS | TPAMI 2022 (Ranftl) | 1/5（無 keypoint） | 3/5（lift 3D） | ❌（被 M3 取代） |
| M2 | DPT | ICCV 2021 | 1/5 | 3/5 | ❌（被 M3 取代） |
| M3 | **Depth-Anything V2** | NeurIPS 2024 (Yang et al.) | 2/5 | 4/5 | ⭐ **YES**（最強 MDE） |
| M4 | ZoeDepth | arXiv 2023 (Bhat et al.) | 2/5 | 4/5 | ❌（被 M3/M7 取代） |
| M5 | Marigold | CVPR 2024 Oral (Ke et al.) | 1/5 | 3/5 | ❌（速度差） |
| M6 | Metric3D v2 | arXiv 2024 (Hu et al.) | 2/5 | 4/5 | ⚠️（次選 MDE） |
| M7 | **UniDepth** | CVPR 2024 (Piccinelli et al.) | 2/5 | 5/5 | ⭐ **YES**（無需 intrinsic 唯一解） |
| M8 | OpenPose | CVPR 2017 (Cao et al.) | 4/5 人 / 0 cat | 3/5 | ❌（被 M10 取代） |
| M9 | HRNet | CVPR 2019 (Sun et al.) | 4/5 人 / 0 cat | 3/5 | ❌（被 M10 取代） |
| M10 | **ViTPose++** | TPAMI 2023 (Xu et al.) | 5/5（人+貓都有） | 5/5（跨 instance OK） | ⭐ **YES**（R5/R6 字面最佳） |
| M11 | MediaPipe FaceMesh | Google arXiv 2019 | 5/5 人 / 0 cat | 4/5 人 | ⚠️（搭 M10 用） |
| M12 | DeepLabCut | Nature Neuro 2018 (Mathis) | 1/5（需訓練） | 1/5 | ❌（非 zero-shot） |
| M13 | PIFu / ECON | ICCV 2019 / CVPR 2023 | 2/5（殺雞用牛刀） | 2/5 | ❌（不必要） |
| M14 | InsightFace 106-pt | arXiv 2019 + InsightFace project | 5/5 人 / 0 cat | 4/5 人 | ⚠️（M11 替代） |
| M15 | Perceiving Humans / SocialDistance | arXiv 2020/2022 | 1/5（粒度粗） | 3/5 概念性 | ❌（粒度不符） |
| M16 | NeRF / 3D Gaussian Splatting | ECCV 2020 / SIGGRAPH 2023 | ❌ 0/5 | ❌ 0/5 | ❌（需多視角） |

---

## Final 3 推薦（B 組）

### Final-1: M10 ViTPose++（AP-10K + COCO）— R5/R6 字面任務的核心
- **理由**：唯一一個同時偵測「人雙眼 keypoint」與「貓雙眼 keypoint」的 SOTA pose model。R5（同 instance 雙眼像素距離）與 R6（跨 instance 右眼像素距離）字面要求 = 兩個 keypoint 像素座標差。ViTPose++ 直接給座標，OKS evaluation 是 industry-standard。對 413395（1 人 + 2 cats）的 multi-instance + 跨物種 keypoint 抽取是 perfect fit。

### Final-2: M7 UniDepth — R6 lift 到 3D 公尺距離的最佳路徑
- **理由**：題目明示「無 camera intrinsic」，UniDepth 是 CVPR 2024 中**唯一同時 self-predict camera + metric depth** 的模型。R6 若需要從「像素距離」延伸到「真實世界 3D 公尺距離」（典型量測學常見需求），UniDepth 是唯一不需要 reference object / EXIF / manual intrinsic 的路徑。配合 M10 抓的 keypoint 直接 lookup depth + 3D back-projection。

### Final-3: M11 MediaPipe FaceMesh + IPD-anchor — R5 人類部分的最高精度路徑
- **理由**：對 413395 中的「人」眼睛位置，468 個 3D face landmarks 的 sub-pixel 精度遠超 COCO 17-keypoint。Bonus：可用 IPD ≈ 63mm 人類學常數作為 metric scale anchor，**反推驗證 M7 UniDepth 的 metric depth**（cross-validation）。對 cat 失效（用 M10 補）。

### 組合 pipeline（建議）
```
413395.jpg
  ↓
M10 ViTPose++（human+animal head）→ 取出 left_eye, right_eye for [person_0, cat_1, cat_2]
  ↓ R5：直接算同 instance 雙眼像素距離 ✅
  ↓ R6：直接算 cross-instance right_eye 像素距離 ✅
  ↓
M11 MediaPipe FaceMesh（僅對 person_0 bbox）→ 高精度人眼 + IPD≈63mm anchor
  ↓
M7 UniDepth（dense metric depth + self-predicted intrinsic）
  ↓ R6-3D extension：lift keypoints to 3D，輸出公尺距離
  ↓ 用 IPD-anchor cross-validate UniDepth metric scale
```

這個組合涵蓋 R5/R6 字面像素需求（M10），同時為未來 3D extension 留 hook（M7+M11），且有 cross-validation 防呆。

---

## Sources

- [MiDaS arXiv:1907.01341](https://arxiv.org/abs/1907.01341) / [GitHub isl-org/MiDaS](https://github.com/isl-org/MiDaS)
- [DPT arXiv:2103.13413](https://arxiv.org/abs/2103.13413) / [GitHub isl-org/DPT](https://github.com/isl-org/DPT)
- [Depth Anything V2 arXiv:2406.09414](https://arxiv.org/abs/2406.09414) / [GitHub DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)
- [ZoeDepth arXiv:2302.12288](https://arxiv.org/abs/2302.12288) / [GitHub isl-org/ZoeDepth](https://github.com/isl-org/ZoeDepth)
- [Marigold arXiv:2312.02145](https://arxiv.org/abs/2312.02145) / [GitHub prs-eth/Marigold](https://github.com/prs-eth/Marigold)
- [Metric3D arXiv:2307.10984](https://arxiv.org/abs/2307.10984) / [Metric3D v2 arXiv:2404.15506](https://arxiv.org/abs/2404.15506) / [GitHub YvanYin/Metric3D](https://github.com/YvanYin/Metric3D)
- [UniDepth arXiv:2403.18913](https://arxiv.org/abs/2403.18913) / [GitHub lpiccinelli-eth/UniDepth](https://github.com/lpiccinelli-eth/UniDepth)
- [OpenPose arXiv:1812.08008](https://arxiv.org/abs/1812.08008) / [GitHub CMU-Perceptual-Computing-Lab/openpose](https://github.com/CMU-Perceptual-Computing-Lab/openpose)
- [HRNet CVPR 2019 paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Sun_Deep_High-Resolution_Representation_Learning_for_Human_Pose_Estimation_CVPR_2019_paper.pdf) / [arXiv:1908.07919](https://arxiv.org/abs/1908.07919) / [GitHub leoxiaobin/deep-high-resolution-net.pytorch](https://github.com/leoxiaobin/deep-high-resolution-net.pytorch)
- [ViTPose arXiv:2204.12484](https://arxiv.org/abs/2204.12484) / [ViTPose++ arXiv:2212.04246](https://arxiv.org/abs/2212.04246) / [AP-10K arXiv:2108.12617](https://arxiv.org/abs/2108.12617) / [GitHub ViTAE-Transformer/ViTPose](https://github.com/ViTAE-Transformer/ViTPose)
- [MediaPipe FaceMesh arXiv:1907.06724](https://arxiv.org/abs/1907.06724) / [GitHub google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe)
- [DeepLabCut Nature Neuroscience 2018](https://www.nature.com/articles/s41593-018-0209-y) / [GitHub DeepLabCut/DeepLabCut](https://github.com/DeepLabCut/DeepLabCut)
- [PIFu arXiv:1905.05172](https://arxiv.org/abs/1905.05172) / [ECON arXiv:2212.07422](https://arxiv.org/abs/2212.07422) / [SMPL paper page](https://smpl.is.tue.mpg.de/)
- [InsightFace 106-pt arXiv:1905.03469](https://arxiv.org/abs/1905.03469) / [ArcFace arXiv:1801.07698](https://arxiv.org/abs/1801.07698) / [GitHub deepinsight/insightface](https://github.com/deepinsight/insightface)
- [Perceiving Humans arXiv:2009.00984](https://arxiv.org/abs/2009.00984) / [Monitoring Social Distancing arXiv:2204.01693](https://arxiv.org/pdf/2204.01693) / [Vision-based Social Distancing arXiv:2007.03578](https://arxiv.org/pdf/2007.03578)
- [NeRF arXiv:2003.08934](https://arxiv.org/abs/2003.08934) / [3DGS arXiv:2308.04079](https://arxiv.org/abs/2308.04079)
