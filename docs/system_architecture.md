# 系統架構（Quad-Depth Pipeline）

> 對應 Wiwynn 交付物清單第 5 條「系統架構圖」。本文件 5 個 mermaid 圖呈現：(1) Pipeline 全景、(2) Hybrid Keypoint Detector 物種特化 routing、(3) Quad-Depth Methodology 4 method 並聯、(4) 5-Layer Validation 體系、(5) 部署架構。

---

## 1. Pipeline 全景（Stage 1–4）

```mermaid
graph TB
    IMG[輸入：000000413395.jpg<br/>COCO val2017<br/>421 × 640, 1 person + 2 cats]

    subgraph S1["Stage 1 — R3 動物 + 人類輪廓 Segmentation"]
        YOLO[YOLOv8x-seg<br/>Ultralytics 2023, AGPL-3.0<br/>COCO 80 類]
        NMS["Class-Specific NMS Dedup<br/>IoU &gt; 0.5 → 保留高 conf"]
        OUT1[3 instances<br/>#0 person + #1 cat + #2 cat]
    end

    subgraph S2["Stage 2 — R4 動物眼睛 Segmentation"]
        HYBRID[Hybrid Keypoint Detector<br/>物種特化 routing<br/>見圖 2]
        SAM["SAM 2.1 hiera tiny<br/>facebook/sam2.1-hiera-tiny<br/>box+ROI2x+negative point<br/>area cap (person 800 / cat 400/200)"]
        S2_NOTE["產 6 個 eye mask<br/>(僅用於 Stage 2 可視化<br/>不參與 R5/R6 距離)"]
    end

    subgraph S34["Stage 3 (R5) + Stage 4 (R6) — Quad-Depth Distance"]
        QUAD["Quad-Depth Methodology<br/>4 method 並聯<br/>見圖 3"]
        CONSENSUS["Cross-method Consensus<br/>Median ± σ ± 95% LoA<br/>(n = 4 methods)"]
    end

    subgraph OUTPUT["輸出檔案"]
        OUTS1[stage1_contour_segmentation.jpg]
        OUTS2[stage2_eye_segmentation.jpg]
        OUTS3["stage3_r5_intra_eye_distance_M{1..4}prime.jpg<br/>(4 張)"]
        OUTS4["stage4_r6_inter_right_eye_distance_M{1..4}prime.jpg<br/>(4 張)"]
        SUMMARY["outputs/methods_v3/summary.json<br/>(4 method × R5(3) + R6(3) = 24 距離<br/>+ cross-method consensus<br/>+ deploy/inference 計時<br/>+ intrinsic K̂ + depth range<br/>+ discipline 標註)"]
    end

    IMG --> YOLO
    YOLO --> NMS
    NMS --> OUT1
    OUT1 --> HYBRID
    HYBRID --> SAM
    SAM --> S2_NOTE
    OUT1 --> QUAD
    HYBRID --> QUAD
    QUAD --> CONSENSUS

    OUT1 -.-> OUTS1
    SAM -.-> OUTS2
    QUAD -.-> OUTS3
    QUAD -.-> OUTS4
    CONSENSUS -.-> SUMMARY

    style S1 fill:#e6f7ff
    style S2 fill:#fff4e6
    style S34 fill:#e6ffe6
    style QUAD fill:#ffe6f7
    style S2_NOTE fill:#ffe6e6
```

---

## 2. Hybrid Keypoint Detector — 物種特化 Routing

```mermaid
graph LR
    IN[YOLOv8x-seg instance bbox<br/>+ class_id] --> ROUTE{class_id?}

    ROUTE -->|0 person| PERSON_PATH
    ROUTE -->|15 cat| CAT_PATH

    subgraph PERSON_PATH["Person → YOLOv8m-pose"]
        POSE[YOLOv8m-pose<br/>COCO 17-kp head<br/>Ultralytics 2023]
        POSE_PICK["pick kp[1]=L_Eye, kp[2]=R_Eye<br/>conf threshold 0.20<br/>bbox IoU ≥ 0.30 alignment"]
        POSE --> POSE_PICK
    end

    subgraph CAT_PATH["Cat → Haar + Anatomical (Individual Perspective v3)"]
        HAAR["OpenCV Haar frontalcatface.xml<br/>Viola-Jones CVPR 2001<br/>(Google Scholar 引用 35,000+)<br/>scaleFactor=1.05, minNeighbors=2"]
        ANATOMY["Anatomical Prior<br/>L_eye = (face_x + 0.67·fw, face_y + 0.40·fh)<br/>R_eye = (face_x + 0.33·fw, face_y + 0.40·fh)<br/>(個體自身視角)"]
        FALLBACK["Haar fail → fallback<br/>face = (0, 0, bw, bh·0.5)<br/>conf 0.85 → 0.25<br/>標 anatomical_prior_from_cat_bbox_upper_half"]
        HAAR --> ANATOMY
        HAAR -.-> FALLBACK
        FALLBACK --> ANATOMY
    end

    POSE_PICK --> OUT["(L_eye, R_eye) keypoint<br/>+ confidence + detector label"]
    ANATOMY --> OUT

    OUT --> SAM_PROMPT["SAM 2.1 prompt 來源<br/>(Stage 2 mask 可視化)"]
    OUT --> DEPTH_QUERY["4 method dense depth<br/>查詢座標<br/>(Stage 3/4 距離)"]

    style PERSON_PATH fill:#c0e0ff
    style CAT_PATH fill:#ffe0c0
    style OUT fill:#a0e0a0
```

**物種特化 routing 理由**：

1. YOLOv8m-pose 只訓練 COCO human 17-kp，對動物 keypoint 完全無效。
2. 反過來 Haar `frontalcatface` 對人臉無效。
3. 從 round 1 NG 學到：ViTPose++ AP-10K head 對 413395 黑色側面貓 cat#1 嚴重 OOD（兩眼 keypoint 重疊、R5 = 10.6 px），改用 Haar + anatomical 後 round 3 視覺一致。

---

## 3. Quad-Depth Methodology Pipeline（4 Method 並聯）

```mermaid
graph TB
    IN["Input: I (RGB)<br/>+ Hybrid Keypoints (6 個)<br/>{(u_L^k, v_L^k), (u_R^k, v_R^k) for k ∈ instances}"]

    subgraph PARALLEL["4 個 Monocular Metric Depth Network (並聯獨立)"]
        M1["M1' UniDepth-V2 ViT-L<br/>Piccinelli CVPR 2024 arXiv:2403.18913<br/>lpiccinelli/unidepth-v2-vitl14<br/>↓<br/>z_M1'(u,v) [m] + K̂_M1' (self-predicted)"]

        M2["M2' Depth-Anything V2 Metric Indoor<br/>Yang NeurIPS 2024 arXiv:2406.09414<br/>depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf<br/>↓<br/>z_M2'(u,v) [m] + K̂_M2' (default focal=max(W,H))"]

        M3["M3' Metric3D v2 ViT-Large<br/>Hu arXiv:2404.15506<br/>YvanYin/Metric3D torch.hub + JUGGHM/Metric3D 1.53 GB ckpt<br/>↓<br/>z_M3'(u,v) [m] + K̂_M3' (canonical camera transform)"]

        M4["M4' ZoeDepth NYU-KITTI<br/>Bhat arXiv:2302.12288<br/>Intel/zoedepth-nyu-kitti<br/>↓<br/>z_M4'(u,v) [m] + K̂_M4' (default focal=max(W,H))"]
    end

    BP["3D Back-Projection (per method)<br/>P_m(u, v) = z_m(u, v) · K̂_m⁻¹ · [u, v, 1]ᵀ"]

    R5["R5 Intra-Instance<br/>d_m_R5(k) = ‖P_m(L_k) - P_m(R_k)‖₂<br/>(meters)"]
    R6["R6 Inter-Instance<br/>d_m_R6(i, j) = ‖P_m(R_i) - P_m(R_j)‖₂<br/>(meters)"]

    CONS["Cross-Method Consensus (n = 4)<br/>Median ± σ ± 95% LoA"]

    DISC["紀律 (design v3 §8)<br/>任一 method depth_estimation_failed → 標 fail<br/>z(u,v) ≤ 0 or NaN → 標 depth_invalid_at_keypoint<br/>SAM mask 失敗 → 不退化為 keypoint 取代距離<br/>summary.json status field 明確標出"]

    IN --> M1
    IN --> M2
    IN --> M3
    IN --> M4
    M1 --> BP
    M2 --> BP
    M3 --> BP
    M4 --> BP
    BP --> R5
    BP --> R6
    R5 --> CONS
    R6 --> CONS

    PARALLEL -.-> DISC

    style M1 fill:#ffe0e0
    style M2 fill:#e0f0ff
    style M3 fill:#e0ffe0
    style M4 fill:#fff0e0
    style CONS fill:#a0e0a0
    style DISC fill:#ffe6e6
```

**4 method underlying algorithm 完全獨立**：

| Method | Underlying algorithm |
|---|---|
| M1' UniDepth | Self-predict camera intrinsic + pseudo-spherical decomposition + metric depth |
| M2' Depth-Anything V2 | DPT-style decoder + foundation-scale data distillation + metric variant |
| M3' Metric3D v2 | Canonical camera space transformation + scale recovery |
| M4' ZoeDepth | MiDaS relative depth + lightweight metric bin head + zero-shot transfer |

→ Cross-method validation 有意義（4 個方法獨立 estimator，median 為 robust consensus，σ 量化分歧）。

---

## 4. 5-Layer Validation 體系

```mermaid
graph TB
    DELIVERABLE[413395 Quad-Depth Deliverable]

    L1["L1 程式單元測試<br/>pytest tests/<br/>- Euclidean property (≥0/symmetric/triangle)<br/>- mask centroid in-bounds<br/>- 4 method output shape<br/>- back_project z≤0/NaN 守則"]

    L2["L2 整合測試<br/>- API curl health/infer 200 OK<br/>- python scripts/run_4depth_methods.py e2e<br/>- 10 overlay + summary.json 完整"]

    L3["L3 量化指標 (學術 standard)<br/>- AbsRel / δ&lt;1.25 / RMSE / RMSE_log<br/>- 4 method 在 NYU + KITTI paper-reported<br/>- M1' δ&lt;1.25 = 0.987 / M2' 0.979 / M3' 0.989 / M4' 0.955"]

    L4["L4 Cross-method Consistency<br/>- 4 method 對同一 query 算 median / σ / 95% LoA<br/>- 24/24 query 全 status=ok<br/>- Anatomical sanity 對照 (人 IPD 63mm / 貓 25-35mm)<br/>- M3' Metric3D v2 person IPD 62.8mm 最接近真值"]

    L5["L5 需求逐條驗收<br/>- R1 COCO ✅<br/>- R2 多動物 ✅<br/>- R3 輪廓 segmentation ✅<br/>- R4 眼睛 segmentation ✅<br/>- R5 同 instance 雙眼距離 ✅ (4 method × 3 instance)<br/>- R6 跨 instance 右眼距離 ✅ (4 method × 3 pair)<br/>- R7 模型解釋 ✅ (docs/model_choice.md)<br/>- R8 量測公式 + 驗證 ✅ (docs/metrology_formula.md)<br/>- 交付物 5 條全綠"]

    DELIVERABLE --> L1
    DELIVERABLE --> L2
    DELIVERABLE --> L3
    DELIVERABLE --> L4
    DELIVERABLE --> L5

    L1 -.-> VERDICT[Verdict ✅ PASS]
    L2 -.-> VERDICT
    L3 -.-> VERDICT
    L4 -.-> VERDICT
    L5 -.-> VERDICT

    style L1 fill:#e6f7ff
    style L2 fill:#e6f7ff
    style L3 fill:#fff4e6
    style L4 fill:#ffe6f7
    style L5 fill:#e6ffe6
    style VERDICT fill:#a0e0a0
```

---

## 5. 部署架構

```mermaid
graph LR
    subgraph DEV["本地開發"]
        SCRIPT[python scripts/run_4depth_methods.py]
        PYTEST[pytest tests/]
        APISVC[uvicorn src/api/server.py]
    end

    subgraph DOCKER["Docker"]
        CPU[api profile / CPU]
        GPU[api-gpu profile / NVIDIA Container Toolkit]
    end

    subgraph WEIGHTS["模型權重 (runtime 自動下載)"]
        YOLO_W[yolov8x-seg.pt &nbsp;~144 MB]
        POSE_W[yolov8m-pose.pt &nbsp;~53 MB]
        HAAR_W[haarcascade_frontalcatface.xml<br/>OpenCV 內建]
        SAM_W[facebook/sam2.1-hiera-tiny &nbsp;~39 MB]
        M1_W[lpiccinelli/unidepth-v2-vitl14 &nbsp;~0.4 GB]
        M2_W[Depth-Anything-V2-Metric-Indoor-Large-hf &nbsp;~1.3 GB]
        M3_W[JUGGHM/Metric3D ViT-L &nbsp;~1.53 GB]
        M4_W[Intel/zoedepth-nyu-kitti &nbsp;~1.5 GB]
    end

    SCRIPT --> YOLO_W & POSE_W & HAAR_W & SAM_W & M1_W & M2_W & M3_W & M4_W
    APISVC --> SCRIPT
    CPU --> YOLO_W & POSE_W & HAAR_W & SAM_W & M1_W & M2_W & M3_W & M4_W
    GPU --> YOLO_W & POSE_W & HAAR_W & SAM_W & M1_W & M2_W & M3_W & M4_W

    style DEV fill:#e6f7ff
    style DOCKER fill:#fff4e6
    style WEIGHTS fill:#e6ffe6
```

**首次部署成本**：4 個 depth method 模型總計 ~5 GB 下載；首次 inference 含 deploy 約 25–40 分鐘；已快取後完整 pipeline ~2 分鐘（CPU）。GPU 速度大幅提升（M3' Metric3D v2 ViT-Large 從 ~58 秒降到 < 5 秒）。

---

## 6. 文件對照表

| Mermaid 圖 | 對應 docs |
|---|---|
| 圖 1 Pipeline 全景 | `docs/evaluation_baseline.md`（4 Stage 完整實證結果）|
| 圖 2 Hybrid Keypoint | `docs/model_choice.md` §2（為什麼 hybrid + 各 detector spec）|
| 圖 3 Quad-Depth | `docs/model_choice.md` §4 + `docs/metrology_formula.md` §2–§5（4 method 完整 paper + 公式 + 實證）|
| 圖 4 5-Layer Validation | `docs/metrology_formula.md` §8 + `docs/evaluation_baseline.md` §9 |
| 圖 5 部署架構 | `README.md` §4–§5（本地運行 + Docker）|

---

**版本**：v6 quad-depth final（2026-05-25 對齊 design v3 + round 4 實證；5 個 mermaid 圖反映最終 quad-depth 方法論）
