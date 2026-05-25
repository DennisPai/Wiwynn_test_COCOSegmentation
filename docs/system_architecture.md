# 系統架構

> 對應 Wiwynn 交付物清單第 5 條「系統架構圖」。

---

## 1. Pipeline 全景

```mermaid
graph TB
    IMG[原圖 413395.jpg<br/>1 person + 2 cats]

    subgraph R3["R3 動物 + 人類 segmentation"]
        YOLO[YOLOv8x-seg<br/>COCO 80 類]
        NMS[Class-Specific NMS<br/>IoU > 0.5]
    end

    subgraph R4["R4 物種特化 eye routing"]
        ROUTE{class_id?}
        HUMAN[person → YOLOv8m-pose<br/>kp 1=L_Eye / 2=R_Eye]
        CAT[cat → Haar frontalcatface<br/>+ anatomical 33%/67%×40%]
        DOG[dog → Florence-2 'dog face'<br/>+ anatomical / fallback]
        SAM_MASK[SAM 2.1 hiera tiny<br/>point prompt → eye mask]
    end

    subgraph R5R6["R5/R6 5 量測方法"]
        M1[M1 Keypoint Euclidean]
        M2[M2 Mask Centroid<br/>★ 盲評最佳 9/10]
        M3[M3 Bbox Center]
        M4[M4 + Anatomical Sanity]
        M5[M5 Ensemble median + std]
    end

    subgraph Validate["5-Layer 驗證"]
        L1[L1 pytest 114 cases]
        L2[L2 API e2e]
        L3[L3 量化指標 + Bland-Altman]
        L4[L4 盲評 5 Opus 4.7 reviewer]
        L5[L5 需求逐條驗收]
    end

    IMG --> YOLO
    YOLO --> NMS
    NMS --> ROUTE
    ROUTE --> HUMAN
    ROUTE --> CAT
    ROUTE --> DOG
    HUMAN --> SAM_MASK
    CAT --> SAM_MASK
    DOG --> SAM_MASK
    SAM_MASK --> M1
    SAM_MASK --> M2
    SAM_MASK --> M3
    M1 --> M4
    M1 --> M5
    M2 --> M5
    M3 --> M5

    M1 -.-> L3
    M2 -.-> L3
    M3 -.-> L3
    M5 -.-> L3
    SAM_MASK -.-> L4

    style M2 fill:#a0e0a0
    style R4 fill:#fff4e6
    style Validate fill:#e6f7ff
```

---

## 2. 物種特化 eye routing

```mermaid
graph LR
    A[YOLOv8x-seg detection] --> B{class_id?}
    B -->|0 person| C[YOLOv8m-pose<br/>COCO human]
    B -->|15 cat| D[Haar frontalcatface]
    B -->|16 dog| E[Florence-2 'dog face']
    B -->|14, 17-23 其他動物| F[animal bbox upper half]

    C --> G[(L_Eye, R_Eye) keypoint]
    D --> H[face bbox → 33%/67%×40%]
    E --> I[face bbox → anatomical]
    F --> J[anatomical fallback]

    H --> G
    I --> G
    J --> G

    G --> K[SAM 2.1 → eye mask]

    style C fill:#c0e0ff
    style D fill:#ffe0c0
```

---

## 3. 5 量測方法 ensemble

```mermaid
graph LR
    SAM[SAM mask + Keypoint] --> M1[M1 Keypoint Euclidean]
    SAM --> M2[M2 Mask Centroid<br/>argwhere mean]
    SAM --> M3[M3 Mask Bbox-Center]
    M1 --> M4[M4 M1 + Anatomical Sanity]
    M1 --> M5[M5 median + std]
    M2 --> M5
    M3 --> M5

    BA[Bland-Altman LoA<br/>跨方法一致性]
    M1 --> BA
    M2 --> BA
    M3 --> BA

    BLIND[5 Opus 4.7 reviewer 盲評<br/>5 軸 × 0/1/2 = 10 分]
    M1 --> BLIND
    M2 --> BLIND
    M3 --> BLIND
    M4 --> BLIND
    M5 --> BLIND

    BLIND --> BEST[最佳：M2 9/10]

    style M2 fill:#a0e0a0
    style BEST fill:#a0e0a0
```

---

## 4. 部署架構

```mermaid
graph TB
    subgraph "本地開發"
        DEV[python scripts/run_final_pipeline.py]
        DEV2[python scripts/run_5methods.py]
        PYTEST[pytest tests/]
    end

    subgraph "Docker"
        CPU[api CPU profile]
        GPU[api-gpu profile]
    end

    subgraph "模型權重（runtime 自動下載）"
        YOLO_W[yolov8x-seg.pt 144MB]
        POSE_W[yolov8m-pose.pt 53MB]
        SAM2_W[facebook/sam2.1-hiera-tiny 39M]
        FLORENCE_W[microsoft/Florence-2-large 770M]
        HAAR[OpenCV haarcascade XML]
    end

    DEV --> YOLO_W & POSE_W & SAM2_W & FLORENCE_W & HAAR
    CPU --> YOLO_W
    GPU --> YOLO_W
```

---

**版本**：v4 final（2026-05-25 對齊單張 413395 + M2 盲評最佳）
