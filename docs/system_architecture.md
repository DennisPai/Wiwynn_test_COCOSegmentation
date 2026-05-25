# 系統架構

> 對應 Wiwynn 交付物清單第 5 條「系統架構圖」。

---

## 1. Pipeline 全景

```mermaid
graph TB
    subgraph Input["輸入"]
        IMG[原圖 jpg/png]
        CONF[".env: device, threshold"]
    end

    subgraph Step1["Step 1: YOLOv8x-seg + class NMS"]
        YOLO[YOLOv8x-seg<br/>COCO 80 類]
        NMS[Class NMS IoU > 0.5<br/>dedup 同類重疊]
    end

    subgraph Step2["Step 2: 物種特化 eye detection"]
        ROUTE{species router}
        HUMAN[person → YOLOv8m-pose<br/>kp 1=L_Eye, 2=R_Eye]
        CAT[cat → Haar frontalcatface<br/>+ anatomical 33%/67%×40%]
        DOG[dog → Florence-2 'dog face'<br/>+ anatomical / fallback bbox top]
        OTHER[其他 → bbox upper half<br/>+ anatomical]
    end

    subgraph Step3["Step 3: SAM 2.1 mask"]
        SAM[SAM 2.1 hiera tiny<br/>point prompt → eye mask]
    end

    subgraph Step4["Step 4: 5 量測方法"]
        M1[M1 Keypoint Euclidean]
        M2[M2 Mask Centroid Euclidean]
        M3[M3 Mask Bbox-Center Euclidean]
        M4[M4 M1 + Anatomical Sanity]
        M5[M5 Ensemble = median + std<br/>→ CV confidence tier]
    end

    subgraph Step5["Step 5: 5-Layer Validation"]
        L1[L1 pytest unit 114 cases]
        L2[L2 API e2e]
        L3[L3 mIoU/OKS/MAE/Bland-Altman]
        L4[L4 Opus 4.7 cross-modal]
        L5[L5 需求逐條 R1-R8]
    end

    IMG --> YOLO
    CONF --> YOLO
    YOLO --> NMS
    NMS --> ROUTE
    ROUTE --> HUMAN
    ROUTE --> CAT
    ROUTE --> DOG
    ROUTE --> OTHER
    HUMAN --> SAM
    CAT --> SAM
    DOG --> SAM
    OTHER --> SAM
    SAM --> M1
    SAM --> M2
    SAM --> M3
    M1 --> M4
    M1 --> M5
    M2 --> M5
    M3 --> M5

    M1 -.-> L3
    M2 -.-> L3
    M3 -.-> L3
    M5 -.-> L3
    SAM -.-> L4

    style Step2 fill:#fff4e6
    style Step4 fill:#e6f7ff
    style M5 fill:#a0e0a0
```

---

## 2. 物種特化 routing 邏輯

```mermaid
graph LR
    A[YOLOv8x-seg detection<br/>class_id] --> B{class_id?}
    B -->|0 person| C[YOLOv8m-pose<br/>COCO human]
    B -->|15 cat| D[Haar frontalcatface]
    B -->|16 dog| E[Florence-2 'dog face']
    B -->|14,17-23 其他動物| F[animal bbox upper half]

    C --> G[(L_Eye, R_Eye keypoint)]
    D --> H[face bbox → anatomical 33%/67%×40%]
    E --> I[face bbox → anatomical]
    F --> J[face bbox → anatomical]

    H --> G
    I --> G
    J --> G

    G --> K[SAM 2.1 → eye mask]
```

---

## 3. 5 量測方法 ensemble

```mermaid
graph LR
    SAM[SAM mask] --> M1[M1 Keypoint Euclidean<br/>用 detector keypoint]
    SAM --> M2[M2 Mask Centroid<br/>argwhere mean]
    SAM --> M3[M3 Mask Bbox-Center<br/>對角線中點]
    M1 --> M4[M4 + Anatomical IPD sanity]
    M1 --> M5[M5 median + std]
    M2 --> M5
    M3 --> M5

    M5 --> CV{CV?}
    CV -->|< 10%| HIGH[🟢 high confidence]
    CV -->|10-30%| MED[🟡 medium]
    CV -->|≥ 30%| LOW[🔴 推薦人工 review]

    M1 --> BA[Bland-Altman bias + LoA]
    M2 --> BA
    M3 --> BA
```

---

## 4. 模組層次

```mermaid
graph LR
    subgraph src["src/"]
        DATA["data/<br/>coco_loader<br/>animal_categories"]
        MODELS["models/<br/>segmenter (YOLOv8x-seg)<br/>eye_detector (Haar)"]
        EYE_EXP["eye_exp/<br/>face_first (cat/dog face)<br/>detectors (ViTPose/Florence-2/YOLO-pose/Haar)<br/>sams (SAM2.1, MobileSAM)"]
        METRO["metrology/<br/>distance<br/>species_prior<br/>validator<br/>depth_estimator"]
        EVAL["eval/<br/>segmentation_metrics<br/>keypoint_metrics"]
        VIZ["viz/<br/>overlay"]
        REPORT["report/<br/>generator"]
        API["api/<br/>server (FastAPI)"]
        VALID["validation/<br/>cross_modal"]
    end

    DATA --> MODELS
    MODELS --> EYE_EXP
    EYE_EXP --> METRO
    METRO --> REPORT
    METRO --> VIZ
    REPORT --> API
    VIZ --> API
    EYE_EXP --> VALID
```

---

## 5. 部署架構

```mermaid
graph TB
    subgraph "Local 開發"
        DEV[python -m src.cli run]
        DEV2[python scripts/run_final_with_human.py]
        DEV3[python scripts/run_5methods_413395.py]
    end

    subgraph "Docker Compose"
        API_CPU[api-cpu profile]
        API_GPU[api-gpu profile<br/>NVIDIA Container Toolkit]
    end

    subgraph "Models（runtime 自動下載）"
        YOLO_W[yolov8x-seg.pt 144MB]
        POSE_W[yolov8m-pose.pt 53MB]
        VITPOSE_W[usyd-community/vitpose-plus-base 100M params]
        SAM2_W[facebook/sam2.1-hiera-tiny 38.9M]
        FLORENCE_W[microsoft/Florence-2-large 770M]
        HAAR_W[OpenCV haarcascade_frontalcatface.xml]
    end

    DEV --> YOLO_W
    DEV2 --> YOLO_W & POSE_W & SAM2_W & FLORENCE_W & HAAR_W
    DEV3 --> YOLO_W & POSE_W & SAM2_W & HAAR_W
    API_CPU --> YOLO_W
```

---

**版本**：v3（2026-05-25 final pipeline + person + 5 量測方法）
