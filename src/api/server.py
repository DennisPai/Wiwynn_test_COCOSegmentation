"""
FastAPI 推論服務。

端點：
- GET  /health      — 健康檢查
- POST /infer       — 上傳圖片，回傳動物分割 + 眼睛 + 距離量測結果
"""
from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.config import settings

# ── FastAPI 應用程式 ──────────────────────────────────────────────────────────

app = FastAPI(
    title="COCO Animal Eye Metrology API",
    description="動物實例分割與雙眼距離量測推論服務",
    version="0.1.0",
)

# ── 延遲初始化的全域物件 ─────────────────────────────────────────────────────

_segmenter = None
_eye_detector = None


def _get_segmenter():
    global _segmenter
    if _segmenter is None:
        from src.models.segmenter import AnimalSegmenter

        _segmenter = AnimalSegmenter(
            model_name=settings.yolo_model,
            device=settings.device,
            confidence_threshold=settings.confidence_threshold,
        )
    return _segmenter


def _get_eye_detector():
    global _eye_detector
    if _eye_detector is None:
        from src.models.eye_detector import EyeDetector

        _eye_detector = EyeDetector(
            haar_cascade_dir=settings.haar_cascade_dir,
        )
    return _eye_detector


# ── Response Schema ──────────────────────────────────────────────────────────


class EyeKeypointResponse(BaseModel):
    x: float
    y: float
    confidence: float
    method: str
    side: str


class AnimalDetectionResponse(BaseModel):
    idx: int
    class_name: str
    confidence: float
    bbox: List[float]
    head_bbox: List[float]


class AnimalEyeResponse(BaseModel):
    animal_idx: int
    class_name: str
    left_eye: Optional[EyeKeypointResponse]
    right_eye: Optional[EyeKeypointResponse]
    method: str
    warnings: List[str]


class DistanceRecordResponse(BaseModel):
    type: str
    distance_px: float
    distance_cm: Optional[float]
    unit: str


class ValidationRecordResponse(BaseModel):
    animal_idx: int
    class_name: str
    anatomical_ok: bool
    symmetry_ok: bool
    is_valid: bool
    warnings: List[str]


class InferResponse(BaseModel):
    image_name: str
    inference_time_ms: float
    n_animals: int
    detections: List[AnimalDetectionResponse]
    eye_results: List[AnimalEyeResponse]
    distances: List[DistanceRecordResponse]
    validations: List[ValidationRecordResponse]


# ── 端點 ─────────────────────────────────────────────────────────────────────


@app.get("/health", summary="健康檢查")
async def health():
    """確認服務正常運行。"""
    return {
        "status": "ok",
        "device": settings.device,
        "confidence_threshold": settings.confidence_threshold,
        "model": settings.yolo_model,
    }


@app.post("/infer", response_model=InferResponse, summary="推論端點")
async def infer(
    file: UploadFile = File(..., description="上傳圖片（jpg/png/bmp）"),
    scale_ref_cm_per_px: Optional[float] = Query(
        default=None,
        description="尺度換算比例（cm/px），不指定則輸出 pixel",
    ),
):
    """
    對上傳圖片執行：
    1. YOLOv8 動物實例分割
    2. 眼睛位置偵測
    3. 雙眼距離量測（intra + inter）
    4. 解剖學 sanity check

    回傳完整 JSON 結果。
    """
    # 驗證圖片格式
    allowed_types = {"image/jpeg", "image/png", "image/bmp", "image/webp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"不支援的檔案格式：{file.content_type}。支援：{allowed_types}",
        )

    # 讀取圖片
    content = await file.read()
    try:
        import cv2

        nparr = np.frombuffer(content, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("圖片解碼失敗")
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"圖片解析錯誤：{e}")

    start_time = time.time()

    # 分割
    segmenter = _get_segmenter()
    detections = segmenter.infer(image)

    # 眼睛偵測
    eye_detector = _get_eye_detector()
    from src.models.eye_detector import AnimalEyeResult

    eye_results: List[AnimalEyeResult] = eye_detector.detect_batch(image, detections)

    # 距離計算
    from src.metrology.distance import compute_all_distances

    scale = scale_ref_cm_per_px or settings.scale_ref_cm_per_px
    distances = compute_all_distances(eye_results, scale_ref_cm_per_px=scale)

    # 驗證
    from src.metrology.validator import validate_all

    validations = validate_all(eye_results, detections, distances)

    elapsed_ms = (time.time() - start_time) * 1000

    # ── 組裝回應 ──────────────────────────────────────────────────────────────

    det_responses = [
        AnimalDetectionResponse(
            idx=d.idx,
            class_name=d.class_name,
            confidence=d.confidence,
            bbox=d.bbox,
            head_bbox=d.head_bbox,
        )
        for d in detections
    ]

    eye_responses = [
        AnimalEyeResponse(
            animal_idx=er.animal_idx,
            class_name=er.class_name,
            left_eye=(
                EyeKeypointResponse(**er.left_eye.to_dict())
                if er.left_eye
                else None
            ),
            right_eye=(
                EyeKeypointResponse(**er.right_eye.to_dict())
                if er.right_eye
                else None
            ),
            method=er.method,
            warnings=er.warnings,
        )
        for er in eye_results
    ]

    dist_responses = [
        DistanceRecordResponse(
            type=r.get("type", ""),
            distance_px=r.get("distance_px", 0.0),
            distance_cm=r.get("distance_cm"),
            unit=r.get("unit", "px"),
        )
        for r in distances
    ]

    val_responses = [
        ValidationRecordResponse(
            animal_idx=vr.animal_idx,
            class_name=vr.class_name,
            anatomical_ok=vr.anatomical_ok,
            symmetry_ok=vr.symmetry_ok,
            is_valid=vr.is_valid,
            warnings=[
                msg
                for msg in [vr.anatomical_message, vr.symmetry_message]
                if msg and msg != "通過"
            ],
        )
        for vr in validations
    ]

    return InferResponse(
        image_name=file.filename or "uploaded_image",
        inference_time_ms=round(elapsed_ms, 2),
        n_animals=len(detections),
        detections=det_responses,
        eye_results=eye_responses,
        distances=dist_responses,
        validations=val_responses,
    )
