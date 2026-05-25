"""C2 — YOLO11x-seg（Ultralytics 最新同家族升級）。"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from src.models.segmenter import AnimalSegmenter
from .common import ContourResult

METHOD_NAME = "C2_yolo11x_seg"
MODEL_NAME = "yolo11x-seg.pt"


class ContourC2:
    def __init__(self, device: str = "cpu", confidence: float = 0.25):
        self.segmenter = AnimalSegmenter(
            model_name=MODEL_NAME,
            device=device,
            confidence_threshold=confidence,
        )

    def infer(self, image_path: Path | str | np.ndarray) -> List[ContourResult]:
        detections = self.segmenter.infer(image_path)
        return [
            ContourResult(
                animal_idx=d.idx,
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=d.confidence,
                bbox=list(d.bbox),
                mask=d.mask,
                method=METHOD_NAME,
            )
            for d in detections
        ]
