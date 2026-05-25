"""C1 — YOLOv8x-seg baseline（reuse 既有 src/models/segmenter.py）。"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from src.models.segmenter import AnimalSegmenter
from .common import ContourResult

METHOD_NAME = "C1_yolov8x_seg"


class ContourC1:
    def __init__(self, device: str = "cpu", confidence: float = 0.25):
        self.segmenter = AnimalSegmenter(
            model_name="yolov8x-seg.pt",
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
