"""C3 — Mask2Former Swin-L on COCO instance segmentation。

模型：facebook/mask2former-swin-large-coco-instance
- COCO mask AP 50.1（R-B: +6.7 vs YOLOv8x-seg）
- transformers 原生支援
- License: code Apache 2.0 / weights CC-BY-NC 4.0（學術評估 OK，產品上線需重訓）
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from src.data.animal_categories import YOLO_ANIMAL_CLASS_IDS, yolo_class_to_name
from .common import ContourResult

METHOD_NAME = "C3_mask2former"
MODEL_NAME = "facebook/mask2former-swin-large-coco-instance"


class ContourC3:
    def __init__(self, device: str = "cpu", confidence: float = 0.25):
        self.device = device
        self.confidence = confidence
        self._model: Optional[object] = None
        self._processor: Optional[object] = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import Mask2FormerImageProcessor, Mask2FormerForUniversalSegmentation
        self._processor = Mask2FormerImageProcessor.from_pretrained(MODEL_NAME)
        self._model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL_NAME).to(self.device).eval()

    def infer(self, image_path: Path | str) -> List[ContourResult]:
        import torch
        from PIL import Image

        self._load()
        image = Image.open(str(image_path)).convert("RGB")
        inputs = self._processor(images=image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self._model(**inputs)

        target_size = [(image.size[1], image.size[0])]
        results = self._processor.post_process_instance_segmentation(
            outputs,
            target_sizes=target_size,
            threshold=self.confidence,
        )[0]

        segmentation = results["segmentation"].cpu().numpy()
        segments_info = results["segments_info"]

        # Map COCO 80 → only animal classes
        coco_animal_ids = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
        coco_to_yolo = {
            14: 14, 15: 15, 16: 16, 17: 17, 18: 18,
            19: 19, 20: 20, 21: 21, 22: 22, 23: 23,
        }

        detections: List[ContourResult] = []
        idx_counter = 0
        for seg in segments_info:
            label_id = seg["label_id"]
            if label_id not in coco_animal_ids:
                continue
            mask = (segmentation == seg["id"])
            if not mask.any():
                continue
            ys, xs = np.where(mask)
            bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
            yolo_cls = coco_to_yolo[label_id]
            detections.append(ContourResult(
                animal_idx=idx_counter,
                class_id=yolo_cls,
                class_name=yolo_class_to_name(yolo_cls),
                confidence=float(seg["score"]),
                bbox=bbox,
                mask=mask,
                method=METHOD_NAME,
            ))
            idx_counter += 1

        return detections
