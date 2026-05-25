"""C4 — Mask R-CNN R50-FPN（torchvision 教科書 baseline 對照）。

模型：torchvision.models.detection.maskrcnn_resnet50_fpn (pre-trained on COCO 2017)
- COCO mask AP ~38（R-B 表）
- License: BSD-3-Clause（最商業友善的對照）
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from src.data.animal_categories import yolo_class_to_name
from .common import ContourResult

METHOD_NAME = "C4_mask_rcnn"

# torchvision COCO class index 1-90（含 11 個未用 id），動物 id：
# 16: bird, 17: cat, 18: dog, 19: horse, 20: sheep, 21: cow,
# 22: elephant, 23: bear, 24: zebra, 25: giraffe
TORCHVISION_ANIMAL_TO_YOLO = {
    16: 14,  # bird
    17: 15,  # cat
    18: 16,  # dog
    19: 17,  # horse
    20: 18,  # sheep
    21: 19,  # cow
    22: 20,  # elephant
    23: 21,  # bear
    24: 22,  # zebra
    25: 23,  # giraffe
}


class ContourC4:
    def __init__(self, device: str = "cpu", confidence: float = 0.25):
        self.device = device
        self.confidence = confidence
        self._model: Optional[object] = None

    def _load(self):
        if self._model is not None:
            return
        from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
        weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
        self._model = maskrcnn_resnet50_fpn(weights=weights).to(self.device).eval()

    def infer(self, image_path: Path | str) -> List[ContourResult]:
        import torch
        from PIL import Image
        from torchvision.transforms.functional import to_tensor

        self._load()
        image = Image.open(str(image_path)).convert("RGB")
        tensor = to_tensor(image).to(self.device)

        with torch.no_grad():
            outputs = self._model([tensor])[0]

        scores = outputs["scores"].cpu().numpy()
        labels = outputs["labels"].cpu().numpy()
        boxes = outputs["boxes"].cpu().numpy()
        masks = outputs["masks"].cpu().numpy()  # (N, 1, H, W) prob

        detections: List[ContourResult] = []
        idx_counter = 0
        for i in range(len(scores)):
            if scores[i] < self.confidence:
                continue
            label_id = int(labels[i])
            if label_id not in TORCHVISION_ANIMAL_TO_YOLO:
                continue
            yolo_cls = TORCHVISION_ANIMAL_TO_YOLO[label_id]
            mask = masks[i, 0] > 0.5
            if not mask.any():
                continue
            detections.append(ContourResult(
                animal_idx=idx_counter,
                class_id=yolo_cls,
                class_name=yolo_class_to_name(yolo_cls),
                confidence=float(scores[i]),
                bbox=boxes[i].tolist(),
                mask=mask,
                method=METHOD_NAME,
            ))
            idx_counter += 1

        return detections
