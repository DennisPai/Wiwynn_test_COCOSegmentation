"""SAM variants: S1 SAM 2.1 tiny / S2 MobileSAM.

Each SAM wrapper takes (image_pil, prompt_type, prompt_data) and returns mask.
- prompt_type = "point" → prompt_data = (x, y)
- prompt_type = "bbox" → prompt_data = (x1, y1, x2, y2)
"""
from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


class SAM2TinyWrapper:
    def __init__(self):
        self.name = "S1_sam2_tiny"
        self._processor = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import Sam2Model, Sam2Processor
        self._processor = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-tiny")
        self._model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-tiny").eval()

    def mask_from_point(self, image_pil: Image.Image, x: float, y: float,
                       animal_area: float = 0) -> Optional[np.ndarray]:
        self._load()
        try:
            inputs = self._processor(
                image_pil,
                input_points=[[[[x, y]]]],
                input_labels=[[[1]]],
                return_tensors="pt",
            )
            with torch.no_grad():
                outputs = self._model(**inputs)
            masks_list = self._processor.post_process_masks(
                outputs.pred_masks, inputs["original_sizes"]
            )
            return self._pick_smallest(masks_list[0], animal_area)
        except Exception as e:
            logger.warning(f"[{self.name}] point prompt failed: {e}")
            return None

    def mask_from_bbox(self, image_pil: Image.Image, x1, y1, x2, y2,
                      animal_area: float = 0) -> Optional[np.ndarray]:
        self._load()
        try:
            inputs = self._processor(
                image_pil,
                input_boxes=[[[x1, y1, x2, y2]]],
                return_tensors="pt",
            )
            with torch.no_grad():
                outputs = self._model(**inputs)
            masks_list = self._processor.post_process_masks(
                outputs.pred_masks, inputs["original_sizes"]
            )
            return self._pick_smallest(masks_list[0], animal_area)
        except Exception as e:
            logger.warning(f"[{self.name}] bbox prompt failed: {e}")
            return None

    def _pick_smallest(self, mask_tensor, animal_area: float) -> Optional[np.ndarray]:
        """挑眼睛大小 mask（< 5% animal area），失敗取最小。"""
        n = mask_tensor.shape[1]
        candidates = []
        for i in range(n):
            m = mask_tensor[0, i].numpy().astype(bool)
            candidates.append((m, int(m.sum())))
        eye_upper = animal_area * 0.05 if animal_area > 0 else float("inf")
        abs_upper = animal_area * 0.15 if animal_area > 0 else float("inf")
        within_eye = [(m, a) for m, a in candidates if 0 < a <= eye_upper]
        if within_eye:
            return max(within_eye, key=lambda x: x[1])[0]
        non_empty = [(m, a) for m, a in candidates if 0 < a <= abs_upper]
        if not non_empty:
            return None
        return min(non_empty, key=lambda x: x[1])[0]


class MobileSAMWrapper:
    """MobileSAM (TinyViT image encoder + SAM mask decoder)."""

    def __init__(self):
        self.name = "S2_mobilesam"
        self._predictor = None

    def _load(self):
        if self._predictor is not None:
            return
        from mobile_sam import sam_model_registry, SamPredictor
        # MobileSAM 預設 weight URL
        from urllib.request import urlretrieve
        import os
        weight_path = os.path.expanduser("~/.cache/mobile_sam.pt")
        if not os.path.exists(weight_path):
            url = "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"
            urlretrieve(url, weight_path)
        model = sam_model_registry["vit_t"](checkpoint=weight_path)
        model.eval()
        self._predictor = SamPredictor(model)

    def mask_from_point(self, image_pil: Image.Image, x: float, y: float,
                       animal_area: float = 0) -> Optional[np.ndarray]:
        self._load()
        try:
            img_np = np.array(image_pil)  # H,W,3 RGB
            self._predictor.set_image(img_np)
            point_coords = np.array([[x, y]])
            point_labels = np.array([1])
            masks, scores, _ = self._predictor.predict(
                point_coords=point_coords, point_labels=point_labels, multimask_output=True
            )
            return self._pick_smallest(masks, animal_area)
        except Exception as e:
            logger.warning(f"[{self.name}] point failed: {e}")
            return None

    def mask_from_bbox(self, image_pil: Image.Image, x1, y1, x2, y2,
                      animal_area: float = 0) -> Optional[np.ndarray]:
        self._load()
        try:
            img_np = np.array(image_pil)
            self._predictor.set_image(img_np)
            box = np.array([x1, y1, x2, y2])
            masks, scores, _ = self._predictor.predict(
                box=box, multimask_output=True
            )
            return self._pick_smallest(masks, animal_area)
        except Exception as e:
            logger.warning(f"[{self.name}] bbox failed: {e}")
            return None

    def _pick_smallest(self, masks: np.ndarray, animal_area: float) -> Optional[np.ndarray]:
        # masks shape: (3, H, W) bool
        candidates = [(masks[i].astype(bool), int(masks[i].sum())) for i in range(masks.shape[0])]
        eye_upper = animal_area * 0.05 if animal_area > 0 else float("inf")
        abs_upper = animal_area * 0.15 if animal_area > 0 else float("inf")
        within = [(m, a) for m, a in candidates if 0 < a <= eye_upper]
        if within:
            return max(within, key=lambda x: x[1])[0]
        non_empty = [(m, a) for m, a in candidates if 0 < a <= abs_upper]
        if not non_empty:
            return None
        return min(non_empty, key=lambda x: x[1])[0]


def get_sam(sam_id: str):
    if sam_id == "S1":
        return SAM2TinyWrapper()
    if sam_id == "S2":
        return MobileSAMWrapper()
    raise ValueError(f"Unknown SAM: {sam_id}")
