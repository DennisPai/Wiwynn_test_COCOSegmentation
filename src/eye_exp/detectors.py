"""8 個 eye detectors（D1-D8）。

每個 detector 接 image (PIL RGB) + animal_bbox，回傳 list[EyePrediction]
（無 mask，centroid + 可選 bbox）。後續 SAM 階段補 mask。
"""
from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

from .common import EyePrediction

logger = logging.getLogger(__name__)


# =============================================================================
# D1 / D2 — ViTPose++ AP-10K (base / large)
# =============================================================================
class ViTPoseDetector:
    """AP-10K trained ViTPose++. base (D1) or large (D2)."""
    AP10K_DATASET_INDEX = 3
    LEFT_EYE_IDX = 0
    RIGHT_EYE_IDX = 1
    MIN_CONF = 0.3

    def __init__(self, model_id: str, detector_name: str):
        self.model_id = model_id
        self.detector_name = detector_name
        self._processor = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import AutoProcessor, VitPoseForPoseEstimation
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = VitPoseForPoseEstimation.from_pretrained(self.model_id).eval()

    def detect(self, image_pil: Image.Image, animal_bbox: list[float], animal_idx: int) -> list[EyePrediction]:
        self._load()
        x1, y1, x2, y2 = animal_bbox
        try:
            inputs = self._processor(image_pil, boxes=[[animal_bbox]], return_tensors="pt")
            dataset_idx = torch.tensor([self.AP10K_DATASET_INDEX])
            with torch.no_grad():
                outputs = self._model(**inputs, dataset_index=dataset_idx)
            pose_results = self._processor.post_process_pose_estimation(outputs, boxes=[[animal_bbox]])
            if not pose_results or not pose_results[0]:
                return []
            person = pose_results[0][0]
            kp = person["keypoints"].numpy() if hasattr(person["keypoints"], "numpy") else np.array(person["keypoints"])
            sc = person["scores"].numpy() if hasattr(person["scores"], "numpy") else np.array(person["scores"])
            preds = []
            for idx, side in [(self.LEFT_EYE_IDX, "left"), (self.RIGHT_EYE_IDX, "right")]:
                kx, ky, conf = float(kp[idx][0]), float(kp[idx][1]), float(sc[idx])
                if conf < self.MIN_CONF:
                    continue
                # bbox clip
                if not (x1 <= kx <= x2 and y1 <= ky <= y2):
                    continue
                preds.append(EyePrediction(
                    animal_idx=animal_idx, eye_idx=len(preds) + 1, side=side,
                    centroid=(kx, ky), confidence=conf, detector=self.detector_name,
                ))
            return preds
        except Exception as e:
            logger.warning(f"[{self.detector_name}] animal {animal_idx} failed: {e}")
            return []


# =============================================================================
# D3 — YOLOv8-pose (COCO human keypoint, transfer to animals)
# =============================================================================
class YOLOv8PoseDetector:
    """YOLOv8m-pose 用 COCO human 17 keypoint。0=nose, 1=L_eye, 2=R_eye."""
    LEFT_EYE_IDX = 1
    RIGHT_EYE_IDX = 2
    MIN_CONF = 0.2

    def __init__(self):
        self.detector_name = "D3_yolov8m_pose"
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from ultralytics import YOLO
        self._model = YOLO("yolov8m-pose.pt")

    def detect(self, image_pil: Image.Image, animal_bbox: list[float], animal_idx: int) -> list[EyePrediction]:
        self._load()
        x1, y1, x2, y2 = [int(v) for v in animal_bbox]
        # Crop animal region
        crop = image_pil.crop((x1, y1, x2, y2))
        try:
            results = self._model(crop, verbose=False)
            if not results or len(results) == 0:
                return []
            r = results[0]
            if r.keypoints is None or len(r.keypoints.data) == 0:
                return []
            # Take first person detection's keypoints
            kp = r.keypoints.data[0].cpu().numpy()  # (17, 3) x,y,conf
            preds = []
            for idx, side in [(self.LEFT_EYE_IDX, "left"), (self.RIGHT_EYE_IDX, "right")]:
                if idx >= kp.shape[0]:
                    continue
                kx_crop, ky_crop, conf = float(kp[idx][0]), float(kp[idx][1]), float(kp[idx][2])
                if conf < self.MIN_CONF:
                    continue
                # Translate crop coords back to original image coords
                kx, ky = kx_crop + x1, ky_crop + y1
                preds.append(EyePrediction(
                    animal_idx=animal_idx, eye_idx=len(preds) + 1, side=side,
                    centroid=(kx, ky), confidence=conf, detector=self.detector_name,
                ))
            return preds
        except Exception as e:
            logger.warning(f"[{self.detector_name}] animal {animal_idx} failed: {e}")
            return []


# =============================================================================
# D4-D7 — Florence-2 with various prompts
# =============================================================================
class Florence2Detector:
    """Florence-2 large + phrase grounding. Different prompt variants D4-D7."""
    GROUNDING_TASK = "<CAPTION_TO_PHRASE_GROUNDING>"

    def __init__(self, prompt_template: str, detector_name: str):
        """prompt_template uses {species} placeholder if needed."""
        self.prompt_template = prompt_template
        self.detector_name = detector_name
        self._processor = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoProcessor
        self._processor = AutoProcessor.from_pretrained("microsoft/Florence-2-large", trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            "microsoft/Florence-2-large", trust_remote_code=True, dtype=torch.float32
        ).eval()

    def detect(self, image_pil: Image.Image, animal_bbox: list[float], animal_idx: int,
               species: str = "animal") -> list[EyePrediction]:
        self._load()
        x1, y1, x2, y2 = [int(v) for v in animal_bbox]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(image_pil.width, x2); y2 = min(image_pil.height, y2)
        if x2 <= x1 or y2 <= y1:
            return []
        raw_crop = image_pil.crop((x1, y1, x2, y2))
        crop_w = x2 - x1; crop_h = y2 - y1
        sq = max(crop_w, crop_h)
        crop_pil = Image.new("RGB", (sq, sq), (0, 0, 0))
        crop_pil.paste(raw_crop, (0, 0))

        # Build prompt
        if "{species}" in self.prompt_template:
            phrase = self.prompt_template.format(species=species)
        else:
            phrase = self.prompt_template
        prompt = f"{self.GROUNDING_TASK}{phrase}"

        try:
            inputs = self._processor(text=prompt, images=crop_pil, return_tensors="pt")
            with torch.no_grad():
                gen_ids = self._model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=128,
                    num_beams=1, do_sample=False,
                )
            gen_text = self._processor.batch_decode(gen_ids, skip_special_tokens=False)[0]
            parsed = self._processor.post_process_generation(
                gen_text, task=self.GROUNDING_TASK, image_size=(sq, sq)
            )
            bboxes = parsed.get(self.GROUNDING_TASK, {}).get("bboxes", [])
            labels = parsed.get(self.GROUNDING_TASK, {}).get("labels", [])

            preds = []
            for bbox, label in zip(bboxes, labels):
                bx1, by1, bx2, by2 = bbox
                # Crop coords → original image coords
                ox1, oy1 = x1 + bx1, y1 + by1
                ox2, oy2 = x1 + bx2, y1 + by2
                if (ox2 - ox1) * (oy2 - oy1) < 16:
                    continue
                # Determine side from label or position
                if "left" in label.lower():
                    side = "left"
                elif "right" in label.lower():
                    side = "right"
                else:
                    side = "single"
                cx = (ox1 + ox2) / 2.0
                cy = (oy1 + oy2) / 2.0
                preds.append(EyePrediction(
                    animal_idx=animal_idx, eye_idx=len(preds) + 1, side=side,
                    centroid=(cx, cy), bbox=(ox1, oy1, ox2, oy2),
                    confidence=0.7, detector=self.detector_name,
                ))
            # Auto-assign left/right by x-coordinate if no explicit labels and 2 detections
            singles = [p for p in preds if p.side == "single"]
            if len(singles) == 2 and not any(p.side in ("left", "right") for p in preds):
                singles.sort(key=lambda p: p.centroid[0])
                singles[0].side = "left"
                singles[1].side = "right"
            return preds
        except Exception as e:
            logger.warning(f"[{self.detector_name}] animal {animal_idx} failed: {e}")
            return []


# =============================================================================
# D8 — Haar cascade (cat frontal face → infer eyes)
# =============================================================================
class HaarDetector:
    """OpenCV Haar cascade. frontalcatface 對正面貓臉有效，狗無 cascade."""

    def __init__(self):
        self.detector_name = "D8_haar"
        self._cat_cascade = None
        self._eye_cascade = None

    def _load(self):
        if self._cat_cascade is not None:
            return
        haar_dir = cv2.data.haarcascades
        self._cat_cascade = cv2.CascadeClassifier(haar_dir + "haarcascade_frontalcatface.xml")
        self._eye_cascade = cv2.CascadeClassifier(haar_dir + "haarcascade_eye.xml")

    def detect(self, image_pil: Image.Image, animal_bbox: list[float], animal_idx: int,
               species: str = "animal") -> list[EyePrediction]:
        self._load()
        x1, y1, x2, y2 = [int(v) for v in animal_bbox]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(image_pil.width, x2); y2 = min(image_pil.height, y2)
        if x2 <= x1 or y2 <= y1:
            return []
        crop = np.array(image_pil.crop((x1, y1, x2, y2)))[:, :, ::-1]  # RGB → BGR
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        preds = []
        # Step 1: 找 cat face（dog 不適用）
        if species == "cat":
            faces = self._cat_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
            if len(faces) > 0:
                # 第一個 cat face
                fx, fy, fw, fh = faces[0]
                # 假設眼睛在 face 上半 1/3 + 左右 1/3 + 2/3
                # 經驗法則：cat eyes 在 face bbox 的 ~30% y, ~30%/70% x
                cat_left_eye = (fx + fw * 0.30 + x1, fy + fh * 0.40 + y1)
                cat_right_eye = (fx + fw * 0.70 + x1, fy + fh * 0.40 + y1)
                preds.append(EyePrediction(
                    animal_idx=animal_idx, eye_idx=1, side="left",
                    centroid=cat_left_eye, confidence=0.6, detector=self.detector_name,
                ))
                preds.append(EyePrediction(
                    animal_idx=animal_idx, eye_idx=2, side="right",
                    centroid=cat_right_eye, confidence=0.6, detector=self.detector_name,
                ))
                return preds

        # Step 2: fallback try human eye cascade
        eyes = self._eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
        for i, (ex, ey, ew, eh) in enumerate(eyes[:2]):
            cx = ex + ew / 2.0 + x1
            cy = ey + eh / 2.0 + y1
            side = "left" if i == 0 else "right"
            preds.append(EyePrediction(
                animal_idx=animal_idx, eye_idx=i + 1, side=side,
                centroid=(cx, cy), bbox=(ex + x1, ey + y1, ex + ew + x1, ey + eh + y1),
                confidence=0.4, detector=self.detector_name,
            ))
        return preds


# =============================================================================
# Factory
# =============================================================================
def get_detector(detector_id: str):
    """Return detector instance by ID."""
    if detector_id == "D1":
        return ViTPoseDetector("usyd-community/vitpose-plus-base", "D1_vitpose_base")
    if detector_id == "D2":
        return ViTPoseDetector("usyd-community/vitpose-plus-large", "D2_vitpose_large")
    if detector_id == "D3":
        return YOLOv8PoseDetector()
    if detector_id == "D4":
        return Florence2Detector("eye", "D4_florence2_eye")
    if detector_id == "D5":
        return Florence2Detector("animal eye", "D5_florence2_animal_eye")
    if detector_id == "D6":
        return Florence2Detector("{species} eye", "D6_florence2_species_eye")
    if detector_id == "D7":
        return Florence2Detector("left eye<and>right eye", "D7_florence2_left_right")
    if detector_id == "D8":
        return HaarDetector()
    raise ValueError(f"Unknown detector: {detector_id}")
