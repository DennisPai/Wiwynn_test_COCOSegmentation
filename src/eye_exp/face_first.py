"""Face-first 兩階段 pipeline.

Step 1: detect face (cat → Haar frontalcatface / dog → Florence-2 "dog face")
Step 2: detect eyes on face crop (ViTPose / YOLOv8-pose / anatomical prior)
Step 3: SAM mask for each eye

如果 Step 1 失敗（face miss），整個 pipeline 對該動物回 [] (而不是死掉)。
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
# Face detection — cat Haar + dog Florence-2
# =============================================================================
class CatFaceDetector:
    def __init__(self):
        self._cascade = None

    def _load(self):
        if self._cascade is None:
            haar_dir = cv2.data.haarcascades
            self._cascade = cv2.CascadeClassifier(haar_dir + "haarcascade_frontalcatface.xml")

    def detect(self, image_pil: Image.Image, animal_bbox: list[float]) -> Optional[tuple[float, float, float, float]]:
        """Return face bbox in original image coords (x1, y1, x2, y2) or None."""
        self._load()
        x1, y1, x2, y2 = [int(v) for v in animal_bbox]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(image_pil.width, x2); y2 = min(image_pil.height, y2)
        crop = np.array(image_pil.crop((x1, y1, x2, y2)))[:, :, ::-1]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
        if len(faces) == 0:
            return None
        # Take largest face
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        fx, fy, fw, fh = faces[0]
        return (fx + x1, fy + y1, fx + fw + x1, fy + fh + y1)


class DogFaceDetector:
    """Florence-2 phrase grounding for 'dog face'."""
    GROUNDING_TASK = "<CAPTION_TO_PHRASE_GROUNDING>"

    def __init__(self):
        self._processor = None
        self._model = None

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForCausalLM, AutoProcessor
            self._processor = AutoProcessor.from_pretrained("microsoft/Florence-2-large", trust_remote_code=True)
            self._model = AutoModelForCausalLM.from_pretrained(
                "microsoft/Florence-2-large", trust_remote_code=True, dtype=torch.float32
            ).eval()

    def detect(self, image_pil: Image.Image, animal_bbox: list[float]) -> Optional[tuple[float, float, float, float]]:
        self._load()
        x1, y1, x2, y2 = [int(v) for v in animal_bbox]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(image_pil.width, x2); y2 = min(image_pil.height, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        raw_crop = image_pil.crop((x1, y1, x2, y2))
        sq = max(x2 - x1, y2 - y1)
        crop_pil = Image.new("RGB", (sq, sq), (0, 0, 0))
        crop_pil.paste(raw_crop, (0, 0))
        try:
            prompt = f"{self.GROUNDING_TASK}dog face"
            inputs = self._processor(text=prompt, images=crop_pil, return_tensors="pt")
            with torch.no_grad():
                gen_ids = self._model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=64, num_beams=1, do_sample=False,
                )
            gen_text = self._processor.batch_decode(gen_ids, skip_special_tokens=False)[0]
            parsed = self._processor.post_process_generation(
                gen_text, task=self.GROUNDING_TASK, image_size=(sq, sq)
            )
            bboxes = parsed.get(self.GROUNDING_TASK, {}).get("bboxes", [])
            if not bboxes:
                return None
            # Take largest
            bboxes_sorted = sorted(bboxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
            bx1, by1, bx2, by2 = bboxes_sorted[0]
            return (bx1 + x1, by1 + y1, bx2 + x1, by2 + y1)
        except Exception as e:
            logger.warning(f"DogFaceDetector failed: {e}")
            return None


# =============================================================================
# Eye detection on face crop (F1/F2/F3)
# =============================================================================
class FaceEyeViTPose:
    """F1: face crop → ViTPose++ base AP-10K → eye keypoints."""
    def __init__(self):
        self.name = "F1_face_vitpose"
        self._processor = None
        self._model = None

    def _load(self):
        if self._model is None:
            from transformers import AutoProcessor, VitPoseForPoseEstimation
            self._processor = AutoProcessor.from_pretrained("usyd-community/vitpose-plus-base")
            self._model = VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-plus-base").eval()

    def detect_eyes(self, image_pil: Image.Image, face_bbox: tuple[float, float, float, float],
                    animal_idx: int) -> list[EyePrediction]:
        self._load()
        x1, y1, x2, y2 = face_bbox
        try:
            face_box_list = [[float(x1), float(y1), float(x2), float(y2)]]
            inputs = self._processor(image_pil, boxes=[face_box_list], return_tensors="pt")
            ds_idx = torch.tensor([3])  # AP-10K
            with torch.no_grad():
                outputs = self._model(**inputs, dataset_index=ds_idx)
            pose_results = self._processor.post_process_pose_estimation(outputs, boxes=[face_box_list])
            if not pose_results or not pose_results[0]:
                return []
            person = pose_results[0][0]
            kp = person["keypoints"].numpy() if hasattr(person["keypoints"], "numpy") else np.array(person["keypoints"])
            sc = person["scores"].numpy() if hasattr(person["scores"], "numpy") else np.array(person["scores"])
            preds = []
            for idx, side in [(0, "left"), (1, "right")]:
                kx, ky = float(kp[idx][0]), float(kp[idx][1])
                conf = float(sc[idx])
                if conf < 0.2:
                    continue
                if not (x1 <= kx <= x2 and y1 <= ky <= y2):
                    continue
                preds.append(EyePrediction(
                    animal_idx=animal_idx, eye_idx=len(preds) + 1, side=side,
                    centroid=(kx, ky), confidence=conf, detector=self.name,
                ))
            return preds
        except Exception as e:
            logger.warning(f"[{self.name}] failed: {e}")
            return []


class FaceEyeYOLOv8Pose:
    """F2: face crop → YOLOv8m-pose (COCO human, 1=L_eye, 2=R_eye)."""
    def __init__(self):
        self.name = "F2_face_yolov8pose"
        self._model = None

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO("yolov8m-pose.pt")

    def detect_eyes(self, image_pil: Image.Image, face_bbox, animal_idx: int) -> list[EyePrediction]:
        self._load()
        x1, y1, x2, y2 = [int(v) for v in face_bbox]
        try:
            crop = image_pil.crop((x1, y1, x2, y2))
            results = self._model(crop, verbose=False)
            if not results or results[0].keypoints is None or len(results[0].keypoints.data) == 0:
                return []
            kp = results[0].keypoints.data[0].cpu().numpy()
            preds = []
            for idx, side in [(1, "left"), (2, "right")]:
                if idx >= kp.shape[0]:
                    continue
                kx, ky, conf = float(kp[idx][0]), float(kp[idx][1]), float(kp[idx][2])
                if conf < 0.15:
                    continue
                kx, ky = kx + x1, ky + y1
                preds.append(EyePrediction(
                    animal_idx=animal_idx, eye_idx=len(preds) + 1, side=side,
                    centroid=(kx, ky), confidence=conf, detector=self.name,
                ))
            return preds
        except Exception as e:
            logger.warning(f"[{self.name}] failed: {e}")
            return []


class FaceEyeAnatomical:
    """F3: face crop → 解剖學 prior 33% / 67% × 40%."""
    def __init__(self):
        self.name = "F3_face_anatomical"

    def detect_eyes(self, image_pil: Image.Image, face_bbox, animal_idx: int) -> list[EyePrediction]:
        x1, y1, x2, y2 = face_bbox
        fw = x2 - x1
        fh = y2 - y1
        # Cat/dog 解剖：eyes 在 face 上半（y=40% from top）, x at 33% / 67%
        left_eye = (x1 + fw * 0.33, y1 + fh * 0.40)
        right_eye = (x1 + fw * 0.67, y1 + fh * 0.40)
        return [
            EyePrediction(animal_idx=animal_idx, eye_idx=1, side="left",
                          centroid=left_eye, confidence=0.5, detector=self.name),
            EyePrediction(animal_idx=animal_idx, eye_idx=2, side="right",
                          centroid=right_eye, confidence=0.5, detector=self.name),
        ]


# =============================================================================
# Face-first pipeline orchestrator
# =============================================================================
class FaceFirstPipeline:
    """Cat → Haar / Dog → Florence-2 face → eye detector → SAM mask."""

    def __init__(self, eye_detector_id: str):
        """eye_detector_id: F1 / F2 / F3"""
        self._cat_face = CatFaceDetector()
        self._dog_face = DogFaceDetector()
        if eye_detector_id == "F1":
            self._eye = FaceEyeViTPose()
        elif eye_detector_id == "F2":
            self._eye = FaceEyeYOLOv8Pose()
        elif eye_detector_id == "F3":
            self._eye = FaceEyeAnatomical()
        else:
            raise ValueError(f"Unknown eye detector: {eye_detector_id}")
        self.detector_name = self._eye.name

    def detect(self, image_pil: Image.Image, animal_bbox: list[float],
               animal_idx: int, species: str) -> tuple[list[EyePrediction], Optional[tuple]]:
        """Return (eye_predictions, face_bbox). face_bbox=None if face miss."""
        species_lower = species.lower()
        if "cat" in species_lower:
            face_bbox = self._cat_face.detect(image_pil, animal_bbox)
        elif "dog" in species_lower:
            face_bbox = self._dog_face.detect(image_pil, animal_bbox)
        else:
            # Fallback: animal bbox 上半作為 face
            x1, y1, x2, y2 = animal_bbox
            face_bbox = (x1, y1, x2, y1 + (y2 - y1) * 0.5)

        if face_bbox is None:
            return [], None

        # Verify face_bbox ⊂ animal_bbox
        ax1, ay1, ax2, ay2 = animal_bbox
        fx1, fy1, fx2, fy2 = face_bbox
        if not (ax1 - 5 <= fx1 and fy1 >= ay1 - 5 and fx2 <= ax2 + 5 and fy2 <= ay2 + 5):
            logger.warning(f"face bbox {face_bbox} not within animal bbox {animal_bbox}")

        eyes = self._eye.detect_eyes(image_pil, face_bbox, animal_idx)
        return eyes, face_bbox


def get_face_first(eye_detector_id: str) -> FaceFirstPipeline:
    return FaceFirstPipeline(eye_detector_id)
