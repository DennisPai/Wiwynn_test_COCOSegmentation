"""
E2：Grounded-SAM 2 + Florence-2 text prompt → eye mask

流程：
1. YOLOv8x-seg 給每隻動物的 bbox + class_name（如 "dog"）
2. 對每隻動物 crop bbox，餵給 Florence-2 with prompt
   "<CAPTION_TO_PHRASE_GROUNDING><and>left eye<and>right eye"
3. 取出 left/right eye 的 bbox（座標換算回原圖）
4. 把 bbox 餵給 SAM 2.1 作 box prompt → eye mask
5. 若 Florence-2 沒輸出某隻眼（bbox 不存在或信心低），標 eye_side="single"

模型：
- microsoft/Florence-2-large（770M, MIT）
- facebook/sam2.1-hiera-tiny（38.9M params, Apache-2.0）

Notes：
- Florence-2 的 CAPTION_TO_PHRASE_GROUNDING 任務用 <and> 分隔多個 phrase
- 若 Florence-2 回傳 bboxes 數量不符，以最接近中心的作左右指派
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from src.models.eye_ablation.common import EyeMaskResult, compute_mask_centroid
from src.models.segmenter import AnimalDetection

logger = logging.getLogger(__name__)

FLORENCE2_MODEL_ID = "microsoft/Florence-2-large"
SAM2_MODEL_ID = "facebook/sam2.1-hiera-tiny"

# Florence-2 task token for phrase grounding
GROUNDING_TASK = "<CAPTION_TO_PHRASE_GROUNDING>"

# Minimum bounding box area (px^2) to accept Florence-2 result
MIN_BBOX_AREA = 16  # 4×4 px minimum


class E2GroundedSAM2:
    """
    E2 ablation 方案：Florence-2 phrase grounding + SAM 2.1 box prompt。

    使用方式
    --------
    model = E2GroundedSAM2(device="cpu")
    results = model.infer(image_bgr, detections)
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._florence_model = None
        self._florence_processor = None
        self._sam2_model = None
        self._sam2_processor = None
        self._models_loaded = False

    def _load_models(self) -> None:
        """延遲載入 Florence-2 與 SAM 2.1 模型。"""
        if self._models_loaded:
            return

        logger.info("[E2] 載入 Florence-2 model: %s", FLORENCE2_MODEL_ID)
        from transformers import AutoModelForCausalLM, AutoProcessor  # type: ignore

        self._florence_processor = AutoProcessor.from_pretrained(
            FLORENCE2_MODEL_ID, trust_remote_code=True
        )
        self._florence_model = AutoModelForCausalLM.from_pretrained(
            FLORENCE2_MODEL_ID,
            trust_remote_code=True,
            dtype=torch.float32,
        )
        self._florence_model.eval()

        logger.info("[E2] 載入 SAM 2.1 model: %s", SAM2_MODEL_ID)
        # transformers 5.x: Sam2Model + Sam2Processor
        from transformers import Sam2Model, Sam2Processor  # type: ignore

        self._sam2_processor = Sam2Processor.from_pretrained(SAM2_MODEL_ID)
        self._sam2_model = Sam2Model.from_pretrained(SAM2_MODEL_ID)
        self._sam2_model.eval()

        self._models_loaded = True
        logger.info("[E2] 模型載入完成")

    def infer(
        self,
        image_bgr: np.ndarray,
        detections: List[AnimalDetection],
    ) -> List[EyeMaskResult]:
        """
        對一張圖的所有動物執行 E2 眼睛 segmentation。

        參數
        ----
        image_bgr : np.ndarray
            原圖（BGR，H × W × 3）
        detections : List[AnimalDetection]
            YOLOv8x-seg 輸出的動物 detection 列表

        回傳
        ----
        List[EyeMaskResult]
        """
        self._load_models()

        if not detections:
            return []

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_full = Image.fromarray(image_rgb)
        img_h, img_w = image_bgr.shape[:2]

        results: List[EyeMaskResult] = []
        for det in detections:
            eye_results = self._process_animal(pil_full, det, img_h, img_w)
            results.extend(eye_results)

        return results

    def _process_animal(
        self,
        pil_full: Image.Image,
        det: AnimalDetection,
        img_h: int,
        img_w: int,
    ) -> List[EyeMaskResult]:
        """
        對單隻動物：Florence-2 找 left/right eye bbox → SAM 2.1 box prompt → mask。
        """
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(img_w, x2)
        y2 = min(img_h, y2)

        if x2 <= x1 or y2 <= y1:
            return self._fallback_single(det)

        # Crop 動物 ROI，並調整為正方形（Florence-2 DaViT 需要正方形輸入）
        raw_crop = pil_full.crop((x1, y1, x2, y2))
        crop_w = x2 - x1
        crop_h = y2 - y1
        # Pad to square with black background
        sq_size = max(crop_w, crop_h)
        crop_pil = Image.new("RGB", (sq_size, sq_size), (0, 0, 0))
        crop_pil.paste(raw_crop, (0, 0))

        # Florence-2 phrase grounding: find "left eye" and "right eye"
        grounding_text = f"{GROUNDING_TASK}left eye<and>right eye"
        florence_bboxes = self._run_florence2(crop_pil, grounding_text, sq_size, sq_size)

        # 轉換 crop 座標回原圖座標
        eye_boxes_original = []
        for (ex1, ey1, ex2, ey2, phrase) in florence_bboxes:
            ox1 = x1 + ex1
            oy1 = y1 + ey1
            ox2 = x1 + ex2
            oy2 = y1 + ey2
            eye_boxes_original.append((ox1, oy1, ox2, oy2, phrase))

        if not eye_boxes_original:
            return self._fallback_single(det)

        # 指派左右眼（依 x 座標中心判定）
        assigned = self._assign_eye_sides(eye_boxes_original, x1, x2)

        eye_results: List[EyeMaskResult] = []
        for side, box in assigned.items():
            if box is None:
                continue
            bx1, by1, bx2, by2 = box
            # bbox 面積過小則跳過
            if (bx2 - bx1) * (by2 - by1) < MIN_BBOX_AREA:
                continue

            mask = self._run_sam2_box(pil_full, bx1, by1, bx2, by2, img_h, img_w)

            if mask is not None:
                centroid = compute_mask_centroid(mask)
            else:
                centroid = (float((bx1 + bx2) / 2), float((by1 + by2) / 2))

            eye_results.append(EyeMaskResult(
                animal_idx=det.idx,
                eye_side=side,
                mask=mask,
                centroid=centroid,
                confidence=0.7,  # Florence-2 沒有直接的 per-phrase confidence
                method="E2_grounded_sam2",
            ))

        if not eye_results:
            return self._fallback_single(det)

        return eye_results

    def _run_florence2(
        self,
        crop_pil: Image.Image,
        text: str,
        crop_w: int = 0,
        crop_h: int = 0,
    ) -> List[Tuple[float, float, float, float, str]]:
        """
        呼叫 Florence-2 CAPTION_TO_PHRASE_GROUNDING。
        crop_pil 必須為正方形（Florence-2 DaViT 限制）。

        回傳
        ----
        List of (x1, y1, x2, y2, phrase) in crop 座標系
        """
        try:
            inputs = self._florence_processor(
                text=text,
                images=crop_pil,
                return_tensors="pt",
            )

            with torch.no_grad():
                generated_ids = self._florence_model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=128,
                    num_beams=1,
                    do_sample=False,
                )

            generated_text = self._florence_processor.batch_decode(
                generated_ids, skip_special_tokens=False
            )[0]

            # post_process_generation 解析 Florence-2 output
            parsed = self._florence_processor.post_process_generation(
                generated_text,
                task=GROUNDING_TASK,
                image_size=(crop_pil.height, crop_pil.width),
            )

            # parsed 格式：{"<CAPTION_TO_PHRASE_GROUNDING>": {"bboxes": [...], "labels": [...]}}
            task_result = parsed.get(GROUNDING_TASK, {})
            bboxes = task_result.get("bboxes", [])
            labels = task_result.get("labels", [])

            results = []
            for bbox, label in zip(bboxes, labels):
                if len(bbox) == 4:
                    x1, y1, x2, y2 = bbox
                    results.append((float(x1), float(y1), float(x2), float(y2), str(label)))

            return results

        except Exception as e:
            logger.warning("[E2] Florence-2 推論失敗: %s", e)
            return []

    def _assign_eye_sides(
        self,
        eye_boxes: List[Tuple[float, float, float, float, str]],
        animal_x1: int,
        animal_x2: int,
    ) -> dict:
        """
        指派左右眼。

        策略：
        1. 若 label 直接含 "left"/"right" 字串，優先用 label
        2. 否則依 x 座標中心：較小者為 left，較大者為 right
        """
        result = {"left": None, "right": None}

        if not eye_boxes:
            return result

        # 先嘗試 label-based 指派
        label_assigned = {"left": None, "right": None}
        unassigned = []
        for box in eye_boxes:
            bx1, by1, bx2, by2, phrase = box
            p_lower = phrase.lower()
            if "left" in p_lower and label_assigned["left"] is None:
                label_assigned["left"] = (bx1, by1, bx2, by2)
            elif "right" in p_lower and label_assigned["right"] is None:
                label_assigned["right"] = (bx1, by1, bx2, by2)
            else:
                unassigned.append((bx1, by1, bx2, by2))

        # 填入 label-based 結果
        if label_assigned["left"] or label_assigned["right"]:
            result.update(label_assigned)
            # 補未指派的到空缺
            for box in unassigned:
                bx1, by1, bx2, by2 = box
                cx = (bx1 + bx2) / 2.0
                if result["left"] is None:
                    result["left"] = (bx1, by1, bx2, by2)
                elif result["right"] is None:
                    result["right"] = (bx1, by1, bx2, by2)
            return result

        # Fallback：x 座標排序
        all_boxes = [(b[0], b[1], b[2], b[3]) for b in eye_boxes]
        all_boxes.sort(key=lambda b: (b[0] + b[2]) / 2.0)
        if len(all_boxes) >= 2:
            result["left"] = all_boxes[0]
            result["right"] = all_boxes[1]
        elif len(all_boxes) == 1:
            cx_animal = (animal_x1 + animal_x2) / 2.0
            bx1, by1, bx2, by2 = all_boxes[0]
            cx_box = (bx1 + bx2) / 2.0
            side = "left" if cx_box < cx_animal else "right"
            result[side] = all_boxes[0]

        return result

    def _run_sam2_box(
        self,
        pil_image: Image.Image,
        bx1: float,
        by1: float,
        bx2: float,
        by2: float,
        img_h: int,
        img_w: int,
    ) -> Optional[np.ndarray]:
        """
        以 bbox [bx1, by1, bx2, by2] 作為 box prompt 呼叫 SAM 2.1。

        SAM 2 transformers 5.x nesting：
        - input_boxes: [[[x1, y1, x2, y2]]] (3 levels: image, box, coordinate)
        - pred_masks: (B, N_objects, N_masks, H_enc, W_enc)
        - post_process_masks 回傳 list of (N_objects, N_masks, H_orig, W_orig)

        回傳
        ----
        np.ndarray (H × W bool) 或 None
        """
        try:
            # 3-level nesting for boxes
            input_boxes = [[[bx1, by1, bx2, by2]]]

            inputs = self._sam2_processor(
                pil_image,
                input_boxes=input_boxes,
                return_tensors="pt",
            )

            with torch.no_grad():
                outputs = self._sam2_model(**inputs)

            masks_list = self._sam2_processor.post_process_masks(
                outputs.pred_masks,
                inputs["original_sizes"],
            )

            if not masks_list or masks_list[0] is None:
                return None

            # masks_list[0]: (N_objects, N_masks, H, W) — N_objects=1, N_masks=3
            mask_tensor = masks_list[0]  # (1, 3, H, W)
            iou_scores = outputs.iou_scores[0, 0]  # (3,)
            best_idx = int(iou_scores.argmax().item())
            mask_2d = mask_tensor[0, best_idx].numpy().astype(bool)

            if mask_2d.shape != (img_h, img_w):
                mask_2d = cv2.resize(
                    mask_2d.astype(np.uint8),
                    (img_w, img_h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)

            return mask_2d

        except Exception as e:
            logger.warning("[E2] SAM 2.1 box prompt 推論失敗: %s", e)
            return None

    def _fallback_single(self, det: AnimalDetection) -> List[EyeMaskResult]:
        """回傳 single 標記（Florence-2 完全無輸出時）。"""
        hx1, hy1, hx2, hy2 = det.head_bbox or det.bbox
        cx = (hx1 + hx2) / 2.0
        cy = (hy1 + hy2) / 2.0
        return [EyeMaskResult(
            animal_idx=det.idx,
            eye_side="single",
            mask=None,
            centroid=(cx, cy),
            confidence=0.0,
            method="E2_grounded_sam2",
        )]
