"""
E1：ViTPose++ AP-10K → SAM 2.1 point prompt → eye mask

流程：
1. YOLOv8x-seg 給每隻動物的 bbox（reuse segmenter.py）
2. ViTPose++ on animal bbox，dataset_index=3 對應 AP-10K
3. 取 keypoint idx 0 (Left Eye) + idx 1 (Right Eye)
4. 對每個眼睛 keypoint：餵給 SAM 2.1 作 point prompt → eye mask
5. 若 keypoint confidence < 0.3，輸出 eye_side="single" + skip 該眼

模型：
- usyd-community/vitpose-plus-base（74.5 AP, 100M params, Apache-2.0）
- facebook/sam2.1-hiera-tiny（38.9M params, Apache-2.0, CPU 友善）

SAM 2 API（transformers 5.x）：
- 類別名稱：Sam2Model（非 Sam2ForImageSegmentation）
- Point prompt nesting：[[[[x, y]]]]（4 層）
- Label prompt nesting：[[[1]]]（3 層）
- post_process_masks(pred_masks, original_sizes) → list of (1, N_masks, H, W)
- 選最高 iou_scores 的 mask channel

CPU 推論估時：ViTPose++ ~5-10s/張，SAM 2 ~20-40s/眼睛點；兩眼合計約 40-90s/動物。
"""
from __future__ import annotations

import logging
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from src.models.eye_ablation.common import EyeMaskResult, compute_mask_centroid
from src.models.segmenter import AnimalDetection

logger = logging.getLogger(__name__)

# AP-10K MoE expert index
AP10K_DATASET_INDEX = 3
LEFT_EYE_IDX = 0
RIGHT_EYE_IDX = 1
MIN_KP_CONF = 0.3

SAM2_MODEL_ID = "facebook/sam2.1-hiera-tiny"
VITPOSE_MODEL_ID = "usyd-community/vitpose-plus-base"


class E1ViTPoseSAM2:
    """
    E1 ablation 方案：ViTPose++ AP-10K + SAM 2.1 point prompt。

    使用方式
    --------
    model = E1ViTPoseSAM2(device="cpu")
    results = model.infer(image_bgr, detections)
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._vitpose_model = None
        self._vitpose_processor = None
        self._sam2_model = None
        self._sam2_processor = None
        self._models_loaded = False

    def _load_models(self) -> None:
        """延遲載入 ViTPose++ 與 SAM 2.1 模型。"""
        if self._models_loaded:
            return

        logger.info("[E1] 載入 ViTPose++ model: %s", VITPOSE_MODEL_ID)
        from transformers import AutoProcessor, VitPoseForPoseEstimation  # type: ignore

        self._vitpose_processor = AutoProcessor.from_pretrained(VITPOSE_MODEL_ID)
        self._vitpose_model = VitPoseForPoseEstimation.from_pretrained(VITPOSE_MODEL_ID)
        self._vitpose_model.eval()

        logger.info("[E1] 載入 SAM 2.1 model: %s", SAM2_MODEL_ID)
        # transformers 5.x: Sam2Model + Sam2Processor
        from transformers import Sam2Model, Sam2Processor  # type: ignore

        self._sam2_processor = Sam2Processor.from_pretrained(SAM2_MODEL_ID)
        self._sam2_model = Sam2Model.from_pretrained(SAM2_MODEL_ID)
        self._sam2_model.eval()

        self._models_loaded = True
        logger.info("[E1] 模型載入完成")

    def infer(
        self,
        image_bgr: np.ndarray,
        detections: List[AnimalDetection],
    ) -> List[EyeMaskResult]:
        """
        對一張圖的所有動物執行 E1 眼睛 segmentation。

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
        pil_image = Image.fromarray(image_rgb)
        img_h, img_w = image_bgr.shape[:2]

        results: List[EyeMaskResult] = []
        for det in detections:
            eye_results = self._process_animal(pil_image, det, img_h, img_w)
            results.extend(eye_results)

        return results

    def _process_animal(
        self,
        pil_image: Image.Image,
        det: AnimalDetection,
        img_h: int,
        img_w: int,
    ) -> List[EyeMaskResult]:
        """
        對單隻動物：ViTPose++ keypoint detection → SAM 2.1 point prompt → eye mask。

        修復歷史（2026-05-25）：
        - Round 1: SAM 2 multimask 選 argmax(iou) → 選到 whole-animal mask
        - Round 2: SAM 2 改選 "eye-sized" (< 5% bbox) → 仍漏 cat/elephant 大 bbox
        - Round 3（本次）：加 bbox clipping + 嚴格 mask 過濾。Cross-modal validation
          抓到 ViTPose++ keypoint 會超出 bbox，造成 cross-animal confusion。
        """
        x1, y1, x2, y2 = det.bbox
        animal_bbox = [[x1, y1, x2, y2]]
        animal_area = max((x2 - x1) * (y2 - y1), 1.0)

        kp_left, kp_right = self._run_vitpose(pil_image, animal_bbox)

        eye_results: List[EyeMaskResult] = []

        for side, kp in [("left", kp_left), ("right", kp_right)]:
            if kp is None:
                continue
            kx, ky, kconf = kp
            if kconf < MIN_KP_CONF:
                logger.debug(
                    "[E1] animal=%d %s eye conf=%.3f < %.2f, skip",
                    det.idx, side, kconf, MIN_KP_CONF,
                )
                continue

            # **修復 Round 3**：強制 keypoint 在 bbox 內。out-of-bbox 視為信心降低不可信，
            # 標 single 帶警示。這直接消除 cross-animal confusion。
            in_bbox = (x1 <= kx <= x2) and (y1 <= ky <= y2)
            if not in_bbox:
                logger.debug(
                    "[E1] animal=%d %s eye (%.1f, %.1f) out of bbox [%.1f, %.1f, %.1f, %.1f] — skip",
                    det.idx, side, kx, ky, x1, y1, x2, y2,
                )
                # 不加結果，後續若兩眼都缺會 fallback 到 single
                continue

            mask = self._run_sam2_point(
                pil_image, kx, ky, img_h, img_w, animal_area=animal_area
            )

            # 眼睛位置就是 ViTPose 的 keypoint，centroid 用 keypoint（不從 mask 算，避免被
            # SAM 2 過大 mask 拉走中心）。mask 用 SAM2 篩選後最小的那個（near-eye-sized）。
            centroid = (float(kx), float(ky))

            eye_results.append(EyeMaskResult(
                animal_idx=det.idx,
                eye_side=side,
                mask=mask,
                centroid=centroid,
                confidence=float(kconf),
                method="E1_vitpose_sam2",
            ))

        # 若兩眼都未通過 conf 閾值，回傳 single 標記
        if not eye_results:
            hx1, hy1, hx2, hy2 = det.head_bbox or det.bbox
            cx = (hx1 + hx2) / 2.0
            cy = (hy1 + hy2) / 2.0
            eye_results.append(EyeMaskResult(
                animal_idx=det.idx,
                eye_side="single",
                mask=None,
                centroid=(cx, cy),
                confidence=0.0,
                method="E1_vitpose_sam2",
            ))

        return eye_results

    def _run_vitpose(
        self,
        pil_image: Image.Image,
        animal_bboxes: List[List[float]],
    ) -> Tuple[Optional[Tuple], Optional[Tuple]]:
        """
        執行 ViTPose++ 取得 left/right eye keypoint。

        回傳
        ----
        (kp_left, kp_right) 各為 (x, y, confidence) 或 None
        """
        try:
            dataset_index = torch.tensor([AP10K_DATASET_INDEX])
            inputs = self._vitpose_processor(
                pil_image,
                boxes=[animal_bboxes],
                return_tensors="pt",
            )
            with torch.no_grad():
                outputs = self._vitpose_model(**inputs, dataset_index=dataset_index)

            pose_results = self._vitpose_processor.post_process_pose_estimation(
                outputs,
                boxes=[animal_bboxes],
            )

            if not pose_results or not pose_results[0]:
                return None, None

            person_result = pose_results[0][0]
            keypoints = person_result.get("keypoints", None)
            scores = person_result.get("scores", None)

            if keypoints is None or scores is None:
                return None, None

            if hasattr(keypoints, "numpy"):
                kp_arr = keypoints.numpy()
            else:
                kp_arr = np.array(keypoints)

            if hasattr(scores, "numpy"):
                sc_arr = scores.numpy()
            else:
                sc_arr = np.array(scores)

            if kp_arr.shape[0] <= RIGHT_EYE_IDX:
                return None, None

            kp_left = (
                float(kp_arr[LEFT_EYE_IDX][0]),
                float(kp_arr[LEFT_EYE_IDX][1]),
                float(sc_arr[LEFT_EYE_IDX]),
            )
            kp_right = (
                float(kp_arr[RIGHT_EYE_IDX][0]),
                float(kp_arr[RIGHT_EYE_IDX][1]),
                float(sc_arr[RIGHT_EYE_IDX]),
            )
            return kp_left, kp_right

        except Exception as e:
            logger.warning("[E1] ViTPose++ 推論失敗: %s", e)
            return None, None

    def _run_sam2_point(
        self,
        pil_image: Image.Image,
        px: float,
        py: float,
        img_h: int,
        img_w: int,
        animal_area: float = 0.0,
    ) -> Optional[np.ndarray]:
        """
        以 (px, py) 為 point prompt 呼叫 SAM 2.1，回傳 **眼睛大小** 的 binary mask。

        關鍵修正（2026-05-25）：
        SAM 2 multimask output（3 個 mask）對「眼睛 point prompt」這種小目標常見的失敗：
        - idx 0 (smallest): subpart / 眼睛或更小
        - idx 1 (medium): part / 頭部
        - idx 2 (largest): whole object / 整隻動物
        若按 iou_scores.argmax()，常選到 largest（整隻動物），把 mask centroid 拉到動物中心，
        而非眼睛中心。這正是 cross-modal validation 在 image 031269/039769/041888 抓到的 bug。

        修正策略：
        1. 從 3 個 mask 中挑「眼睛大小範圍」(< 5% 動物 bbox 面積) 中**最大**的
        2. 若都超過 5%，取 3 者中**最小**（最 conservative）
        3. 仍超過動物 bbox 面積 50% 的視為失效，回 None

        SAM 2 transformers 5.x nesting：
        - input_points: [[[[x, y]]]]  (4 levels: image, object, point, coordinate)
        - input_labels: [[[1]]]       (3 levels: image, object, label)
        - pred_masks: (B, N_objects, N_masks, H_enc, W_enc)
        """
        try:
            input_points = [[[[px, py]]]]
            input_labels = [[[1]]]

            inputs = self._sam2_processor(
                pil_image,
                input_points=input_points,
                input_labels=input_labels,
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

            mask_tensor = masks_list[0]  # (1, 3, H, W)
            n_masks = mask_tensor.shape[1]

            # 計算各 mask 的面積
            candidate_areas = []
            for i in range(n_masks):
                m_i = mask_tensor[0, i].numpy().astype(bool)
                candidate_areas.append((i, m_i, int(m_i.sum())))

            # 動物 bbox 面積 × 3% 視為眼睛上限（更嚴格，從 5% 緊縮到 3%）
            eye_area_upper = animal_area * 0.03 if animal_area > 0 else float("inf")
            # 動物 bbox 面積 × 10% 視為「絕對上限」（從 50% 緊縮到 10%，cross-modal validation
            # 抓到 17000-20000 px mask 對應 ~16% bbox 仍是 body leakage）
            absolute_upper = animal_area * 0.10 if animal_area > 0 else float("inf")

            # 策略 1：眼睛大小範圍中最大（信號最強的眼睛 mask）
            within_eye = [(i, m, a) for i, m, a in candidate_areas if a <= eye_area_upper and a > 0]
            if within_eye:
                chosen = max(within_eye, key=lambda x: x[2])
            else:
                # 策略 2：都超過 3%，取最小但需 ≤ 10% absolute upper
                non_empty = [(i, m, a) for i, m, a in candidate_areas if 0 < a <= absolute_upper]
                if not non_empty:
                    # 全失敗：3 個 SAM2 mask 都太大，視為 mask 不可信
                    logger.debug("[E1] 所有 SAM2 mask 都超過 10%% bbox 視為 leak，回 None")
                    return None
                chosen = min(non_empty, key=lambda x: x[2])

            chosen_idx, chosen_mask, chosen_area = chosen

            mask_2d = chosen_mask
            if mask_2d.shape != (img_h, img_w):
                mask_2d = cv2.resize(
                    mask_2d.astype(np.uint8),
                    (img_w, img_h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)

            return mask_2d

        except Exception as e:
            logger.warning("[E1] SAM 2.1 推論失敗: %s", e)
            return None
