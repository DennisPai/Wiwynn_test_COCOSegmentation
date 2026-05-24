"""
動物實例分割模型（YOLOv8x-seg）。

流程：
1. 載入 YOLOv8x-seg 預訓練模型（COCO 80 類）
2. 推論時過濾 YOLO_ANIMAL_CLASS_IDS（14-23）
3. 回傳每個動物的 mask / bbox / class / confidence
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.data.animal_categories import YOLO_ANIMAL_CLASS_IDS, yolo_class_to_name


@dataclass
class AnimalDetection:
    """單一動物的分割結果。"""

    # 動物序號（同一張圖內唯一）
    idx: int

    # YOLO class index（14-23）
    class_id: int

    # 類別名稱（英文）
    class_name: str

    # 信心分數（0-1）
    confidence: float

    # 邊界框 [x1, y1, x2, y2]（pixel 座標）
    bbox: List[float]

    # 二值 mask（H × W，bool array）
    mask: np.ndarray

    # 輔助：head region bbox（mask 上方 1/3）
    head_bbox: Optional[List[float]] = None

    def __post_init__(self):
        # 計算 head region bbox（用於眼睛定位）
        if self.head_bbox is None:
            self.head_bbox = self._compute_head_bbox()

    def _compute_head_bbox(self) -> List[float]:
        """
        估算頭部區域：mask 的上方 1/3 的 bounding box。
        這是 heuristic；對於仰頭 / 側身動物可能不準，
        eye_detector 會用此 bbox 再精算。
        """
        x1, y1, x2, y2 = self.bbox
        head_height = (y2 - y1) / 3.0
        return [x1, y1, x2, y1 + head_height]

    @property
    def bbox_diagonal(self) -> float:
        """bbox 對角線長度（pixel）。"""
        x1, y1, x2, y2 = self.bbox
        return float(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))

    @property
    def bbox_width(self) -> float:
        """bbox 寬度（pixel）。"""
        return float(self.bbox[2] - self.bbox[0])

    @property
    def bbox_height(self) -> float:
        """bbox 高度（pixel）。"""
        return float(self.bbox[3] - self.bbox[1])


class AnimalSegmenter:
    """
    YOLOv8x-seg 動物分割器。

    使用方式
    --------
    segmenter = AnimalSegmenter(device="cpu")
    detections = segmenter.infer(image_path)
    """

    def __init__(
        self,
        model_name: str = "yolov8x-seg.pt",
        device: str = "cpu",
        confidence_threshold: float = 0.25,
    ):
        """
        初始化分割器。

        參數
        ----
        model_name : str
            Ultralytics 模型名稱或本地路徑（會自動下載）
        device : str
            推論裝置（cpu / cuda / mps）
        confidence_threshold : float
            過濾低信心 detection 的閾值
        """
        self.model_name = model_name
        self.device = device
        self.confidence_threshold = confidence_threshold
        self._model = None  # 延遲載入

    def _load_model(self):
        """延遲載入 YOLO 模型（避免 import 時就觸發下載）。"""
        if self._model is not None:
            return

        from ultralytics import YOLO  # type: ignore

        self._model = YOLO(self.model_name)

    def infer(self, image_path: Path | str | np.ndarray) -> List[AnimalDetection]:
        """
        對單張圖片執行動物分割。

        參數
        ----
        image_path : Path | str | np.ndarray
            圖片路徑或已讀入的 BGR numpy array

        回傳
        ----
        List[AnimalDetection]
            過濾後的動物 detection 列表（信心 >= confidence_threshold）
        """
        self._load_model()

        results = self._model(
            image_path,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False,
        )

        if not results:
            return []

        result = results[0]
        return self._parse_results(result)

    def _parse_results(self, result) -> List[AnimalDetection]:
        """
        解析 YOLO 推論結果，只保留動物類別。

        參數
        ----
        result : ultralytics.engine.results.Results

        回傳
        ----
        List[AnimalDetection]
        """
        detections: List[AnimalDetection] = []

        if result.boxes is None or result.masks is None:
            return detections

        boxes = result.boxes
        masks = result.masks

        img_h, img_w = result.orig_img.shape[:2]

        # 取得 mask 的 xy 形式（已縮放到原圖尺寸）
        mask_arrays = masks.data.cpu().numpy()  # (N, H, W)

        idx_counter = 0
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())

            # 只保留動物類別
            if cls_id not in YOLO_ANIMAL_CLASS_IDS:
                continue

            conf = float(boxes.conf[i].item())
            bbox = boxes.xyxy[i].cpu().numpy().tolist()

            # 取得對應 mask（調整為原圖尺寸）
            raw_mask = mask_arrays[i]  # (H_mask, W_mask)
            # Resize mask 到原圖尺寸
            if raw_mask.shape != (img_h, img_w):
                import cv2  # type: ignore

                raw_mask = cv2.resize(
                    raw_mask.astype(np.uint8),
                    (img_w, img_h),
                    interpolation=cv2.INTER_NEAREST,
                )
            binary_mask = raw_mask > 0.5

            detection = AnimalDetection(
                idx=idx_counter,
                class_id=cls_id,
                class_name=yolo_class_to_name(cls_id),
                confidence=conf,
                bbox=bbox,
                mask=binary_mask,
            )
            detections.append(detection)
            idx_counter += 1

        return detections

    def infer_batch(
        self,
        image_paths: List[Path | str],
    ) -> Dict[str, List[AnimalDetection]]:
        """
        批次推論多張圖片。

        回傳
        ----
        Dict[str, List[AnimalDetection]]
            以圖片檔名（不含目錄）為 key 的 detection 字典
        """
        results = {}
        for img_path in image_paths:
            key = Path(img_path).name
            results[key] = self.infer(img_path)
        return results
