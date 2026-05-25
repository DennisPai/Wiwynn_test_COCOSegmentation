"""ContourResult — 4 個方案統一輸出資料結構。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class ContourResult:
    """單一動物的輪廓 segmentation 結果（一個 ablation method 一張圖一隻動物）。"""

    animal_idx: int               # 動物序號（同一張圖內唯一）
    class_id: int                 # COCO class index（動物 14-23）
    class_name: str               # 類別名（"dog", "cat" 等）
    confidence: float             # 偵測信心 0-1
    bbox: List[float]             # [x1, y1, x2, y2] pixel 座標
    mask: Optional[np.ndarray]    # H × W bool array；某些方案可能沒 mask 只 bbox
    method: str                   # "C1_yolov8x_seg" | "C2_yolo11x_seg" | "C3_mask2former" | "C4_mask_rcnn"

    @property
    def bbox_width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def bbox_height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])

    @property
    def mask_area(self) -> int:
        return int(self.mask.sum()) if self.mask is not None else 0
