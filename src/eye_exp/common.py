"""Eye experiment common types."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class EyePrediction:
    """單個眼睛預測（centroid + optional bbox + optional mask）。"""
    animal_idx: int            # which animal in the image (YOLO 順序)
    eye_idx: int               # 1, 2, 3... unique within image
    side: str                  # "left" | "right" | "single"
    centroid: tuple[float, float]  # (x, y) pixel
    bbox: Optional[tuple[float, float, float, float]] = None  # x1,y1,x2,y2
    mask: Optional[np.ndarray] = None    # H × W bool
    confidence: float = 0.0
    detector: str = ""         # "D1_vitpose_base" etc
    sam: str = ""              # "S1_sam2_tiny" / "S2_mobilesam" / "none"


@dataclass
class ImageResult:
    """單張圖的全部 eye predictions."""
    image_id: str
    image_path: str
    n_animals_detected: int    # YOLO 偵測到的動物數
    predictions: list[EyePrediction] = field(default_factory=list)
    detector_time_s: float = 0.0
    sam_time_s: float = 0.0
    total_time_s: float = 0.0
    error: Optional[str] = None
