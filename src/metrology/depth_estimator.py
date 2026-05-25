"""Depth Anything V2 Small 推論模組。

R-C 推薦：NeurIPS 2024 SOTA monocular depth、CPU 可跑 ~2-5 秒/張、Apache-2.0 license。
HF: depth-anything/Depth-Anything-V2-Small-hf (~24.8M params, ~100MB)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"


class DepthEstimator:
    """Depth Anything V2 Small wrapper（lazy load）。"""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._pipeline: Optional[object] = None

    def _load(self):
        if self._pipeline is not None:
            return
        from transformers import pipeline
        self._pipeline = pipeline(
            task="depth-estimation",
            model=MODEL_NAME,
            device=self.device,
        )

    def estimate(self, image_path: Path | str) -> np.ndarray:
        """回傳 H × W float32 相對深度圖（值越大越近 / 視 model）。"""
        from PIL import Image
        self._load()
        image = Image.open(str(image_path)).convert("RGB")
        result = self._pipeline(image)
        depth = np.array(result["depth"]).astype(np.float32)
        return depth

    def depth_at_point(self, depth_map: np.ndarray, x: float, y: float) -> float:
        h, w = depth_map.shape
        x_int = int(np.clip(round(x), 0, w - 1))
        y_int = int(np.clip(round(y), 0, h - 1))
        return float(depth_map[y_int, x_int])
