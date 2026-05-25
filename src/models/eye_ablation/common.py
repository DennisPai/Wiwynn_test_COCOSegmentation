"""
共用資料結構：EyeMaskResult。

所有 ablation 方案（E1/E2/E3）均輸出此結構，
讓 run_eye_ablation.py runner 統一處理。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass
class EyeMaskResult:
    """
    單眼 segmentation 結果。

    所有 ablation 方案（E1/E2/E3）輸出的統一格式。
    """

    # 對應 segmenter 的動物 index（同一張圖內唯一）
    animal_idx: int

    # "left" | "right" | "single"（側面眼物種只見一隻時用 single）
    eye_side: str

    # H × W binary mask（若方案是 keypoint-only 則為 None）
    mask: Optional[np.ndarray]

    # (x, y) mask 質心或 keypoint 座標（原圖座標）
    centroid: Tuple[float, float]

    # 信心分數（0-1）
    confidence: float

    # 方案識別碼
    method: str  # "E1_vitpose_sam2" | "E2_grounded_sam2" | "E3_vlpart"

    def to_dict(self) -> dict:
        """序列化（mask 轉為 run-length encoding 大小，避免 JSON 爆炸）。"""
        mask_info = None
        if self.mask is not None:
            nnz = int(np.count_nonzero(self.mask))
            h, w = self.mask.shape
            mask_info = {"height": h, "width": w, "nonzero_pixels": nnz}
        return {
            "animal_idx": self.animal_idx,
            "eye_side": self.eye_side,
            "mask_info": mask_info,
            "centroid": list(self.centroid),
            "confidence": round(float(self.confidence), 4),
            "method": self.method,
        }


def compute_mask_centroid(mask: np.ndarray) -> Tuple[float, float]:
    """
    計算 binary mask 的質心座標 (x, y)。

    若 mask 全為 0 則回傳 (-1, -1)。
    """
    if mask is None or not np.any(mask):
        return (-1.0, -1.0)
    ys, xs = np.where(mask > 0)
    return (float(xs.mean()), float(ys.mean()))
