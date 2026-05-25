"""
Eye Ablation 方案套件。

提供 3 個眼睛 segmentation ablation 方案：
- E1: ViTPose++ AP-10K → SAM 2.1 point prompt
- E2: Grounded-SAM 2 + Florence-2 text prompt
- E3: Grounded-SAM 2 + "<species> eye" open-vocab prompt（VLPart fallback）
- E4: 保留現有 Haar baseline（在 eye_detector.py，不在此套件）

共用資料結構：EyeMaskResult
"""
from src.models.eye_ablation.common import EyeMaskResult

__all__ = ["EyeMaskResult"]
