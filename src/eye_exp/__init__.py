"""Eye detection experiment — 16 combinations ablation.

8 detectors × 2 SAM variants = 16 combos:

Detectors:
- D1 ViTPose++ AP-10K base (HF: usyd-community/vitpose-plus-base)
- D2 ViTPose++ AP-10K large (HF: usyd-community/vitpose-plus-large)
- D3 YOLOv8m-pose (Ultralytics, COCO human keypoint — animal transfer)
- D4 Florence-2 "eye" prompt
- D5 Florence-2 "animal eye" prompt
- D6 Florence-2 "<species> eye" prompt
- D7 Florence-2 "left eye<and>right eye" prompt
- D8 Haar cascade (cat frontal face, dog n/a)

SAM:
- S1 SAM 2.1 hiera tiny
- S2 MobileSAM
"""
from .common import EyePrediction

__all__ = ["EyePrediction"]
