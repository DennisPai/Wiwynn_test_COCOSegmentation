"""動物輪廓 instance segmentation ablation 套件（4 方案）。

C1 - YOLOv8x-seg (baseline, current production)
C2 - YOLO11x-seg (Ultralytics 最新同家族升級)
C3 - Mask2Former Swin-L (HF transformers, COCO instance SOTA challenger)
C4 - Mask R-CNN R50-FPN (torchvision, 教科書 baseline 對照)
"""
from .common import ContourResult

__all__ = ["ContourResult"]
