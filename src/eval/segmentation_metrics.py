"""
分割評估指標。

指標：
1. Mask IoU: |M_pred ∩ M_gt| / |M_pred ∪ M_gt|
2. mAP@[.5:.95]：透過 pycocotools COCOeval 計算

使用方式：
- 單一 mask IoU：compute_mask_iou(pred_mask, gt_mask)
- 批次 mIoU：compute_mean_iou(pred_masks, gt_masks)
- COCO mAP：compute_coco_map(...)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def compute_mask_iou(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> float:
    """
    計算兩個 binary mask 的 IoU。

    參數
    ----
    pred_mask : np.ndarray
        預測 mask（bool 或 0/1 整數，任意 shape）
    gt_mask : np.ndarray
        真實 mask（同 shape）

    回傳
    ----
    float
        IoU 值（0-1）。若 union = 0 則回傳 1.0（兩者均空）
    """
    pred_bool = pred_mask.astype(bool)
    gt_bool = gt_mask.astype(bool)

    intersection = np.logical_and(pred_bool, gt_bool).sum()
    union = np.logical_or(pred_bool, gt_bool).sum()

    if union == 0:
        return 1.0  # 兩者均空視為完全匹配

    return float(intersection) / float(union)


def compute_mean_iou(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
) -> Dict:
    """
    計算一批 mask 的平均 IoU（mIoU）。

    pred_masks[i] 與 gt_masks[i] 配對計算。
    長度不一致時，取較短者。

    回傳
    ----
    Dict
        {
            "miou": float,
            "per_mask_iou": List[float],
            "n_pairs": int,
        }
    """
    n = min(len(pred_masks), len(gt_masks))
    if n == 0:
        return {"miou": 0.0, "per_mask_iou": [], "n_pairs": 0}

    ious = [compute_mask_iou(pred_masks[i], gt_masks[i]) for i in range(n)]
    return {
        "miou": float(np.mean(ious)),
        "per_mask_iou": ious,
        "n_pairs": n,
    }


def compute_coco_map(
    coco_gt_path: Path,
    pred_results: List[Dict],
    iou_type: str = "segm",
) -> Optional[Dict]:
    """
    使用 pycocotools 計算 COCO mAP@[.5:.95]。

    參數
    ----
    coco_gt_path : Path
        instances_val2017.json 路徑
    pred_results : List[Dict]
        COCO 格式預測結果（含 image_id, category_id, segmentation, score）
    iou_type : str
        "segm"（mask IoU）或 "bbox"

    回傳
    ----
    Dict | None
        {
            "AP": float,
            "AP50": float,
            "AP75": float,
            "APs": float,
            "APm": float,
            "APl": float,
        }
        或 None（pycocotools 不可用時）
    """
    try:
        import json
        import tempfile

        from pycocotools.coco import COCO  # type: ignore
        from pycocotools.cocoeval import COCOeval  # type: ignore
    except ImportError:
        return None

    if not pred_results:
        return None

    coco_gt = COCO(str(coco_gt_path))

    # 寫入臨時檔
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as f:
        json.dump(pred_results, f)
        tmp_path = f.name

    try:
        coco_dt = coco_gt.loadRes(tmp_path)
        coco_eval = COCOeval(coco_gt, coco_dt, iou_type)
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        stats = coco_eval.stats
        return {
            "AP": float(stats[0]),
            "AP50": float(stats[1]),
            "AP75": float(stats[2]),
            "APs": float(stats[3]),
            "APm": float(stats[4]),
            "APl": float(stats[5]),
        }
    finally:
        import os
        os.unlink(tmp_path)


def mask_to_coco_rle(mask: np.ndarray) -> Dict:
    """
    將 binary mask 編碼為 COCO RLE 格式（供 compute_coco_map 使用）。

    參數
    ----
    mask : np.ndarray
        binary mask（H × W）

    回傳
    ----
    Dict
        COCO RLE 格式 {"counts": List[int], "size": [H, W]}
    """
    try:
        from pycocotools import mask as coco_mask  # type: ignore

        rle = coco_mask.encode(np.asfortranarray(mask.astype(np.uint8)))
        rle["counts"] = rle["counts"].decode("utf-8")
        return rle
    except ImportError:
        # Fallback：簡單的 run-length encoding
        return _simple_rle(mask)


def _simple_rle(mask: np.ndarray) -> Dict:
    """簡易 RLE 編碼（pycocotools 不可用時的備用）。"""
    h, w = mask.shape
    flat = mask.flatten(order="F").astype(np.uint8)
    counts = []
    current_val = 0
    count = 0
    for px in flat:
        if px == current_val:
            count += 1
        else:
            counts.append(count)
            current_val = 1 - current_val
            count = 1
    counts.append(count)
    return {"counts": counts, "size": [h, w]}
