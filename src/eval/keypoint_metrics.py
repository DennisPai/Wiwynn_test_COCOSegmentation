"""
Keypoint 評估指標（OKS）。

公式（brief §5）：
OKS = Σ exp(-d²/(2s²κ²)) δ(v>0) / Σ δ(v>0)

其中：
- d    = 預測與 GT 的歐氏距離（pixel）
- s    = 物件尺寸（sqrt(bbox area)）
- κ    = 關鍵點特定常數（眼睛 κ=0.025）
- v    = GT visibility flag（v>0 表示有 GT）
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# 眼睛 OKS 常數（COCO keypoint spec）
KAPPA_EYE: float = 0.025


def compute_oks_single(
    pred_x: float,
    pred_y: float,
    gt_x: float,
    gt_y: float,
    object_scale: float,
    kappa: float = KAPPA_EYE,
    visibility: int = 1,
) -> float:
    """
    計算單個 keypoint 的 OKS 分數。

    參數
    ----
    pred_x, pred_y : float
        預測座標
    gt_x, gt_y : float
        GT 座標
    object_scale : float
        物件尺寸（s = sqrt(bbox_area)）
    kappa : float
        關鍵點常數（眼睛 0.025）
    visibility : int
        GT visibility（0 = 不可見；1 或 2 = 可見）

    回傳
    ----
    float
        OKS 分數（0-1）
    """
    if visibility == 0:
        return 0.0

    d_sq = (pred_x - gt_x) ** 2 + (pred_y - gt_y) ** 2
    s_sq = object_scale ** 2
    kappa_sq = kappa ** 2
    denominator = 2.0 * s_sq * kappa_sq

    if denominator <= 0:
        return 0.0

    return math.exp(-d_sq / denominator)


def compute_oks_animal(
    pred_eyes: Dict,
    gt_eyes: Dict,
    bbox: List[float],
    kappa: float = KAPPA_EYE,
) -> Dict:
    """
    計算單隻動物雙眼的 OKS 分數。

    參數
    ----
    pred_eyes : Dict
        {
            "left_eye": {"x": float, "y": float},  # 或 None
            "right_eye": {"x": float, "y": float}, # 或 None
        }
    gt_eyes : Dict
        {
            "left_eye": {"x": float, "y": float, "visibility": int},  # 或 None
            "right_eye": {"x": float, "y": float, "visibility": int}, # 或 None
        }
    bbox : List[float]
        [x1, y1, x2, y2]（用於計算 object scale）
    kappa : float
        眼睛 OKS 常數

    回傳
    ----
    Dict
        {
            "left_oks": float | None,
            "right_oks": float | None,
            "mean_oks": float,
            "n_visible": int,
        }
    """
    x1, y1, x2, y2 = bbox
    object_scale = math.sqrt(max((x2 - x1) * (y2 - y1), 1.0))

    left_oks: Optional[float] = None
    right_oks: Optional[float] = None
    total_oks = 0.0
    n_visible = 0

    for side in ["left_eye", "right_eye"]:
        pred_eye = pred_eyes.get(side)
        gt_eye = gt_eyes.get(side)

        if gt_eye is None:
            continue

        vis = gt_eye.get("visibility", 1)
        if vis == 0:
            continue

        n_visible += 1

        if pred_eye is None:
            # 預測缺失 → OKS = 0
            oks = 0.0
        else:
            oks = compute_oks_single(
                pred_x=pred_eye["x"],
                pred_y=pred_eye["y"],
                gt_x=gt_eye["x"],
                gt_y=gt_eye["y"],
                object_scale=object_scale,
                kappa=kappa,
                visibility=vis,
            )

        total_oks += oks
        if side == "left_eye":
            left_oks = oks
        else:
            right_oks = oks

    mean_oks = total_oks / n_visible if n_visible > 0 else 0.0

    return {
        "left_oks": left_oks,
        "right_oks": right_oks,
        "mean_oks": mean_oks,
        "n_visible": n_visible,
    }


def compute_pixel_error(
    pred_x: float,
    pred_y: float,
    gt_x: float,
    gt_y: float,
) -> float:
    """計算預測與 GT 的 pixel 誤差（歐氏距離）。"""
    return math.sqrt((pred_x - gt_x) ** 2 + (pred_y - gt_y) ** 2)


def evaluate_with_gt(
    eye_results: List[Dict],
    gt_path: Path,
) -> Dict:
    """
    使用手標 GT 評估眼睛偵測品質。

    參數
    ----
    eye_results : List[Dict]
        eye_detector 回傳的結果列表（to_dict() 格式）
    gt_path : Path
        tests/fixtures/eye_gt.json 路徑

    回傳
    ----
    Dict
        {
            "mean_oks": float,
            "mean_pixel_error_px": float,
            "n_evaluated": int,
            "per_animal": List[Dict],
            "fallback_ratio": float,
        }
    """
    gt_path = Path(gt_path)
    if not gt_path.exists():
        return {
            "mean_oks": None,
            "mean_pixel_error_px": None,
            "n_evaluated": 0,
            "per_animal": [],
            "fallback_ratio": 0.0,
            "error": f"GT 檔案不存在：{gt_path}",
        }

    with gt_path.open("r", encoding="utf-8") as f:
        gt_data = json.load(f)

    # 建立 image_id + animal_idx 的索引
    gt_index: Dict[Tuple, Dict] = {}
    for entry in gt_data:
        key = (entry.get("image_id"), entry.get("animal_idx"))
        gt_index[key] = entry

    per_animal_results = []
    total_oks = 0.0
    total_pixel_error = 0.0
    n_evaluated = 0

    for pred in eye_results:
        image_id = pred.get("image_id")
        animal_idx = pred.get("animal_idx")
        key = (image_id, animal_idx)

        gt = gt_index.get(key)
        if gt is None:
            continue

        bbox = gt.get("bbox", [0, 0, 100, 100])

        # OKS
        oks_result = compute_oks_animal(
            pred_eyes={
                "left_eye": pred.get("left_eye"),
                "right_eye": pred.get("right_eye"),
            },
            gt_eyes={
                "left_eye": gt.get("left_eye"),
                "right_eye": gt.get("right_eye"),
            },
            bbox=bbox,
        )

        # Pixel error（對每個可見眼分別計算）
        pixel_errors = []
        for side in ["left_eye", "right_eye"]:
            pred_eye = pred.get(side)
            gt_eye = gt.get(side)
            if pred_eye and gt_eye and gt_eye.get("visibility", 1) > 0:
                err = compute_pixel_error(
                    pred_eye["x"], pred_eye["y"],
                    gt_eye["x"], gt_eye["y"],
                )
                pixel_errors.append(err)

        mean_pixel_error = (
            sum(pixel_errors) / len(pixel_errors) if pixel_errors else None
        )

        per_animal_results.append(
            {
                "image_id": image_id,
                "animal_idx": animal_idx,
                "mean_oks": oks_result["mean_oks"],
                "pixel_error_px": mean_pixel_error,
                "n_visible": oks_result["n_visible"],
            }
        )

        total_oks += oks_result["mean_oks"]
        if mean_pixel_error is not None:
            total_pixel_error += mean_pixel_error
        n_evaluated += 1

    if n_evaluated == 0:
        return {
            "mean_oks": None,
            "mean_pixel_error_px": None,
            "n_evaluated": 0,
            "per_animal": [],
            "fallback_ratio": 0.0,
        }

    # 計算 fallback 比例
    fallback_count = sum(
        1 for p in eye_results
        if p.get("method") == "heuristic"
    )
    fallback_ratio = fallback_count / len(eye_results) if eye_results else 0.0

    return {
        "mean_oks": total_oks / n_evaluated,
        "mean_pixel_error_px": total_pixel_error / n_evaluated,
        "n_evaluated": n_evaluated,
        "per_animal": per_animal_results,
        "fallback_ratio": fallback_ratio,
    }
