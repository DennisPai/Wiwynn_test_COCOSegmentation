"""
眼睛距離量測。

功能：
1. intra_animal_eye_distance  — 同一隻動物左右眼 pixel 距離
2. inter_animal_right_eye_distances — 任兩隻動物右眼之間的 pixel 距離

公式（brief §5）：
- 同一動物：d = sqrt((xL-xR)² + (yL-yR)²)
- 跨動物：  d_ij = sqrt((xRi-xRj)² + (yRi-yRj)²)，∀ i<j
- 換算：    d_cm = d_px × scale_ref_cm_per_px
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

from src.models.eye_detector import AnimalEyeResult


def _euclidean(x1: float, y1: float, x2: float, y2: float) -> float:
    """計算兩點歐氏距離。"""
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def intra_animal_eye_distance(
    eye_result: AnimalEyeResult,
    scale_ref_cm_per_px: Optional[float] = None,
) -> Optional[Dict]:
    """
    計算單隻動物左右眼距離。

    參數
    ----
    eye_result : AnimalEyeResult
        單隻動物的眼睛偵測結果
    scale_ref_cm_per_px : float, optional
        尺度換算比例（cm/px），None = 保持 pixel 單位

    回傳
    ----
    Dict | None
        {
            "type": "intra",
            "animal_idx": int,
            "class_name": str,
            "distance_px": float,
            "distance_cm": float | None,
            "unit": "px" | "cm",
            "left_eye_method": str,
            "right_eye_method": str,
            "left_eye_confidence": float,
            "right_eye_confidence": float,
        }
        或 None（缺少左眼或右眼時）
    """
    le = eye_result.left_eye
    re = eye_result.right_eye

    if le is None or re is None:
        return None

    dist_px = _euclidean(le.x, le.y, re.x, re.y)
    dist_cm: Optional[float] = None

    if scale_ref_cm_per_px is not None:
        dist_cm = dist_px * scale_ref_cm_per_px

    return {
        "type": "intra",
        "animal_idx": eye_result.animal_idx,
        "class_name": eye_result.class_name,
        "distance_px": dist_px,
        "distance_cm": dist_cm,
        "unit": "cm" if dist_cm is not None else "px",
        "left_eye_x": le.x,
        "left_eye_y": le.y,
        "right_eye_x": re.x,
        "right_eye_y": re.y,
        "left_eye_method": le.method,
        "right_eye_method": re.method,
        "left_eye_confidence": le.confidence,
        "right_eye_confidence": re.confidence,
    }


def inter_animal_right_eye_distances(
    eye_results: List[AnimalEyeResult],
    scale_ref_cm_per_px: Optional[float] = None,
) -> List[Dict]:
    """
    計算所有動物配對的右眼間距離（∀ i < j）。

    參數
    ----
    eye_results : List[AnimalEyeResult]
        所有動物的眼睛偵測結果
    scale_ref_cm_per_px : float, optional
        尺度換算比例（cm/px）

    回傳
    ----
    List[Dict]
        每筆包含：
        {
            "type": "inter",
            "animal_i": int,
            "animal_j": int,
            "class_i": str,
            "class_j": str,
            "distance_px": float,
            "distance_cm": float | None,
            "unit": "px" | "cm",
            "method_i": str,
            "method_j": str,
            "confidence_i": float,
            "confidence_j": float,
        }
    """
    records: List[Dict] = []

    n = len(eye_results)
    for i in range(n):
        for j in range(i + 1, n):
            re_i = eye_results[i].right_eye
            re_j = eye_results[j].right_eye

            # 如果任一缺少右眼，跳過
            if re_i is None or re_j is None:
                continue

            dist_px = _euclidean(re_i.x, re_i.y, re_j.x, re_j.y)
            dist_cm: Optional[float] = None
            if scale_ref_cm_per_px is not None:
                dist_cm = dist_px * scale_ref_cm_per_px

            records.append(
                {
                    "type": "inter",
                    "animal_i": eye_results[i].animal_idx,
                    "animal_j": eye_results[j].animal_idx,
                    "class_i": eye_results[i].class_name,
                    "class_j": eye_results[j].class_name,
                    "distance_px": dist_px,
                    "distance_cm": dist_cm,
                    "unit": "cm" if dist_cm is not None else "px",
                    "right_eye_x_i": re_i.x,
                    "right_eye_y_i": re_i.y,
                    "right_eye_x_j": re_j.x,
                    "right_eye_y_j": re_j.y,
                    "method_i": re_i.method,
                    "method_j": re_j.method,
                    "confidence_i": re_i.confidence,
                    "confidence_j": re_j.confidence,
                }
            )

    return records


def compute_all_distances(
    eye_results: List[AnimalEyeResult],
    scale_ref_cm_per_px: Optional[float] = None,
) -> List[Dict]:
    """
    一次計算所有距離（intra + inter）。

    回傳
    ----
    List[Dict]
        intra 和 inter 記錄的合併列表
    """
    all_records: List[Dict] = []

    # Intra（同一動物雙眼）
    for r in eye_results:
        rec = intra_animal_eye_distance(r, scale_ref_cm_per_px)
        if rec is not None:
            all_records.append(rec)

    # Inter（跨動物右眼）
    inter_records = inter_animal_right_eye_distances(eye_results, scale_ref_cm_per_px)
    all_records.extend(inter_records)

    return all_records
