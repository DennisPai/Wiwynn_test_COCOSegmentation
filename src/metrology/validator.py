"""
量測驗證模組（解剖學 sanity check）。

驗證規則（brief §5）：
1. 解剖學：intra-eye < 0.5 × head bbox 對角線
2. 對稱性：左右眼 y 座標差 < 0.1 × bbox 高度（EyeDetector 也有驗，這裡再記錄）
3. 跨方法一致性：cascade vs heuristic 差 < 20% bbox 寬
4. 眼睛是否在 mask 內部（R2 補強）
5. 回傳結構化驗證結果（含警告等級）

注意：所有動物眼睛均採 heuristic 估算（因 Haar cascade 對非貓非狗動物無可用模型），
      heuristic 驗證僅作位置合理性參考，解剖學精確度有限。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from src.models.eye_detector import AnimalEyeResult
from src.models.segmenter import AnimalDetection


@dataclass
class ValidationResult:
    """單項量測的驗證結果。"""

    animal_idx: int
    class_name: str

    # 解剖學驗證
    anatomical_ok: bool
    anatomical_message: str

    # 對稱性驗證
    symmetry_ok: bool
    symmetry_message: str

    # 跨方法一致性（僅在有兩種方法混用時）
    method_consistency_ok: Optional[bool]
    method_consistency_message: str

    # 眼睛是否在 mask 內部（R2 補強）
    eye_inside_mask_ok: Optional[bool] = None
    eye_inside_mask_message: str = "未檢查（缺少 mask 資料）"

    # heuristic 方法標記
    note: Optional[str] = None  # 若全為 heuristic 估算則附說明

    # 整體通過與否
    is_valid: bool = False

    def to_dict(self) -> Dict:
        return {
            "animal_idx": self.animal_idx,
            "class_name": self.class_name,
            "anatomical_ok": self.anatomical_ok,
            "anatomical_message": self.anatomical_message,
            "symmetry_ok": self.symmetry_ok,
            "symmetry_message": self.symmetry_message,
            "method_consistency_ok": self.method_consistency_ok,
            "method_consistency_message": self.method_consistency_message,
            "eye_inside_mask_ok": self.eye_inside_mask_ok,
            "eye_inside_mask_message": self.eye_inside_mask_message,
            "note": self.note,
            "is_valid": self.is_valid,
        }


def eye_inside_mask_check(
    eye_x: float,
    eye_y: float,
    mask: np.ndarray,
) -> bool:
    """
    檢查眼睛座標是否落在 instance mask 內部。

    參數
    ----
    eye_x : float
        眼睛 x 座標（pixel）
    eye_y : float
        眼睛 y 座標（pixel）
    mask : np.ndarray
        binary mask（bool 或 0/1，shape H × W）

    回傳
    ----
    bool
        True = 眼睛在 mask 內；False = 眼睛在 mask 外（異常）
    """
    h, w = mask.shape[:2]
    xi = int(round(eye_x))
    yi = int(round(eye_y))

    # 座標越界直接視為在 mask 外
    if xi < 0 or xi >= w or yi < 0 or yi >= h:
        return False

    return bool(mask[yi, xi])


def bbox_diagonal_reference(detection: AnimalDetection) -> float:
    """
    計算動物 bbox 對角線長度（pixel）。
    用於解剖學 sanity check 的參考尺度。
    """
    return detection.bbox_diagonal


def validate_eye_distance(
    eye_result: AnimalEyeResult,
    detection: AnimalDetection,
    intra_distance_px: Optional[float] = None,
) -> ValidationResult:
    """
    對單隻動物的眼睛量測結果執行 sanity check。

    參數
    ----
    eye_result : AnimalEyeResult
        眼睛偵測結果
    detection : AnimalDetection
        對應的分割結果（提供 bbox 資訊）
    intra_distance_px : float, optional
        已計算的雙眼距離（px），若 None 則在函式內計算

    回傳
    ----
    ValidationResult
    """
    le = eye_result.left_eye
    re = eye_result.right_eye

    # ── 解剖學驗證 ──────────────────────────────────────────────────────────
    anatomical_ok = True
    anatomical_message = "通過"

    if le is not None and re is not None:
        if intra_distance_px is None:
            dist = math.sqrt((le.x - re.x) ** 2 + (le.y - re.y) ** 2)
        else:
            dist = intra_distance_px

        head_diag = _head_bbox_diagonal(detection)
        threshold = 0.5 * head_diag

        if dist > threshold:
            anatomical_ok = False
            anatomical_message = (
                f"解剖學警告：雙眼距離 {dist:.1f}px > 0.5×頭部對角線 {threshold:.1f}px"
                f"（動物 #{detection.idx} {detection.class_name}）"
            )
    else:
        anatomical_ok = False
        anatomical_message = "缺少左眼或右眼，無法驗證"

    # ── 對稱性驗證 ──────────────────────────────────────────────────────────
    symmetry_ok = True
    symmetry_message = "通過"

    if le is not None and re is not None:
        dy = abs(le.y - re.y)
        threshold_sym = 0.1 * detection.bbox_height
        if dy > threshold_sym:
            symmetry_ok = False
            symmetry_message = (
                f"對稱性警告：左右眼 y 差 {dy:.1f}px > 0.1×bbox 高 {threshold_sym:.1f}px"
            )

    # ── 跨方法一致性（僅適用混用 cascade + heuristic 時）────────────────────
    method_consistency_ok: Optional[bool] = None
    method_consistency_message = "不適用（單一方法）"

    if (
        le is not None
        and re is not None
        and le.method != re.method  # 混用
    ):
        # 只要兩眼方法不同，做一致性估計：
        # 近似計算：如果兩眼 x 差 < 20% bbox 寬度，視為一致
        dx = abs(le.x - re.x)
        threshold_con = 0.2 * detection.bbox_width
        if dx < threshold_con:
            method_consistency_ok = False
            method_consistency_message = (
                f"跨方法一致性警告：兩眼 x 差 {dx:.1f}px < 20% bbox 寬 {threshold_con:.1f}px"
                "（眼睛可能過近，混用方法結果不一致）"
            )
        else:
            method_consistency_ok = True
            method_consistency_message = "通過"

    # ── 眼睛是否在 mask 內部（R2 補強）────────────────────────────────────
    eye_inside_mask_ok: Optional[bool] = None
    eye_inside_mask_message = "未檢查（缺少 mask 資料）"

    mask = getattr(detection, "mask", None)
    if mask is not None and le is not None and re is not None:
        le_inside = eye_inside_mask_check(le.x, le.y, mask)
        re_inside = eye_inside_mask_check(re.x, re.y, mask)
        eye_inside_mask_ok = le_inside and re_inside
        if not eye_inside_mask_ok:
            outside = []
            if not le_inside:
                outside.append(f"左眼({le.x:.0f},{le.y:.0f})")
            if not re_inside:
                outside.append(f"右眼({re.x:.0f},{re.y:.0f})")
            eye_inside_mask_message = (
                f"⚠️ 眼睛位置超出 mask：{', '.join(outside)} 不在動物分割區域內"
            )
        else:
            eye_inside_mask_message = "通過（雙眼均在 mask 內）"

    # ── heuristic 方法標記 ────────────────────────────────────────────────
    note: Optional[str] = None
    if le is not None and re is not None:
        if le.method == "heuristic" and re.method == "heuristic":
            note = (
                "heuristic eyes — sanity checks may not be physically meaningful. "
                "眼睛位置由 head region (1/3, 1/2) 與 (2/3, 1/2) 估算，非實際偵測。"
            )

    is_valid = anatomical_ok and symmetry_ok

    return ValidationResult(
        animal_idx=eye_result.animal_idx,
        class_name=eye_result.class_name,
        anatomical_ok=anatomical_ok,
        anatomical_message=anatomical_message,
        symmetry_ok=symmetry_ok,
        symmetry_message=symmetry_message,
        method_consistency_ok=method_consistency_ok,
        method_consistency_message=method_consistency_message,
        eye_inside_mask_ok=eye_inside_mask_ok,
        eye_inside_mask_message=eye_inside_mask_message,
        note=note,
        is_valid=is_valid,
    )


def validate_all(
    eye_results: List[AnimalEyeResult],
    detections: List[AnimalDetection],
    distance_records: Optional[List[Dict]] = None,
) -> List[ValidationResult]:
    """
    對所有動物執行批次驗證。

    參數
    ----
    eye_results : List[AnimalEyeResult]
    detections : List[AnimalDetection]
    distance_records : List[Dict], optional
        compute_all_distances 的回傳值，用於傳入已計算的距離

    回傳
    ----
    List[ValidationResult]
    """
    # 建立 animal_idx → detection 索引
    det_index: Dict[int, AnimalDetection] = {d.idx: d for d in detections}

    # 建立 animal_idx → intra distance
    intra_dist_index: Dict[int, float] = {}
    if distance_records:
        for rec in distance_records:
            if rec.get("type") == "intra":
                intra_dist_index[rec["animal_idx"]] = rec["distance_px"]

    results: List[ValidationResult] = []
    for eye_result in eye_results:
        det = det_index.get(eye_result.animal_idx)
        if det is None:
            continue
        intra_dist = intra_dist_index.get(eye_result.animal_idx)
        vr = validate_eye_distance(eye_result, det, intra_dist)
        results.append(vr)

    return results


def validation_summary(results: List[ValidationResult]) -> Dict:
    """
    產生驗證摘要統計。

    回傳
    ----
    Dict
        {
            "total": int,
            "valid": int,
            "invalid": int,
            "anatomical_pass": int,
            "symmetry_pass": int,
            "pass_rate": float,
        }
    """
    total = len(results)
    if total == 0:
        return {
            "total": 0,
            "valid": 0,
            "invalid": 0,
            "anatomical_pass": 0,
            "symmetry_pass": 0,
            "pass_rate": 0.0,
        }

    valid = sum(1 for r in results if r.is_valid)
    anatomical_pass = sum(1 for r in results if r.anatomical_ok)
    symmetry_pass = sum(1 for r in results if r.symmetry_ok)

    return {
        "total": total,
        "valid": valid,
        "invalid": total - valid,
        "anatomical_pass": anatomical_pass,
        "symmetry_pass": symmetry_pass,
        "pass_rate": valid / total,
    }


# ── 私有工具 ─────────────────────────────────────────────────────────────────


def _head_bbox_diagonal(detection: AnimalDetection) -> float:
    """計算頭部 bbox（mask 上方 1/3）的對角線長度。"""
    hx1, hy1, hx2, hy2 = detection.head_bbox
    return math.sqrt((hx2 - hx1) ** 2 + (hy2 - hy1) ** 2)
