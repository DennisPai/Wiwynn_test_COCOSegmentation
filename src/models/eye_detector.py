"""
動物眼睛定位模組。

策略（優先順序）：
1. OpenCV Haar Cascade（貓眼 / 狗眼）— 僅對 cat / dog 有效
2. Heuristic fallback：在 head region 的 (1/3, 1/2) 與 (2/3, 1/2) 位置
3. 每個 keypoint 標記：x, y, confidence, method

Method 標記：
- "haar_cascade" — Haar 偵測成功
- "heuristic"    — fallback 估算
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.data.animal_categories import HAAR_CAPABLE_CATEGORIES
from src.models.segmenter import AnimalDetection


@dataclass
class EyeKeypoint:
    """單個眼睛 keypoint。"""

    x: float
    y: float
    confidence: float  # 0-1
    method: str  # "haar_cascade" 或 "heuristic"
    side: str  # "left" 或 "right"（依 x 座標判定）

    def to_dict(self) -> Dict:
        return {
            "x": self.x,
            "y": self.y,
            "confidence": self.confidence,
            "method": self.method,
            "side": self.side,
        }


@dataclass
class AnimalEyeResult:
    """單隻動物的眼睛偵測結果。"""

    animal_idx: int
    class_name: str
    left_eye: Optional[EyeKeypoint]
    right_eye: Optional[EyeKeypoint]
    method: str  # 主要方法（"haar_cascade" / "heuristic"）
    warnings: List[str]  # 警告訊息（symmetry flag / anatomical flag 等）

    def to_dict(self) -> Dict:
        return {
            "animal_idx": self.animal_idx,
            "class_name": self.class_name,
            "left_eye": self.left_eye.to_dict() if self.left_eye else None,
            "right_eye": self.right_eye.to_dict() if self.right_eye else None,
            "method": self.method,
            "warnings": self.warnings,
        }


class EyeDetector:
    """
    動物眼睛定位器。

    使用混合策略：Haar cascade + heuristic fallback。
    """

    # Haar cascade 檔案名稱
    _HAAR_CAT_EYE = "haarcascade_frontalcatface.xml"
    _HAAR_EYE = "haarcascade_eye.xml"

    def __init__(
        self,
        haar_cascade_dir: Optional[Path] = None,
        min_haar_detections: int = 2,
    ):
        """
        初始化眼睛偵測器。

        參數
        ----
        haar_cascade_dir : Path, optional
            Haar cascade XML 目錄；None 使用 OpenCV 內建路徑
        min_haar_detections : int
            Haar 最少需偵測到的候選數量（< 此數值則 fallback）
        """
        self.haar_cascade_dir = haar_cascade_dir
        self.min_haar_detections = min_haar_detections

        # 延遲載入 Haar cascade
        self._cat_cascade: Optional[cv2.CascadeClassifier] = None
        self._eye_cascade: Optional[cv2.CascadeClassifier] = None
        self._cascade_loaded = False

    def _load_cascades(self) -> None:
        """載入 Haar cascade XML 檔。"""
        if self._cascade_loaded:
            return

        opencv_data = cv2.data.haarcascades  # type: ignore

        # 貓臉 cascade（用於找貓眼位置）
        cat_path = str(Path(opencv_data) / self._HAAR_CAT_EYE)
        if os.path.exists(cat_path):
            self._cat_cascade = cv2.CascadeClassifier(cat_path)

        # 通用眼睛 cascade（用於找貓狗眼）
        eye_path = str(Path(opencv_data) / self._HAAR_EYE)
        if os.path.exists(eye_path):
            self._eye_cascade = cv2.CascadeClassifier(eye_path)

        self._cascade_loaded = True

    def detect_eyes(
        self,
        image: np.ndarray,
        detection: AnimalDetection,
    ) -> AnimalEyeResult:
        """
        偵測單隻動物的雙眼。

        參數
        ----
        image : np.ndarray
            原圖（BGR，H × W × 3）
        detection : AnimalDetection
            分割結果（含 mask + bbox + head_bbox）

        回傳
        ----
        AnimalEyeResult
            左右眼 keypoint + 方法標記 + 警告
        """
        self._load_cascades()
        warnings: List[str] = []

        # 嘗試 Haar cascade（僅 cat / dog）
        if detection.class_name in HAAR_CAPABLE_CATEGORIES:
            eyes = self._detect_haar(image, detection)
            if len(eyes) >= 2:
                left_eye, right_eye = self._assign_sides(eyes[:2])
                # 對稱性驗證
                sym_warn = self._check_symmetry(left_eye, right_eye, detection)
                if sym_warn:
                    warnings.append(sym_warn)
                return AnimalEyeResult(
                    animal_idx=detection.idx,
                    class_name=detection.class_name,
                    left_eye=left_eye,
                    right_eye=right_eye,
                    method="haar_cascade",
                    warnings=warnings,
                )
            elif len(eyes) == 1:
                # 只偵測到 1 隻眼，用 heuristic 補另一隻
                known_eye = eyes[0]
                known_eye.method = "haar_cascade"
                fallback_eye = self._heuristic_fallback_one_eye(detection, known_eye)
                fallback_eye.method = "heuristic"
                left_eye, right_eye = self._assign_sides([known_eye, fallback_eye])
                warnings.append("只偵測到 1 眼，另一眼使用 heuristic fallback")
                return AnimalEyeResult(
                    animal_idx=detection.idx,
                    class_name=detection.class_name,
                    left_eye=left_eye,
                    right_eye=right_eye,
                    method="hybrid",
                    warnings=warnings,
                )

        # 全 heuristic fallback
        left_eye, right_eye = self._heuristic_fallback(detection)
        warnings.append(f"class={detection.class_name} 使用 heuristic fallback")
        return AnimalEyeResult(
            animal_idx=detection.idx,
            class_name=detection.class_name,
            left_eye=left_eye,
            right_eye=right_eye,
            method="heuristic",
            warnings=warnings,
        )

    def detect_batch(
        self,
        image: np.ndarray,
        detections: List[AnimalDetection],
    ) -> List[AnimalEyeResult]:
        """
        對一張圖的所有動物執行眼睛偵測。

        參數
        ----
        image : np.ndarray
            原圖（BGR）
        detections : List[AnimalDetection]
            分割結果列表

        回傳
        ----
        List[AnimalEyeResult]
        """
        return [self.detect_eyes(image, det) for det in detections]

    # ── Haar Cascade 偵測 ─────────────────────────────────────────────────────

    def _detect_haar(
        self,
        image: np.ndarray,
        detection: AnimalDetection,
    ) -> List[EyeKeypoint]:
        """
        在 head region 內執行 Haar cascade 眼睛偵測。
        回傳信心最高的候選清單。
        """
        hx1, hy1, hx2, hy2 = [int(v) for v in detection.head_bbox]
        # 防止越界
        h, w = image.shape[:2]
        hx1 = max(0, hx1)
        hy1 = max(0, hy1)
        hx2 = min(w, hx2)
        hy2 = min(h, hy2)

        if hx2 <= hx1 or hy2 <= hy1:
            return []

        head_crop = image[hy1:hy2, hx1:hx2]
        gray = cv2.cvtColor(head_crop, cv2.COLOR_BGR2GRAY)

        candidates: List[EyeKeypoint] = []

        # 通用眼睛 cascade
        if self._eye_cascade is not None and not self._eye_cascade.empty():
            eyes = self._eye_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(10, 10),
            )
            if len(eyes) > 0:
                for (ex, ey, ew, eh) in eyes:
                    cx = float(hx1 + ex + ew / 2)
                    cy = float(hy1 + ey + eh / 2)
                    candidates.append(
                        EyeKeypoint(x=cx, y=cy, confidence=0.75, method="haar_cascade", side="?")
                    )

        # 貓臉 cascade（找到貓臉後再推算眼睛位置）
        if detection.class_name == "cat" and self._cat_cascade is not None and not self._cat_cascade.empty():
            faces = self._cat_cascade.detectMultiScale(
                gray,
                scaleFactor=1.05,
                minNeighbors=3,
                minSize=(30, 30),
            )
            if len(faces) > 0:
                for (fx, fy, fw, fh) in faces:
                    # 眼睛通常在臉部上方 35-45%，左右各 1/3
                    eye_y = hy1 + fy + int(fh * 0.35)
                    le_x = hx1 + fx + int(fw * 0.25)
                    re_x = hx1 + fx + int(fw * 0.75)
                    candidates.append(
                        EyeKeypoint(x=float(le_x), y=float(eye_y), confidence=0.85, method="haar_cascade", side="?")
                    )
                    candidates.append(
                        EyeKeypoint(x=float(re_x), y=float(eye_y), confidence=0.85, method="haar_cascade", side="?")
                    )

        # 去重複（距離 < 10px 視為同一個）並取信心最高的 2 個
        candidates = _deduplicate_keypoints(candidates, min_dist=10.0)
        candidates.sort(key=lambda k: k.confidence, reverse=True)
        return candidates[:4]  # 最多回傳 4 個候選

    # ── Heuristic Fallback ────────────────────────────────────────────────────

    def _heuristic_fallback(
        self,
        detection: AnimalDetection,
    ) -> Tuple[EyeKeypoint, EyeKeypoint]:
        """
        Heuristic 估算雙眼位置。
        左眼 = head bbox 的 (1/3, 1/2)
        右眼 = head bbox 的 (2/3, 1/2)
        """
        hx1, hy1, hx2, hy2 = detection.head_bbox
        hx1 = max(0.0, hx1)
        hy1 = max(0.0, hy1)

        left_x = hx1 + (hx2 - hx1) / 3.0
        right_x = hx1 + 2.0 * (hx2 - hx1) / 3.0
        eye_y = hy1 + (hy2 - hy1) / 2.0

        left_eye = EyeKeypoint(
            x=left_x, y=eye_y, confidence=0.35, method="heuristic", side="left"
        )
        right_eye = EyeKeypoint(
            x=right_x, y=eye_y, confidence=0.35, method="heuristic", side="right"
        )
        return left_eye, right_eye

    def _heuristic_fallback_one_eye(
        self,
        detection: AnimalDetection,
        known_eye: EyeKeypoint,
    ) -> EyeKeypoint:
        """
        已知一眼，用 head bbox 估算對側眼。
        """
        hx1, hy1, hx2, hy2 = detection.head_bbox
        center_x = (hx1 + hx2) / 2.0
        # 對稱翻轉
        mirror_x = 2.0 * center_x - known_eye.x
        return EyeKeypoint(
            x=mirror_x,
            y=known_eye.y,
            confidence=0.30,
            method="heuristic",
            side="?",
        )

    # ── 輔助方法 ─────────────────────────────────────────────────────────────

    @staticmethod
    def _assign_sides(
        eyes: List[EyeKeypoint],
    ) -> Tuple[EyeKeypoint, EyeKeypoint]:
        """
        依 x 座標將兩個 keypoint 分配 left/right。
        x 較小的為左眼（影像座標）。
        """
        sorted_eyes = sorted(eyes, key=lambda e: e.x)
        sorted_eyes[0].side = "left"
        sorted_eyes[1].side = "right"
        return sorted_eyes[0], sorted_eyes[1]

    @staticmethod
    def _check_symmetry(
        left_eye: EyeKeypoint,
        right_eye: EyeKeypoint,
        detection: AnimalDetection,
    ) -> Optional[str]:
        """
        對稱性驗證：左右眼 y 座標差 < 0.1 × bbox 高度。
        違規回傳警告字串，正常回傳 None。
        """
        dy = abs(left_eye.y - right_eye.y)
        threshold = 0.1 * detection.bbox_height
        if dy > threshold:
            return (
                f"眼睛對稱性警告：dy={dy:.1f}px > threshold={threshold:.1f}px"
                f"（動物 #{detection.idx} {detection.class_name}）"
            )
        return None


# ── 工具函式 ─────────────────────────────────────────────────────────────────


def _deduplicate_keypoints(
    keypoints: List[EyeKeypoint],
    min_dist: float = 10.0,
) -> List[EyeKeypoint]:
    """
    去除距離過近的重複 keypoint（保留信心較高者）。
    """
    if len(keypoints) <= 1:
        return keypoints

    keypoints_sorted = sorted(keypoints, key=lambda k: k.confidence, reverse=True)
    kept: List[EyeKeypoint] = []

    for kp in keypoints_sorted:
        is_dup = False
        for k in kept:
            dist = np.sqrt((kp.x - k.x) ** 2 + (kp.y - k.y) ** 2)
            if dist < min_dist:
                is_dup = True
                break
        if not is_dup:
            kept.append(kp)

    return kept


def compute_fallback_ratio(eye_results: List[AnimalEyeResult]) -> float:
    """
    計算 heuristic fallback 比例（用於報告）。

    回傳 0-1 的比例（1=全部用 fallback）
    """
    if not eye_results:
        return 0.0
    fallback_count = sum(1 for r in eye_results if r.method == "heuristic")
    return fallback_count / len(eye_results)
