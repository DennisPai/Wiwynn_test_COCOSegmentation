"""
validator.py 單元測試（R2 補強）。

測試項目：
1. eye_inside_mask_check：眼睛在 mask 內 → True
2. eye_inside_mask_check：眼睛在 mask 外 → False
3. validate_eye_distance：全 heuristic 方法 → note 欄位非 None
4. validate_eye_distance：眼睛在 mask 內 → eye_inside_mask_ok = True
5. validate_eye_distance：眼睛在 mask 外 → eye_inside_mask_ok = False + 警告訊息
"""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.metrology.validator import (
    eye_inside_mask_check,
    validate_eye_distance,
)


# ── 輔助：建立假的 AnimalEyeResult / AnimalDetection ───────────────────────


def _make_eye_keypoint(x: float, y: float, method: str = "heuristic"):
    """建立 mock EyeKeypoint。"""
    eye = MagicMock()
    eye.x = x
    eye.y = y
    eye.confidence = 0.5
    eye.method = method
    eye.side = "left"
    return eye


def _make_eye_result(le_x, le_y, re_x, re_y, method="heuristic"):
    """建立 mock AnimalEyeResult。"""
    result = MagicMock()
    result.animal_idx = 0
    result.class_name = "dog"
    result.left_eye = _make_eye_keypoint(le_x, le_y, method)
    result.right_eye = _make_eye_keypoint(re_x, re_y, method)
    return result


def _make_detection(mask: np.ndarray):
    """建立 mock AnimalDetection，含真實 mask。"""
    det = MagicMock()
    det.idx = 0
    det.class_name = "dog"
    det.mask = mask
    det.bbox_diagonal = 100.0
    det.bbox_height = 80.0
    det.bbox_width = 60.0
    # head_bbox 讓 _head_bbox_diagonal 可算
    det.head_bbox = (0, 0, 60, 27)  # 對角線 ≈ 65.8
    return det


# ── 測試 eye_inside_mask_check ───────────────────────────────────────────────


class TestEyeInsideMaskCheck:
    def test_eye_inside_mask_returns_true(self):
        """眼睛座標在 mask 內部時回傳 True。"""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[40:60, 40:60] = 1  # 20×20 的白色方塊
        assert eye_inside_mask_check(50.0, 50.0, mask) is True

    def test_eye_outside_mask_returns_false(self):
        """眼睛座標不在 mask 內時回傳 False。"""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[40:60, 40:60] = 1  # 20×20 的白色方塊
        assert eye_inside_mask_check(10.0, 10.0, mask) is False

    def test_eye_at_boundary_outside(self):
        """眼睛座標剛好在 mask 邊界外（白色方塊外）。"""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[40:60, 40:60] = 1
        # row=39, col=40 → 在 mask 外（row < 40）
        assert eye_inside_mask_check(40.0, 39.0, mask) is False

    def test_eye_out_of_image_bounds_returns_false(self):
        """眼睛座標超出圖片邊界時回傳 False。"""
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[:] = 1  # 全白
        assert eye_inside_mask_check(100.0, 100.0, mask) is False

    def test_eye_negative_coord_returns_false(self):
        """眼睛座標為負數時回傳 False。"""
        mask = np.ones((50, 50), dtype=np.uint8)
        assert eye_inside_mask_check(-1.0, -1.0, mask) is False


# ── 測試 validate_eye_distance ───────────────────────────────────────────────


class TestValidateEyeDistance:
    def _get_mask_with_eyes_inside(self, le_x, le_y, re_x, re_y):
        """建立一個覆蓋雙眼座標的 mask（200×200）。"""
        mask = np.zeros((200, 200), dtype=np.uint8)
        # 確保雙眼都在 mask 內
        xi_min = min(int(le_x), int(re_x)) - 10
        xi_max = max(int(le_x), int(re_x)) + 10
        yi_min = min(int(le_y), int(re_y)) - 10
        yi_max = max(int(le_y), int(re_y)) + 10
        xi_min = max(0, xi_min)
        yi_min = max(0, yi_min)
        xi_max = min(199, xi_max)
        yi_max = min(199, yi_max)
        mask[yi_min:yi_max, xi_min:xi_max] = 1
        return mask

    def test_heuristic_eyes_get_note(self):
        """全 heuristic 方法時，結果應有 note 欄位說明。"""
        mask = self._get_mask_with_eyes_inside(40, 50, 60, 50)
        eye_result = _make_eye_result(40, 50, 60, 50, method="heuristic")
        det = _make_detection(mask)
        result = validate_eye_distance(eye_result, det)
        assert result.note is not None
        assert "heuristic" in result.note

    def test_eyes_inside_mask_pass(self):
        """雙眼都在 mask 內時 eye_inside_mask_ok = True。"""
        mask = self._get_mask_with_eyes_inside(40, 50, 60, 50)
        eye_result = _make_eye_result(40, 50, 60, 50)
        det = _make_detection(mask)
        result = validate_eye_distance(eye_result, det)
        assert result.eye_inside_mask_ok is True
        assert "通過" in result.eye_inside_mask_message

    def test_eye_outside_mask_flag(self):
        """眼睛座標在 mask 外時 eye_inside_mask_ok = False + 警告訊息。"""
        # mask 只覆蓋 (40-70, 40-70)
        mask = np.zeros((200, 200), dtype=np.uint8)
        mask[40:70, 40:70] = 1

        # 左眼在 mask 內，右眼在 mask 外
        eye_result = _make_eye_result(50, 50, 150, 150)
        det = _make_detection(mask)
        result = validate_eye_distance(eye_result, det)

        assert result.eye_inside_mask_ok is False
        assert "超出 mask" in result.eye_inside_mask_message

    def test_all_heuristic_adds_note_to_result(self):
        """全 heuristic 驗證後 note 包含必要說明文字。"""
        mask = self._get_mask_with_eyes_inside(40, 50, 60, 50)
        eye_result = _make_eye_result(40, 50, 60, 50, method="heuristic")
        det = _make_detection(mask)
        result = validate_eye_distance(eye_result, det)
        assert result.note is not None
        assert "sanity checks may not be physically meaningful" in result.note
