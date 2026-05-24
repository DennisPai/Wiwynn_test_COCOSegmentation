"""
eye_detector 單元測試。
使用合成圖片 + mock AnimalDetection，不需要真實模型或 COCO 資料。
"""
from __future__ import annotations

from typing import List
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from src.models.eye_detector import (
    EyeDetector,
    EyeKeypoint,
    AnimalEyeResult,
    _deduplicate_keypoints,
    compute_fallback_ratio,
)
from src.models.segmenter import AnimalDetection


# ── Fixture：建立假 AnimalDetection ──────────────────────────────────────────


def _make_detection(
    idx: int = 0,
    class_name: str = "dog",
    bbox: List[float] = None,
    mask_shape: tuple = (480, 640),
) -> AnimalDetection:
    """建立用於測試的假 AnimalDetection。"""
    if bbox is None:
        bbox = [100.0, 50.0, 300.0, 400.0]

    mask = np.zeros(mask_shape, dtype=bool)
    x1, y1, x2, y2 = [int(v) for v in bbox]
    mask[y1:y2, x1:x2] = True

    return AnimalDetection(
        idx=idx,
        class_id=16,  # YOLO dog class
        class_name=class_name,
        confidence=0.9,
        bbox=bbox,
        mask=mask,
    )


def _make_rgb_image(h: int = 480, w: int = 640) -> np.ndarray:
    """建立合成 BGR 圖片。"""
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


# ── 測試 EyeKeypoint ─────────────────────────────────────────────────────────


class TestEyeKeypoint:
    def test_to_dict(self):
        kp = EyeKeypoint(x=100.0, y=200.0, confidence=0.8, method="heuristic", side="left")
        d = kp.to_dict()
        assert d["x"] == 100.0
        assert d["y"] == 200.0
        assert d["confidence"] == 0.8
        assert d["method"] == "heuristic"
        assert d["side"] == "left"


# ── 測試 EyeDetector heuristic fallback ─────────────────────────────────────


class TestEyeDetectorHeuristic:
    """測試 heuristic fallback（不需要 OpenCV Haar）。"""

    def setup_method(self):
        self.detector = EyeDetector()

    def test_heuristic_fallback_returns_two_eyes(self):
        det = _make_detection(class_name="horse")
        left, right = self.detector._heuristic_fallback(det)
        assert left is not None
        assert right is not None

    def test_heuristic_left_x_less_than_right_x(self):
        det = _make_detection(class_name="horse", bbox=[100.0, 50.0, 300.0, 400.0])
        left, right = self.detector._heuristic_fallback(det)
        assert left.x < right.x

    def test_heuristic_same_y(self):
        det = _make_detection(class_name="giraffe", bbox=[100.0, 50.0, 300.0, 400.0])
        left, right = self.detector._heuristic_fallback(det)
        assert left.y == pytest.approx(right.y)

    def test_heuristic_method_label(self):
        det = _make_detection(class_name="zebra")
        left, right = self.detector._heuristic_fallback(det)
        assert left.method == "heuristic"
        assert right.method == "heuristic"

    def test_heuristic_confidence_below_threshold(self):
        det = _make_detection(class_name="cow")
        left, right = self.detector._heuristic_fallback(det)
        # heuristic confidence 應低於 Haar（0.35 < 0.75）
        assert left.confidence < 0.5
        assert right.confidence < 0.5

    def test_heuristic_eyes_within_bbox(self):
        bbox = [100.0, 50.0, 300.0, 400.0]
        det = _make_detection(class_name="bear", bbox=bbox)
        left, right = self.detector._heuristic_fallback(det)
        # 眼睛應在 head region 內（head region = bbox 上方 1/3）
        head_y_max = det.head_bbox[3]
        assert left.y <= head_y_max + 1.0  # +1 容忍浮點
        assert right.y <= head_y_max + 1.0


# ── 測試 detect_eyes（end-to-end heuristic）─────────────────────────────────


class TestDetectEyes:
    def setup_method(self):
        self.detector = EyeDetector()

    def test_detect_returns_animal_eye_result(self):
        det = _make_detection(class_name="elephant")
        img = _make_rgb_image()
        result = self.detector.detect_eyes(img, det)
        assert isinstance(result, AnimalEyeResult)

    def test_detect_animal_idx_matches(self):
        det = _make_detection(idx=3, class_name="sheep")
        img = _make_rgb_image()
        result = self.detector.detect_eyes(img, det)
        assert result.animal_idx == 3

    def test_detect_class_name_matches(self):
        det = _make_detection(class_name="bird")
        img = _make_rgb_image()
        result = self.detector.detect_eyes(img, det)
        assert result.class_name == "bird"

    def test_detect_both_eyes_present(self):
        det = _make_detection(class_name="cow")
        img = _make_rgb_image()
        result = self.detector.detect_eyes(img, det)
        assert result.left_eye is not None
        assert result.right_eye is not None

    def test_detect_has_method(self):
        det = _make_detection(class_name="giraffe")
        img = _make_rgb_image()
        result = self.detector.detect_eyes(img, det)
        assert result.method in ("haar_cascade", "heuristic", "hybrid")

    def test_detect_heuristic_for_non_cat_dog(self):
        """非貓非狗應直接走 heuristic。"""
        det = _make_detection(class_name="elephant")
        img = _make_rgb_image()
        result = self.detector.detect_eyes(img, det)
        assert result.method == "heuristic"

    def test_detect_warnings_list(self):
        det = _make_detection(class_name="horse")
        img = _make_rgb_image()
        result = self.detector.detect_eyes(img, det)
        assert isinstance(result.warnings, list)

    def test_to_dict_structure(self):
        det = _make_detection(class_name="cow")
        img = _make_rgb_image()
        result = self.detector.detect_eyes(img, det)
        d = result.to_dict()
        assert "animal_idx" in d
        assert "left_eye" in d
        assert "right_eye" in d
        assert "method" in d
        assert "warnings" in d


# ── 測試 detect_batch ────────────────────────────────────────────────────────


class TestDetectBatch:
    def test_batch_returns_same_count(self):
        detector = EyeDetector()
        detections = [
            _make_detection(idx=0, class_name="horse"),
            _make_detection(idx=1, class_name="cow"),
            _make_detection(idx=2, class_name="sheep"),
        ]
        img = _make_rgb_image()
        results = detector.detect_batch(img, detections)
        assert len(results) == 3

    def test_batch_indices_match(self):
        detector = EyeDetector()
        detections = [_make_detection(idx=i) for i in range(4)]
        img = _make_rgb_image()
        results = detector.detect_batch(img, detections)
        for i, r in enumerate(results):
            assert r.animal_idx == i


# ── 測試 _assign_sides ───────────────────────────────────────────────────────


class TestAssignSides:
    def test_smaller_x_is_left(self):
        kp1 = EyeKeypoint(x=300.0, y=100.0, confidence=0.8, method="heuristic", side="?")
        kp2 = EyeKeypoint(x=100.0, y=100.0, confidence=0.8, method="heuristic", side="?")
        left, right = EyeDetector._assign_sides([kp1, kp2])
        assert left.x < right.x
        assert left.side == "left"
        assert right.side == "right"

    def test_same_x_assignment_deterministic(self):
        kp1 = EyeKeypoint(x=200.0, y=100.0, confidence=0.8, method="heuristic", side="?")
        kp2 = EyeKeypoint(x=200.0, y=110.0, confidence=0.7, method="heuristic", side="?")
        left, right = EyeDetector._assign_sides([kp1, kp2])
        # 應不拋出錯誤
        assert left.side == "left"
        assert right.side == "right"


# ── 測試 _check_symmetry ──────────────────────────────────────────────────────


class TestCheckSymmetry:
    def test_symmetric_eyes_no_warning(self):
        det = _make_detection(bbox=[0.0, 0.0, 200.0, 400.0])
        le = EyeKeypoint(x=50.0, y=100.0, confidence=0.8, method="heuristic", side="left")
        re = EyeKeypoint(x=150.0, y=103.0, confidence=0.8, method="heuristic", side="right")
        # dy=3, bbox_height=400, threshold=40 → 對稱
        warn = EyeDetector._check_symmetry(le, re, det)
        assert warn is None

    def test_asymmetric_eyes_warning(self):
        det = _make_detection(bbox=[0.0, 0.0, 200.0, 100.0])
        le = EyeKeypoint(x=50.0, y=10.0, confidence=0.8, method="heuristic", side="left")
        re = EyeKeypoint(x=150.0, y=80.0, confidence=0.8, method="heuristic", side="right")
        # dy=70, bbox_height=100, threshold=10 → 不對稱
        warn = EyeDetector._check_symmetry(le, re, det)
        assert warn is not None
        assert "對稱性" in warn


# ── 測試 _deduplicate_keypoints ──────────────────────────────────────────────


class TestDeduplicateKeypoints:
    def test_no_dedup_for_far_apart(self):
        kps = [
            EyeKeypoint(x=10.0, y=10.0, confidence=0.9, method="heuristic", side="?"),
            EyeKeypoint(x=200.0, y=200.0, confidence=0.8, method="heuristic", side="?"),
        ]
        result = _deduplicate_keypoints(kps, min_dist=20.0)
        assert len(result) == 2

    def test_dedup_for_close_points(self):
        kps = [
            EyeKeypoint(x=10.0, y=10.0, confidence=0.9, method="heuristic", side="?"),
            EyeKeypoint(x=11.0, y=10.0, confidence=0.7, method="heuristic", side="?"),
            EyeKeypoint(x=200.0, y=200.0, confidence=0.5, method="heuristic", side="?"),
        ]
        result = _deduplicate_keypoints(kps, min_dist=20.0)
        assert len(result) == 2  # (10,10) 和 (200,200) 應保留

    def test_dedup_keeps_highest_confidence(self):
        kps = [
            EyeKeypoint(x=10.0, y=10.0, confidence=0.4, method="heuristic", side="?"),
            EyeKeypoint(x=12.0, y=10.0, confidence=0.9, method="heuristic", side="?"),
        ]
        result = _deduplicate_keypoints(kps, min_dist=20.0)
        assert len(result) == 1
        assert result[0].confidence == 0.9

    def test_empty_input(self):
        result = _deduplicate_keypoints([], min_dist=10.0)
        assert result == []

    def test_single_keypoint(self):
        kps = [EyeKeypoint(x=10.0, y=10.0, confidence=0.8, method="heuristic", side="?")]
        result = _deduplicate_keypoints(kps, min_dist=10.0)
        assert len(result) == 1


# ── 測試 compute_fallback_ratio ──────────────────────────────────────────────


class TestComputeFallbackRatio:
    def _make_result(self, method: str) -> AnimalEyeResult:
        return AnimalEyeResult(
            animal_idx=0,
            class_name="dog",
            left_eye=None,
            right_eye=None,
            method=method,
            warnings=[],
        )

    def test_all_heuristic(self):
        results = [self._make_result("heuristic") for _ in range(4)]
        ratio = compute_fallback_ratio(results)
        assert ratio == pytest.approx(1.0)

    def test_no_heuristic(self):
        results = [self._make_result("haar_cascade") for _ in range(3)]
        ratio = compute_fallback_ratio(results)
        assert ratio == pytest.approx(0.0)

    def test_mixed(self):
        results = [
            self._make_result("haar_cascade"),
            self._make_result("heuristic"),
            self._make_result("heuristic"),
        ]
        ratio = compute_fallback_ratio(results)
        assert ratio == pytest.approx(2 / 3)

    def test_empty_list(self):
        assert compute_fallback_ratio([]) == 0.0
