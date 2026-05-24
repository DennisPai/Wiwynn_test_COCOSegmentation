"""
distance.py 與 validator.py 單元測試。
"""
from __future__ import annotations

import math
from typing import List

import numpy as np
import pytest

from src.models.eye_detector import AnimalEyeResult, EyeKeypoint
from src.models.segmenter import AnimalDetection
from src.metrology.distance import (
    intra_animal_eye_distance,
    inter_animal_right_eye_distances,
    compute_all_distances,
    _euclidean,
)
from src.metrology.validator import (
    bbox_diagonal_reference,
    validate_eye_distance,
    validate_all,
    validation_summary,
    ValidationResult,
)


# ── Fixture 工具 ──────────────────────────────────────────────────────────────


def _make_keypoint(x: float, y: float, confidence: float = 0.8, method: str = "heuristic", side: str = "?") -> EyeKeypoint:
    return EyeKeypoint(x=x, y=y, confidence=confidence, method=method, side=side)


def _make_eye_result(
    animal_idx: int = 0,
    class_name: str = "dog",
    left_x: float = 100.0,
    left_y: float = 200.0,
    right_x: float = 200.0,
    right_y: float = 200.0,
    left_conf: float = 0.8,
    right_conf: float = 0.8,
    method: str = "heuristic",
) -> AnimalEyeResult:
    le = EyeKeypoint(x=left_x, y=left_y, confidence=left_conf, method=method, side="left")
    re = EyeKeypoint(x=right_x, y=right_y, confidence=right_conf, method=method, side="right")
    return AnimalEyeResult(
        animal_idx=animal_idx,
        class_name=class_name,
        left_eye=le,
        right_eye=re,
        method=method,
        warnings=[],
    )


def _make_detection(
    idx: int = 0,
    class_name: str = "dog",
    bbox: List[float] = None,
) -> AnimalDetection:
    if bbox is None:
        bbox = [0.0, 0.0, 400.0, 300.0]
    mask = np.zeros((480, 640), dtype=bool)
    return AnimalDetection(
        idx=idx,
        class_id=16,
        class_name=class_name,
        confidence=0.9,
        bbox=bbox,
        mask=mask,
    )


# ── 測試 _euclidean ───────────────────────────────────────────────────────────


class TestEuclidean:
    def test_zero_distance(self):
        assert _euclidean(1.0, 1.0, 1.0, 1.0) == pytest.approx(0.0)

    def test_horizontal(self):
        assert _euclidean(0.0, 0.0, 3.0, 0.0) == pytest.approx(3.0)

    def test_vertical(self):
        assert _euclidean(0.0, 0.0, 0.0, 4.0) == pytest.approx(4.0)

    def test_diagonal_3_4_5(self):
        assert _euclidean(0.0, 0.0, 3.0, 4.0) == pytest.approx(5.0)

    def test_negative_coords(self):
        assert _euclidean(-1.0, -1.0, 2.0, 3.0) == pytest.approx(5.0)


# ── 測試 intra_animal_eye_distance ───────────────────────────────────────────


class TestIntraAnimalEyeDistance:
    def test_basic_distance(self):
        result = _make_eye_result(left_x=0.0, left_y=0.0, right_x=100.0, right_y=0.0)
        rec = intra_animal_eye_distance(result)
        assert rec is not None
        assert rec["distance_px"] == pytest.approx(100.0)

    def test_diagonal_distance(self):
        result = _make_eye_result(left_x=0.0, left_y=0.0, right_x=30.0, right_y=40.0)
        rec = intra_animal_eye_distance(result)
        assert rec["distance_px"] == pytest.approx(50.0)

    def test_returns_none_without_eyes(self):
        result = AnimalEyeResult(
            animal_idx=0, class_name="dog",
            left_eye=None, right_eye=None,
            method="heuristic", warnings=[]
        )
        assert intra_animal_eye_distance(result) is None

    def test_returns_none_missing_one_eye(self):
        le = _make_keypoint(100.0, 200.0)
        result = AnimalEyeResult(
            animal_idx=0, class_name="dog",
            left_eye=le, right_eye=None,
            method="heuristic", warnings=[]
        )
        assert intra_animal_eye_distance(result) is None

    def test_type_field(self):
        result = _make_eye_result()
        rec = intra_animal_eye_distance(result)
        assert rec["type"] == "intra"

    def test_animal_idx_field(self):
        result = _make_eye_result(animal_idx=5)
        rec = intra_animal_eye_distance(result)
        assert rec["animal_idx"] == 5

    def test_scale_ref_cm(self):
        result = _make_eye_result(left_x=0.0, left_y=0.0, right_x=100.0, right_y=0.0)
        rec = intra_animal_eye_distance(result, scale_ref_cm_per_px=0.5)
        assert rec["distance_cm"] == pytest.approx(50.0)
        assert rec["unit"] == "cm"

    def test_no_scale_ref_unit_px(self):
        result = _make_eye_result()
        rec = intra_animal_eye_distance(result)
        assert rec["unit"] == "px"
        assert rec["distance_cm"] is None

    def test_method_fields_present(self):
        result = _make_eye_result(method="haar_cascade")
        rec = intra_animal_eye_distance(result)
        assert "left_eye_method" in rec
        assert "right_eye_method" in rec
        assert rec["left_eye_method"] == "haar_cascade"

    def test_confidence_fields_present(self):
        result = _make_eye_result(left_conf=0.9, right_conf=0.75)
        rec = intra_animal_eye_distance(result)
        assert rec["left_eye_confidence"] == pytest.approx(0.9)
        assert rec["right_eye_confidence"] == pytest.approx(0.75)


# ── 測試 inter_animal_right_eye_distances ────────────────────────────────────


class TestInterAnimalRightEyeDistances:
    def test_two_animals_one_pair(self):
        r0 = _make_eye_result(animal_idx=0, right_x=0.0, right_y=0.0)
        r1 = _make_eye_result(animal_idx=1, right_x=60.0, right_y=80.0)
        records = inter_animal_right_eye_distances([r0, r1])
        assert len(records) == 1
        assert records[0]["distance_px"] == pytest.approx(100.0)

    def test_three_animals_three_pairs(self):
        results = [_make_eye_result(animal_idx=i) for i in range(3)]
        records = inter_animal_right_eye_distances(results)
        assert len(records) == 3  # C(3,2)=3

    def test_four_animals_six_pairs(self):
        results = [_make_eye_result(animal_idx=i) for i in range(4)]
        records = inter_animal_right_eye_distances(results)
        assert len(records) == 6  # C(4,2)=6

    def test_type_field(self):
        r0 = _make_eye_result(animal_idx=0)
        r1 = _make_eye_result(animal_idx=1)
        records = inter_animal_right_eye_distances([r0, r1])
        for rec in records:
            assert rec["type"] == "inter"

    def test_i_always_less_than_j(self):
        results = [_make_eye_result(animal_idx=i) for i in range(3)]
        records = inter_animal_right_eye_distances(results)
        for rec in records:
            assert rec["animal_i"] < rec["animal_j"]

    def test_empty_input(self):
        records = inter_animal_right_eye_distances([])
        assert records == []

    def test_single_animal(self):
        records = inter_animal_right_eye_distances([_make_eye_result()])
        assert records == []

    def test_scale_ref_applied(self):
        r0 = _make_eye_result(animal_idx=0, right_x=0.0, right_y=0.0)
        r1 = _make_eye_result(animal_idx=1, right_x=100.0, right_y=0.0)
        records = inter_animal_right_eye_distances([r0, r1], scale_ref_cm_per_px=0.1)
        assert records[0]["distance_cm"] == pytest.approx(10.0)

    def test_missing_right_eye_skipped(self):
        r0 = _make_eye_result(animal_idx=0)
        # 讓 r1 沒有右眼
        r1 = AnimalEyeResult(
            animal_idx=1, class_name="cat",
            left_eye=_make_keypoint(100.0, 100.0),
            right_eye=None,
            method="heuristic", warnings=[]
        )
        records = inter_animal_right_eye_distances([r0, r1])
        assert records == []


# ── 測試 compute_all_distances ───────────────────────────────────────────────


class TestComputeAllDistances:
    def test_contains_intra_and_inter(self):
        r0 = _make_eye_result(animal_idx=0)
        r1 = _make_eye_result(animal_idx=1)
        records = compute_all_distances([r0, r1])
        types = {r["type"] for r in records}
        assert "intra" in types
        assert "inter" in types

    def test_total_count(self):
        # 2 隻動物：2 筆 intra + 1 筆 inter = 3
        r0 = _make_eye_result(animal_idx=0)
        r1 = _make_eye_result(animal_idx=1)
        records = compute_all_distances([r0, r1])
        assert len(records) == 3


# ── 測試 bbox_diagonal_reference ─────────────────────────────────────────────


class TestBboxDiagonalReference:
    def test_known_values(self):
        det = _make_detection(bbox=[0.0, 0.0, 300.0, 400.0])
        # 對角線 = sqrt(300²+400²) = 500
        assert bbox_diagonal_reference(det) == pytest.approx(500.0)

    def test_square_bbox(self):
        det = _make_detection(bbox=[0.0, 0.0, 100.0, 100.0])
        assert bbox_diagonal_reference(det) == pytest.approx(100.0 * math.sqrt(2))


# ── 測試 validate_eye_distance ────────────────────────────────────────────────


class TestValidateEyeDistance:
    def test_valid_detection(self):
        """眼睛距離小、對稱 → 應通過。"""
        eye_result = _make_eye_result(
            left_x=130.0, left_y=50.0,
            right_x=170.0, right_y=50.0,
        )
        det = _make_detection(bbox=[0.0, 0.0, 400.0, 300.0])
        vr = validate_eye_distance(eye_result, det)
        assert isinstance(vr, ValidationResult)
        # 雙眼距離 40px，head bbox 對角線 ~ sqrt(400²+100²) ~ 412px，0.5*412=206 >> 40 → 通過
        assert vr.anatomical_ok is True

    def test_invalid_anatomical(self):
        """眼睛距離超過 0.5×head bbox 對角線 → 解剖學不通過。"""
        # head_bbox = [0, 0, 400, 100] → diagonal ~412 → 0.5=206
        # 眼睛距離 = 500px > 206 → 不通過
        eye_result = _make_eye_result(
            left_x=0.0, left_y=50.0,
            right_x=500.0, right_y=50.0,
        )
        det = _make_detection(bbox=[0.0, 0.0, 400.0, 300.0])
        vr = validate_eye_distance(eye_result, det)
        assert vr.anatomical_ok is False

    def test_symmetry_pass(self):
        eye_result = _make_eye_result(
            left_x=100.0, left_y=100.0,
            right_x=200.0, right_y=102.0,
        )
        det = _make_detection(bbox=[0.0, 0.0, 400.0, 300.0])
        vr = validate_eye_distance(eye_result, det)
        # dy=2, threshold=30 → 通過
        assert vr.symmetry_ok is True

    def test_symmetry_fail(self):
        eye_result = _make_eye_result(
            left_x=100.0, left_y=50.0,
            right_x=200.0, right_y=200.0,
        )
        det = _make_detection(bbox=[0.0, 0.0, 200.0, 100.0])
        # dy=150, threshold=0.1*100=10 → 不對稱
        vr = validate_eye_distance(eye_result, det)
        assert vr.symmetry_ok is False

    def test_missing_eyes_invalid(self):
        result = AnimalEyeResult(
            animal_idx=0, class_name="dog",
            left_eye=None, right_eye=None,
            method="heuristic", warnings=[]
        )
        det = _make_detection()
        vr = validate_eye_distance(result, det)
        assert vr.anatomical_ok is False
        assert vr.is_valid is False

    def test_is_valid_combined(self):
        """anatomical_ok 且 symmetry_ok → is_valid True。"""
        eye_result = _make_eye_result(
            left_x=150.0, left_y=50.0,
            right_x=250.0, right_y=51.0,
        )
        det = _make_detection(bbox=[0.0, 0.0, 400.0, 300.0])
        vr = validate_eye_distance(eye_result, det)
        assert vr.is_valid == (vr.anatomical_ok and vr.symmetry_ok)

    def test_to_dict_fields(self):
        eye_result = _make_eye_result()
        det = _make_detection()
        vr = validate_eye_distance(eye_result, det)
        d = vr.to_dict()
        required_keys = {
            "animal_idx", "class_name",
            "anatomical_ok", "anatomical_message",
            "symmetry_ok", "symmetry_message",
            "is_valid",
        }
        assert required_keys.issubset(d.keys())


# ── 測試 validate_all ────────────────────────────────────────────────────────


class TestValidateAll:
    def test_returns_same_count(self):
        eye_results = [_make_eye_result(animal_idx=i) for i in range(3)]
        detections = [_make_detection(idx=i) for i in range(3)]
        results = validate_all(eye_results, detections)
        assert len(results) == 3

    def test_missing_detection_skipped(self):
        eye_results = [_make_eye_result(animal_idx=0), _make_eye_result(animal_idx=99)]
        detections = [_make_detection(idx=0)]  # 只有 idx=0 的 detection
        results = validate_all(eye_results, detections)
        assert len(results) == 1  # idx=99 被跳過


# ── 測試 validation_summary ──────────────────────────────────────────────────


class TestValidationSummary:
    def _make_vr(self, is_valid: bool, anatomical: bool = True, symmetry: bool = True) -> ValidationResult:
        return ValidationResult(
            animal_idx=0, class_name="dog",
            anatomical_ok=anatomical,
            anatomical_message="",
            symmetry_ok=symmetry,
            symmetry_message="",
            method_consistency_ok=None,
            method_consistency_message="",
            is_valid=is_valid,
        )

    def test_empty_returns_zeros(self):
        summary = validation_summary([])
        assert summary["total"] == 0
        assert summary["pass_rate"] == 0.0

    def test_all_valid(self):
        vrs = [self._make_vr(True) for _ in range(5)]
        summary = validation_summary(vrs)
        assert summary["valid"] == 5
        assert summary["pass_rate"] == pytest.approx(1.0)

    def test_mixed(self):
        vrs = [
            self._make_vr(True),
            self._make_vr(True),
            self._make_vr(False, anatomical=False),
        ]
        summary = validation_summary(vrs)
        assert summary["total"] == 3
        assert summary["valid"] == 2
        assert summary["invalid"] == 1
        assert summary["pass_rate"] == pytest.approx(2 / 3)
