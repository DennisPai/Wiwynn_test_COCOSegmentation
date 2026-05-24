"""
coco_loader 單元測試。
使用 mock annotation 資料，不需要真實 COCO 資料集。
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from src.data.animal_categories import ANIMAL_IDS, ANIMAL_ID_SET
from src.data.coco_loader import (
    filter_multi_animal_images,
    load_instances,
    save_selected_images_csv,
)


# ── Fixture：建立假 annotation 檔 ───────────────────────────────────────────


def _make_mock_annotation(tmp_path: Path) -> Path:
    """建立最小化 COCO annotation JSON，供各測試使用。"""
    data = {
        "images": [
            {"id": 1, "file_name": "000001.jpg", "width": 640, "height": 480},
            {"id": 2, "file_name": "000002.jpg", "width": 1280, "height": 720},
            {"id": 3, "file_name": "000003.jpg", "width": 640, "height": 480},
            {"id": 4, "file_name": "000004.jpg", "width": 800, "height": 600},
        ],
        "annotations": [
            # 圖片 1：3 隻動物（dog × 1 + cat × 2）→ 應入選
            {"id": 1, "image_id": 1, "category_id": 18, "segmentation": [], "area": 100, "bbox": [10, 10, 50, 50], "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 17, "segmentation": [], "area": 90, "bbox": [60, 10, 50, 50], "iscrowd": 0},
            {"id": 3, "image_id": 1, "category_id": 17, "segmentation": [], "area": 80, "bbox": [120, 10, 50, 50], "iscrowd": 0},
            # 圖片 2：2 隻動物（horse × 2）→ 應入選
            {"id": 4, "image_id": 2, "category_id": 19, "segmentation": [], "area": 500, "bbox": [0, 0, 100, 200], "iscrowd": 0},
            {"id": 5, "image_id": 2, "category_id": 19, "segmentation": [], "area": 480, "bbox": [200, 0, 100, 200], "iscrowd": 0},
            # 圖片 3：1 隻動物（elephant）→ 不應入選
            {"id": 6, "image_id": 3, "category_id": 22, "segmentation": [], "area": 2000, "bbox": [0, 0, 300, 400], "iscrowd": 0},
            # 圖片 4：1 隻動物（非動物類別 person=1）→ 不應入選
            {"id": 7, "image_id": 4, "category_id": 1, "segmentation": [], "area": 300, "bbox": [100, 0, 80, 200], "iscrowd": 0},
        ],
        "categories": [
            {"id": 1, "name": "person", "supercategory": "person"},
            {"id": 17, "name": "cat", "supercategory": "animal"},
            {"id": 18, "name": "dog", "supercategory": "animal"},
            {"id": 19, "name": "horse", "supercategory": "animal"},
            {"id": 22, "name": "elephant", "supercategory": "animal"},
        ],
    }
    ann_path = tmp_path / "instances_val2017.json"
    ann_path.write_text(json.dumps(data), encoding="utf-8")
    return ann_path


# ── 測試 load_instances ──────────────────────────────────────────────────────


class TestLoadInstances:
    def test_load_returns_images_and_annotations(self, tmp_path):
        ann_path = _make_mock_annotation(tmp_path)
        images, annotations = load_instances(ann_path)
        assert len(images) == 4
        assert len(annotations) == 7

    def test_load_raises_if_file_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_instances(tmp_path / "not_exist.json")

    def test_images_have_required_keys(self, tmp_path):
        ann_path = _make_mock_annotation(tmp_path)
        images, _ = load_instances(ann_path)
        for img in images:
            assert "id" in img
            assert "file_name" in img
            assert "width" in img
            assert "height" in img


# ── 測試 filter_multi_animal_images ─────────────────────────────────────────


class TestFilterMultiAnimalImages:
    def test_default_min_count_2(self, tmp_path):
        ann_path = _make_mock_annotation(tmp_path)
        results = filter_multi_animal_images(ann_path, min_count=2)
        # 圖片 1（3 隻）與圖片 2（2 隻）應入選
        assert len(results) == 2

    def test_result_image_ids(self, tmp_path):
        ann_path = _make_mock_annotation(tmp_path)
        results = filter_multi_animal_images(ann_path, min_count=2)
        ids = {r["image_id"] for r in results}
        assert ids == {1, 2}

    def test_result_sorted_by_animal_count_desc(self, tmp_path):
        ann_path = _make_mock_annotation(tmp_path)
        results = filter_multi_animal_images(ann_path, min_count=2)
        counts = [r["animal_count"] for r in results]
        assert counts == sorted(counts, reverse=True)

    def test_min_count_3_filters_correctly(self, tmp_path):
        ann_path = _make_mock_annotation(tmp_path)
        results = filter_multi_animal_images(ann_path, min_count=3)
        # 只有圖片 1（3 隻）符合
        assert len(results) == 1
        assert results[0]["image_id"] == 1
        assert results[0]["animal_count"] == 3

    def test_result_record_has_required_fields(self, tmp_path):
        ann_path = _make_mock_annotation(tmp_path)
        results = filter_multi_animal_images(ann_path, min_count=2)
        required_keys = {"image_id", "file_name", "width", "height", "animal_count", "animal_categories"}
        for rec in results:
            assert required_keys.issubset(rec.keys())

    def test_animal_categories_list(self, tmp_path):
        ann_path = _make_mock_annotation(tmp_path)
        results = filter_multi_animal_images(ann_path, min_count=2)
        img1 = next(r for r in results if r["image_id"] == 1)
        # 應有 3 個類別名稱
        assert len(img1["animal_categories"]) == 3
        assert "dog" in img1["animal_categories"]
        assert "cat" in img1["animal_categories"]

    def test_non_animal_categories_excluded(self, tmp_path):
        ann_path = _make_mock_annotation(tmp_path)
        results = filter_multi_animal_images(ann_path, min_count=1)
        # 圖片 4（person）不應出現在結果中
        ids = {r["image_id"] for r in results}
        assert 4 not in ids

    def test_single_animal_images_excluded_by_default(self, tmp_path):
        ann_path = _make_mock_annotation(tmp_path)
        results = filter_multi_animal_images(ann_path, min_count=2)
        # 圖片 3（1 隻 elephant）不應入選
        ids = {r["image_id"] for r in results}
        assert 3 not in ids


# ── 測試 save_selected_images_csv ───────────────────────────────────────────


class TestSaveSelectedImagesCsv:
    def test_csv_created(self, tmp_path):
        ann_path = _make_mock_annotation(tmp_path)
        results = filter_multi_animal_images(ann_path, min_count=2)
        csv_path = tmp_path / "out" / "selected.csv"
        save_selected_images_csv(results, csv_path)
        assert csv_path.exists()

    def test_csv_row_count(self, tmp_path):
        import csv

        ann_path = _make_mock_annotation(tmp_path)
        results = filter_multi_animal_images(ann_path, min_count=2)
        csv_path = tmp_path / "selected.csv"
        save_selected_images_csv(results, csv_path)

        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == len(results)

    def test_csv_has_header_fields(self, tmp_path):
        import csv

        ann_path = _make_mock_annotation(tmp_path)
        results = filter_multi_animal_images(ann_path, min_count=2)
        csv_path = tmp_path / "selected.csv"
        save_selected_images_csv(results, csv_path)

        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
        assert "image_id" in fields
        assert "file_name" in fields
        assert "animal_count" in fields


# ── 測試 animal_categories ──────────────────────────────────────────────────


class TestAnimalCategories:
    def test_animal_id_set_size(self):
        assert len(ANIMAL_ID_SET) == 10

    def test_animal_id_range(self):
        assert ANIMAL_ID_SET == frozenset(range(16, 26))

    def test_animal_ids_dict_keys(self):
        assert set(ANIMAL_IDS.keys()) == set(range(16, 26))

    def test_known_categories(self):
        assert ANIMAL_IDS[17] == "cat"
        assert ANIMAL_IDS[18] == "dog"
        assert ANIMAL_IDS[22] == "elephant"
