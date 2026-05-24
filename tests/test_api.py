"""
FastAPI 端點測試。
使用 httpx TestClient，mock 模型推論，不需要真實 GPU / 模型權重。
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.server import app


# ── 工具函式 ──────────────────────────────────────────────────────────────────


def _make_fake_png(width: int = 64, height: int = 64) -> bytes:
    """建立最小有效 PNG（合成圖片）。"""
    import cv2

    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[10:54, 10:54] = (100, 150, 200)  # 填色
    success, buf = cv2.imencode(".png", img)
    assert success
    return buf.tobytes()


def _make_fake_detection(idx: int = 0, class_name: str = "dog") -> MagicMock:
    """建立假 AnimalDetection。"""
    from src.models.segmenter import AnimalDetection

    mask = np.zeros((64, 64), dtype=bool)
    det = AnimalDetection(
        idx=idx,
        class_id=16,
        class_name=class_name,
        confidence=0.85,
        bbox=[10.0, 10.0, 50.0, 50.0],
        mask=mask,
    )
    return det


def _make_fake_eye_result(animal_idx: int = 0, class_name: str = "dog"):
    """建立假 AnimalEyeResult。"""
    from src.models.eye_detector import AnimalEyeResult, EyeKeypoint

    le = EyeKeypoint(x=20.0, y=25.0, confidence=0.7, method="heuristic", side="left")
    re = EyeKeypoint(x=40.0, y=25.0, confidence=0.7, method="heuristic", side="right")
    return AnimalEyeResult(
        animal_idx=animal_idx,
        class_name=class_name,
        left_eye=le,
        right_eye=re,
        method="heuristic",
        warnings=[],
    )


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def client():
    """TestClient（不需要啟動真實 uvicorn）。"""
    with TestClient(app) as c:
        yield c


@pytest.fixture
def fake_png():
    return _make_fake_png()


# ── 測試 GET /health ─────────────────────────────────────────────────────────


class TestHealthEndpoint:
    def test_status_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_response_has_status_field(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert data.get("status") == "ok"

    def test_response_has_device_field(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert "device" in data

    def test_response_has_model_field(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert "model" in data

    def test_response_has_confidence_threshold(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert "confidence_threshold" in data


# ── 測試 POST /infer ─────────────────────────────────────────────────────────


class TestInferEndpoint:
    def _mock_pipeline(self, detections: List = None, eye_results: List = None):
        """建立 pipeline mock context managers。"""
        if detections is None:
            det = _make_fake_detection(0, "dog")
            detections = [det]
        if eye_results is None:
            eye_results = [_make_fake_eye_result(0, "dog")]

        return detections, eye_results

    def test_infer_with_mock_returns_200(self, client, fake_png):
        """基本 200 回應（mock 模型）。"""
        dets, eyes = self._mock_pipeline()

        with (
            patch("src.api.server._get_segmenter") as mock_seg,
            patch("src.api.server._get_eye_detector") as mock_eye,
        ):
            mock_seg.return_value.infer.return_value = dets
            mock_eye.return_value.detect_batch.return_value = eyes

            resp = client.post(
                "/infer",
                files={"file": ("test.png", fake_png, "image/png")},
            )
        assert resp.status_code == 200

    def test_infer_response_structure(self, client, fake_png):
        """回應 JSON 含必要欄位。"""
        dets, eyes = self._mock_pipeline()

        with (
            patch("src.api.server._get_segmenter") as mock_seg,
            patch("src.api.server._get_eye_detector") as mock_eye,
        ):
            mock_seg.return_value.infer.return_value = dets
            mock_eye.return_value.detect_batch.return_value = eyes

            resp = client.post(
                "/infer",
                files={"file": ("test.png", fake_png, "image/png")},
            )

        data = resp.json()
        required_keys = {
            "image_name", "inference_time_ms", "n_animals",
            "detections", "eye_results", "distances", "validations"
        }
        assert required_keys.issubset(data.keys())

    def test_infer_n_animals_matches_detections(self, client, fake_png):
        dets = [_make_fake_detection(i) for i in range(3)]
        eyes = [_make_fake_eye_result(i) for i in range(3)]

        with (
            patch("src.api.server._get_segmenter") as mock_seg,
            patch("src.api.server._get_eye_detector") as mock_eye,
        ):
            mock_seg.return_value.infer.return_value = dets
            mock_eye.return_value.detect_batch.return_value = eyes

            resp = client.post(
                "/infer",
                files={"file": ("test.png", fake_png, "image/png")},
            )

        data = resp.json()
        assert data["n_animals"] == 3

    def test_infer_detections_list_length(self, client, fake_png):
        dets = [_make_fake_detection(i) for i in range(2)]
        eyes = [_make_fake_eye_result(i) for i in range(2)]

        with (
            patch("src.api.server._get_segmenter") as mock_seg,
            patch("src.api.server._get_eye_detector") as mock_eye,
        ):
            mock_seg.return_value.infer.return_value = dets
            mock_eye.return_value.detect_batch.return_value = eyes

            resp = client.post(
                "/infer",
                files={"file": ("test.png", fake_png, "image/png")},
            )

        data = resp.json()
        assert len(data["detections"]) == 2

    def test_infer_eye_results_structure(self, client, fake_png):
        dets, eyes = self._mock_pipeline()

        with (
            patch("src.api.server._get_segmenter") as mock_seg,
            patch("src.api.server._get_eye_detector") as mock_eye,
        ):
            mock_seg.return_value.infer.return_value = dets
            mock_eye.return_value.detect_batch.return_value = eyes

            resp = client.post(
                "/infer",
                files={"file": ("test.png", fake_png, "image/png")},
            )

        data = resp.json()
        if data["eye_results"]:
            er = data["eye_results"][0]
            assert "animal_idx" in er
            assert "left_eye" in er
            assert "right_eye" in er
            assert "method" in er

    def test_infer_distances_have_type_field(self, client, fake_png):
        dets = [_make_fake_detection(i) for i in range(2)]
        eyes = [_make_fake_eye_result(i) for i in range(2)]

        with (
            patch("src.api.server._get_segmenter") as mock_seg,
            patch("src.api.server._get_eye_detector") as mock_eye,
        ):
            mock_seg.return_value.infer.return_value = dets
            mock_eye.return_value.detect_batch.return_value = eyes

            resp = client.post(
                "/infer",
                files={"file": ("test.png", fake_png, "image/png")},
            )

        data = resp.json()
        for dist in data["distances"]:
            assert "type" in dist
            assert dist["type"] in ("intra", "inter")

    def test_infer_no_animals(self, client, fake_png):
        """沒有偵測到動物時應回傳 200 + 空列表。"""
        with (
            patch("src.api.server._get_segmenter") as mock_seg,
            patch("src.api.server._get_eye_detector") as mock_eye,
        ):
            mock_seg.return_value.infer.return_value = []
            mock_eye.return_value.detect_batch.return_value = []

            resp = client.post(
                "/infer",
                files={"file": ("test.png", fake_png, "image/png")},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["n_animals"] == 0
        assert data["detections"] == []

    def test_infer_with_scale_ref(self, client, fake_png):
        """帶 scale_ref_cm_per_px 查詢參數。"""
        dets, eyes = self._mock_pipeline()

        with (
            patch("src.api.server._get_segmenter") as mock_seg,
            patch("src.api.server._get_eye_detector") as mock_eye,
        ):
            mock_seg.return_value.infer.return_value = dets
            mock_eye.return_value.detect_batch.return_value = eyes

            resp = client.post(
                "/infer?scale_ref_cm_per_px=0.5",
                files={"file": ("test.png", fake_png, "image/png")},
            )

        assert resp.status_code == 200
        data = resp.json()
        # 有 scale_ref 時 unit 應為 cm
        for dist in data["distances"]:
            assert dist["unit"] == "cm"

    def test_infer_invalid_file_type(self, client):
        """上傳非圖片應回傳 400。"""
        resp = client.post(
            "/infer",
            files={"file": ("test.txt", b"hello world", "text/plain")},
        )
        assert resp.status_code == 400

    def test_infer_inference_time_positive(self, client, fake_png):
        dets, eyes = self._mock_pipeline()

        with (
            patch("src.api.server._get_segmenter") as mock_seg,
            patch("src.api.server._get_eye_detector") as mock_eye,
        ):
            mock_seg.return_value.infer.return_value = dets
            mock_eye.return_value.detect_batch.return_value = eyes

            resp = client.post(
                "/infer",
                files={"file": ("test.png", fake_png, "image/png")},
            )

        data = resp.json()
        assert data["inference_time_ms"] >= 0

    def test_infer_image_name_preserved(self, client, fake_png):
        dets, eyes = self._mock_pipeline()

        with (
            patch("src.api.server._get_segmenter") as mock_seg,
            patch("src.api.server._get_eye_detector") as mock_eye,
        ):
            mock_seg.return_value.infer.return_value = dets
            mock_eye.return_value.detect_batch.return_value = eyes

            resp = client.post(
                "/infer",
                files={"file": ("my_animal.png", fake_png, "image/png")},
            )

        data = resp.json()
        assert data["image_name"] == "my_animal.png"
