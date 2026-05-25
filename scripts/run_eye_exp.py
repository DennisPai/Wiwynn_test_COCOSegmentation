"""16-combination eye detection ablation runner.

Usage:
    python scripts/run_eye_exp.py --detector D1 --sam S1 \\
        --images-dir samples/cat_dog_10/images/ \\
        --output-dir outputs/eye_exp/D1_S1/

Combinations:
- D1 ViTPose++ base + S1/S2
- D2 ViTPose++ large + S1/S2
- D3 YOLOv8m-pose + S1/S2
- D4-D7 Florence-2 prompt variants + S1/S2
- D8 Haar cascade + S1/S2
= 8 × 2 = 16
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import typer
from PIL import Image

from src.eye_exp.common import EyePrediction, ImageResult
from src.eye_exp.detectors import get_detector
from src.eye_exp.sams import get_sam
from src.models.segmenter import AnimalSegmenter

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("run_eye_exp")

app = typer.Typer(help="16-combination eye detection ablation")


def render_overlay(img_bgr: np.ndarray, results: list[EyePrediction], gt_centroids: list = None) -> np.ndarray:
    out = img_bgr.copy()
    palette = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]
    # Draw GT (green crosses) first if provided
    if gt_centroids:
        for gx, gy in gt_centroids:
            cv2.drawMarker(out, (int(gx), int(gy)), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
    # Draw predictions
    for i, p in enumerate(results):
        color = palette[p.animal_idx % len(palette)]
        cx, cy = int(p.centroid[0]), int(p.centroid[1])
        cv2.circle(out, (cx, cy), 6, color, 2)
        if p.bbox:
            x1, y1, x2, y2 = [int(v) for v in p.bbox]
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
        label = f"a{p.animal_idx}_{p.side[:1]}"
        cv2.putText(out, label, (cx + 8, cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return out


@app.command()
def main(
    detector: str = typer.Option(..., help="D1-D8"),
    sam: str = typer.Option(..., help="S1 or S2"),
    images_dir: Path = typer.Option(..., help="Image directory"),
    output_dir: Path = typer.Option(..., help="Output directory"),
    apply_sam: bool = typer.Option(True, help="Apply SAM for mask"),
    yolo_conf: float = typer.Option(0.25, help="YOLO animal detection conf"),
):
    detector = detector.upper()
    sam_id = sam.upper()
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = output_dir / "overlay"
    overlay_dir.mkdir(exist_ok=True)

    log.info(f"=== {detector} × {sam_id} ===")

    # YOLO for animal detection (用既有 segmenter)
    segmenter = AnimalSegmenter(device="cpu", confidence_threshold=yolo_conf)
    det_obj = get_detector(detector)
    sam_obj = get_sam(sam_id) if apply_sam else None

    images = sorted([p for p in images_dir.glob("*.jpg")])
    log.info(f"Processing {len(images)} images")

    all_results = []
    total_start = time.time()

    for img_path in images:
        image_id = img_path.stem
        log.info(f"--- {image_id} ---")
        img_bgr = cv2.imread(str(img_path))
        image_pil = Image.open(img_path).convert("RGB")
        result = ImageResult(image_id=image_id, image_path=str(img_path), n_animals_detected=0)

        # Step 1: YOLO 找動物
        try:
            yolo_dets = segmenter.infer(img_path)
            result.n_animals_detected = len(yolo_dets)
        except Exception as e:
            result.error = f"YOLO failed: {e}"
            all_results.append(result)
            continue

        # Step 2: 對每隻動物跑 detector
        t_det_start = time.time()
        preds = []
        for det in yolo_dets:
            animal_bbox = list(det.bbox)
            try:
                if detector in ("D6", "D8"):  # species-aware
                    eye_preds = det_obj.detect(image_pil, animal_bbox, det.idx, species=det.class_name)
                else:
                    eye_preds = det_obj.detect(image_pil, animal_bbox, det.idx)
            except Exception as e:
                log.warning(f"  detector failed on animal {det.idx}: {e}")
                eye_preds = []
            preds.extend(eye_preds)
        result.detector_time_s = time.time() - t_det_start

        # Step 3: 對每個 prediction 跑 SAM
        if apply_sam and sam_obj:
            t_sam_start = time.time()
            for p in preds:
                # Find animal area from YOLO dets
                animal_bbox = next((d.bbox for d in yolo_dets if d.idx == p.animal_idx), None)
                if animal_bbox:
                    animal_area = (animal_bbox[2] - animal_bbox[0]) * (animal_bbox[3] - animal_bbox[1])
                else:
                    animal_area = 0
                if p.bbox:
                    mask = sam_obj.mask_from_bbox(image_pil, *p.bbox, animal_area=animal_area)
                else:
                    cx, cy = p.centroid
                    mask = sam_obj.mask_from_point(image_pil, cx, cy, animal_area=animal_area)
                p.mask = mask
                p.sam = sam_obj.name
            result.sam_time_s = time.time() - t_sam_start

        result.predictions = preds
        result.total_time_s = result.detector_time_s + result.sam_time_s

        log.info(f"  YOLO: {len(yolo_dets)} animals / {detector}: {len(preds)} eyes / "
                 f"detector={result.detector_time_s:.1f}s sam={result.sam_time_s:.1f}s")

        # Save overlay
        overlay = render_overlay(img_bgr, preds)
        cv2.imwrite(str(overlay_dir / f"{image_id}.jpg"), overlay)

        all_results.append(result)

    total_elapsed = time.time() - total_start

    # Serialize
    serialized = []
    for r in all_results:
        serialized.append({
            "image_id": r.image_id,
            "image_path": r.image_path,
            "n_animals_detected": int(r.n_animals_detected),
            "predictions": [
                {
                    "animal_idx": int(p.animal_idx),
                    "eye_idx": int(p.eye_idx),
                    "side": p.side,
                    "centroid": [float(p.centroid[0]), float(p.centroid[1])],
                    "bbox": [float(v) for v in p.bbox] if p.bbox else None,
                    "confidence": float(p.confidence),
                    "detector": p.detector,
                    "sam": p.sam,
                    "mask_pixels": int(p.mask.sum()) if p.mask is not None else 0,
                }
                for p in r.predictions
            ],
            "detector_time_s": float(r.detector_time_s),
            "sam_time_s": float(r.sam_time_s),
            "total_time_s": float(r.total_time_s),
            "error": r.error,
        })

    with open(output_dir / "predictions.json", "w") as f:
        json.dump(serialized, f, indent=2, ensure_ascii=False)

    stats = {
        "detector": detector,
        "sam": sam_id,
        "n_images": len(images),
        "total_time_s": total_elapsed,
        "avg_time_per_image_s": total_elapsed / max(len(images), 1),
        "n_predictions_total": sum(len(r.predictions) for r in all_results),
    }
    with open(output_dir / "runtime_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    log.info(f"=== Done: {len(images)} 張, 總 {total_elapsed:.1f}s, "
             f"平均 {stats['avg_time_per_image_s']:.2f}s/張, "
             f"{stats['n_predictions_total']} eye predictions ===")


if __name__ == "__main__":
    app()
