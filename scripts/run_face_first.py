"""Phase 4: face-first 兩階段 pipeline runner.

Usage:
    python scripts/run_face_first.py --eye-detector F1 --sam S1 \\
        --images-dir samples/cat_dog_5/images/ \\
        --output-dir outputs/eye_exp_v3/phase4_face_F1_S1/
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
from src.eye_exp.face_first import get_face_first
from src.eye_exp.sams import get_sam
from src.models.segmenter import AnimalSegmenter

logging.basicConfig(format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", level=logging.INFO)
log = logging.getLogger("run_face_first")

app = typer.Typer()


def render(img_bgr, preds, face_bboxes):
    out = img_bgr.copy()
    palette = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255)]
    # face bboxes 灰色
    for fbox, animal_idx in face_bboxes:
        x1, y1, x2, y2 = [int(v) for v in fbox]
        cv2.rectangle(out, (x1, y1), (x2, y2), (128, 128, 128), 1)
        cv2.putText(out, f"face_a{animal_idx}", (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1, cv2.LINE_AA)
    # eyes
    for p in preds:
        color = palette[p.animal_idx % len(palette)]
        cx, cy = int(p.centroid[0]), int(p.centroid[1])
        cv2.circle(out, (cx, cy), 5, color, 2)
        # mask outline
        if p.mask is not None:
            mask_u8 = p.mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, color, 1)
        label = f"a{p.animal_idx}_{p.side[:1]}"
        cv2.putText(out, label, (cx + 7, cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return out


@app.command()
def main(
    eye_detector: str = typer.Option(..., help="F1 / F2 / F3"),
    sam: str = typer.Option(..., help="S1 / S2"),
    images_dir: Path = typer.Option(..., help="Image directory"),
    output_dir: Path = typer.Option(..., help="Output directory"),
):
    eye_detector = eye_detector.upper()
    sam_id = sam.upper()
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = output_dir / "overlay"
    overlay_dir.mkdir(exist_ok=True)

    log.info(f"=== face-first {eye_detector} + {sam_id} ===")

    segmenter = AnimalSegmenter(device="cpu", confidence_threshold=0.25)
    face_pipeline = get_face_first(eye_detector)
    sam_obj = get_sam(sam_id)

    images = sorted([p for p in images_dir.glob("*.jpg")])
    serialized = []
    total_start = time.time()

    for img_path in images:
        image_id = img_path.stem
        img_bgr = cv2.imread(str(img_path))
        image_pil = Image.open(img_path).convert("RGB")

        try:
            yolo_dets = segmenter.infer(img_path)
        except Exception as e:
            log.warning(f"  {image_id} YOLO failed: {e}")
            continue

        face_bboxes = []
        all_preds = []
        verify_errors = []
        t_det_start = time.time()

        for det in yolo_dets:
            animal_bbox = list(det.bbox)
            animal_area = (det.bbox[2] - det.bbox[0]) * (det.bbox[3] - det.bbox[1])
            eyes, face_bbox = face_pipeline.detect(image_pil, animal_bbox, det.idx, det.class_name)
            if face_bbox is not None:
                face_bboxes.append((face_bbox, det.idx))
                # Verify face_bbox ⊂ animal_bbox (small tolerance)
                fx1, fy1, fx2, fy2 = face_bbox
                ax1, ay1, ax2, ay2 = det.bbox
                if not (ax1 - 5 <= fx1 and fy1 >= ay1 - 5 and fx2 <= ax2 + 5 and fy2 <= ay2 + 5):
                    verify_errors.append(f"animal_{det.idx} face out of animal bbox")
            else:
                verify_errors.append(f"animal_{det.idx} face detection failed")

            # SAM mask for each eye
            for eye in eyes:
                ex, ey = eye.centroid
                mask = sam_obj.mask_from_point(image_pil, ex, ey, animal_area=animal_area)
                eye.mask = mask
                eye.sam = sam_obj.name
            all_preds.extend(eyes)

        det_time = time.time() - t_det_start

        log.info(f"  {image_id}: YOLO={len(yolo_dets)} animals, "
                 f"face_detected={len(face_bboxes)}, eyes={len(all_preds)}, "
                 f"time={det_time:.1f}s, errors={len(verify_errors)}")

        overlay = render(img_bgr, all_preds, face_bboxes)
        cv2.imwrite(str(overlay_dir / f"{image_id}.jpg"), overlay)

        serialized.append({
            "image_id": image_id,
            "n_animals_detected": int(len(yolo_dets)),
            "n_faces_detected": int(len(face_bboxes)),
            "face_bboxes": [{"animal_idx": int(idx), "bbox": [float(v) for v in fb]} for fb, idx in face_bboxes],
            "predictions": [
                {
                    "animal_idx": int(p.animal_idx),
                    "eye_idx": int(p.eye_idx),
                    "side": p.side,
                    "centroid": [float(p.centroid[0]), float(p.centroid[1])],
                    "confidence": float(p.confidence),
                    "detector": p.detector,
                    "sam": p.sam,
                    "mask_pixels": int(p.mask.sum()) if p.mask is not None else 0,
                }
                for p in all_preds
            ],
            "verify_errors": verify_errors,
            "detector_time_s": float(det_time),
        })

    total_elapsed = time.time() - total_start

    with open(output_dir / "predictions.json", "w") as f:
        json.dump(serialized, f, indent=2, ensure_ascii=False)
    with open(output_dir / "runtime_stats.json", "w") as f:
        json.dump({
            "eye_detector": eye_detector, "sam": sam_id,
            "n_images": len(images), "total_time_s": total_elapsed,
            "avg_time_per_image_s": total_elapsed / max(len(images), 1),
            "n_predictions_total": sum(len(r["predictions"]) for r in serialized),
        }, f, indent=2)
    log.info(f"=== Done: {len(images)} images, {total_elapsed:.1f}s ===")


if __name__ == "__main__":
    app()
