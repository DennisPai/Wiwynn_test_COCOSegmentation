"""Phase 1: 動物輪廓 segmentation on 5 cat/dog images.

YOLOv8x-seg → mask + bbox overlay + verification asserts.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.models.segmenter import AnimalSegmenter

IMAGES_DIR = Path("samples/cat_dog_5/images")
OUT_DIR = Path("outputs/eye_exp_v3/phase1_contour")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 255), (255, 0, 255)]


def render(img_bgr, dets):
    out = img_bgr.copy()
    for d in dets:
        color = COLORS[d.idx % len(COLORS)]
        # Mask overlay
        mask_overlay = np.zeros_like(out)
        mask_overlay[d.mask] = color
        out = cv2.addWeighted(out, 1.0, mask_overlay, 0.4, 0)
        # Bbox
        x1, y1, x2, y2 = [int(v) for v in d.bbox]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"#{d.idx} {d.class_name} {d.confidence:.2f}"
        cv2.putText(out, label, (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return out


def verify_detection(d, img_shape):
    """Phase 1 數學/程式驗證 asserts."""
    h, w = img_shape[:2]
    errors = []
    # mask shape
    if d.mask.shape != (h, w):
        errors.append(f"mask shape mismatch: {d.mask.shape} vs ({h},{w})")
    if d.mask.dtype != bool:
        errors.append(f"mask dtype not bool: {d.mask.dtype}")
    if d.mask.sum() == 0:
        errors.append("mask empty")
    # bbox bounds
    x1, y1, x2, y2 = d.bbox
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        errors.append(f"bbox out of bounds: {d.bbox}, img {w}x{h}")
    # mask area vs bbox area ratio
    bbox_area = (x2 - x1) * (y2 - y1)
    mask_area = int(d.mask.sum())
    ratio = mask_area / max(bbox_area, 1)
    if not (0.05 <= ratio <= 1.0):
        errors.append(f"mask/bbox ratio out of range: {ratio:.2f}")
    return errors, ratio, mask_area, bbox_area


def main():
    segmenter = AnimalSegmenter(device="cpu", confidence_threshold=0.25)
    summary = {"per_image": [], "errors": []}
    for img_path in sorted(IMAGES_DIR.glob("*.jpg")):
        image_id = img_path.stem
        img = cv2.imread(str(img_path))
        dets = segmenter.infer(img_path)
        record = {"image_id": image_id, "n_animals": len(dets), "animals": []}
        print(f"\n=== {image_id}: {len(dets)} animals ===")
        for d in dets:
            errs, ratio, mask_area, bbox_area = verify_detection(d, img.shape)
            status = "✅" if not errs else f"⚠️ {errs}"
            print(f"  #{d.idx} {d.class_name} conf={d.confidence:.2f} "
                  f"mask={mask_area}px / bbox={int(bbox_area)}px = {ratio:.2f} {status}")
            record["animals"].append({
                "idx": d.idx, "class_name": d.class_name,
                "confidence": float(d.confidence),
                "bbox": [float(v) for v in d.bbox],
                "mask_area": mask_area, "bbox_area": int(bbox_area),
                "mask_ratio": float(ratio),
                "verify_errors": errs,
            })
            if errs:
                summary["errors"].append({"image": image_id, "animal_idx": d.idx, "errors": errs})
        overlay = render(img, dets)
        cv2.imwrite(str(OUT_DIR / f"{image_id}.jpg"), overlay)
        summary["per_image"].append(record)

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    n_errs = len(summary["errors"])
    print(f"\n=== Done: {len(summary['per_image'])} images, "
          f"{sum(r['n_animals'] for r in summary['per_image'])} animals, "
          f"{n_errs} verification errors ===")


if __name__ == "__main__":
    main()
