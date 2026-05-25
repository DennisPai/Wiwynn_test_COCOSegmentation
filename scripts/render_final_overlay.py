"""Phase 6 prep: render 5 final unified overlays (animal mask + eye mask + R5/R6 lines + labels).

Combines Phase 1 (animal contour) + Phase 5 M5 ensemble (eye centroid + distances).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.eye_exp.detectors import get_detector
from src.eye_exp.sams import get_sam
from src.models.segmenter import AnimalSegmenter

IMAGES_DIR = Path("samples/cat_dog_5/images")
OUT_DIR = Path("outputs/eye_exp_v3/phase6_final")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ANIMAL_COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
EYE_COLOR = (0, 255, 255)
LINE_INTRA = (0, 200, 255)
LINE_INTER = (255, 100, 100)


def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def render_final(img_bgr, dets, eyes_by_animal):
    out = img_bgr.copy()
    h, w = img_bgr.shape[:2]

    # 1. Draw animal masks (translucent overlay)
    for d in dets:
        color = ANIMAL_COLORS[d.idx % len(ANIMAL_COLORS)]
        mask_overlay = np.zeros_like(out)
        mask_overlay[d.mask] = color
        out = cv2.addWeighted(out, 1.0, mask_overlay, 0.25, 0)
        x1, y1, x2, y2 = [int(v) for v in d.bbox]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"#{d.idx} {d.class_name}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    # 2. Draw eye masks (yellow contours) + centroids (yellow dots)
    for idx, eyes in eyes_by_animal.items():
        for side in ["left", "right"]:
            centroid = eyes.get(side)
            mask = eyes.get(f"{side}_mask")
            if centroid is None:
                continue
            cx, cy = int(centroid[0]), int(centroid[1])
            # Mask outline
            if mask is not None and mask.any():
                mask_u8 = mask.astype(np.uint8) * 255
                contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(out, contours, -1, EYE_COLOR, 1)
            # Eye marker
            cv2.circle(out, (cx, cy), 4, EYE_COLOR, 2)
            cv2.putText(out, side[0].upper(), (cx + 5, cy - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, EYE_COLOR, 1, cv2.LINE_AA)

    # 3. Draw R5 intra-animal eye distance lines (cyan)
    r5_records = []
    for idx, eyes in eyes_by_animal.items():
        left = eyes.get("left")
        right = eyes.get("right")
        if left and right:
            d = euclidean(left, right)
            p1 = (int(left[0]), int(left[1]))
            p2 = (int(right[0]), int(right[1]))
            cv2.line(out, p1, p2, LINE_INTRA, 2)
            mid_x = (p1[0] + p2[0]) // 2
            mid_y = (p1[1] + p2[1]) // 2
            cv2.putText(out, f"R5_a{idx}={d:.0f}", (mid_x, mid_y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, LINE_INTRA, 2, cv2.LINE_AA)
            cv2.putText(out, f"R5_a{idx}={d:.0f}", (mid_x, mid_y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            r5_records.append({"animal_idx": idx, "distance_px": d})

    # 4. Draw R6 inter-animal right-eye distance lines (red)
    rights = [(idx, e["right"]) for idx, e in eyes_by_animal.items() if e.get("right")]
    r6_records = []
    for i in range(len(rights)):
        for j in range(i + 1, len(rights)):
            i_idx, i_pt = rights[i]
            j_idx, j_pt = rights[j]
            d = euclidean(i_pt, j_pt)
            p1 = (int(i_pt[0]), int(i_pt[1]))
            p2 = (int(j_pt[0]), int(j_pt[1]))
            cv2.line(out, p1, p2, LINE_INTER, 2)
            mid_x = (p1[0] + p2[0]) // 2
            mid_y = (p1[1] + p2[1]) // 2
            cv2.putText(out, f"R6_{i_idx}-{j_idx}={d:.0f}", (mid_x, mid_y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, LINE_INTER, 2, cv2.LINE_AA)
            cv2.putText(out, f"R6_{i_idx}-{j_idx}={d:.0f}", (mid_x, mid_y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            r6_records.append({"i": i_idx, "j": j_idx, "distance_px": d})

    # 5. Legend at bottom
    cv2.rectangle(out, (5, h - 50), (300, h - 5), (0, 0, 0), -1)
    cv2.putText(out, "yellow=eye / cyan=R5 intra / red=R6 inter", (10, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, "model: YOLOv8x-seg + ViTPose++ AP-10K + SAM 2.1", (10, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

    return out, r5_records, r6_records


def main():
    segmenter = AnimalSegmenter(device="cpu", confidence_threshold=0.25)
    d1 = get_detector("D1")
    sam = get_sam("S1")

    summary = []
    for img_path in sorted(IMAGES_DIR.glob("*.jpg")):
        image_id = img_path.stem
        print(f"\n=== {image_id} ===")
        img_bgr = cv2.imread(str(img_path))
        image_pil = Image.open(img_path).convert("RGB")
        dets = segmenter.infer(img_path)

        eyes_by_animal = {}
        for det in dets:
            animal_bbox = list(det.bbox)
            animal_area = (det.bbox[2] - det.bbox[0]) * (det.bbox[3] - det.bbox[1])
            kp_preds = d1.detect(image_pil, animal_bbox, det.idx)
            ea = {"left": None, "right": None, "left_mask": None, "right_mask": None,
                  "species": det.class_name}
            for kp in kp_preds:
                ea[kp.side] = kp.centroid
                mask = sam.mask_from_point(image_pil, kp.centroid[0], kp.centroid[1],
                                            animal_area=animal_area)
                ea[f"{kp.side}_mask"] = mask
            eyes_by_animal[det.idx] = ea

        out, r5, r6 = render_final(img_bgr, dets, eyes_by_animal)
        out_path = OUT_DIR / f"{image_id}.jpg"
        cv2.imwrite(str(out_path), out)
        print(f"  ✓ {out_path}")
        print(f"  R5: {len(r5)} pairs, R6: {len(r6)} pairs")
        summary.append({
            "image_id": image_id,
            "n_animals": len(dets),
            "species": [d.class_name for d in dets],
            "R5_intra": r5,
            "R6_inter": r6,
        })

    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n✓ {OUT_DIR}/summary.json")


if __name__ == "__main__":
    main()
