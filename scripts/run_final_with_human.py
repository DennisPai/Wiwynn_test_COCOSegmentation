"""Final pipeline with person support — 413395 (2 cats + 1 human).

Pipeline:
1. YOLOv8x-seg unfiltered → animal (14-23) + person (0)
2. Per instance:
   - person → YOLOv8m-pose COCO human, take kp[1]=L_Eye, kp[2]=R_Eye
   - cat → Haar frontalcatface + anatomical 33%/67%×40%
   - dog → Florence-2 'dog face' + anatomical OR fallback animal bbox upper-half + anatomical
3. SAM 2.1 tiny mask for each eye
4. R5 same-instance L/R distance
5. R6 cross-instance right-eye distance
6. Render unified overlay
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from src.eye_exp.face_first import CatFaceDetector, DogFaceDetector
from src.eye_exp.sams import get_sam

logging.basicConfig(format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", level=logging.INFO)
log = logging.getLogger("final_pipeline")
logging.getLogger("httpx").setLevel(logging.WARNING)

IMAGE_PATH = Path("samples/cat_dog_5/images/000000413395.jpg")
OUT_DIR = Path("outputs/eye_exp_v3/phase6b_final_with_human")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Allowed YOLO class indices
ANIMAL_CLASSES = set(range(14, 24))  # bird/cat/dog/horse/sheep/cow/elephant/bear/zebra/giraffe
PERSON_CLASS = 0
ALLOWED = ANIMAL_CLASSES | {PERSON_CLASS}

YOLO_CLASS_NAMES = {
    0: "person",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep",
    19: "cow", 20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe",
}


def bbox_iou(box_a, box_b):
    """Compute IoU between two bboxes [x1,y1,x2,y2]."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1); inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2); inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    a_area = (ax2 - ax1) * (ay2 - ay1)
    b_area = (bx2 - bx1) * (by2 - by1)
    union = a_area + b_area - inter
    return inter / union if union > 0 else 0


def class_nms_dedup(raw_dets, iou_threshold=0.5):
    """Dedup same-class detections via IoU NMS. Keep higher conf."""
    by_class = {}
    for d in raw_dets:
        by_class.setdefault(d["class_id"], []).append(d)
    kept = []
    for cls, items in by_class.items():
        items.sort(key=lambda x: x["confidence"], reverse=True)
        keep_flag = [True] * len(items)
        for i in range(len(items)):
            if not keep_flag[i]:
                continue
            for j in range(i + 1, len(items)):
                if not keep_flag[j]:
                    continue
                if bbox_iou(items[i]["bbox"], items[j]["bbox"]) > iou_threshold:
                    keep_flag[j] = False
        for k, flag in enumerate(keep_flag):
            if flag:
                kept.append(items[k])
    # Re-assign idx
    kept.sort(key=lambda x: (x["class_id"], -x["confidence"]))
    for i, d in enumerate(kept):
        d["idx"] = i
    return kept


def yolo_seg_detect(image_path: Path):
    """Returns list of dicts: {idx, class_id, class_name, confidence, bbox, mask}.

    Apply class-specific NMS to dedup overlapping same-class boxes (IoU > 0.5).
    """
    model = YOLO("yolov8x-seg.pt")
    results = model(image_path, conf=0.25, device="cpu", verbose=False)
    if not results:
        return []
    r = results[0]
    if r.boxes is None or r.masks is None:
        return []
    boxes = r.boxes
    masks = r.masks
    img_h, img_w = r.orig_img.shape[:2]
    mask_arrays = masks.data.cpu().numpy()

    raw_dets = []
    for i in range(len(boxes)):
        cls = int(boxes.cls[i].item())
        if cls not in ALLOWED:
            continue
        conf = float(boxes.conf[i].item())
        bbox = boxes.xyxy[i].cpu().numpy().tolist()
        raw_mask = mask_arrays[i]
        if raw_mask.shape != (img_h, img_w):
            raw_mask = cv2.resize(raw_mask.astype(np.uint8), (img_w, img_h),
                                  interpolation=cv2.INTER_NEAREST)
        binary_mask = raw_mask > 0.5
        raw_dets.append({
            "idx": -1,
            "class_id": cls,
            "class_name": YOLO_CLASS_NAMES.get(cls, f"class_{cls}"),
            "confidence": conf,
            "bbox": bbox,
            "mask": binary_mask,
        })

    # Class-specific NMS dedup
    deduped = class_nms_dedup(raw_dets, iou_threshold=0.5)
    log.info(f"NMS: {len(raw_dets)} raw → {len(deduped)} after dedup")
    return deduped


def human_eye_detect(image_pil: Image.Image, person_bbox: list[float]):
    """YOLOv8m-pose on person crop → L_Eye/R_Eye keypoints in original coords."""
    model = YOLO("yolov8m-pose.pt")
    x1, y1, x2, y2 = [int(v) for v in person_bbox]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(image_pil.width, x2); y2 = min(image_pil.height, y2)
    crop = image_pil.crop((x1, y1, x2, y2))
    results = model(crop, verbose=False)
    if not results or results[0].keypoints is None or len(results[0].keypoints.data) == 0:
        return None, None
    kp = results[0].keypoints.data[0].cpu().numpy()  # (17, 3) x,y,conf
    # idx 1 = L_Eye, idx 2 = R_Eye
    l_eye = None; r_eye = None
    if kp.shape[0] > 1 and kp[1][2] > 0.2:
        l_eye = (float(kp[1][0]) + x1, float(kp[1][1]) + y1)
    if kp.shape[0] > 2 and kp[2][2] > 0.2:
        r_eye = (float(kp[2][0]) + x1, float(kp[2][1]) + y1)
    return l_eye, r_eye


def cat_eye_detect(image_pil: Image.Image, cat_bbox: list[float]):
    """Haar frontalcatface → anatomical 33%/67%×40% within face bbox."""
    cat_face = CatFaceDetector()
    face_bbox = cat_face.detect(image_pil, cat_bbox)
    if face_bbox is None:
        return None, None, None
    fx1, fy1, fx2, fy2 = face_bbox
    fw, fh = fx2 - fx1, fy2 - fy1
    left = (fx1 + fw * 0.33, fy1 + fh * 0.40)
    right = (fx1 + fw * 0.67, fy1 + fh * 0.40)
    return left, right, face_bbox


def dog_eye_detect(image_pil: Image.Image, dog_bbox: list[float]):
    """Florence-2 'dog face' → if found, anatomical. Else fallback animal bbox upper half."""
    dog_face = DogFaceDetector()
    face_bbox = dog_face.detect(image_pil, dog_bbox)
    if face_bbox is None:
        # Fallback: use animal bbox upper 50% as face
        x1, y1, x2, y2 = dog_bbox
        face_bbox = (x1, y1, x2, y1 + (y2 - y1) * 0.5)
    fx1, fy1, fx2, fy2 = face_bbox
    fw, fh = fx2 - fx1, fy2 - fy1
    left = (fx1 + fw * 0.33, fy1 + fh * 0.40)
    right = (fx1 + fw * 0.67, fy1 + fh * 0.40)
    return left, right, face_bbox


def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def render(img_bgr, dets, eyes_by_idx, face_bboxes_by_idx):
    out = img_bgr.copy()
    h, w = img_bgr.shape[:2]
    palette = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]

    # Animal/person masks
    for d in dets:
        color = palette[d["idx"] % len(palette)]
        mask_overlay = np.zeros_like(out)
        mask_overlay[d["mask"]] = color
        out = cv2.addWeighted(out, 1.0, mask_overlay, 0.25, 0)
        x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"#{d['idx']} {d['class_name']}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    # Face bboxes (grey)
    for idx, fbox in face_bboxes_by_idx.items():
        if fbox is None:
            continue
        fx1, fy1, fx2, fy2 = [int(v) for v in fbox]
        cv2.rectangle(out, (fx1, fy1), (fx2, fy2), (128, 128, 128), 1)
        cv2.putText(out, f"face_{idx}", (fx1, fy1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (128, 128, 128), 1, cv2.LINE_AA)

    # Eye markers (yellow)
    EYE = (0, 255, 255)
    for idx, eyes in eyes_by_idx.items():
        for side in ["left", "right"]:
            centroid = eyes.get(side)
            mask = eyes.get(f"{side}_mask")
            if centroid is None:
                continue
            cx, cy = int(centroid[0]), int(centroid[1])
            if mask is not None and mask.any():
                mask_u8 = mask.astype(np.uint8) * 255
                contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(out, contours, -1, EYE, 1)
            cv2.circle(out, (cx, cy), 4, EYE, 2)
            cv2.putText(out, side[0].upper(), (cx + 5, cy - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, EYE, 1, cv2.LINE_AA)

    # R5 intra distances (cyan)
    r5_records = []
    for idx, eyes in eyes_by_idx.items():
        left = eyes.get("left"); right = eyes.get("right")
        if left and right:
            d = euclidean(left, right)
            p1 = (int(left[0]), int(left[1]))
            p2 = (int(right[0]), int(right[1]))
            cv2.line(out, p1, p2, (0, 200, 255), 2)
            mid_x = (p1[0] + p2[0]) // 2
            mid_y = (p1[1] + p2[1]) // 2
            cv2.putText(out, f"R5_a{idx}={d:.0f}", (mid_x, mid_y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, f"R5_a{idx}={d:.0f}", (mid_x, mid_y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
            r5_records.append({"idx": idx, "distance_px": d})

    # R6 inter right-eye distances (red)
    rights = [(idx, e["right"]) for idx, e in eyes_by_idx.items() if e.get("right")]
    r6_records = []
    for i in range(len(rights)):
        for j in range(i + 1, len(rights)):
            i_idx, i_pt = rights[i]
            j_idx, j_pt = rights[j]
            d = euclidean(i_pt, j_pt)
            p1 = (int(i_pt[0]), int(i_pt[1]))
            p2 = (int(j_pt[0]), int(j_pt[1]))
            cv2.line(out, p1, p2, (255, 100, 100), 2)
            mid_x = (p1[0] + p2[0]) // 2
            mid_y = (p1[1] + p2[1]) // 2
            cv2.putText(out, f"R6_{i_idx}-{j_idx}={d:.0f}", (mid_x, mid_y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, f"R6_{i_idx}-{j_idx}={d:.0f}", (mid_x, mid_y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 100, 100), 1, cv2.LINE_AA)
            r6_records.append({"i": i_idx, "j": j_idx, "distance_px": d})

    # Legend
    cv2.rectangle(out, (5, h - 50), (w - 5, h - 5), (0, 0, 0), -1)
    cv2.putText(out, "yellow=eye / cyan=R5 intra / red=R6 inter | YOLOv8x-seg + Haar(cat)/YOLOv8-pose(human) + SAM2.1",
                (10, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out, r5_records, r6_records


def main():
    img_bgr = cv2.imread(str(IMAGE_PATH))
    image_pil = Image.open(IMAGE_PATH).convert("RGB")

    print("=== YOLO segmentation (animals + person) ===")
    dets = yolo_seg_detect(IMAGE_PATH)
    print(f"Detected {len(dets)} instances:")
    for d in dets:
        print(f"  #{d['idx']} {d['class_name']} conf={d['confidence']:.2f} bbox={[round(v,1) for v in d['bbox']]}")

    sam = get_sam("S1")

    eyes_by_idx = {}
    face_bboxes_by_idx = {}
    for d in dets:
        idx = d["idx"]
        bbox = d["bbox"]
        animal_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        species = d["class_name"]
        ea = {"left": None, "right": None, "left_mask": None, "right_mask": None, "species": species}

        if species == "person":
            print(f"\n--- #{idx} person → YOLOv8-pose ---")
            l_eye, r_eye = human_eye_detect(image_pil, bbox)
            ea["left"] = l_eye; ea["right"] = r_eye
            face_bboxes_by_idx[idx] = None  # YOLOv8-pose doesn't use face crop
        elif species == "cat":
            print(f"\n--- #{idx} cat → Haar face + anatomical ---")
            l_eye, r_eye, face_bbox = cat_eye_detect(image_pil, bbox)
            ea["left"] = l_eye; ea["right"] = r_eye
            face_bboxes_by_idx[idx] = face_bbox
        elif species == "dog":
            print(f"\n--- #{idx} dog → Florence-2 face + anatomical ---")
            l_eye, r_eye, face_bbox = dog_eye_detect(image_pil, bbox)
            ea["left"] = l_eye; ea["right"] = r_eye
            face_bboxes_by_idx[idx] = face_bbox
        else:
            print(f"\n--- #{idx} {species} → fallback (no face detector) ---")
            face_bboxes_by_idx[idx] = None
            continue

        print(f"  eyes: L={ea['left']} R={ea['right']}")

        # SAM mask
        for side in ["left", "right"]:
            if ea[side] is not None:
                mask = sam.mask_from_point(image_pil, ea[side][0], ea[side][1], animal_area=animal_area)
                ea[f"{side}_mask"] = mask
                if mask is not None:
                    print(f"  {side} mask: {int(mask.sum())} px")

        eyes_by_idx[idx] = ea

    print("\n=== Rendering ===")
    overlay, r5, r6 = render(img_bgr, dets, eyes_by_idx, face_bboxes_by_idx)
    out_path = OUT_DIR / "000000413395.jpg"
    cv2.imwrite(str(out_path), overlay)
    print(f"✓ {out_path}")

    # Save data
    summary = {
        "image_id": "000000413395",
        "n_instances": len(dets),
        "instances": [
            {"idx": d["idx"], "class_name": d["class_name"], "confidence": d["confidence"],
             "bbox": d["bbox"], "mask_area": int(d["mask"].sum())}
            for d in dets
        ],
        "eyes": [
            {"idx": idx, "species": e["species"],
             "left": e["left"], "right": e["right"],
             "left_mask_px": int(e["left_mask"].sum()) if e["left_mask"] is not None else 0,
             "right_mask_px": int(e["right_mask"].sum()) if e["right_mask"] is not None else 0}
            for idx, e in eyes_by_idx.items()
        ],
        "R5_intra": r5,
        "R6_inter": r6,
    }
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"✓ R5: {len(r5)} pairs, R6: {len(r6)} pairs")


if __name__ == "__main__":
    main()
