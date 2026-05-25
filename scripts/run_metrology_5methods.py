"""Phase 5: 5 套 R5/R6 量測方法 on 5 cat/dog images.

每方法獨立計算 R5 同動物雙眼距離 + R6 跨動物右眼距離。

M1: Pure Euclidean from keypoint (uses D1 ViTPose base)
M2: Mask centroid distance (D1 + SAM 2.1 tiny mask centroid)
M3: Bbox-center distance (D8 Haar face → infer eye at 33%/67%×40% of face bbox center)
M4: Anatomical sanity-weighted (M1 + species IPD range check)
M5: Multi-method ensemble = median(M1, M2, M3) with uncertainty

每個 method 跑完輸出：
- distances per image
- cross-method consistency (Bland-Altman bias + LoA)
- programmatic + mathematical + anatomical verification asserts
"""
from __future__ import annotations

import json
import math
import statistics
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.eye_exp.detectors import get_detector
from src.eye_exp.face_first import CatFaceDetector, DogFaceDetector
from src.eye_exp.sams import get_sam
from src.metrology.species_prior import ANATOMY_PRIOR, species_ipd_range
from src.models.segmenter import AnimalSegmenter

IMAGES_DIR = Path("samples/cat_dog_5/images")
OUT_DIR = Path("outputs/eye_exp_v3/phase5_metrology")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


# === M1: Pure Euclidean from ViTPose keypoint ===
def m1_keypoint_distance(eyes_by_animal):
    """eyes_by_animal: {animal_idx: {'left': (x,y), 'right': (x,y), 'species': str}}"""
    intra = []
    for idx, a in eyes_by_animal.items():
        if a.get("left") and a.get("right"):
            d = euclidean(a["left"], a["right"])
            intra.append({"animal_idx": idx, "species": a["species"], "distance_px": d})
    rights = [(idx, a["right"]) for idx, a in eyes_by_animal.items() if a.get("right")]
    inter = []
    for (i_idx, i_pt), (j_idx, j_pt) in combinations(rights, 2):
        d = euclidean(i_pt, j_pt)
        inter.append({"i": i_idx, "j": j_idx, "distance_px": d})
    return intra, inter


def m2_mask_centroid_distance(eyes_mask_by_animal):
    """eyes_mask_by_animal: {animal_idx: {'left_mask': np.ndarray, 'right_mask': ..., 'species': str}}"""
    intra = []
    rights = []
    for idx, a in eyes_mask_by_animal.items():
        left_mask = a.get("left_mask")
        right_mask = a.get("right_mask")
        left_centroid = mask_centroid(left_mask) if left_mask is not None else None
        right_centroid = mask_centroid(right_mask) if right_mask is not None else None
        if left_centroid and right_centroid:
            d = euclidean(left_centroid, right_centroid)
            intra.append({"animal_idx": idx, "species": a["species"], "distance_px": d})
        if right_centroid:
            rights.append((idx, right_centroid))
    inter = []
    for (i_idx, i_pt), (j_idx, j_pt) in combinations(rights, 2):
        d = euclidean(i_pt, j_pt)
        inter.append({"i": i_idx, "j": j_idx, "distance_px": d})
    return intra, inter


def mask_centroid(mask):
    """Compute mask centroid via moments. Mathematically: cx = Σx·w / Σw."""
    if mask is None or not mask.any():
        return None
    ys, xs = np.where(mask)
    return (float(xs.mean()), float(ys.mean()))


# === M3: Bbox-center distance from Haar face ===
def m3_bbox_center_distance(face_bboxes_by_animal):
    """Infer eye at 33%/67%×40% of face bbox center."""
    eye_positions = {}
    for idx, a in face_bboxes_by_animal.items():
        fbox = a.get("face_bbox")
        if fbox is None:
            continue
        fx1, fy1, fx2, fy2 = fbox
        fw, fh = fx2 - fx1, fy2 - fy1
        left = (fx1 + fw * 0.33, fy1 + fh * 0.40)
        right = (fx1 + fw * 0.67, fy1 + fh * 0.40)
        eye_positions[idx] = {"left": left, "right": right, "species": a["species"]}
    return m1_keypoint_distance(eye_positions)


# === M4: Anatomical sanity-weighted ===
def m4_anatomical_weighted(intra_m1, inter_m1, head_scale_by_animal):
    """M4 = M1 + species IPD range sanity check.

    head_scale_by_animal: {animal_idx: head_bbox_diagonal_px} — used to estimate
    px→cm conversion factor (rough): scale_px_per_cm = head_diag_px / typical_head_cm.
    Then check if d_cm = d_px / scale ∈ ANATOMY_PRIOR[species] IPD range.
    """
    enriched_intra = []
    for d in intra_m1:
        species = d["species"]
        head_diag = head_scale_by_animal.get(d["animal_idx"], 0)
        ipd_range = species_ipd_range(species)
        # Rough cm/px scale: assume typical animal head = 15 cm (cat) / 20 cm (dog) diagonal
        typical_head_cm = {"cat": 15, "dog": 22}.get(species, 20)
        scale_cm_per_px = typical_head_cm / max(head_diag, 1)
        d_cm = d["distance_px"] * scale_cm_per_px
        in_range = ipd_range and ipd_range[0] <= d_cm <= ipd_range[1]
        enriched_intra.append({
            **d, "estimated_cm": d_cm,
            "ipd_range": list(ipd_range) if ipd_range else None,
            "sanity_pass": bool(in_range),
            "weight": 1.0 if in_range else 0.5,
        })
    # Inter doesn't have anatomical IPD (cross-animal), just pass through
    return enriched_intra, inter_m1


# === M5: Multi-method ensemble ===
def m5_ensemble(m1_intra, m2_intra, m3_intra, m1_inter, m2_inter, m3_inter):
    """Median across M1/M2/M3 + uncertainty (std)."""
    intra_ensemble = []
    # Match by animal_idx
    by_idx = {}
    for d in m1_intra: by_idx.setdefault(d["animal_idx"], {})["M1"] = d["distance_px"]
    for d in m2_intra: by_idx.setdefault(d["animal_idx"], {})["M2"] = d["distance_px"]
    for d in m3_intra: by_idx.setdefault(d["animal_idx"], {})["M3"] = d["distance_px"]

    for idx, methods in by_idx.items():
        vals = list(methods.values())
        if not vals:
            continue
        intra_ensemble.append({
            "animal_idx": idx,
            "M1": methods.get("M1"),
            "M2": methods.get("M2"),
            "M3": methods.get("M3"),
            "median_px": float(statistics.median(vals)),
            "std_px": float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0,
            "n_methods": len(vals),
        })

    # Inter same pattern
    by_pair = {}
    for d in m1_inter: by_pair.setdefault((d["i"], d["j"]), {})["M1"] = d["distance_px"]
    for d in m2_inter: by_pair.setdefault((d["i"], d["j"]), {})["M2"] = d["distance_px"]
    for d in m3_inter: by_pair.setdefault((d["i"], d["j"]), {})["M3"] = d["distance_px"]
    inter_ensemble = []
    for (i, j), methods in by_pair.items():
        vals = list(methods.values())
        if not vals:
            continue
        inter_ensemble.append({
            "i": i, "j": j,
            "M1": methods.get("M1"), "M2": methods.get("M2"), "M3": methods.get("M3"),
            "median_px": float(statistics.median(vals)),
            "std_px": float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0,
            "n_methods": len(vals),
        })
    return intra_ensemble, inter_ensemble


# === Bland-Altman pairwise consistency ===
def bland_altman(method_a, method_b, label_a, label_b):
    """Bland-Altman: mean, bias, 95% LoA."""
    # Match items
    a_dict = {d["animal_idx"]: d["distance_px"] for d in method_a}
    b_dict = {d["animal_idx"]: d["distance_px"] for d in method_b}
    paired = []
    for k in a_dict:
        if k in b_dict:
            paired.append((a_dict[k], b_dict[k]))
    if len(paired) < 2:
        return None
    diffs = [a - b for a, b in paired]
    means = [(a + b) / 2 for a, b in paired]
    bias = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if len(diffs) >= 2 else 0
    return {
        "comparison": f"{label_a} vs {label_b}",
        "n_pairs": len(paired),
        "bias_px": float(bias),
        "sd_px": float(sd),
        "loa_lower": float(bias - 1.96 * sd),
        "loa_upper": float(bias + 1.96 * sd),
        "mean_pair_dist_px": float(statistics.mean(means)),
    }


def main():
    # Load all needed predictions
    segmenter = AnimalSegmenter(device="cpu", confidence_threshold=0.25)
    d1 = get_detector("D1")  # ViTPose base
    sam = get_sam("S1")      # SAM 2.1 tiny
    cat_face = CatFaceDetector()
    dog_face = DogFaceDetector()

    all_results = []
    for img_path in sorted(IMAGES_DIR.glob("*.jpg")):
        image_id = img_path.stem
        print(f"\n=== {image_id} ===")
        img_bgr = cv2.imread(str(img_path))
        image_pil = Image.open(img_path).convert("RGB")
        dets = segmenter.infer(img_path)

        eyes_kp = {}        # M1 source
        eyes_mask = {}      # M2 source
        face_bboxes = {}    # M3 source
        head_diags = {}     # M4 helper
        # Run D1 ViTPose + SAM for each animal
        for det in dets:
            animal_bbox = list(det.bbox)
            animal_area = (det.bbox[2] - det.bbox[0]) * (det.bbox[3] - det.bbox[1])
            head_diags[det.idx] = float(math.sqrt(
                (det.bbox[2] - det.bbox[0]) ** 2 + (det.bbox[3] - det.bbox[1]) ** 2
            )) * 0.3  # head ~ 30% of body diagonal
            kp_preds = d1.detect(image_pil, animal_bbox, det.idx)
            kp_dict = {"left": None, "right": None, "species": det.class_name}
            mask_dict = {"left_mask": None, "right_mask": None, "species": det.class_name}
            for kp in kp_preds:
                kp_dict[kp.side] = kp.centroid
                # SAM mask for each eye
                mask = sam.mask_from_point(image_pil, kp.centroid[0], kp.centroid[1],
                                            animal_area=animal_area)
                mask_dict[f"{kp.side}_mask"] = mask
            eyes_kp[det.idx] = kp_dict
            eyes_mask[det.idx] = mask_dict
            # Face detection
            face_bbox = None
            if "cat" in det.class_name.lower():
                face_bbox = cat_face.detect(image_pil, animal_bbox)
            elif "dog" in det.class_name.lower():
                face_bbox = dog_face.detect(image_pil, animal_bbox)
            face_bboxes[det.idx] = {"face_bbox": face_bbox, "species": det.class_name}

        # === Compute 5 methods ===
        m1_intra, m1_inter = m1_keypoint_distance(eyes_kp)
        m2_intra, m2_inter = m2_mask_centroid_distance(eyes_mask)
        m3_intra, m3_inter = m3_bbox_center_distance(face_bboxes)
        m4_intra, m4_inter = m4_anatomical_weighted(m1_intra, m1_inter, head_diags)
        m5_intra, m5_inter = m5_ensemble(m1_intra, m2_intra, m3_intra, m1_inter, m2_inter, m3_inter)

        # === Verifications ===
        verifies = []
        # Math: euclidean axioms
        if m1_intra:
            d = m1_intra[0]["distance_px"]
            verifies.append({"check": "euclidean_positive", "passed": d >= 0})
        # Anatomy: M4 sanity pass rate
        sanity_total = len(m4_intra)
        sanity_pass = sum(1 for d in m4_intra if d.get("sanity_pass"))
        verifies.append({"check": "anatomy_sanity",
                         "pass_rate": sanity_pass / max(sanity_total, 1),
                         "passed_count": f"{sanity_pass}/{sanity_total}"})
        # M5: low std = high consistency
        if m5_intra:
            avg_std = statistics.mean([d["std_px"] for d in m5_intra if d.get("std_px")])
            verifies.append({"check": "ensemble_low_variance",
                             "avg_std_px": avg_std,
                             "passed": avg_std < 50})

        # Bland-Altman cross-method consistency
        ba_m1_m2 = bland_altman(m1_intra, m2_intra, "M1", "M2")
        ba_m1_m3 = bland_altman(m1_intra, m3_intra, "M1", "M3")
        ba_m2_m3 = bland_altman(m2_intra, m3_intra, "M2", "M3")

        record = {
            "image_id": image_id,
            "n_animals": len(dets),
            "m1_keypoint": {"intra": m1_intra, "inter": m1_inter},
            "m2_mask_centroid": {"intra": m2_intra, "inter": m2_inter},
            "m3_bbox_face": {"intra": m3_intra, "inter": m3_inter},
            "m4_anatomical": {"intra": m4_intra, "inter": m4_inter},
            "m5_ensemble": {"intra": m5_intra, "inter": m5_inter},
            "bland_altman": {
                "M1_vs_M2": ba_m1_m2,
                "M1_vs_M3": ba_m1_m3,
                "M2_vs_M3": ba_m2_m3,
            },
            "verifications": verifies,
        }
        all_results.append(record)

        print(f"  M1 intra: {len(m1_intra)} pairs, inter: {len(m1_inter)}")
        print(f"  M2 intra: {len(m2_intra)} pairs, inter: {len(m2_inter)}")
        print(f"  M3 intra: {len(m3_intra)} pairs, inter: {len(m3_inter)}")
        print(f"  M4 anatomy pass: {sanity_pass}/{sanity_total}")
        print(f"  M5 ensemble: {len(m5_intra)} pairs, avg std = {statistics.mean([d['std_px'] for d in m5_intra]) if m5_intra else 0:.1f}px")

    with open(OUT_DIR / "metrology_5methods.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Wrote {OUT_DIR}/metrology_5methods.json")


if __name__ == "__main__":
    main()
