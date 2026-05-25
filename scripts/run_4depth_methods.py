"""4 Monocular Metric Depth Networks × R5/R6 × 413395 (Round 4 — Quad-Depth, unified meters).

實作對應 OpenSpec design_v3_quad_depth_addendum.md（methodology-rebuild-from-papers-2026-05-25）。
取代 round 3 三方法（M1' Hybrid Keypoint / M2' SAM Centroid / M3' UniDepth）為:

  M1' UniDepth-V2 ViT-L           — Piccinelli et al. CVPR 2024  (self-predict K, metric depth)
  M2' Depth-Anything V2 Metric    — Yang et al. NeurIPS 2024     (DPT+foundation, metric variant)
  M3' Metric3D v2 ViT-Large       — Hu et al. arXiv:2404.15506   (canonical-camera transform)
  M4' ZoeDepth NYU-KITTI          — Bhat et al. arXiv:2302.12288 (relative+metric bin head)

Pipeline (per design_v3 §3):
  YOLOv8x-seg + class NMS → 3 instances (1 person + 2 cats)
  ↓
  Stage 1: stage1_contour_segmentation.jpg
  ↓
  Hybrid Keypoint Detector (round 3 preserved):
    person → YOLOv8m-pose (COCO 17-kp: 1=L_eye, 2=R_eye)
    cat    → Haar frontalcatface + anatomical (L=0.67·fw / R=0.33·fw, individual perspective)
  ↓
  SAM 2.1 tiny eye masks → Stage 2 (visualization only — NOT used for distance)
  ↓
  For each method m ∈ {M1' UniDepth, M2' DA-V2 Metric, M3' Metric3D v2, M4' ZoeDepth}:
    - dense metric depth z(u,v) + camera intrinsic K (self-predicted or default focal=max(W,H))
    - 3D back-project P = z·K⁻¹·[u,v,1]ᵀ  at the 6 hybrid keypoints
    - R5 intra(k) = ‖P_L^k - P_R^k‖₂          (meters)
    - R6 inter(i,j) = ‖P_R^i - P_R^j‖₂        (meters)
  ↓
  Cross-method consistency: per-pair median + stdev + 95% LoA across 4 methods
  ↓
  10 overlays → outputs/stages/
  outputs/methods_v3/summary.json

紀律 (design_v3 §8):
  - 任 1 個 depth network 失敗 → 標 status="depth_estimation_failed"；禁 fallback
  - depth z(u,v) ≤ 0 / NaN → 該 entry 標 fail
  - SAM mask 保留作 Stage 2 可視化，**不參與** R5/R6 距離計算
"""
from __future__ import annotations

import json
import logging
import time
import warnings
from itertools import combinations
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING, format="%(message)s")
logger = logging.getLogger(__name__)


# ============================================================================
# Constants
# ============================================================================
IMAGE_PATH = Path("samples/images/000000413395.jpg")
STAGES_DIR = Path("outputs/stages")
METHODS_DIR = Path("outputs/methods_v3")
STAGES_DIR.mkdir(parents=True, exist_ok=True)
METHODS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_CLASSES = set(range(14, 24)) | {0}
COCO_CLASS_NAMES = {0: "person", 14: "bird", 15: "cat", 16: "dog", 17: "horse",
                     18: "sheep", 19: "cow", 20: "elephant", 21: "bear",
                     22: "zebra", 23: "giraffe"}

PALETTE = [
    (86, 180, 233), (230, 159, 0), (0, 158, 115),
    (204, 121, 167), (0, 114, 178),
]
LEFT_EYE_COLOR = (255, 80, 60)
RIGHT_EYE_COLOR = (60, 60, 220)

# YOLOv8m-pose COCO 17-kp eye indices
COCO_KP_LEFT_EYE = 1
COCO_KP_RIGHT_EYE = 2
MIN_KP_CONF = 0.2

# Cat anatomical prior (round 3, individual perspective)
CAT_ANATOMICAL_L_X_FRAC = 0.67
CAT_ANATOMICAL_R_X_FRAC = 0.33
CAT_ANATOMICAL_Y_FRAC = 0.40
CAT_ANATOMICAL_VERSION = "individual_perspective_v3"

# SAM (stage 2 visualization only)
SAM_PERSON_BOX_DELTA = 8
SAM_CAT_BOX_DELTA = 4
SAM_CAT_ROI_MARGIN = 0.20
SAM_CAT_ROI_SCALE = 2.0
SAM_PERSON_BRIDGE_OFFSET_Y = 10
SAM_PERSON_AREA_CAP = 800
SAM_CAT_BIG_AREA_CAP = 400
SAM_CAT_SMALL_AREA_CAP = 200

HAAR_CAT_FACE_XML = "haarcascade_frontalcatface.xml"

# Method labels (for overlay titles, summary.json keys)
METHOD_M1 = "M1prime_unidepth"
METHOD_M2 = "M2prime_depth_anything_v2"
METHOD_M3 = "M3prime_metric3d_v2"
METHOD_M4 = "M4prime_zoedepth"

METHOD_TITLES = {
    METHOD_M1: "M1' UniDepth-V2 (Piccinelli CVPR 2024) -- 3D Metric (meters)",
    METHOD_M2: "M2' Depth-Anything V2 Metric Indoor (Yang NeurIPS 2024) -- 3D Metric (meters)",
    METHOD_M3: "M3' Metric3D v2 (Hu arXiv:2404.15506) -- 3D Metric (meters)",
    METHOD_M4: "M4' ZoeDepth NYU-KITTI (Bhat arXiv:2302.12288) -- 3D Metric (meters)",
}


# ============================================================================
# Stage 0 — YOLOv8x-seg + class NMS
# ============================================================================
def bbox_iou(a, b):
    inter_x1 = max(a[0], b[0])
    inter_y1 = max(a[1], b[1])
    inter_x2 = min(a[2], b[2])
    inter_y2 = min(a[3], b[3])
    inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def yolo_seg_with_dedup(image_path: Path):
    model = YOLO("yolov8x-seg.pt")
    results = model(str(image_path), conf=0.25, verbose=False)
    if not results:
        return []
    r = results[0]
    h, w = r.orig_img.shape[:2]
    raw = []
    if r.masks is None:
        return []
    for i in range(len(r.boxes)):
        cls = int(r.boxes.cls[i].item())
        if cls not in ALLOWED_CLASSES:
            continue
        conf = float(r.boxes.conf[i].item())
        bbox = r.boxes.xyxy[i].cpu().numpy().tolist()
        m = r.masks.data[i].cpu().numpy()
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        raw.append({
            "class_id": cls,
            "class_name": COCO_CLASS_NAMES.get(cls, f"cls{cls}"),
            "confidence": conf,
            "bbox": bbox,
            "mask": (m > 0.5).astype(bool),
        })
    by_class = {}
    for d in raw:
        by_class.setdefault(d["class_id"], []).append(d)
    kept = []
    for cls_id, items in by_class.items():
        items.sort(key=lambda x: x["confidence"], reverse=True)
        flags = [True] * len(items)
        for i in range(len(items)):
            if not flags[i]:
                continue
            for j in range(i + 1, len(items)):
                if not flags[j]:
                    continue
                if bbox_iou(items[i]["bbox"], items[j]["bbox"]) > 0.5:
                    flags[j] = False
        for k, f in enumerate(flags):
            if f:
                kept.append(items[k])
    kept.sort(key=lambda x: (x["class_id"] != 0, x["class_id"], -x["confidence"]))
    for i, d in enumerate(kept):
        d["idx"] = i
    return kept


# ============================================================================
# Hybrid Keypoint Detector (round 3 preserved verbatim)
# ============================================================================
class HybridKeypointDetector:
    def __init__(self, yolo_pose_weights: str = "yolov8m-pose.pt"):
        self.yolo_pose_weights = yolo_pose_weights
        self._pose_model = None
        self._pose_results_cache = None
        self._haar = None

    def _load(self):
        if self._pose_model is None:
            self._pose_model = YOLO(self.yolo_pose_weights)
        if self._haar is None:
            haar_path = Path(cv2.data.haarcascades) / HAAR_CAT_FACE_XML
            self._haar = cv2.CascadeClassifier(str(haar_path))
            if self._haar.empty():
                raise RuntimeError(f"Failed to load Haar cascade: {haar_path}")

    def run_image(self, image_path: Path):
        self._load()
        results = self._pose_model(str(image_path), conf=0.25, verbose=False)
        self._pose_results_cache = results[0] if results else None
        return self._pose_results_cache

    def detect_eyes(self, image_bgr, bbox, class_name, image_path=None):
        self._load()
        if class_name == "person":
            return self._detect_person_eyes(image_path, bbox)
        return self._detect_cat_eyes(image_bgr, bbox)

    def _detect_person_eyes(self, image_path, bbox):
        if self._pose_results_cache is None and image_path is not None:
            self.run_image(image_path)
        r = self._pose_results_cache
        if r is None or r.keypoints is None or len(r.keypoints) == 0:
            return None, None
        try:
            yolo_boxes = r.boxes.xyxy.cpu().numpy()
            kps_all = r.keypoints.data.cpu().numpy()
        except Exception as e:
            logger.warning(f"[YOLOv8m-pose] read failed: {e}")
            return None, None
        if yolo_boxes.shape[0] == 0:
            return None, None
        best_iou, best_idx = 0.0, -1
        for i in range(yolo_boxes.shape[0]):
            iou = bbox_iou(yolo_boxes[i].tolist(), bbox)
            if iou > best_iou:
                best_iou, best_idx = iou, i
        if best_idx < 0 or best_iou < 0.30:
            return None, None
        kps = kps_all[best_idx]
        le = self._extract_kp(kps, COCO_KP_LEFT_EYE, bbox)
        re = self._extract_kp(kps, COCO_KP_RIGHT_EYE, bbox)
        return le, re

    @staticmethod
    def _extract_kp(kps_array, idx, bbox):
        if idx >= kps_array.shape[0]:
            return None
        x, y, conf = float(kps_array[idx, 0]), float(kps_array[idx, 1]), float(kps_array[idx, 2])
        if conf < MIN_KP_CONF:
            return None
        x1, y1, x2, y2 = bbox
        if not (x1 <= x <= x2 and y1 <= y <= y2):
            return None
        return (x, y, conf)

    def _detect_cat_eyes(self, image_bgr, bbox):
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        H, W = image_bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            return None, None
        crop_bgr = image_bgr[y1:y2, x1:x2]
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        haar_face, haar_conf = None, 0.0
        try:
            faces = self._haar.detectMultiScale(crop_gray, scaleFactor=1.05,
                                                 minNeighbors=2, minSize=(20, 20))
            if len(faces) > 0:
                faces_sorted = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                fx, fy, fw, fh = faces_sorted[0]
                haar_face = (fx, fy, fw, fh)
                haar_conf = 0.85
        except Exception as e:
            logger.warning(f"[Haar] failed: {e}")
        if haar_face is None:
            bw, bh = x2 - x1, y2 - y1
            fx, fy, fw, fh = 0, 0, bw, int(bh * 0.5)
            haar_conf = 0.25
            source = "anatomical_prior_from_cat_bbox_upper_half"
        else:
            fx, fy, fw, fh = haar_face
            source = "haar_frontalcatface_anatomical"
        L_x = x1 + fx + CAT_ANATOMICAL_L_X_FRAC * fw
        L_y = y1 + fy + CAT_ANATOMICAL_Y_FRAC * fh
        R_x = x1 + fx + CAT_ANATOMICAL_R_X_FRAC * fw
        R_y = y1 + fy + CAT_ANATOMICAL_Y_FRAC * fh

        def _clip_or_none(px, py):
            if not (x1 <= px <= x2 and y1 <= py <= y2):
                return None
            return (float(px), float(py), float(haar_conf))

        le = _clip_or_none(L_x, L_y)
        re = _clip_or_none(R_x, R_y)
        self._last_cat_source = source
        self._last_cat_face_bbox = (x1 + fx, y1 + fy, x1 + fx + fw, y1 + fy + fh)
        return le, re


# ============================================================================
# SAM 2.1 (Stage 2 visualization only)
# ============================================================================
class SAM2EyeSegmenter:
    """Stage 2 visualization SAM — design_v3 §8 says SAM mask 不再參與距離量測，
    這裡只保留 round 3 的 prompt 策略產 mask 給 stage2 overlay。"""

    SANITY_CENTROID_DRIFT_RATIO = 0.10

    def __init__(self):
        self._processor = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import Sam2Model, Sam2Processor
        self._processor = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-tiny")
        self._model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-tiny").eval()

    def _sam_multimask(self, image_pil, input_points=None, input_labels=None, input_boxes=None):
        kwargs = {"images": image_pil, "return_tensors": "pt"}
        if input_points is not None:
            kwargs["input_points"] = input_points
            kwargs["input_labels"] = input_labels
        if input_boxes is not None:
            kwargs["input_boxes"] = input_boxes
        inputs = self._processor(**kwargs)
        with torch.no_grad():
            outputs = self._model(**inputs)
        masks_list = self._processor.post_process_masks(outputs.pred_masks, inputs["original_sizes"])
        m_tensor = masks_list[0]
        try:
            iou = outputs.iou_scores.detach().cpu().numpy().reshape(-1)
        except Exception:
            iou = None
        cands = []
        m_arr = m_tensor.detach().cpu().numpy()
        if m_arr.ndim == 4:
            m_arr = m_arr[0]
        for i in range(m_arr.shape[0]):
            m = m_arr[i].astype(bool)
            cands.append({"mask": m, "area": int(m.sum()),
                          "score": float(iou[i]) if iou is not None and i < len(iou) else 0.0})
        return cands

    def _pick_eye_mask(self, cands, area_cap, kp_xy=None, drift_budget=None):
        non_empty = [c for c in cands if c["area"] > 0]
        if not non_empty:
            return None
        within = [c for c in non_empty if c["area"] <= area_cap]
        if not within:
            return None
        within.sort(key=lambda c: c["area"])
        for cand in within:
            m = cand["mask"]
            if kp_xy is not None and drift_budget is not None:
                yx = np.argwhere(m)
                if yx.size == 0:
                    continue
                cy, cx = yx.mean(axis=0)
                drift = np.hypot(cx - kp_xy[0], cy - kp_xy[1])
                if drift > drift_budget:
                    continue
            return m
        return None

    def mask_for_person_eye(self, image_pil, kp_xy, bridge_xy, animal_area):
        self._load()
        x, y = kp_xy
        bx, by = bridge_xy
        delta = SAM_PERSON_BOX_DELTA
        box = [x - delta, y - delta, x + delta, y + delta]
        points = [[[[float(x), float(y)], [float(bx), float(by)]]]]
        labels = [[[1, 0]]]
        boxes = [[[float(box[0]), float(box[1]), float(box[2]), float(box[3])]]]
        try:
            cands = self._sam_multimask(image_pil, input_points=points,
                                         input_labels=labels, input_boxes=boxes)
        except Exception as e:
            logger.warning(f"[SAM2 person] failed: {e}")
            return None
        bbox_side = float(np.sqrt(animal_area)) if animal_area > 0 else 50.0
        drift_budget = bbox_side * self.SANITY_CENTROID_DRIFT_RATIO
        return self._pick_eye_mask(cands, area_cap=SAM_PERSON_AREA_CAP,
                                    kp_xy=kp_xy, drift_budget=drift_budget)

    def mask_for_cat_eye(self, image_bgr, kp_xy, face_bbox, cat_bbox, animal_area, area_cap):
        self._load()
        H, W = image_bgr.shape[:2]
        x, y = kp_xy
        if face_bbox is not None:
            fx1, fy1, fx2, fy2 = face_bbox
            mx = int(round((fx2 - fx1) * SAM_CAT_ROI_MARGIN))
            my = int(round((fy2 - fy1) * SAM_CAT_ROI_MARGIN))
            roi_x1 = int(max(0, fx1 - mx))
            roi_y1 = int(max(0, fy1 - my))
            roi_x2 = int(min(W, fx2 + mx))
            roi_y2 = int(min(H, fy2 + my))
        else:
            cx1, cy1, cx2, cy2 = cat_bbox
            roi_x1 = int(max(0, cx1))
            roi_y1 = int(max(0, cy1))
            roi_x2 = int(min(W, cx2))
            roi_y2 = int(min(H, (cy1 + cy2) / 2))
        if roi_x2 <= roi_x1 or roi_y2 <= roi_y1:
            return None
        if not (roi_x1 <= x <= roi_x2 and roi_y1 <= y <= roi_y2):
            roi_x1 = int(max(0, min(roi_x1, x - 10)))
            roi_y1 = int(max(0, min(roi_y1, y - 10)))
            roi_x2 = int(min(W, max(roi_x2, x + 10)))
            roi_y2 = int(min(H, max(roi_y2, y + 10)))
        roi_bgr = image_bgr[roi_y1:roi_y2, roi_x1:roi_x2]
        scale = SAM_CAT_ROI_SCALE
        roi_2x_bgr = cv2.resize(roi_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        roi_2x_rgb = cv2.cvtColor(roi_2x_bgr, cv2.COLOR_BGR2RGB)
        roi_pil = Image.fromarray(roi_2x_rgb)
        kp_roi_x = (x - roi_x1) * scale
        kp_roi_y = (y - roi_y1) * scale
        delta_2x = SAM_CAT_BOX_DELTA * scale
        box_2x = [kp_roi_x - delta_2x, kp_roi_y - delta_2x,
                  kp_roi_x + delta_2x, kp_roi_y + delta_2x]
        boxes = [[[float(box_2x[0]), float(box_2x[1]), float(box_2x[2]), float(box_2x[3])]]]
        points = [[[[float(kp_roi_x), float(kp_roi_y)]]]]
        labels = [[[1]]]
        try:
            cands_2x = self._sam_multimask(roi_pil, input_points=points,
                                            input_labels=labels, input_boxes=boxes)
        except Exception as e:
            logger.warning(f"[SAM2 cat] failed: {e}")
            return None
        cap_2x = int(area_cap * (scale ** 2))
        kp_in_2x = (kp_roi_x, kp_roi_y)
        bbox_side_2x = float(np.sqrt(animal_area)) * scale if animal_area > 0 else 100.0
        drift_budget_2x = bbox_side_2x * self.SANITY_CENTROID_DRIFT_RATIO
        mask_2x = self._pick_eye_mask(cands_2x, area_cap=cap_2x, kp_xy=kp_in_2x,
                                       drift_budget=drift_budget_2x)
        if mask_2x is None:
            return None
        mask_2x_u8 = mask_2x.astype(np.uint8)
        roi_h = roi_y2 - roi_y1
        roi_w = roi_x2 - roi_x1
        mask_roi = cv2.resize(mask_2x_u8, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST).astype(bool)
        mask_full = np.zeros((H, W), dtype=bool)
        mask_full[roi_y1:roi_y2, roi_x1:roi_x2] = mask_roi
        return mask_full


# ============================================================================
# Depth network wrappers — 4 methods
# ============================================================================
class DepthMethodResult:
    """Container holding dense depth + intrinsic K from one depth network."""
    def __init__(self, name, depth_map, K, intrinsic_source, status="ok", error=None,
                 paper=None, model_label=None, deploy_seconds=None, inference_seconds=None):
        self.name = name
        self.depth = depth_map        # np.ndarray (H, W) meters
        self.K = K                    # np.ndarray (3,3) or None
        self.intrinsic_source = intrinsic_source  # "self_predicted" / "default_max_W_H" / etc.
        self.status = status
        self.error = error
        self.paper = paper
        self.model_label = model_label
        self.deploy_seconds = deploy_seconds
        self.inference_seconds = inference_seconds

    def back_project(self, u, v):
        if self.status != "ok" or self.depth is None or self.K is None:
            return None, None
        H, W = self.depth.shape
        ui, vi = int(round(u)), int(round(v))
        if not (0 <= ui < W and 0 <= vi < H):
            return None, None
        z = float(self.depth[vi, ui])
        if z <= 0 or not np.isfinite(z):
            return None, None
        K_inv = np.linalg.inv(self.K)
        P = z * (K_inv @ np.array([u, v, 1.0]))
        return P, z


def default_intrinsic(H, W):
    """Default K when self-predict not available — focal = max(W, H), principal pt = (W/2, H/2)."""
    f = float(max(W, H))
    return np.array([[f, 0.0, W / 2.0],
                     [0.0, f, H / 2.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


# ---- M1' UniDepth-V2 ViT-L --------------------------------------------------
def run_unidepth(image_pil):
    t0 = time.time()
    try:
        from unidepth.models import UniDepthV2
        model = UniDepthV2.from_pretrained("lpiccinelli/unidepth-v2-vitl14")
        model.interpolation_mode = "bilinear"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device).eval()
        t_deploy = time.time() - t0
    except Exception as e:
        return DepthMethodResult(METHOD_M1, None, None, "n/a",
                                  status="deployment_failed",
                                  error=f"{type(e).__name__}: {e}",
                                  paper="Piccinelli CVPR 2024 (arXiv:2403.18913)",
                                  model_label="UniDepth-V2 ViT-L14",
                                  deploy_seconds=time.time() - t0)
    t1 = time.time()
    try:
        rgb = np.array(image_pil)
        rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).to(device)
        with torch.no_grad():
            preds = model.infer(rgb_t)
        depth = preds["depth"].squeeze().cpu().numpy()
        K = preds["intrinsics"].squeeze().cpu().numpy()
        return DepthMethodResult(METHOD_M1, depth, K, "self_predicted", status="ok",
                                  paper="Piccinelli CVPR 2024 (arXiv:2403.18913)",
                                  model_label="UniDepth-V2 ViT-L14 (lpiccinelli/unidepth-v2-vitl14)",
                                  deploy_seconds=t_deploy,
                                  inference_seconds=time.time() - t1)
    except Exception as e:
        return DepthMethodResult(METHOD_M1, None, None, "n/a",
                                  status="inference_failed",
                                  error=f"{type(e).__name__}: {e}",
                                  paper="Piccinelli CVPR 2024 (arXiv:2403.18913)",
                                  model_label="UniDepth-V2 ViT-L14",
                                  deploy_seconds=t_deploy,
                                  inference_seconds=time.time() - t1)


# ---- M2' Depth-Anything V2 Metric Indoor Large -------------------------------
def run_depth_anything_v2(image_pil):
    HF_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"
    t0 = time.time()
    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        processor = AutoImageProcessor.from_pretrained(HF_ID)
        model = AutoModelForDepthEstimation.from_pretrained(HF_ID).eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        t_deploy = time.time() - t0
    except Exception as e:
        return DepthMethodResult(METHOD_M2, None, None, "n/a",
                                  status="deployment_failed",
                                  error=f"{type(e).__name__}: {e}",
                                  paper="Yang NeurIPS 2024 (arXiv:2406.09414)",
                                  model_label=HF_ID,
                                  deploy_seconds=time.time() - t0)
    t1 = time.time()
    try:
        inputs = processor(images=image_pil, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        # predicted_depth: (1, h', w'); need to resize to original
        pred = outputs.predicted_depth
        H, W = image_pil.size[1], image_pil.size[0]
        if pred.ndim == 3:
            pred = pred.unsqueeze(1)
        depth_resized = torch.nn.functional.interpolate(
            pred, size=(H, W), mode="bicubic", align_corners=False
        ).squeeze().cpu().numpy()
        K = default_intrinsic(H, W)
        return DepthMethodResult(METHOD_M2, depth_resized, K,
                                  "default_focal_max_W_H",
                                  status="ok",
                                  paper="Yang NeurIPS 2024 (arXiv:2406.09414)",
                                  model_label=HF_ID,
                                  deploy_seconds=t_deploy,
                                  inference_seconds=time.time() - t1)
    except Exception as e:
        return DepthMethodResult(METHOD_M2, None, None, "n/a",
                                  status="inference_failed",
                                  error=f"{type(e).__name__}: {e}",
                                  paper="Yang NeurIPS 2024 (arXiv:2406.09414)",
                                  model_label=HF_ID,
                                  deploy_seconds=t_deploy,
                                  inference_seconds=time.time() - t1)


# ---- M3' Metric3D v2 ViT-Large (torch.hub) -----------------------------------
def run_metric3d_v2(image_pil):
    """Metric3D v2 ViT-Large — torch.hub from YvanYin/Metric3D GitHub.
    Output is metric depth in meters with canonical-camera intrinsic."""
    t0 = time.time()
    try:
        # torch.hub loads from GitHub repo. trust_repo=True to silence prompt.
        model = torch.hub.load("YvanYin/Metric3D", "metric3d_vit_large",
                                pretrain=True, trust_repo=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device).eval()
        t_deploy = time.time() - t0
    except Exception as e:
        return DepthMethodResult(METHOD_M3, None, None, "n/a",
                                  status="deployment_failed",
                                  error=f"{type(e).__name__}: {e}",
                                  paper="Hu arXiv:2404.15506",
                                  model_label="Metric3D v2 ViT-Large (YvanYin/Metric3D torch.hub)",
                                  deploy_seconds=time.time() - t0)
    t1 = time.time()
    try:
        # Metric3D v2 hub inference: see https://github.com/YvanYin/Metric3D/blob/main/hubconf.py
        # Pipeline: resize → pad → normalize → infer → undo pad+resize → unscale by focal ratio
        rgb = np.array(image_pil)  # H, W, 3 RGB uint8
        H, W = rgb.shape[:2]

        # Canonical intrinsic for input (assume centered, focal = max(W, H))
        focal_input = float(max(W, H))
        cx, cy = W / 2.0, H / 2.0
        intrinsic_input = [focal_input, focal_input, cx, cy]

        # Step 1: resize to ViT-Large preferred input (1064, ratio-preserving)
        input_size = (616, 1064)
        scale = min(input_size[0] / H, input_size[1] / W)
        new_h, new_w = int(round(H * scale)), int(round(W * scale))
        rgb_resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        # remember scale to unscale focal
        scaled_intrinsic = [focal_input * scale, focal_input * scale, cx * scale, cy * scale]

        # Step 2: pad to input_size
        pad_h = input_size[0] - new_h
        pad_w = input_size[1] - new_w
        pad_top = pad_h // 2
        pad_bot = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        mean_val = [123.675, 116.28, 103.53]
        rgb_padded = cv2.copyMakeBorder(rgb_resized, pad_top, pad_bot, pad_left, pad_right,
                                          cv2.BORDER_CONSTANT, value=mean_val)

        # Step 3: normalize (ImageNet)
        mean = torch.tensor([123.675, 116.28, 103.53]).float().view(3, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375]).float().view(3, 1, 1)
        rgb_t = torch.from_numpy(rgb_padded.transpose(2, 0, 1)).float()
        rgb_t = torch.div((rgb_t - mean), std).unsqueeze(0).to(device)

        # Step 4: inference
        with torch.no_grad():
            pred_depth, _, _ = model.inference({"input": rgb_t})
        # pred_depth: (1, 1, H_in, W_in) at canonical scale
        # Undo pad
        pred_depth = pred_depth.squeeze()
        pred_depth = pred_depth[pad_top:pred_depth.shape[0] - pad_bot,
                                pad_left:pred_depth.shape[1] - pad_right]
        # Undo resize back to original
        pred_depth_np = pred_depth.detach().cpu().numpy()
        depth_full = cv2.resize(pred_depth_np, (W, H), interpolation=cv2.INTER_LINEAR)

        # Unscale canonical depth to metric: canonical_focal / actual_focal
        canonical_focal = 1000.0  # Metric3D v2 canonical focal in pixel (per hubconf example)
        scale_to_metric = focal_input / canonical_focal
        depth_metric = depth_full * scale_to_metric

        # Clamp to plausible range
        depth_metric = np.clip(depth_metric, 0.0, 300.0)

        K = default_intrinsic(H, W)
        return DepthMethodResult(METHOD_M3, depth_metric, K,
                                  "canonical_camera_transform (focal=max(W,H))",
                                  status="ok",
                                  paper="Hu arXiv:2404.15506",
                                  model_label="Metric3D v2 ViT-Large (YvanYin/Metric3D torch.hub)",
                                  deploy_seconds=t_deploy,
                                  inference_seconds=time.time() - t1)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return DepthMethodResult(METHOD_M3, None, None, "n/a",
                                  status="inference_failed",
                                  error=f"{type(e).__name__}: {e}",
                                  paper="Hu arXiv:2404.15506",
                                  model_label="Metric3D v2 ViT-Large",
                                  deploy_seconds=t_deploy,
                                  inference_seconds=time.time() - t1)


# ---- M4' ZoeDepth NYU-KITTI --------------------------------------------------
def run_zoedepth(image_pil):
    HF_ID = "Intel/zoedepth-nyu-kitti"
    t0 = time.time()
    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        processor = AutoImageProcessor.from_pretrained(HF_ID)
        model = AutoModelForDepthEstimation.from_pretrained(HF_ID).eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        t_deploy = time.time() - t0
    except Exception as e:
        return DepthMethodResult(METHOD_M4, None, None, "n/a",
                                  status="deployment_failed",
                                  error=f"{type(e).__name__}: {e}",
                                  paper="Bhat arXiv:2302.12288",
                                  model_label=HF_ID,
                                  deploy_seconds=time.time() - t0)
    t1 = time.time()
    try:
        inputs = processor(images=image_pil, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        pred = outputs.predicted_depth
        H, W = image_pil.size[1], image_pil.size[0]
        if pred.ndim == 3:
            pred = pred.unsqueeze(1)
        depth_resized = torch.nn.functional.interpolate(
            pred, size=(H, W), mode="bicubic", align_corners=False
        ).squeeze().cpu().numpy()
        K = default_intrinsic(H, W)
        return DepthMethodResult(METHOD_M4, depth_resized, K,
                                  "default_focal_max_W_H",
                                  status="ok",
                                  paper="Bhat arXiv:2302.12288",
                                  model_label=HF_ID,
                                  deploy_seconds=t_deploy,
                                  inference_seconds=time.time() - t1)
    except Exception as e:
        return DepthMethodResult(METHOD_M4, None, None, "n/a",
                                  status="inference_failed",
                                  error=f"{type(e).__name__}: {e}",
                                  paper="Bhat arXiv:2302.12288",
                                  model_label=HF_ID,
                                  deploy_seconds=t_deploy,
                                  inference_seconds=time.time() - t1)


# ============================================================================
# Overlay drawing
# ============================================================================
def draw_stage1_contour(image_bgr, instances):
    out = image_bgr.copy()
    alpha = 0.40
    for inst in instances:
        idx = inst["idx"]
        color = PALETTE[idx % len(PALETTE)]
        mask = inst["mask"]
        if mask.any():
            arr = np.array(color, dtype=np.float32)
            out[mask] = (alpha * arr + (1 - alpha) * out[mask].astype(np.float32)).astype(np.uint8)
        x1, y1, x2, y2 = [int(v) for v in inst["bbox"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{inst['class_name']} #{idx} ({inst['confidence']:.2f})"
        _draw_label(out, label, (x1, max(y1 - 6, 14)), color, font_scale=0.50)
    _draw_title(out, "Stage 1: Contour Segmentation (YOLOv8x-seg)")
    return out


def draw_stage2_eye_masks(image_bgr, instances, eye_masks):
    out = image_bgr.copy()
    alpha = 0.55
    for inst in instances:
        idx = inst["idx"]
        for side, color in [("left", LEFT_EYE_COLOR), ("right", RIGHT_EYE_COLOR)]:
            m = eye_masks.get((idx, side))
            if m is None or not m.any():
                continue
            arr = np.array(color, dtype=np.float32)
            out[m] = (alpha * arr + (1 - alpha) * out[m].astype(np.float32)).astype(np.uint8)
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, color, 1)
        x1, y1, x2, y2 = [int(v) for v in inst["bbox"]]
        col = PALETTE[idx % len(PALETTE)]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 1)
        _draw_label(out, f"{inst['class_name']} #{idx}",
                      (x1, max(y1 - 6, 14)), col, font_scale=0.45)
    _draw_label(out, "Left eye", (10, 20), LEFT_EYE_COLOR, font_scale=0.5)
    _draw_label(out, "Right eye", (110, 20), RIGHT_EYE_COLOR, font_scale=0.5)
    _draw_title(out, "Stage 2: Eye Segmentation (SAM 2.1, visualization only — not used for distance)",
                  y=out.shape[0] - 10)
    return out


def draw_stage3_r5(image_bgr, instances, eyes_by_inst, r5_records, method_title):
    out = image_bgr.copy()
    if all(r.get("status") != "ok" for r in r5_records):
        _draw_label(out, "ALL R5 RESULTS FAILED (see summary.json)", (10, 40),
                      (0, 0, 255), font_scale=0.55)
    for inst in instances:
        idx = inst["idx"]
        color = PALETTE[idx % len(PALETTE)]
        x1, y1, x2, y2 = [int(v) for v in inst["bbox"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
        _draw_label(out, f"{inst['class_name']} #{idx}",
                      (x1, max(y1 - 6, 14)), color, font_scale=0.42)
    for rec in r5_records:
        idx = rec["instance_id"]
        color = PALETTE[idx % len(PALETTE)]
        if rec.get("status") != "ok":
            le = eyes_by_inst.get((idx, "left"))
            re = eyes_by_inst.get((idx, "right"))
            ref = le or re
            if ref is not None:
                _draw_label(out, f"#{idx} [FAIL: {rec['status']}]",
                              (int(ref[0]) + 5, int(ref[1])), (0, 0, 255), font_scale=0.42)
            continue
        le = eyes_by_inst[(idx, "left")]
        re = eyes_by_inst[(idx, "right")]
        p1 = (int(le[0]), int(le[1]))
        p2 = (int(re[0]), int(re[1]))
        cv2.line(out, p1, p2, color, 2, cv2.LINE_AA)
        cv2.circle(out, p1, 4, LEFT_EYE_COLOR, -1)
        cv2.circle(out, p2, 4, RIGHT_EYE_COLOR, -1)
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        txt = f"#{idx}: {rec['distance_meters']:.3f}m"
        _draw_label(out, txt, (mid[0] - 40, mid[1] - 8), color, font_scale=0.50)
    _draw_title(out, f"Stage 3 R5 intra-eye: {method_title}")
    return out


def draw_stage4_r6(image_bgr, instances, eyes_by_inst, r6_records, method_title):
    out = image_bgr.copy()
    if all(r.get("status") != "ok" for r in r6_records):
        _draw_label(out, "ALL R6 RESULTS FAILED (see summary.json)", (10, 40),
                      (0, 0, 255), font_scale=0.55)
    for inst in instances:
        idx = inst["idx"]
        color = PALETTE[idx % len(PALETTE)]
        x1, y1, x2, y2 = [int(v) for v in inst["bbox"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
        _draw_label(out, f"{inst['class_name']} #{idx}",
                      (x1, max(y1 - 6, 14)), color, font_scale=0.42)
    for (idx, side), pt in eyes_by_inst.items():
        if side == "right" and pt is not None:
            cv2.circle(out, (int(pt[0]), int(pt[1])), 5, RIGHT_EYE_COLOR, -1)
            cv2.circle(out, (int(pt[0]), int(pt[1])), 6, (255, 255, 255), 1)
    for rec in r6_records:
        i, j = rec["pair"]
        if rec.get("status") != "ok":
            continue
        pi = eyes_by_inst.get((i, "right"))
        pj = eyes_by_inst.get((j, "right"))
        if pi is None or pj is None:
            continue
        p1 = (int(pi[0]), int(pi[1]))
        p2 = (int(pj[0]), int(pj[1]))
        _draw_dashed_line(out, p1, p2, (40, 40, 40), thickness=3, dash_len=14)
        _draw_dashed_line(out, p1, p2, (255, 255, 255), thickness=1, dash_len=14)
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        txt = f"R[{i}-{j}]: {rec['distance_meters']:.3f}m"
        _draw_label(out, txt, (mid[0] - 60, mid[1] - 8), (220, 220, 220), font_scale=0.48)
    _draw_title(out, f"Stage 4 R6 inter-right-eye: {method_title}")
    return out


def _draw_label(img, text, pos, color, font_scale=0.5, thickness=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(img, (x - 1, y - th - baseline - 1),
                  (x + tw + 1, y + baseline - 1), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def _draw_title(img, text, y=12):
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.50
    (tw, th), _ = cv2.getTextSize(text, font, fs, 1)
    x = max(4, (w - tw) // 2)
    cv2.rectangle(img, (x - 4, y - th - 4), (x + tw + 4, y + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, fs, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_dashed_line(img, p1, p2, color, thickness=1, dash_len=14):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    dist = max(1, int(np.sqrt(dx * dx + dy * dy)))
    steps = dist // (dash_len * 2)
    for s in range(steps + 1):
        t0 = s * 2 * dash_len / dist
        t1 = min(1.0, (s * 2 + 1) * dash_len / dist)
        pt0 = (int(x1 + dx * t0), int(y1 + dy * t0))
        pt1 = (int(x1 + dx * t1), int(y1 + dy * t1))
        cv2.line(img, pt0, pt1, color, thickness, cv2.LINE_AA)


# ============================================================================
# Distance helpers
# ============================================================================
def euclid_3d(P1, P2):
    return float(np.linalg.norm(np.asarray(P1) - np.asarray(P2)))


# ============================================================================
# Main pipeline
# ============================================================================
def main():
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(IMAGE_PATH)

    print(f"[load] image: {IMAGE_PATH}")
    image_pil = Image.open(IMAGE_PATH).convert("RGB")
    image_bgr = cv2.imread(str(IMAGE_PATH))
    H_img, W_img = image_bgr.shape[:2]

    # ------ Stage 0: YOLOv8x-seg + NMS ------
    print("[stage0] YOLOv8x-seg + class NMS dedup ...")
    instances = yolo_seg_with_dedup(IMAGE_PATH)
    print(f"  -> {len(instances)} instances:")
    for inst in instances:
        x1, y1, x2, y2 = inst["bbox"]
        print(f"    #{inst['idx']} {inst['class_name']} conf={inst['confidence']:.3f} "
              f"bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")

    # ------ Stage 1 overlay ------
    print("[stage1] drawing contour overlay ...")
    s1 = draw_stage1_contour(image_bgr, instances)
    cv2.imwrite(str(STAGES_DIR / "stage1_contour_segmentation.jpg"), s1)

    # ------ Hybrid Keypoint Detector (preserved from round 3) ------
    print("[hybrid] YOLOv8m-pose (person) + Haar+anatomical (cat) ...")
    hybrid = HybridKeypointDetector(yolo_pose_weights="yolov8m-pose.pt")
    hybrid.run_image(IMAGE_PATH)
    keypoints = {}     # (idx, side) -> (x, y, conf) or None
    kp_per_inst = {}
    cat_face_bbox_by_inst = {}
    for inst in instances:
        idx = inst["idx"]
        le, re = hybrid.detect_eyes(image_bgr, inst["bbox"], inst["class_name"],
                                     image_path=IMAGE_PATH)
        keypoints[(idx, "left")] = le
        keypoints[(idx, "right")] = re
        if inst["class_name"] == "person":
            detector = "yolov8m_pose_coco_kp"
            cat_face_bbox_by_inst[idx] = None
            cat_src = None
        else:
            detector = "haar_frontalcatface_plus_anatomical"
            cat_src = getattr(hybrid, "_last_cat_source", None)
            cat_face_bbox_by_inst[idx] = getattr(hybrid, "_last_cat_face_bbox", None)
        kp_per_inst[idx] = {
            "detector": detector,
            "cat_face_source": cat_src,
            "left_eye": list(le[:2]) if le else None,
            "right_eye": list(re[:2]) if re else None,
            "left_eye_conf": le[2] if le else None,
            "right_eye_conf": re[2] if re else None,
            "keypoint_anatomical_fix": (CAT_ANATOMICAL_VERSION
                                         if inst["class_name"] != "person" else None),
        }
        print(f"  #{idx} {inst['class_name']} [{detector}]: L={le}, R={re}"
              + (f"  cat_src={cat_src}" if cat_src else ""))

    # ------ Stage 2: SAM 2.1 eye masks (visualization only) ------
    print("[stage2] SAM 2.1 eye masks (VISUALIZATION ONLY, not used for distance) ...")
    sam = SAM2EyeSegmenter()
    eye_masks = {}
    cat_inst_areas = []
    for inst in instances:
        if inst["class_name"] != "person":
            x1, y1, x2, y2 = inst["bbox"]
            cat_inst_areas.append((inst["idx"], (x2 - x1) * (y2 - y1)))
    cat_inst_areas.sort(key=lambda t: t[1], reverse=True)
    cat_area_cap = {}
    if cat_inst_areas:
        cat_area_cap[cat_inst_areas[0][0]] = SAM_CAT_BIG_AREA_CAP
    for cidx, _ in cat_inst_areas[1:]:
        cat_area_cap[cidx] = SAM_CAT_SMALL_AREA_CAP

    for inst in instances:
        idx = inst["idx"]
        x1, y1, x2, y2 = inst["bbox"]
        animal_area = (x2 - x1) * (y2 - y1)
        bridge_xy = None
        if inst["class_name"] == "person":
            kL = keypoints.get((idx, "left"))
            kR = keypoints.get((idx, "right"))
            if kL and kR:
                mx = 0.5 * (kL[0] + kR[0])
                my = 0.5 * (kL[1] + kR[1]) - SAM_PERSON_BRIDGE_OFFSET_Y
                bridge_xy = (mx, my)
        for side in ("left", "right"):
            kp = keypoints.get((idx, side))
            if kp is None:
                eye_masks[(idx, side)] = None
                continue
            kp_xy = (kp[0], kp[1])
            if inst["class_name"] == "person":
                bx = bridge_xy if bridge_xy is not None else (kp_xy[0], kp_xy[1] - 30)
                mask = sam.mask_for_person_eye(image_pil, kp_xy=kp_xy,
                                                 bridge_xy=bx, animal_area=animal_area)
            else:
                face_bbox = cat_face_bbox_by_inst.get(idx)
                cap = cat_area_cap.get(idx, SAM_CAT_SMALL_AREA_CAP)
                mask = sam.mask_for_cat_eye(image_bgr, kp_xy=kp_xy,
                                              face_bbox=face_bbox,
                                              cat_bbox=tuple(inst["bbox"]),
                                              animal_area=animal_area, area_cap=cap)
            eye_masks[(idx, side)] = mask

    print("[stage2] drawing eye mask overlay ...")
    s2 = draw_stage2_eye_masks(image_bgr, instances, eye_masks)
    cv2.imwrite(str(STAGES_DIR / "stage2_eye_segmentation.jpg"), s2)

    # ------ 4 Depth Networks ------
    print("\n========== Depth Networks ==========")
    print("[M1' UniDepth-V2] loading + inferring ...")
    res_m1 = run_unidepth(image_pil)
    print(f"  status={res_m1.status}, deploy={res_m1.deploy_seconds:.1f}s, "
          f"infer={res_m1.inference_seconds if res_m1.inference_seconds else 'n/a'}")
    if res_m1.status == "ok":
        print(f"  depth range = [{res_m1.depth.min():.2f}, {res_m1.depth.max():.2f}] m, "
              f"K_source={res_m1.intrinsic_source}")
    elif res_m1.error:
        print(f"  ERROR: {res_m1.error}")

    print("\n[M4' ZoeDepth] (easiest 2nd; HF transformers) loading + inferring ...")
    res_m4 = run_zoedepth(image_pil)
    print(f"  status={res_m4.status}, deploy={res_m4.deploy_seconds:.1f}s, "
          f"infer={res_m4.inference_seconds if res_m4.inference_seconds else 'n/a'}")
    if res_m4.status == "ok":
        print(f"  depth range = [{res_m4.depth.min():.2f}, {res_m4.depth.max():.2f}] m, "
              f"K_source={res_m4.intrinsic_source}")
    elif res_m4.error:
        print(f"  ERROR: {res_m4.error}")

    print("\n[M2' Depth-Anything V2 Metric Indoor] loading + inferring ...")
    res_m2 = run_depth_anything_v2(image_pil)
    print(f"  status={res_m2.status}, deploy={res_m2.deploy_seconds:.1f}s, "
          f"infer={res_m2.inference_seconds if res_m2.inference_seconds else 'n/a'}")
    if res_m2.status == "ok":
        print(f"  depth range = [{res_m2.depth.min():.2f}, {res_m2.depth.max():.2f}] m, "
              f"K_source={res_m2.intrinsic_source}")
    elif res_m2.error:
        print(f"  ERROR: {res_m2.error}")

    print("\n[M3' Metric3D v2] loading + inferring ...")
    res_m3 = run_metric3d_v2(image_pil)
    print(f"  status={res_m3.status}, deploy={res_m3.deploy_seconds:.1f}s, "
          f"infer={res_m3.inference_seconds if res_m3.inference_seconds else 'n/a'}")
    if res_m3.status == "ok":
        print(f"  depth range = [{res_m3.depth.min():.2f}, {res_m3.depth.max():.2f}] m, "
              f"K_source={res_m3.intrinsic_source}")
    elif res_m3.error:
        print(f"  ERROR: {res_m3.error}")

    method_results = {
        METHOD_M1: res_m1,
        METHOD_M2: res_m2,
        METHOD_M3: res_m3,
        METHOD_M4: res_m4,
    }

    # ------ Compute R5/R6 per method ------
    print("\n[compute] R5 / R6 per method ...")
    per_method_eyes_3d = {}     # method -> {(idx, side): np.ndarray(3) or None}
    per_method_depth_at = {}    # method -> {(idx, side): float or None}
    per_method_r5 = {}
    per_method_r6 = {}

    inst_idxs = [inst["idx"] for inst in instances]
    class_by_idx = {inst["idx"]: inst["class_name"] for inst in instances}

    for mkey, res in method_results.items():
        eyes_3d = {}
        depth_at = {}
        for inst in instances:
            idx = inst["idx"]
            for side in ("left", "right"):
                kp = keypoints.get((idx, side))
                if kp is None or res.status != "ok":
                    eyes_3d[(idx, side)] = None
                    depth_at[(idx, side)] = None
                    continue
                P, z = res.back_project(kp[0], kp[1])
                eyes_3d[(idx, side)] = P
                depth_at[(idx, side)] = z
        per_method_eyes_3d[mkey] = eyes_3d
        per_method_depth_at[mkey] = depth_at

        # R5
        r5 = []
        for inst in instances:
            idx = inst["idx"]
            Pl = eyes_3d.get((idx, "left"))
            Pr = eyes_3d.get((idx, "right"))
            if res.status != "ok":
                r5.append({"instance_id": idx, "class": inst["class_name"],
                            "status": "depth_estimation_failed",
                            "distance_meters": None,
                            "note": f"{mkey} {res.status}: {res.error}"})
                continue
            if Pl is None or Pr is None:
                missing = []
                if Pl is None: missing.append("left")
                if Pr is None: missing.append("right")
                # Distinguish keypoint vs depth invalid
                kp_left_missing = keypoints.get((idx, "left")) is None
                kp_right_missing = keypoints.get((idx, "right")) is None
                if kp_left_missing or kp_right_missing:
                    status = "keypoint_missing"
                else:
                    status = "depth_invalid_at_keypoint"
                r5.append({"instance_id": idx, "class": inst["class_name"],
                            "status": status,
                            "distance_meters": None,
                            "missing_sides": missing})
            else:
                d = euclid_3d(Pl, Pr)
                r5.append({"instance_id": idx, "class": inst["class_name"],
                            "status": "ok",
                            "distance_meters": round(d, 4),
                            "P_left_meters": [round(float(x), 4) for x in Pl],
                            "P_right_meters": [round(float(x), 4) for x in Pr],
                            "depth_left_m": round(depth_at[(idx, "left")], 4),
                            "depth_right_m": round(depth_at[(idx, "right")], 4)})
        per_method_r5[mkey] = r5

        # R6 (right-eye pairs)
        r6 = []
        for i, j in combinations(inst_idxs, 2):
            Pi = eyes_3d.get((i, "right"))
            Pj = eyes_3d.get((j, "right"))
            if res.status != "ok":
                r6.append({"pair": [i, j], "status": "depth_estimation_failed",
                            "distance_meters": None,
                            "note": f"{mkey} {res.status}: {res.error}"})
                continue
            if Pi is None or Pj is None:
                r6.append({"pair": [i, j],
                            "status": "depth_invalid_or_keypoint_missing",
                            "distance_meters": None})
            else:
                d = euclid_3d(Pi, Pj)
                r6.append({"pair": [i, j], "status": "ok",
                            "distance_meters": round(d, 4),
                            "P_right_i_meters": [round(float(x), 4) for x in Pi],
                            "P_right_j_meters": [round(float(x), 4) for x in Pj]})
        per_method_r6[mkey] = r6

    # ------ Cross-method consistency ------
    print("[consistency] computing cross-method median + stdev + 95% LoA ...")
    cross_r5 = {}
    cross_r6 = {}
    for inst in instances:
        idx = inst["idx"]
        vals = []
        for mkey in method_results.keys():
            r = next((rec for rec in per_method_r5[mkey] if rec["instance_id"] == idx), None)
            if r and r["status"] == "ok" and r["distance_meters"] is not None:
                vals.append((mkey, r["distance_meters"]))
        key = f"{inst['class_name']}_#{idx}"
        if vals:
            arr = np.array([v for _, v in vals])
            cross_r5[key] = {
                "n_methods_ok": len(vals),
                "median_m": round(float(np.median(arr)), 4),
                "mean_m": round(float(np.mean(arr)), 4),
                "stdev_m": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
                "min_m": round(float(arr.min()), 4),
                "max_m": round(float(arr.max()), 4),
                "loa_95_m": [round(float(np.mean(arr) - 1.96 * np.std(arr, ddof=1)), 4)
                                if len(arr) > 1 else None,
                              round(float(np.mean(arr) + 1.96 * np.std(arr, ddof=1)), 4)
                                if len(arr) > 1 else None],
                "per_method": [{"method": m, "distance_m": d} for m, d in vals],
            }
        else:
            cross_r5[key] = {"n_methods_ok": 0,
                              "median_m": None, "stdev_m": None,
                              "per_method": []}

    for i, j in combinations(inst_idxs, 2):
        vals = []
        for mkey in method_results.keys():
            r = next((rec for rec in per_method_r6[mkey] if rec["pair"] == [i, j]), None)
            if r and r["status"] == "ok" and r["distance_meters"] is not None:
                vals.append((mkey, r["distance_meters"]))
        key = f"{class_by_idx[i]}_#{i}__to__{class_by_idx[j]}_#{j}"
        if vals:
            arr = np.array([v for _, v in vals])
            cross_r6[key] = {
                "n_methods_ok": len(vals),
                "median_m": round(float(np.median(arr)), 4),
                "mean_m": round(float(np.mean(arr)), 4),
                "stdev_m": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
                "min_m": round(float(arr.min()), 4),
                "max_m": round(float(arr.max()), 4),
                "loa_95_m": [round(float(np.mean(arr) - 1.96 * np.std(arr, ddof=1)), 4)
                                if len(arr) > 1 else None,
                              round(float(np.mean(arr) + 1.96 * np.std(arr, ddof=1)), 4)
                                if len(arr) > 1 else None],
                "per_method": [{"method": m, "distance_m": d} for m, d in vals],
            }
        else:
            cross_r6[key] = {"n_methods_ok": 0,
                              "median_m": None, "stdev_m": None,
                              "per_method": []}

    # ------ Stage 3 / 4 overlays per method ------
    print("[stage3,4] drawing per-method overlays ...")
    keypoints_pt = {k: (v[0], v[1]) if v else None for k, v in keypoints.items()}

    suffix_map = {
        METHOD_M1: "M1prime",
        METHOD_M2: "M2prime",
        METHOD_M3: "M3prime",
        METHOD_M4: "M4prime",
    }
    for mkey, res in method_results.items():
        title = METHOD_TITLES[mkey]
        suf = suffix_map[mkey]
        cv2.imwrite(str(STAGES_DIR / f"stage3_r5_intra_eye_distance_{suf}.jpg"),
                     draw_stage3_r5(image_bgr, instances, keypoints_pt,
                                      per_method_r5[mkey], title))
        cv2.imwrite(str(STAGES_DIR / f"stage4_r6_inter_right_eye_distance_{suf}.jpg"),
                     draw_stage4_r6(image_bgr, instances, keypoints_pt,
                                      per_method_r6[mkey], title))

    # ------ summary.json ------
    print("[summary] writing summary.json ...")
    inst_summary = []
    for inst in instances:
        idx = inst["idx"]
        per_inst = {
            "id": idx,
            "class": inst["class_name"],
            "class_id": inst["class_id"],
            "confidence": round(inst["confidence"], 4),
            "bbox": [round(v, 2) for v in inst["bbox"]],
            "mask_area_px": int(inst["mask"].sum()),
            "hybrid_keypoints": kp_per_inst[idx],
            "depth_at_keypoints_m": {
                mkey: {
                    "left": (round(per_method_depth_at[mkey][(idx, "left")], 4)
                              if per_method_depth_at[mkey][(idx, "left")] is not None else None),
                    "right": (round(per_method_depth_at[mkey][(idx, "right")], 4)
                              if per_method_depth_at[mkey][(idx, "right")] is not None else None),
                }
                for mkey in method_results.keys()
            },
        }
        inst_summary.append(per_inst)

    methods_summary = {}
    for mkey, res in method_results.items():
        methods_summary[mkey] = {
            "model": res.model_label,
            "paper": res.paper,
            "intrinsic_source": res.intrinsic_source,
            "status": res.status,
            "error": res.error,
            "deploy_seconds": (round(res.deploy_seconds, 2)
                                if res.deploy_seconds is not None else None),
            "inference_seconds": (round(res.inference_seconds, 2)
                                    if res.inference_seconds is not None else None),
            "intrinsic_K": (res.K.tolist() if res.K is not None else None),
            "depth_range_m": ([round(float(res.depth.min()), 4),
                                round(float(res.depth.max()), 4)]
                                if res.status == "ok" else None),
            "r5_intra": per_method_r5[mkey],
            "r6_inter": per_method_r6[mkey],
        }

    summary = {
        "image": IMAGE_PATH.name,
        "image_size_hw": [H_img, W_img],
        "pipeline_version": "v3_quad_depth",
        "stage_overlays": {
            "stage1_contour_segmentation": str(STAGES_DIR / "stage1_contour_segmentation.jpg"),
            "stage2_eye_segmentation": str(STAGES_DIR / "stage2_eye_segmentation.jpg"),
            **{f"stage3_r5_{suffix_map[mkey]}":
                 str(STAGES_DIR / f"stage3_r5_intra_eye_distance_{suffix_map[mkey]}.jpg")
               for mkey in method_results.keys()},
            **{f"stage4_r6_{suffix_map[mkey]}":
                 str(STAGES_DIR / f"stage4_r6_inter_right_eye_distance_{suffix_map[mkey]}.jpg")
               for mkey in method_results.keys()},
        },
        "instances": inst_summary,
        "hybrid_keypoint_detector": {
            "person_detector": "YOLOv8m-pose (Ultralytics 2023)",
            "cat_detector": ("OpenCV Haar frontalcatface (Viola-Jones CVPR 2001) + "
                              "anatomical L=0.67·fw / R=0.33·fw, "
                              f"version={CAT_ANATOMICAL_VERSION}"),
            "anatomical_correction": CAT_ANATOMICAL_VERSION,
            "min_kp_confidence": MIN_KP_CONF,
        },
        "sam_eye_mask": {
            "used_for": "stage2_visualization_only_NOT_used_for_distance",
            "model": "facebook/sam2.1-hiera-tiny",
            "prompt_strategy": "round3 box+ROI2x (carried over for visualization parity)",
        },
        "methods": methods_summary,
        "cross_method_consistency": {
            "r5_intra": cross_r5,
            "r6_inter": cross_r6,
            "loa_formula": "mean ± 1.96·stdev (n=4 methods, treat all-ok rows only)",
        },
        "discipline": {
            "fallback_policy": "STRICT: depth network 失敗即標 depth_estimation_failed (design_v3 §8)",
            "depth_invalid_at_keypoint": "z(u,v) ≤ 0 or NaN → entry marked fail (design_v3 §8)",
            "sam_mask_role": "stage2 visualization only, not used for distance (design_v3 §3)",
        },
    }

    out_path = METHODS_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] summary.json -> {out_path}")
    print(f"[done] 10 overlays under {STAGES_DIR}/")

    # ------ Textual recap ------
    print("\n===== R5 (intra-instance interocular) [meters] =====")
    for inst in instances:
        idx = inst["idx"]
        print(f"#{idx} {inst['class_name']}:")
        for mkey in method_results.keys():
            r = next(rec for rec in per_method_r5[mkey] if rec["instance_id"] == idx)
            short = mkey.replace("prime_", "' ").replace("_", " ")
            print(f"   {short:32s}: status={r['status']:30s}  "
                  f"d={r.get('distance_meters')}m")
        cross = cross_r5[f"{inst['class_name']}_#{idx}"]
        print(f"   CROSS-METHOD MEDIAN ± σ           : "
              f"{cross.get('median_m')} ± {cross.get('stdev_m')} m  "
              f"(n_ok={cross['n_methods_ok']}/4)")

    print("\n===== R6 (inter-instance right-eye) [meters] =====")
    for i, j in combinations(inst_idxs, 2):
        print(f"pair {i}<->{j}:")
        for mkey in method_results.keys():
            r = next(rec for rec in per_method_r6[mkey] if rec["pair"] == [i, j])
            short = mkey.replace("prime_", "' ").replace("_", " ")
            print(f"   {short:32s}: status={r['status']:30s}  "
                  f"d={r.get('distance_meters')}m")
        cross = cross_r6[f"{class_by_idx[i]}_#{i}__to__{class_by_idx[j]}_#{j}"]
        print(f"   CROSS-METHOD MEDIAN ± σ           : "
              f"{cross.get('median_m')} ± {cross.get('stdev_m')} m  "
              f"(n_ok={cross['n_methods_ok']}/4)")


if __name__ == "__main__":
    main()
