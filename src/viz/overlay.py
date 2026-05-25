"""
視覺化疊加模組。

功能：
1. 半透明 mask 上色
2. bbox + 標籤
3. 眼睛位置（以彩色圓點標示）
4. 量測線段（雙眼距離）
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.models.segmenter import AnimalDetection


# 預定義顏色調色板（BGR 格式）
_PALETTE = [
    (86, 180, 233),   # 天藍
    (230, 159, 0),    # 橙
    (0, 158, 115),    # 翠綠
    (204, 121, 167),  # 玫瑰
    (0, 114, 178),    # 深藍
    (213, 94, 0),     # 橘紅
    (0, 178, 169),    # 青
    (240, 228, 66),   # 黃
]


def _get_color(idx: int) -> Tuple[int, int, int]:
    """依動物序號取顏色（循環使用調色板）。"""
    return _PALETTE[idx % len(_PALETTE)]


def draw_segmentation_overlay(
    image: np.ndarray,
    detections: List[AnimalDetection],
    alpha: float = 0.4,
    draw_bbox: bool = True,
    draw_label: bool = True,
) -> np.ndarray:
    """
    在圖片上疊加分割 mask + bbox + 標籤。

    參數
    ----
    image : np.ndarray
        原圖（BGR，H × W × 3）
    detections : List[AnimalDetection]
        分割結果列表
    alpha : float
        mask 透明度（0=完全透明，1=完全不透明）
    draw_bbox : bool
        是否繪製 bounding box
    draw_label : bool
        是否繪製類別標籤

    回傳
    ----
    np.ndarray
        疊加後的圖片（BGR）
    """
    output = image.copy()
    overlay = image.copy()

    for det in detections:
        color = _get_color(det.idx)

        # 繪製 mask（只在 mask 區域做混合，背景維持原圖不變暗）
        mask_bool = det.mask.astype(bool)
        if mask_bool.any():
            color_arr = np.array(color, dtype=np.float32)
            overlay[mask_bool] = (
                alpha * color_arr + (1 - alpha) * overlay[mask_bool].astype(np.float32)
            ).astype(np.uint8)

        if draw_bbox:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

        if draw_label:
            x1, y1 = int(det.bbox[0]), int(det.bbox[1])
            label = f"{det.class_name} #{det.idx} ({det.confidence:.2f})"
            _draw_label(overlay, label, (x1, y1 - 5), color)

    return overlay


def draw_eye_markers(
    image: np.ndarray,
    eye_results: List[Dict],
    radius: int = 6,
) -> np.ndarray:
    """
    在圖片上標示眼睛位置。

    參數
    ----
    image : np.ndarray
        原圖或已疊加 mask 的圖
    eye_results : List[Dict]
        eye_detector 回傳的結果列表，每個 dict 含：
        {
            "animal_idx": int,
            "left_eye": {"x": float, "y": float, "confidence": float, "method": str} | None,
            "right_eye": {"x": float, "y": float, "confidence": float, "method": str} | None,
        }
    radius : int
        眼睛圓點半徑

    回傳
    ----
    np.ndarray
        含眼睛標記的圖片
    """
    output = image.copy()

    for result in eye_results:
        animal_idx = result.get("animal_idx", 0)
        color = _get_color(animal_idx)

        for side_key, side_label in [("left_eye", "L"), ("right_eye", "R")]:
            eye = result.get(side_key)
            if eye is None:
                continue

            x, y = int(eye["x"]), int(eye["y"])
            # 外圈（白色）+ 內圈（動物顏色）
            cv2.circle(output, (x, y), radius + 2, (255, 255, 255), -1)
            cv2.circle(output, (x, y), radius, color, -1)

            # 標示 L/R
            cv2.putText(
                output,
                side_label,
                (x + radius + 2, y - radius),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                output,
                side_label,
                (x + radius + 2, y - radius),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
            )

    return output


def draw_distance_lines(
    image: np.ndarray,
    distance_records: List[Dict],
    eye_results: List[Dict],
    unit: str = "px",
) -> np.ndarray:
    """
    繪製量測線段（雙眼距離 + 跨動物右眼距離）。

    參數
    ----
    image : np.ndarray
        已有 mask + eye 標記的圖
    distance_records : List[Dict]
        distance.py 回傳的量測結果
    eye_results : List[Dict]
        eye_detector 回傳的結果（用於取座標）
    unit : str
        單位標示（"px" 或 "cm"）

    回傳
    ----
    np.ndarray
        含量測線段的圖片
    """
    output = image.copy()

    # 建立 animal_idx → eye 座標索引
    eye_index: Dict[int, Dict] = {}
    for r in eye_results:
        eye_index[r["animal_idx"]] = r

    for rec in distance_records:
        dist_type = rec.get("type")
        value = rec.get("distance_px", 0)
        label = f"{value:.1f}{unit}"

        if dist_type == "intra":
            # 同一動物雙眼
            idx = rec["animal_idx"]
            eyes = eye_index.get(idx, {})
            le = eyes.get("left_eye")
            re = eyes.get("right_eye")
            if le and re:
                p1 = (int(le["x"]), int(le["y"]))
                p2 = (int(re["x"]), int(re["y"]))
                color = _get_color(idx)
                cv2.line(output, p1, p2, color, 2, cv2.LINE_AA)
                mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2 - 6)
                _draw_label(output, label, mid, color, font_scale=0.45)

        elif dist_type == "inter":
            # 跨動物右眼
            idx_i = rec["animal_i"]
            idx_j = rec["animal_j"]
            eyes_i = eye_index.get(idx_i, {})
            eyes_j = eye_index.get(idx_j, {})
            re_i = eyes_i.get("right_eye")
            re_j = eyes_j.get("right_eye")
            if re_i and re_j:
                p1 = (int(re_i["x"]), int(re_i["y"]))
                p2 = (int(re_j["x"]), int(re_j["y"]))
                # 跨動物用白色虛線（近似）
                _draw_dashed_line(output, p1, p2, (255, 255, 255), dash_len=15)
                mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2 - 6)
                _draw_label(output, label, mid, (200, 200, 200), font_scale=0.4)

    return output


def save_overlay(
    image: np.ndarray,
    output_path: Path | str,
) -> None:
    """儲存疊加圖片到磁碟。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def create_full_overlay(
    image_path: Path | str,
    detections: List[AnimalDetection],
    eye_results: List[Dict],
    distance_records: List[Dict],
    output_path: Optional[Path | str] = None,
    unit: str = "px",
) -> np.ndarray:
    """
    一次呼叫完成所有疊加：mask + bbox + label + 眼睛 + 量測線。

    回傳已疊加圖片（BGR numpy array），並視情況儲存至 output_path。
    """
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"無法讀取圖片：{image_path}")

    result = draw_segmentation_overlay(image, detections)
    result = draw_eye_markers(result, eye_results)
    result = draw_distance_lines(result, distance_records, eye_results, unit=unit)

    if output_path:
        save_overlay(result, output_path)

    return result


# ── 私有工具 ──────────────────────────────────────────────────────────────────


def _draw_label(
    image: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    color: Tuple[int, int, int],
    font_scale: float = 0.5,
    thickness: int = 1,
) -> None:
    """繪製帶背景的文字標籤。"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos

    # 黑色背景
    cv2.rectangle(
        image,
        (x - 1, y - th - baseline - 1),
        (x + tw + 1, y + baseline - 1),
        (0, 0, 0),
        -1,
    )
    # 文字
    cv2.putText(image, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def _draw_dashed_line(
    image: np.ndarray,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 15,
) -> None:
    """繪製虛線（近似，用多段實線模擬）。"""
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    dist = max(1, int(np.sqrt(dx ** 2 + dy ** 2)))

    steps = dist // (dash_len * 2)
    for s in range(steps + 1):
        t0 = s * 2 * dash_len / dist
        t1 = min(1.0, (s * 2 + 1) * dash_len / dist)
        pt0 = (int(x1 + dx * t0), int(y1 + dy * t0))
        pt1 = (int(x1 + dx * t1), int(y1 + dy * t1))
        cv2.line(image, pt0, pt1, color, thickness, cv2.LINE_AA)
