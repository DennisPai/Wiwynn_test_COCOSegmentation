"""
視覺化疊加模組。

功能：
1. 半透明 mask 上色
2. bbox + 標籤（含碰撞迴避，密集場景自動縮小字體）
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

# 最小眼睛距離（pixel），低於此值視為 heuristic 異常，不繪製 intra 連線
_MIN_INTRA_EYE_DIST_PX = 5.0


def _get_color(idx: int) -> Tuple[int, int, int]:
    """依動物序號取顏色（循環使用調色板）。"""
    return _PALETTE[idx % len(_PALETTE)]


def _label_font_scale(n_detections: int) -> float:
    """依偵測物件數決定標籤字體大小（密集場景縮小）。"""
    if n_detections <= 3:
        return 0.50
    elif n_detections <= 6:
        return 0.42
    else:
        return 0.35


def _find_free_label_pos(
    used_rects: List[Tuple[int, int, int, int]],
    x: int,
    y: int,
    tw: int,
    th: int,
    img_h: int,
    img_w: int,
    prefer_above: bool = True,
) -> Tuple[int, int]:
    """
    在不與已用標籤矩形重疊的位置放置新標籤。

    策略：從原始 y 開始，每次向上（或向下）移動 th+2，最多嘗試 8 次。
    回傳最終 (x, y) 文字基線位置。
    """
    margin = 2
    step = th + margin

    for attempt in range(10):
        if prefer_above:
            candidate_y = y - attempt * step
        else:
            candidate_y = y + attempt * step

        # 標籤框（文字基線在 candidate_y，框頂在 candidate_y - th）
        rect_top = candidate_y - th - margin
        rect_bot = candidate_y + margin
        rect_left = x - 1
        rect_right = x + tw + 1

        # 邊界限制
        if rect_top < 0:
            candidate_y = th + margin + 1
            rect_top = 0
        if rect_bot > img_h:
            candidate_y = img_h - margin - 1
            rect_bot = img_h
        if rect_right > img_w:
            x = max(0, img_w - tw - 2)
            rect_right = img_w

        # 檢查與已用矩形是否重疊
        overlap = False
        for (rl, rt, rr, rb) in used_rects:
            if rect_left < rr and rect_right > rl and rect_top < rb and rect_bot > rt:
                overlap = True
                break

        if not overlap:
            used_rects.append((rect_left, rect_top, rect_right, rect_bot))
            return x, candidate_y

    # 找不到空位：直接用最後嘗試的位置（接受重疊）
    used_rects.append((rect_left, rect_top, rect_right, rect_bot))  # type: ignore[possibly-undefined]
    return x, candidate_y  # type: ignore[possibly-undefined]


def draw_segmentation_overlay(
    image: np.ndarray,
    detections: List[AnimalDetection],
    alpha: float = 0.4,
    draw_bbox: bool = True,
    draw_label: bool = True,
    _shared_rects: Optional[List[Tuple[int, int, int, int]]] = None,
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
    _shared_rects : List, optional
        跨函式共用的已佔用標籤矩形清單（由 create_full_overlay 傳入以避免跨階段重疊）

    回傳
    ----
    np.ndarray
        疊加後的圖片（BGR）
    """
    img_h, img_w = image.shape[:2]
    output = image.copy()

    # 若無任何偵測，加浮水印提示
    if not detections:
        _draw_no_detection_watermark(output)
        return output

    n = len(detections)
    font_scale = _label_font_scale(n)
    used_label_rects: List[Tuple[int, int, int, int]] = _shared_rects if _shared_rects is not None else []

    for det in detections:
        color = _get_color(det.idx)

        # 繪製 mask（只在 mask 區域做混合，背景維持原圖不變暗）
        mask_bool = det.mask.astype(bool)
        if mask_bool.any():
            color_arr = np.array(color, dtype=np.float32)
            output[mask_bool] = (
                alpha * color_arr + (1 - alpha) * output[mask_bool].astype(np.float32)
            ).astype(np.uint8)

        if draw_bbox:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        if draw_label:
            x1, y1 = int(det.bbox[0]), int(det.bbox[1])
            label = f"{det.class_name} #{det.idx} ({det.confidence:.2f})"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, 1)

            lx, ly = _find_free_label_pos(
                used_label_rects,
                x=max(0, x1),
                y=max(th + 2, y1 - 5),
                tw=tw,
                th=th,
                img_h=img_h,
                img_w=img_w,
                prefer_above=True,
            )
            _draw_label(output, label, (lx, ly), color, font_scale=font_scale)

    return output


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
    n = len(eye_results)
    # 密集場景（≥7 隻動物）省略 L/R 文字，只繪製彩色圓點，減少視覺雜訊
    draw_lr_text = n < 7
    # 動物越多、個體越小，眼睛圓點也縮小
    actual_radius = max(3, radius - (n // 4))

    for result in eye_results:
        animal_idx = result.get("animal_idx", 0)
        color = _get_color(animal_idx)

        for side_key, side_label in [("left_eye", "L"), ("right_eye", "R")]:
            eye = result.get(side_key)
            if eye is None:
                continue

            x, y = int(eye["x"]), int(eye["y"])
            # 外圈（白色）+ 內圈（動物顏色）
            cv2.circle(output, (x, y), actual_radius + 2, (255, 255, 255), -1)
            cv2.circle(output, (x, y), actual_radius, color, -1)

            if draw_lr_text:
                # 標示 L/R（帶小背景，避免在雜亂背景難辨識）
                lx = x + actual_radius + 2
                ly = y - actual_radius
                font = cv2.FONT_HERSHEY_SIMPLEX
                fs = 0.35
                (tw, th), _ = cv2.getTextSize(side_label, font, fs, 1)
                # 小黑底
                cv2.rectangle(output, (lx - 1, ly - th - 1), (lx + tw + 1, ly + 2), (0, 0, 0), -1)
                cv2.putText(output, side_label, (lx, ly), font, fs, (255, 255, 255), 1, cv2.LINE_AA)

    return output


def draw_distance_lines(
    image: np.ndarray,
    distance_records: List[Dict],
    eye_results: List[Dict],
    unit: str = "px",
    _shared_rects: Optional[List[Tuple[int, int, int, int]]] = None,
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
    _shared_rects : List, optional
        跨函式共用的已佔用標籤矩形清單（由 create_full_overlay 傳入以避免跨階段重疊）

    回傳
    ----
    np.ndarray
        含量測線段的圖片
    """
    output = image.copy()
    img_h, img_w = output.shape[:2]

    # 建立 animal_idx → eye 座標索引
    eye_index: Dict[int, Dict] = {}
    for r in eye_results:
        eye_index[r["animal_idx"]] = r

    # 與 draw_segmentation_overlay 共用已佔用標籤矩形（避免跨階段重疊）
    used_dist_rects: List[Tuple[int, int, int, int]] = _shared_rects if _shared_rects is not None else []
    dist_font_scale = 0.45

    # 對於跨動物（inter）記錄，只繪製最短距離那一對（視覺不過載）
    # 計算哪一對 inter 距離最短，只標記該對
    inter_records = [r for r in distance_records if r.get("type") == "inter"]
    inter_draw_key: Optional[Tuple[int, int]] = None
    if inter_records:
        shortest = min(inter_records, key=lambda r: r.get("distance_px", float("inf")))
        inter_draw_key = (shortest["animal_i"], shortest["animal_j"])

    for rec in distance_records:
        dist_type = rec.get("type")
        value = rec.get("distance_px", 0)
        label = f"{value:.1f}{unit}"

        if dist_type == "intra":
            # 同一動物雙眼 —— 只有距離夠大才繪製（過小表示 heuristic 位置異常）
            idx = rec["animal_idx"]
            eyes = eye_index.get(idx, {})
            le = eyes.get("left_eye")
            re = eyes.get("right_eye")
            if le and re:
                p1 = (int(le["x"]), int(le["y"]))
                p2 = (int(re["x"]), int(re["y"]))
                dist = float(np.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2))
                if dist < _MIN_INTRA_EYE_DIST_PX:
                    continue  # 異常距離，略過
                color = _get_color(idx)
                cv2.line(output, p1, p2, color, 2, cv2.LINE_AA)
                # 距離標籤放在線段中點上方，並做碰撞迴避
                mid_x = (p1[0] + p2[0]) // 2
                mid_y = (p1[1] + p2[1]) // 2
                font = cv2.FONT_HERSHEY_SIMPLEX
                (tw, th), _ = cv2.getTextSize(label, font, dist_font_scale, 1)
                lx, ly = _find_free_label_pos(
                    used_dist_rects,
                    x=max(0, mid_x - tw // 2),
                    y=max(th + 2, mid_y - 8),
                    tw=tw,
                    th=th,
                    img_h=img_h,
                    img_w=img_w,
                    prefer_above=True,
                )
                _draw_label(output, label, (lx, ly), color, font_scale=dist_font_scale)

        elif dist_type == "inter":
            # 跨動物右眼：只繪製最短距離那一對（其餘仍在報告中，不在 overlay 畫）
            idx_i = rec["animal_i"]
            idx_j = rec["animal_j"]
            if inter_draw_key is not None and (idx_i, idx_j) != inter_draw_key:
                continue
            eyes_i = eye_index.get(idx_i, {})
            eyes_j = eye_index.get(idx_j, {})
            re_i = eyes_i.get("right_eye")
            re_j = eyes_j.get("right_eye")
            if re_i and re_j:
                p1 = (int(re_i["x"]), int(re_i["y"]))
                p2 = (int(re_j["x"]), int(re_j["y"]))
                # 跨動物用虛線：先深色描邊再白色主線，確保在任何背景下可見
                _draw_dashed_line(output, p1, p2, (40, 40, 40), thickness=3, dash_len=15)
                _draw_dashed_line(output, p1, p2, (255, 255, 255), thickness=1, dash_len=15)
                mid_x = (p1[0] + p2[0]) // 2
                mid_y = (p1[1] + p2[1]) // 2
                font = cv2.FONT_HERSHEY_SIMPLEX
                (tw, th), _ = cv2.getTextSize(label, font, dist_font_scale, 1)
                lx, ly = _find_free_label_pos(
                    used_dist_rects,
                    x=max(0, mid_x - tw // 2),
                    y=max(th + 2, mid_y - 8),
                    tw=tw,
                    th=th,
                    img_h=img_h,
                    img_w=img_w,
                    prefer_above=True,
                )
                _draw_label(output, label, (lx, ly), (200, 200, 200), font_scale=dist_font_scale)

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

    # 共用標籤矩形清單，避免各階段標籤互相覆蓋
    shared_rects: List[Tuple[int, int, int, int]] = []

    result = draw_segmentation_overlay(image, detections, _shared_rects=shared_rects)
    result = draw_eye_markers(result, eye_results)
    result = draw_distance_lines(result, distance_records, eye_results, unit=unit, _shared_rects=shared_rects)

    if output_path:
        save_overlay(result, output_path)

    return result


# ── 私有工具 ──────────────────────────────────────────────────────────────────


def _draw_no_detection_watermark(image: np.ndarray) -> None:
    """在無偵測結果時，於圖片右下角加上提示文字。"""
    h, w = image.shape[:2]
    text = "no animals detected"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x = w - tw - 10
    y = h - 10
    # 半透明黑底
    cv2.rectangle(image, (x - 4, y - th - 4), (x + tw + 4, y + baseline + 2), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), font, font_scale, (180, 180, 180), thickness, cv2.LINE_AA)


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

    # 黑色背景（帶邊距）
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
