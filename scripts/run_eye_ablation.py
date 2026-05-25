"""
統一 CLI Runner — 眼睛 segmentation ablation 方案

用法：
    python scripts/run_eye_ablation.py \\
        --method E1 \\
        --images-dir samples/sanity_100/images/ \\
        --output-dir outputs/ablation/eye_E1/ \\
        [--limit 5]

方法：
    E1  — ViTPose++ AP-10K → SAM 2.1 point prompt
    E2  — Florence-2 phrase grounding → SAM 2.1 box prompt
    E3  — Florence-2 species-specific prompt（VLPart fallback）→ SAM 2.1 box prompt
    E4  — Haar cascade baseline（現有 eye_detector.py，不需模型下載）

輸出：
    outputs/ablation/eye_<method>/predictions.json
    outputs/ablation/eye_<method>/overlay/<image_id>.jpg
    outputs/ablation/eye_<method>/runtime_stats.json
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import typer

# ── 路徑設定（允許從 project root 直接執行）─────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.models.eye_ablation.common import EyeMaskResult
from src.models.segmenter import AnimalDetection, AnimalSegmenter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_eye_ablation")

# ── 支援的方法 ────────────────────────────────────────────────────────────────
SUPPORTED_METHODS = ["E1", "E2", "E3", "E4"]

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


# ── 方法載入 ──────────────────────────────────────────────────────────────────

def load_method(method: str, device: str = "cpu"):
    """動態載入對應的 ablation 方案 class。"""
    if method == "E1":
        from src.models.eye_ablation.e1_vitpose_sam2 import E1ViTPoseSAM2
        return E1ViTPoseSAM2(device=device)
    elif method == "E2":
        from src.models.eye_ablation.e2_grounded_sam2 import E2GroundedSAM2
        return E2GroundedSAM2(device=device)
    elif method == "E3":
        from src.models.eye_ablation.e3_vlpart import E3VLPart
        return E3VLPart(device=device)
    elif method == "E4":
        from src.models.eye_detector import EyeDetector
        return EyeDetector()
    else:
        raise ValueError(f"Unknown method: {method}. Choose from {SUPPORTED_METHODS}")


# ── 推論介面封裝（統一呼叫 API）─────────────────────────────────────────────

def run_method_on_image(
    method_name: str,
    model,
    image_bgr: np.ndarray,
    detections: List[AnimalDetection],
) -> List[EyeMaskResult]:
    """
    統一介面：呼叫 E1/E2/E3 或 E4（EyeDetector）並轉換成 EyeMaskResult 列表。
    """
    if method_name in ("E1", "E2", "E3"):
        return model.infer(image_bgr, detections)
    elif method_name == "E4":
        # E4 EyeDetector 回傳 List[AnimalEyeResult]，需轉換成 EyeMaskResult
        eye_results_e4 = model.detect_batch(image_bgr, detections)
        return _convert_e4_results(eye_results_e4)
    else:
        raise ValueError(f"Unknown method: {method_name}")


def _convert_e4_results(eye_results_e4) -> List[EyeMaskResult]:
    """
    將 EyeDetector（E4）的 AnimalEyeResult 列表轉換成 EyeMaskResult 列表。

    E4 只有 keypoint，沒有 mask，所以 mask=None。
    """
    results: List[EyeMaskResult] = []
    for er in eye_results_e4:
        for side, kp in [("left", er.left_eye), ("right", er.right_eye)]:
            if kp is None:
                continue
            results.append(EyeMaskResult(
                animal_idx=er.animal_idx,
                eye_side=side,
                mask=None,
                centroid=(float(kp.x), float(kp.y)),
                confidence=float(kp.confidence),
                method="E4_haar_baseline",
            ))
    return results


# ── 視覺化 ────────────────────────────────────────────────────────────────────

def draw_eye_overlay(
    image_bgr: np.ndarray,
    detections: List[AnimalDetection],
    eye_results: List[EyeMaskResult],
    method_name: str,
) -> np.ndarray:
    """
    在原圖上疊加眼睛 mask + centroid 標記 + 動物 bbox。

    顏色：
    - 動物 bbox：綠色
    - left eye mask：藍色（半透明）
    - right eye mask：紅色（半透明）
    - single eye：黃色
    - centroid 點：白色圓點 + 文字標籤
    """
    overlay = image_bgr.copy()
    alpha = 0.45

    # 顏色定義（BGR）
    color_map = {
        "left": (255, 100, 50),    # 藍橙
        "right": (50, 100, 255),   # 紅藍
        "single": (0, 220, 220),   # 黃色
    }

    # 畫動物 bbox
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 200, 0), 2)
        label = f"#{det.idx} {det.class_name}"
        cv2.putText(overlay, label, (x1, max(y1 - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)

    # 畫眼睛 mask + centroid
    for er in eye_results:
        color = color_map.get(er.eye_side, (128, 128, 128))

        # 疊加 mask
        if er.mask is not None and np.any(er.mask):
            mask_colored = np.zeros_like(image_bgr)
            mask_colored[er.mask] = color
            cv2.addWeighted(mask_colored, alpha, overlay, 1 - alpha, 0, overlay)
            # mask 邊界
            contours, _ = cv2.findContours(
                er.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, color, 1)

        # 畫 centroid 點
        cx, cy = int(er.centroid[0]), int(er.centroid[1])
        if 0 <= cx < overlay.shape[1] and 0 <= cy < overlay.shape[0]:
            cv2.circle(overlay, (cx, cy), 4, (255, 255, 255), -1)
            cv2.circle(overlay, (cx, cy), 5, color, 1)
            label = f"{er.eye_side[0].upper()}{er.animal_idx}"
            cv2.putText(overlay, label, (cx + 6, cy - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

    # 方法標籤
    cv2.putText(
        overlay, f"method={method_name}",
        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA
    )

    return overlay


# ── 主要 CLI ──────────────────────────────────────────────────────────────────

@app.command()
def main(
    method: str = typer.Option(..., help="方法：E1 / E2 / E3 / E4"),
    images_dir: Path = typer.Option(..., help="圖片目錄（jpg/png）"),
    output_dir: Path = typer.Option(..., help="輸出目錄"),
    limit: Optional[int] = typer.Option(None, help="只處理前 N 張（smoke test 用）"),
    device: str = typer.Option("cpu", help="推論裝置（cpu / cuda）"),
    yolo_model: str = typer.Option("yolov8x-seg.pt", help="YOLO 模型名稱"),
    yolo_conf: float = typer.Option(0.25, help="YOLO 信心門檻"),
):
    """
    眼睛 segmentation ablation runner。

    執行範例（smoke test 5 張）：
        python scripts/run_eye_ablation.py \\
            --method E1 \\
            --images-dir samples/images/ \\
            --output-dir outputs/ablation/eye_E1/ \\
            --limit 5
    """
    method = method.upper()
    if method not in SUPPORTED_METHODS:
        typer.echo(f"[ERROR] method must be one of {SUPPORTED_METHODS}", err=True)
        raise typer.Exit(code=1)

    # 建立輸出目錄
    output_dir = output_dir / f"eye_{method}" if not output_dir.name.startswith("eye_") else output_dir
    overlay_dir = output_dir / "overlay"
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    # 收集圖片
    image_paths = sorted(
        [p for p in images_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    if not image_paths:
        typer.echo(f"[ERROR] No images found in {images_dir}", err=True)
        raise typer.Exit(code=1)

    if limit is not None:
        image_paths = image_paths[:limit]
        logger.info("smoke test 模式：只處理前 %d 張", limit)

    logger.info("方法=%s, 圖片數=%d, 裝置=%s", method, len(image_paths), device)

    # 載入模型（延遲載入，這裡觸發）
    logger.info("[YOLO] 載入 %s", yolo_model)
    segmenter = AnimalSegmenter(model_name=yolo_model, device=device, confidence_threshold=yolo_conf)

    logger.info("[%s] 載入 ablation 方案", method)
    eye_model = load_method(method, device=device)

    # 推論主迴圈
    all_predictions = []
    runtime_stats = []
    total_start = time.time()

    for img_path in image_paths:
        image_id = img_path.stem
        logger.info("處理 %s ...", image_id)

        # 讀圖
        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            logger.warning("無法讀取 %s，跳過", img_path)
            continue

        t0 = time.time()

        # Step 1: 動物分割
        t_yolo_start = time.time()
        detections = segmenter.infer(img_path)
        t_yolo = time.time() - t_yolo_start

        logger.info("  YOLO: %d 隻動物 (%.2fs)", len(detections), t_yolo)

        # Step 2: 眼睛 segmentation
        t_eye_start = time.time()
        eye_results = run_method_on_image(method, eye_model, image_bgr, detections)
        t_eye = time.time() - t_eye_start

        t_total = time.time() - t0
        logger.info(
            "  眼睛: %d 個結果 (eye=%.2fs, total=%.2fs)",
            len(eye_results), t_eye, t_total
        )

        # CPU 100 秒/張警告
        if t_total > 100.0:
            logger.warning("  [WARN] 本張推論超過 100 秒 (%.1fs)", t_total)

        # Step 3: 視覺化 overlay
        overlay = draw_eye_overlay(image_bgr, detections, eye_results, method)
        overlay_path = overlay_dir / f"{image_id}.jpg"
        cv2.imwrite(str(overlay_path), overlay)

        # 組裝 prediction record
        # 按動物分組
        animals_dict: Dict[int, dict] = {}
        for det in detections:
            animals_dict[det.idx] = {
                "animal_idx": det.idx,
                "class_name": det.class_name,
                "bbox": det.bbox,
                "confidence": round(float(det.confidence), 4),
                "eye_results": [],
            }

        for er in eye_results:
            if er.animal_idx not in animals_dict:
                animals_dict[er.animal_idx] = {
                    "animal_idx": er.animal_idx,
                    "class_name": "unknown",
                    "bbox": [],
                    "confidence": 0.0,
                    "eye_results": [],
                }
            animals_dict[er.animal_idx]["eye_results"].append(er.to_dict())

        all_predictions.append({
            "image_id": image_id,
            "image_path": str(img_path),
            "animals": list(animals_dict.values()),
        })

        runtime_stats.append({
            "image_id": image_id,
            "n_animals": len(detections),
            "n_eye_results": len(eye_results),
            "yolo_time_s": round(t_yolo, 3),
            "eye_time_s": round(t_eye, 3),
            "total_time_s": round(t_total, 3),
        })

    total_elapsed = time.time() - total_start

    # 儲存輸出
    pred_path = output_dir / "predictions.json"
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(all_predictions, f, ensure_ascii=False, indent=2)

    stats_summary = {
        "method": method,
        "n_images": len(runtime_stats),
        "total_time_s": round(total_elapsed, 3),
        "avg_time_per_image_s": round(total_elapsed / max(len(runtime_stats), 1), 3),
        "per_image": runtime_stats,
    }
    stats_path = output_dir / "runtime_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_summary, f, ensure_ascii=False, indent=2)

    # 摘要輸出
    typer.echo("\n" + "=" * 60)
    typer.echo(f"方法      : {method}")
    typer.echo(f"圖片數    : {len(runtime_stats)}")
    typer.echo(f"總耗時    : {total_elapsed:.1f}s")
    typer.echo(f"平均/張   : {total_elapsed / max(len(runtime_stats), 1):.1f}s")
    typer.echo(f"predictions: {pred_path}")
    typer.echo(f"runtime    : {stats_path}")
    typer.echo(f"overlay    : {overlay_dir}")
    typer.echo("=" * 60)


if __name__ == "__main__":
    app()
