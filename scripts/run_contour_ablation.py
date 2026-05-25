"""輪廓 segmentation ablation runner（C1-C4）。

Usage:
    python scripts/run_contour_ablation.py --method C1 \\
        --images-dir samples/sanity_100/images/ \\
        --output-dir outputs/ablation/contour_C1/

支援 --limit N 做 smoke test。
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import typer

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("run_contour_ablation")

app = typer.Typer(help="輪廓 segmentation ablation runner")


def get_method(method: str, device: str, confidence: float):
    if method == "C1":
        from src.models.contour_ablation.c1_yolov8x_seg import ContourC1
        return ContourC1(device=device, confidence=confidence)
    if method == "C2":
        from src.models.contour_ablation.c2_yolo11x_seg import ContourC2
        return ContourC2(device=device, confidence=confidence)
    if method == "C3":
        from src.models.contour_ablation.c3_mask2former import ContourC3
        return ContourC3(device=device, confidence=confidence)
    if method == "C4":
        from src.models.contour_ablation.c4_mask_rcnn import ContourC4
        return ContourC4(device=device, confidence=confidence)
    raise ValueError(f"Unknown method: {method}")


def render_overlay(image_bgr: np.ndarray, results: list) -> np.ndarray:
    out = image_bgr.copy()
    palette = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 255),
        (255, 0, 255), (255, 255, 0), (128, 0, 128), (0, 128, 128),
        (128, 128, 0), (0, 128, 255), (255, 128, 0), (128, 255, 0),
    ]
    for r in results:
        color = palette[r.animal_idx % len(palette)]
        if r.mask is not None:
            mask_overlay = np.zeros_like(out)
            mask_overlay[r.mask] = color
            out = cv2.addWeighted(out, 1.0, mask_overlay, 0.4, 0)
        x1, y1, x2, y2 = [int(v) for v in r.bbox]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"#{r.animal_idx} {r.class_name} {r.confidence:.2f}"
        cv2.putText(out, label, (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


@app.command()
def main(
    method: str = typer.Option(..., help="方法：C1 / C2 / C3 / C4"),
    images_dir: Path = typer.Option(..., help="圖片目錄"),
    output_dir: Path = typer.Option(..., help="輸出目錄"),
    limit: int = typer.Option(None, help="只處理前 N 張（smoke test 用）"),
    device: str = typer.Option("cpu", help="推論裝置"),
    confidence: float = typer.Option(0.25, help="信心門檻"),
):
    method = method.upper()
    if method not in ("C1", "C2", "C3", "C4"):
        raise typer.BadParameter(f"method must be C1/C2/C3/C4, got {method}")

    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = output_dir / "overlay"
    overlay_dir.mkdir(exist_ok=True)

    images = sorted([p for p in images_dir.glob("*.jpg")] + [p for p in images_dir.glob("*.png")])
    if limit:
        images = images[:limit]

    log.info(f"方法={method}, 圖片數={len(images)}, 裝置={device}")
    detector = get_method(method, device, confidence)

    predictions = []
    per_image_stats = []
    total_start = time.time()

    for img_path in images:
        image_id = img_path.stem
        log.info(f"處理 {image_id} ...")
        img = cv2.imread(str(img_path))
        if img is None:
            log.warning(f"  讀取失敗，跳過")
            continue

        t0 = time.time()
        results = detector.infer(img_path)
        elapsed = time.time() - t0

        # Serialize predictions (mask -> compact info)
        animals_serial = [
            {
                "animal_idx": r.animal_idx,
                "class_id": r.class_id,
                "class_name": r.class_name,
                "confidence": r.confidence,
                "bbox": r.bbox,
                "mask_info": (
                    {"height": int(r.mask.shape[0]), "width": int(r.mask.shape[1]),
                     "nonzero_pixels": int(r.mask.sum())}
                    if r.mask is not None else None
                ),
                "method": r.method,
            }
            for r in results
        ]
        predictions.append({
            "image_id": image_id,
            "image_path": str(img_path.relative_to(Path.cwd())) if Path.cwd() in img_path.parents else str(img_path),
            "n_animals": len(results),
            "animals": animals_serial,
            "infer_time_s": elapsed,
        })
        per_image_stats.append({
            "image_id": image_id,
            "n_animals": len(results),
            "infer_time_s": elapsed,
        })

        # Save overlay
        overlay = render_overlay(img, results)
        cv2.imwrite(str(overlay_dir / f"{image_id}.jpg"), overlay)

        # Save per-image masks compactly (npz)
        if results:
            masks_dict = {f"animal_{r.animal_idx}_mask": r.mask.astype(np.uint8)
                          for r in results if r.mask is not None}
            if masks_dict:
                np.savez_compressed(output_dir / f"{image_id}_masks.npz", **masks_dict)

        log.info(f"  {len(results)} 隻動物，{elapsed:.2f}s")

    total_elapsed = time.time() - total_start

    # Write predictions.json
    with open(output_dir / "predictions.json", "w") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    # Write runtime_stats.json
    stats = {
        "method": method,
        "n_images": len(images),
        "total_time_s": total_elapsed,
        "avg_time_per_image_s": total_elapsed / max(len(images), 1),
        "per_image": per_image_stats,
    }
    with open(output_dir / "runtime_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    log.info(f"=== {method} done: {len(images)} 張, 總 {total_elapsed:.1f}s, 平均 {stats['avg_time_per_image_s']:.2f}s/張 ===")


if __name__ == "__main__":
    app()
