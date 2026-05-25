"""
CLI 入口（typer）。

命令：
- run                    — 對一批圖片執行完整 pipeline
- count-check            — 偵測數量比例統計（注意：不計算 mIoU / mAP）
- evaluate-segmentation  — 使用 COCO GT 計算真實 mIoU + mAP@0.5/0.75
- download-coco          — 下載 COCO val2017 資料集
- serve                  — 啟動 FastAPI 服務
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.table import Table
from rich import print as rprint

app = typer.Typer(
    name="animal-eye",
    help="COCO 動物實例分割與雙眼距離量測工具",
    add_completion=False,
)

console = Console()


# ── run 命令 ─────────────────────────────────────────────────────────────────


@app.command()
def run(
    images: Path = typer.Option(
        ...,
        "--images",
        "-i",
        help="圖片目錄或單一圖片路徑",
        exists=True,
    ),
    output_dir: Path = typer.Option(
        Path("outputs"),
        "--output-dir",
        "-o",
        help="視覺化輸出目錄",
    ),
    report_dir: Path = typer.Option(
        Path("reports"),
        "--report-dir",
        "-r",
        help="報告輸出目錄",
    ),
    device: str = typer.Option(
        "cpu",
        "--device",
        "-d",
        help="推論裝置（cpu/cuda/mps）",
    ),
    confidence: float = typer.Option(
        0.25,
        "--confidence",
        "-c",
        help="YOLOv8 信心閾值（0.0-1.0）",
    ),
    scale_ref: Optional[float] = typer.Option(
        None,
        "--scale-ref",
        help="尺度換算比例（cm/px），不指定則保持 pixel 單位",
    ),
    save_overlay: bool = typer.Option(
        True,
        "--save-overlay/--no-save-overlay",
        help="是否儲存視覺化結果",
    ),
    gt_path: Optional[Path] = typer.Option(
        None,
        "--gt",
        help="手標 GT JSON 路徑（用於 OKS 評估）",
    ),
):
    """
    對一批圖片執行完整 pipeline：
    分割 → 眼睛偵測 → 距離量測 → 驗證 → 視覺化 → 報告
    """
    from src.config import settings
    from src.models.segmenter import AnimalSegmenter
    from src.models.eye_detector import EyeDetector
    from src.metrology.distance import compute_all_distances
    from src.metrology.validator import validate_all
    from src.viz.overlay import create_full_overlay
    from src.report.generator import generate_run_report

    import cv2

    # 收集圖片路徑
    image_paths = _collect_image_paths(images)
    if not image_paths:
        console.print("[red]找不到圖片檔案。[/red]")
        raise typer.Exit(code=1)

    console.print(f"[cyan]找到 {len(image_paths)} 張圖片[/cyan]")

    # 初始化模型
    segmenter = AnimalSegmenter(
        model_name=settings.yolo_model,
        device=device,
        confidence_threshold=confidence,
    )
    eye_detector = EyeDetector(haar_cascade_dir=settings.haar_cascade_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # 逐圖處理
    all_detections = {}
    all_eye_results = {}
    all_distances = {}
    all_validations = {}

    for img_path in image_paths:
        console.print(f"處理：[bold]{img_path.name}[/bold]")

        image = cv2.imread(str(img_path))
        if image is None:
            console.print(f"  [yellow]警告：無法讀取 {img_path.name}，跳過[/yellow]")
            continue

        # 分割
        detections = segmenter.infer(img_path)
        console.print(f"  偵測到 {len(detections)} 隻動物")

        # 眼睛偵測
        eye_results = eye_detector.detect_batch(image, detections)

        # 距離計算
        distances = compute_all_distances(eye_results, scale_ref_cm_per_px=scale_ref)

        # 驗證
        validations = validate_all(eye_results, detections, distances)

        # 儲存結果
        file_name = img_path.name
        all_detections[file_name] = detections
        all_eye_results[file_name] = [er.to_dict() for er in eye_results]
        all_distances[file_name] = distances
        all_validations[file_name] = [vr.to_dict() for vr in validations]

        # 視覺化
        if save_overlay:
            overlay_path = output_dir / f"overlay_{file_name}"
            create_full_overlay(
                image_path=img_path,
                detections=detections,
                eye_results=[er.to_dict() for er in eye_results],
                distance_records=distances,
                output_path=overlay_path,
                unit="cm" if scale_ref else "px",
            )
            console.print(f"  視覺化已儲存：[green]{overlay_path}[/green]")

        # 印出距離結果
        _print_distance_table(distances, scale_ref)

    # 產生報告
    import datetime
    report_name = f"report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    report_path = report_dir / report_name
    generate_run_report(
        image_paths=image_paths,
        all_detections=all_detections,
        all_eye_results=all_eye_results,
        all_distances=all_distances,
        all_validations=all_validations,
        output_path=report_path,
        scale_ref_cm_per_px=scale_ref,
    )
    console.print(f"\n[bold green]報告已儲存：{report_path}[/bold green]")

    # OKS 評估（如有 GT）
    if gt_path and gt_path.exists():
        from src.eval.keypoint_metrics import evaluate_with_gt

        flat_eye_results = []
        for file_name, eye_list in all_eye_results.items():
            for er in eye_list:
                er["image_file"] = file_name
                flat_eye_results.append(er)

        eval_result = evaluate_with_gt(flat_eye_results, gt_path)
        console.print(
            f"\n[bold]OKS 評估[/bold]：mean_oks={eval_result.get('mean_oks', 'N/A'):.3f}，"
            f"mean_pixel_error={eval_result.get('mean_pixel_error_px', 'N/A'):.1f}px"
        )


# ── count-check 命令（原 evaluate，重新命名以正確反映功能）─────────────────


@app.command(name="count-check")
def count_check(
    annotation_path: Path = typer.Option(
        ...,
        "--annotation",
        "-a",
        help="instances_val2017.json 路徑",
        exists=True,
    ),
    images_dir: Path = typer.Option(
        ...,
        "--images-dir",
        help="COCO val2017 圖片目錄",
        exists=True,
    ),
    n_samples: int = typer.Option(
        20,
        "--n-samples",
        help="評估圖片數",
    ),
    device: str = typer.Option("cpu", "--device"),
):
    """
    偵測數量比例統計（注意：此命令只計算偵測到的動物數 vs GT 數量比例，
    不計算 mIoU / mAP 等分割品質指標）。
    若需要真實分割評估，請使用 evaluate-segmentation 命令。
    """
    from src.data.coco_loader import filter_multi_animal_images
    from src.models.segmenter import AnimalSegmenter

    console.print("[cyan]載入 COCO annotation...[/cyan]")
    console.print("[yellow]注意：此命令只統計偵測數量比例，非 mIoU/mAP 評估[/yellow]")
    records = filter_multi_animal_images(annotation_path, min_count=2)
    console.print(f"找到 {len(records)} 張多動物圖片")

    samples = records[:n_samples]
    segmenter = AnimalSegmenter(device=device)

    detection_ratios = []
    for rec in samples:
        img_path = images_dir / rec["file_name"]
        if not img_path.exists():
            continue

        detections = segmenter.infer(img_path)
        console.print(
            f"  {rec['file_name']}：偵測 {len(detections)} 隻（GT {rec['animal_count']} 隻）"
        )
        # 只算偵測數量比例（min/max），不是 IoU
        detection_ratios.append(
            min(len(detections), rec["animal_count"]) / max(rec["animal_count"], 1)
        )

    if detection_ratios:
        avg = sum(detection_ratios) / len(detection_ratios)
        console.print(f"\n[bold]平均偵測數量比例[/bold]：{avg:.2%}（{len(detection_ratios)} 張）")
        console.print("[yellow]提醒：此數值不等同於 mAP 或 mIoU，請使用 evaluate-segmentation 取得真實評估指標[/yellow]")


# ── evaluate-segmentation 命令（真實 mIoU + mAP 評估）─────────────────────


@app.command(name="evaluate-segmentation")
def evaluate_segmentation(
    annotation_path: Path = typer.Option(
        ...,
        "--annotation",
        "-a",
        help="instances_val2017.json 路徑",
        exists=True,
    ),
    images_dir: Path = typer.Option(
        ...,
        "--images-dir",
        help="COCO val2017 圖片目錄（需包含對應圖片）",
        exists=True,
    ),
    n_samples: int = typer.Option(
        30,
        "--n-samples",
        help="評估圖片數（建議 ≥ 30 張）",
    ),
    device: str = typer.Option("cpu", "--device"),
    output_baseline: Optional[Path] = typer.Option(
        None,
        "--output-baseline",
        help="將評估結果寫入 Markdown 檔（如 docs/evaluation_baseline.md）",
    ),
):
    """
    使用 COCO GT 計算真實分割品質：mIoU + mAP@0.5 / mAP@0.75 / mAP@[.5:.95]。
    需要已安裝 pycocotools。

    與 count-check 的差異：
    - count-check 只比較「偵測到幾隻」vs「GT 幾隻」
    - evaluate-segmentation 計算每個 mask 的真實 IoU + COCO AP
    """
    import json
    import datetime

    import numpy as np

    from src.data.coco_loader import filter_multi_animal_images
    from src.models.segmenter import AnimalSegmenter
    from src.eval.segmentation_metrics import (
        compute_mask_iou,
        compute_coco_map,
        mask_to_coco_rle,
    )

    try:
        from pycocotools.coco import COCO  # type: ignore
        has_pycocotools = True
    except ImportError:
        has_pycocotools = False
        console.print("[yellow]警告：pycocotools 未安裝，僅計算 mIoU（跳過 mAP）[/yellow]")

    console.print("[cyan]載入 COCO annotation...[/cyan]")
    records = filter_multi_animal_images(annotation_path, min_count=2)
    console.print(f"找到 {len(records)} 張多動物圖片，取前 {n_samples} 張評估")
    samples = records[:n_samples]

    segmenter = AnimalSegmenter(device=device)

    # 載入完整 annotation（用於取 GT mask）
    with open(annotation_path, "r") as f:
        coco_data = json.load(f)

    # image_id → annotations 索引
    ann_by_image: dict = {}
    for ann in coco_data.get("annotations", []):
        iid = ann["image_id"]
        ann_by_image.setdefault(iid, []).append(ann)

    # category_id → name 索引（只取動物類）
    animal_cat_ids = {c["id"]: c["name"] for c in coco_data.get("categories", [])
                      if c["name"] in {
                          "bird", "cat", "dog", "horse", "sheep",
                          "cow", "elephant", "bear", "zebra", "giraffe"
                      }}

    all_ious: list[float] = []
    pred_results: list[dict] = []  # COCO 格式，用於 compute_coco_map

    import cv2

    processed = 0
    for rec in samples:
        img_path = images_dir / rec["file_name"]
        if not img_path.exists():
            continue

        image_id = rec["image_id"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]

        # 取 GT annotations（只取動物類）
        gt_anns = [
            a for a in ann_by_image.get(image_id, [])
            if a.get("category_id") in animal_cat_ids and not a.get("iscrowd", 0)
        ]
        if not gt_anns:
            continue

        # 執行分割推論
        detections = segmenter.infer(img_path)

        # 對每個 GT annotation，找 pred mask IoU 最高的 detection
        for gt_ann in gt_anns:
            gt_seg = gt_ann.get("segmentation")
            if not gt_seg:
                continue

            # 將 COCO polygon 轉為 mask
            try:
                if has_pycocotools:
                    from pycocotools import mask as coco_mask_util
                    if isinstance(gt_seg, list):
                        rle = coco_mask_util.frPyObjects(gt_seg, h, w)
                        gt_mask = coco_mask_util.decode(coco_mask_util.merge(rle)).astype(bool)
                    else:
                        gt_mask = coco_mask_util.decode(gt_seg).astype(bool)
                else:
                    # Fallback：用 cv2 polygon rasterize
                    gt_mask = np.zeros((h, w), dtype=bool)
                    if isinstance(gt_seg, list):
                        for poly in gt_seg:
                            pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
                            cv2.fillPoly(gt_mask.view(np.uint8), [pts], 1)
            except Exception:
                continue

            # 找最佳 pred mask
            best_iou = 0.0
            best_det = None
            for det in detections:
                if det.mask.shape != gt_mask.shape:
                    continue
                iou = compute_mask_iou(det.mask, gt_mask)
                if iou > best_iou:
                    best_iou = iou
                    best_det = det

            all_ious.append(best_iou)

            # 準備 COCO 格式預測（用於 mAP）
            if best_det is not None and best_iou > 0:
                rle = mask_to_coco_rle(best_det.mask)
                pred_results.append({
                    "image_id": image_id,
                    "category_id": gt_ann["category_id"],
                    "segmentation": rle,
                    "score": float(best_det.confidence),
                })

        processed += 1
        console.print(f"  [{processed}/{len(samples)}] {rec['file_name']}：{len(detections)} 偵測 vs {len(gt_anns)} GT")

    # ── 輸出結果 ──────────────────────────────────────────────────────────
    miou = float(np.mean(all_ious)) if all_ious else 0.0
    n_pairs = len(all_ious)

    console.print(f"\n[bold green]評估結果（{processed} 張，{n_pairs} mask 對）[/bold green]")
    console.print(f"  mIoU：[bold]{miou:.4f}[/bold]")

    map_results = None
    if has_pycocotools and pred_results:
        console.print("[cyan]計算 COCO mAP...[/cyan]")
        map_results = compute_coco_map(annotation_path, pred_results, iou_type="segm")
        if map_results:
            console.print(f"  mAP@[.5:.95]：[bold]{map_results['AP']:.4f}[/bold]")
            console.print(f"  mAP@0.5：[bold]{map_results['AP50']:.4f}[/bold]")
            console.print(f"  mAP@0.75：[bold]{map_results['AP75']:.4f}[/bold]")

    # ── 寫入 baseline 文件 ─────────────────────────────────────────────────
    if output_baseline:
        _write_evaluation_baseline(
            output_path=output_baseline,
            samples=samples[:processed],
            miou=miou,
            n_pairs=n_pairs,
            map_results=map_results,
            device=device,
        )
        console.print(f"\n[bold green]baseline 已儲存：{output_baseline}[/bold green]")


def _write_evaluation_baseline(
    output_path: Path,
    samples: list,
    miou: float,
    n_pairs: int,
    map_results: Optional[dict],
    device: str,
) -> None:
    """將評估結果寫入 Markdown 格式的 baseline 文件。"""
    import datetime
    import subprocess

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent.parent,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        sha = "unknown"

    lines = [
        "# Evaluation Baseline",
        "",
        "## 評估環境",
        "",
        f"| 項目 | 值 |",
        f"|---|---|",
        f"| 評估日期 | {now} |",
        f"| Git commit | {sha} |",
        f"| 推論裝置 | {device} |",
        f"| 分割模型 | YOLOv8x-seg（COCO 80 類預訓練）|",
        f"| 評估資料集 | COCO val2017 |",
        f"| 評估張數 | {len(samples)} |",
        f"| mask 配對數 | {n_pairs} |",
        "",
        "## 評估結果",
        "",
        "| 指標 | 數值 |",
        "|---|---|",
        f"| mIoU | {miou:.4f} |",
    ]

    if map_results:
        lines += [
            f"| mAP@[.5:.95] | {map_results['AP']:.4f} |",
            f"| mAP@0.5 | {map_results['AP50']:.4f} |",
            f"| mAP@0.75 | {map_results['AP75']:.4f} |",
            f"| AP（small）| {map_results['APs']:.4f} |",
            f"| AP（medium）| {map_results['APm']:.4f} |",
            f"| AP（large）| {map_results['APl']:.4f} |",
        ]
    else:
        lines += [
            "| mAP@0.5 | N/A（需安裝 pycocotools）|",
            "| mAP@0.75 | N/A（需安裝 pycocotools）|",
        ]

    lines += [
        "",
        "## 評估圖片列表",
        "",
        "| image_id | file_name | animal_count |",
        "|---|---|---|",
    ]
    for rec in samples:
        lines.append(f"| {rec['image_id']} | {rec['file_name']} | {rec['animal_count']} |")

    lines += [
        "",
        "## OKS（Keypoint 評估）",
        "",
        "**Pending**: requires hand-annotated keypoint GT（v2 planned）",
        "",
        "目前眼睛位置全部採 heuristic 估算，無法對應 COCO keypoint GT 進行 OKS 計算。",
        "計畫在 v2 導入 AP-10K 或手標 5 張 keypoint GT 後啟用。",
        "",
    ]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")



# ── download-coco 命令 ────────────────────────────────────────────────────────


@app.command(name="download-coco")
def download_coco(
    data_dir: Path = typer.Option(
        Path("data/coco"),
        "--data-dir",
        help="資料根目錄",
    ),
    skip_images: bool = typer.Option(
        False,
        "--skip-images/--no-skip-images",
        help="只下載 annotation（241MB），跳過圖片（5GB）",
    ),
):
    """
    下載 COCO val2017 資料集（圖片 5GB + annotation 241MB）。
    """
    from src.data.coco_loader import download_val2017

    console.print(f"[cyan]下載 COCO val2017 到：{data_dir}[/cyan]")
    if not skip_images:
        console.print("[yellow]注意：圖片約 5GB，需要一段時間[/yellow]")

    instances_path = download_val2017(data_dir, skip_images=skip_images)
    console.print(f"[bold green]完成！annotation 路徑：{instances_path}[/bold green]")


# ── serve 命令 ────────────────────────────────────────────────────────────────


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", help="綁定 host"),
    port: int = typer.Option(8000, "--port", "-p", help="埠號"),
    reload: bool = typer.Option(False, "--reload/--no-reload", help="開啟 hot reload（開發用）"),
):
    """啟動 FastAPI 推論服務。"""
    import uvicorn

    console.print(f"[bold cyan]啟動服務：http://{host}:{port}[/bold cyan]")
    uvicorn.run(
        "src.api.server:app",
        host=host,
        port=port,
        reload=reload,
    )


# ── 工具函式 ─────────────────────────────────────────────────────────────────


def _collect_image_paths(path: Path) -> List[Path]:
    """收集圖片路徑（支援目錄或單一檔案）。"""
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if path.is_file():
        return [path] if path.suffix.lower() in EXTENSIONS else []
    return sorted(
        p for p in path.iterdir() if p.suffix.lower() in EXTENSIONS
    )


def _print_distance_table(distances: list, scale_ref: Optional[float]) -> None:
    """在終端機印出距離量測表格。"""
    if not distances:
        console.print("  [yellow]（無量測結果）[/yellow]")
        return

    unit = "cm" if scale_ref else "px"
    table = Table(title="量測結果", show_header=True)
    table.add_column("類型")
    table.add_column("動物")
    table.add_column(f"距離（{unit}）")
    table.add_column("方法")

    for rec in distances:
        if rec["type"] == "intra":
            dist = rec.get("distance_cm") if scale_ref else rec.get("distance_px")
            table.add_row(
                "雙眼（同動物）",
                f"#{rec['animal_idx']} {rec['class_name']}",
                f"{dist:.2f}",
                f"{rec.get('left_eye_method')} / {rec.get('right_eye_method')}",
            )
        elif rec["type"] == "inter":
            dist = rec.get("distance_cm") if scale_ref else rec.get("distance_px")
            table.add_row(
                "跨動物右眼",
                f"#{rec['animal_i']}↔#{rec['animal_j']}",
                f"{dist:.2f}",
                f"{rec.get('method_i')} / {rec.get('method_j')}",
            )

    console.print(table)


if __name__ == "__main__":
    app()
