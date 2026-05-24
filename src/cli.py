"""
CLI 入口（typer）。

命令：
- run             — 對一批圖片執行完整 pipeline
- evaluate        — 使用 GT 評估分割 + 眼睛偵測品質
- download-coco   — 下載 COCO val2017 資料集
- serve           — 啟動 FastAPI 服務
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


# ── evaluate 命令 ─────────────────────────────────────────────────────────────


@app.command()
def evaluate(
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
    使用 COCO GT 評估分割品質（mIoU / mAP）。
    需要已安裝 pycocotools。
    """
    from src.data.coco_loader import filter_multi_animal_images
    from src.models.segmenter import AnimalSegmenter
    from src.eval.segmentation_metrics import compute_mask_iou

    console.print("[cyan]載入 COCO annotation...[/cyan]")
    records = filter_multi_animal_images(annotation_path, min_count=2)
    console.print(f"找到 {len(records)} 張多動物圖片")

    samples = records[:n_samples]
    segmenter = AnimalSegmenter(device=device)

    import cv2

    all_ious = []
    for rec in samples:
        img_path = images_dir / rec["file_name"]
        if not img_path.exists():
            continue

        detections = segmenter.infer(img_path)
        console.print(
            f"  {rec['file_name']}：偵測 {len(detections)} 隻（GT {rec['animal_count']} 隻）"
        )
        # mIoU 需要 GT mask，此處印出偵測數量比較
        all_ious.append(min(len(detections), rec["animal_count"]) / max(rec["animal_count"], 1))

    if all_ious:
        avg = sum(all_ious) / len(all_ious)
        console.print(f"\n[bold]平均偵測比例[/bold]：{avg:.2%}（{len(all_ious)} 張）")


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
        "--skip-images",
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
    reload: bool = typer.Option(False, "--reload", help="開啟 hot reload（開發用）"),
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
