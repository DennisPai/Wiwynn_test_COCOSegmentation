"""
COCO 資料集載入與篩選。

功能：
1. download_val2017() — 自動下載 COCO val2017 圖片與 annotation（約 5GB）
2. filter_multi_animal_images() — 篩選含 2+ 隻動物的圖片
3. load_image_annotations() — 載入單張圖片的 annotation
"""
from __future__ import annotations

import csv
import json
import os
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from tqdm import tqdm

from src.data.animal_categories import ANIMAL_ID_SET

# COCO 官方下載網址
COCO_VAL2017_IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_ANNOTATIONS_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
COCO_VAL2017_INSTANCES = "instances_val2017.json"


def download_val2017(
    data_dir: Path,
    skip_images: bool = False,
) -> Path:
    """
    自動下載 COCO val2017 資料集（約 5GB）到 data_dir。

    參數
    ----
    data_dir : Path
        資料根目錄（會在此建立 val2017/ + annotations/）
    skip_images : bool
        若只需要 annotation 可設為 True（只下載 241MB）

    回傳
    ----
    Path
        instances_val2017.json 路徑
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    ann_dir = data_dir / "annotations"
    instances_path = ann_dir / COCO_VAL2017_INSTANCES

    # 下載 annotation
    if not instances_path.exists():
        ann_zip = data_dir / "annotations_trainval2017.zip"
        _download_file(COCO_ANNOTATIONS_URL, ann_zip)
        _extract_zip(ann_zip, data_dir)
        ann_zip.unlink(missing_ok=True)

    # 下載圖片（可選）
    if not skip_images:
        img_dir = data_dir / "val2017"
        if not img_dir.exists() or not any(img_dir.iterdir()):
            img_zip = data_dir / "val2017.zip"
            _download_file(COCO_VAL2017_IMAGES_URL, img_zip)
            _extract_zip(img_zip, data_dir)
            img_zip.unlink(missing_ok=True)

    return instances_path


def load_instances(annotation_path: Path) -> Tuple[List[dict], List[dict]]:
    """
    載入 instances_val2017.json。

    回傳
    ----
    (images, annotations) : tuple
        images — COCO image 記錄列表
        annotations — COCO annotation 記錄列表
    """
    annotation_path = Path(annotation_path)
    if not annotation_path.exists():
        raise FileNotFoundError(f"找不到 annotation 檔：{annotation_path}")

    with annotation_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    return data["images"], data["annotations"]


def filter_multi_animal_images(
    annotation_path: Path,
    min_count: int = 2,
) -> List[Dict]:
    """
    篩選含 min_count 隻（含）以上動物的圖片。

    參數
    ----
    annotation_path : Path
        instances_val2017.json 路徑
    min_count : int
        最少動物數量（預設 2）

    回傳
    ----
    List[Dict]
        符合條件的圖片記錄，每筆包含：
        {
            "image_id": int,
            "file_name": str,
            "width": int,
            "height": int,
            "animal_count": int,
            "animal_categories": List[str],  # 類別名稱列表（含重複）
        }
    """
    images, annotations = load_instances(annotation_path)

    # 建立 image_id → image 記錄索引
    image_index: Dict[int, dict] = {img["id"]: img for img in images}

    # 統計每張圖的動物 annotation
    image_animals: Dict[int, List[int]] = defaultdict(list)
    for ann in annotations:
        if ann["category_id"] in ANIMAL_ID_SET:
            image_animals[ann["image_id"]].append(ann["category_id"])

    # 篩選 >= min_count 隻的圖片
    from src.data.animal_categories import ANIMAL_IDS

    result: List[Dict] = []
    for image_id, cat_ids in image_animals.items():
        if len(cat_ids) >= min_count and image_id in image_index:
            img = image_index[image_id]
            result.append(
                {
                    "image_id": image_id,
                    "file_name": img["file_name"],
                    "width": img["width"],
                    "height": img["height"],
                    "animal_count": len(cat_ids),
                    "animal_categories": [
                        ANIMAL_IDS.get(cid, f"unknown_{cid}") for cid in cat_ids
                    ],
                }
            )

    # 按 animal_count 降序排列
    result.sort(key=lambda x: x["animal_count"], reverse=True)
    return result


def save_selected_images_csv(
    records: List[Dict],
    output_path: Path,
) -> None:
    """
    將篩選結果寫出為 CSV。

    參數
    ----
    records : List[Dict]
        filter_multi_animal_images 回傳值
    output_path : Path
        輸出 CSV 路徑
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "image_id",
        "file_name",
        "width",
        "height",
        "animal_count",
        "animal_categories",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            row = dict(rec)
            row["animal_categories"] = ",".join(row["animal_categories"])
            writer.writerow(row)


def load_image_annotations(
    annotation_path: Path,
    image_id: int,
) -> Tuple[Optional[dict], List[dict]]:
    """
    載入單張圖片的 COCO annotation。

    回傳
    ----
    (image_info, annotations) : tuple
        image_info — COCO image 記錄（或 None）
        annotations — 該圖片的所有動物 annotation
    """
    images, annotations = load_instances(annotation_path)
    image_index = {img["id"]: img for img in images}
    image_info = image_index.get(image_id)
    anns = [
        a
        for a in annotations
        if a["image_id"] == image_id and a["category_id"] in ANIMAL_ID_SET
    ]
    return image_info, anns


def download_sample_images(
    annotation_path: Path,
    output_dir: Path,
    n: int = 5,
    seed: int = 42,
) -> List[Dict]:
    """
    從 COCO val2017 隨機選取 n 張多動物圖片並下載到 output_dir。
    用於建立 repo 內的 sample 資料集（不下載完整 5GB）。

    參數
    ----
    annotation_path : Path
        instances_val2017.json 路徑
    output_dir : Path
        圖片儲存目錄
    n : int
        下載張數（預設 5）
    seed : int
        隨機種子（確保重現性）

    回傳
    ----
    List[Dict]
        已下載圖片的記錄列表
    """
    import random

    random.seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = filter_multi_animal_images(annotation_path, min_count=2)
    if not records:
        raise RuntimeError("找不到含 2+ 動物的圖片")

    # 隨機選取 n 張
    selected = random.sample(records[: min(200, len(records))], min(n, len(records)))

    downloaded = []
    for rec in selected:
        file_name = rec["file_name"]
        url = f"https://images.cocodataset.org/val2017/{file_name}"
        dest = output_dir / file_name

        if dest.exists():
            downloaded.append(rec)
            continue

        try:
            resp = requests.get(url, timeout=30, stream=True)
            resp.raise_for_status()
            with dest.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            downloaded.append(rec)
            print(f"已下載：{file_name}（{rec['animal_count']} 隻動物）")
        except Exception as e:
            print(f"下載失敗 {file_name}：{e}")

    return downloaded


# ── 私有工具函式 ──────────────────────────────────────────────────────────────


def _download_file(url: str, dest: Path) -> None:
    """帶進度條的 HTTP 下載。"""
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))

    with dest.open("wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=dest.name
    ) as bar:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))


def _extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """解壓縮 zip 到目標目錄。"""
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
