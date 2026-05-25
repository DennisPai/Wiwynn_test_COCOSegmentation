"""補抽 10 張 cat/dog 給懷特挑（排除已秀過的 20 張）。"""
from __future__ import annotations

import csv
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

ANNOTATION_PATH = Path("data/coco/annotations/instances_val2017.json")
PREV_CSV = Path("samples/cat_dog_20/image_ids.csv")
OUT_DIR = Path("samples/cat_dog_more10")
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR = OUT_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)
SEED = 201

TARGET_IDS = {17: "cat", 18: "dog"}
MIN_BBOX_AREA = 5000


def main():
    # Load already-shown IDs to exclude
    excluded = set()
    if PREV_CSV.exists():
        with open(PREV_CSV) as f:
            reader = csv.DictReader(f)
            excluded = {int(row["image_id"]) for row in reader}
    print(f"Excluding {len(excluded)} already-shown image_ids")

    print(f"Loading {ANNOTATION_PATH}...")
    with open(ANNOTATION_PATH) as f:
        data = json.load(f)

    img_animals: dict[int, list] = defaultdict(list)
    for ann in data["annotations"]:
        if ann["category_id"] not in TARGET_IDS:
            continue
        if ann.get("iscrowd", 0):
            continue
        bbox_area = ann["bbox"][2] * ann["bbox"][3]
        img_animals[ann["image_id"]].append((ann["category_id"], bbox_area))

    images = {img["id"]: img for img in data["images"]}

    candidates = []
    for img_id, animals in img_animals.items():
        if img_id in excluded:
            continue
        if len(animals) < 2:
            continue
        if not all(a[1] >= MIN_BBOX_AREA for a in animals):
            continue
        species = sorted({TARGET_IDS[a[0]] for a in animals})
        candidates.append({
            "image_id": img_id,
            "species": species,
            "n": len(animals),
            "max_bbox_area": max(a[1] for a in animals),
            "min_bbox_area": min(a[1] for a in animals),
        })

    print(f"Remaining candidates: {len(candidates)}")
    pure_cat = [c for c in candidates if c["species"] == ["cat"]]
    pure_dog = [c for c in candidates if c["species"] == ["dog"]]
    mixed = [c for c in candidates if c["species"] == ["cat", "dog"]]
    print(f"  cat: {len(pure_cat)} / dog: {len(pure_dog)} / mixed: {len(mixed)}")

    # 4 cat + 4 dog + 2 mixed = 10
    rng = np.random.default_rng(SEED)
    selected = []
    for pool, name, target in [(pure_cat, "cat", 4), (pure_dog, "dog", 4), (mixed, "mixed", 2)]:
        if not pool:
            continue
        n = min(target, len(pool))
        # 隨機抽（不像第一批偏好 large bbox），維持多樣性
        indices = rng.choice(len(pool), size=n, replace=False)
        for i in indices:
            selected.append(pool[i])
        print(f"  Picked {n} from {name}")

    print(f"\nTotal selected: {len(selected)}")

    csv_path = OUT_DIR / "image_ids.csv"
    with open(csv_path, "w") as f:
        f.write("idx,image_id,file_name,species,n_animals,max_bbox_area,min_bbox_area\n")
        for idx, c in enumerate(selected, start=21):  # continue numbering from 21
            img = images[c["image_id"]]
            file_name = img["file_name"]
            dst = IMAGES_DIR / file_name
            if not dst.exists():
                url = f"http://images.cocodataset.org/val2017/{file_name}"
                try:
                    urllib.request.urlretrieve(url, dst)
                except Exception as e:
                    print(f"  ✗ {file_name}: {e}")
                    continue
            f.write(f"{idx},{c['image_id']},{file_name},{'+'.join(c['species'])},{c['n']},{c['max_bbox_area']:.0f},{c['min_bbox_area']:.0f}\n")
            print(f"  {idx:2d}. {file_name} | {'+'.join(c['species'])} | n={c['n']} | bbox {c['min_bbox_area']:.0f}-{c['max_bbox_area']:.0f}")


if __name__ == "__main__":
    main()
