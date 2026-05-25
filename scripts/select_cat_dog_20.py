"""從 COCO val2017 篩選 20 張 cat 或 dog 圖片給懷特挑 10 張。

需求：
- ≥2 隻動物，必須是 cat 或 dog（含同物種多隻 + 跨種 cat+dog）
- bbox area ≥ medium（讓眼睛較大、好標）
- 多樣性：close-up / 多姿勢 / cat+dog 混合

抽 20 張：
- 10 張 cat（含 cat+cat 多隻 + cat+dog 跨種）
- 10 張 dog（含 dog+dog 多隻 + cat+dog 跨種）
"""
from __future__ import annotations

import json
import shutil
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

ANNOTATION_PATH = Path("data/coco/annotations/instances_val2017.json")
OUT_DIR = Path("samples/cat_dog_20")
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR = OUT_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)
SEED = 200

# COCO category id: 17=cat, 18=dog
TARGET_IDS = {17: "cat", 18: "dog"}
MIN_BBOX_AREA = 5000  # > 70x70 px²，比較好標


def main():
    print(f"Loading {ANNOTATION_PATH}...")
    with open(ANNOTATION_PATH) as f:
        data = json.load(f)

    # image_id -> list of (cat_id, bbox_area)
    img_animals: dict[int, list] = defaultdict(list)
    for ann in data["annotations"]:
        if ann["category_id"] not in TARGET_IDS:
            continue
        if ann.get("iscrowd", 0):
            continue
        bbox_area = ann["bbox"][2] * ann["bbox"][3]
        img_animals[ann["image_id"]].append((ann["category_id"], bbox_area))

    images = {img["id"]: img for img in data["images"]}

    # 篩選：≥2 隻 cat 或 dog 且全部 bbox 都 ≥ MIN_BBOX_AREA
    candidates = []
    for img_id, animals in img_animals.items():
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

    print(f"\nTotal candidates: {len(candidates)}")
    pure_cat = [c for c in candidates if c["species"] == ["cat"]]
    pure_dog = [c for c in candidates if c["species"] == ["dog"]]
    mixed = [c for c in candidates if c["species"] == ["cat", "dog"]]
    print(f"  Pure cat (≥2 cats): {len(pure_cat)}")
    print(f"  Pure dog (≥2 dogs): {len(pure_dog)}")
    print(f"  Mixed cat+dog: {len(mixed)}")

    # 抽樣：8 cat + 8 dog + 4 mixed = 20
    rng = np.random.default_rng(SEED)
    selected = []
    for pool, name, target in [(pure_cat, "cat", 8), (pure_dog, "dog", 8), (mixed, "mixed", 4)]:
        if not pool:
            continue
        n = min(target, len(pool))
        # 偏好 bbox 大（max_bbox_area 高的）
        pool_sorted = sorted(pool, key=lambda x: x["max_bbox_area"], reverse=True)
        top_half = pool_sorted[:len(pool_sorted) // 2 + n]
        indices = rng.choice(len(top_half), size=n, replace=False)
        for i in indices:
            selected.append(top_half[i])
        print(f"  Picked {n} from {name} pool")

    print(f"\nTotal selected: {len(selected)} images")

    # 下載圖片
    print(f"\n[Downloading...]")
    csv_path = OUT_DIR / "image_ids.csv"
    with open(csv_path, "w") as f:
        f.write("idx,image_id,file_name,species,n_animals,max_bbox_area,min_bbox_area\n")
        for idx, c in enumerate(selected, 1):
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
            print(f"  {idx:2d}. {file_name} | {'+'.join(c['species'])} | n={c['n']} | bbox area {c['min_bbox_area']:.0f}-{c['max_bbox_area']:.0f}")

    print(f"\n✓ {csv_path}")
    print(f"✓ Images in {IMAGES_DIR}/")


if __name__ == "__main__":
    main()
