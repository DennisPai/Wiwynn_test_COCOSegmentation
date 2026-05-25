"""100 張 sanity dataset 分層抽樣腳本（R-F 14 stratum 方案）。

從 COCO val2017 instances annotations 篩選 ≥2 動物的圖，按物種/密度/前置 vs 側面眼
分層抽 100 張。輸出 image_ids.csv + 下載 100 張 images 到 samples/sanity_100/.

可重現：numpy seed=42。
契約：openspec/changes/eye-segmentation-rebuild-2026-05-25/requirements.md R2。
"""
from __future__ import annotations

import json
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

ANNOTATION_PATH = Path("data/coco/annotations/instances_val2017.json")
OUT_DIR = Path("samples/sanity_100")
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR = OUT_DIR / "images"
IMAGES_DIR.mkdir(exist_ok=True)
SEED = 42

ANIMAL_NAMES = {
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe",
}

# R-F 14 stratum plan
STRATA = [
    {"id": "S1", "desc": "dog 2-3 隻", "species": "dog", "min_n": 2, "max_n": 3, "single_species_only": True, "n": 8},
    {"id": "S2", "desc": "cat 2-3 隻", "species": "cat", "min_n": 2, "max_n": 3, "single_species_only": True, "n": 8},
    {"id": "S3", "desc": "bear 2-3 隻", "species": "bear", "min_n": 2, "max_n": 3, "single_species_only": True, "n": 5},
    {"id": "S4", "desc": "horse 2-3 隻", "species": "horse", "min_n": 2, "max_n": 3, "single_species_only": True, "n": 8},
    {"id": "S5", "desc": "cow 2-3 隻", "species": "cow", "min_n": 2, "max_n": 3, "single_species_only": True, "n": 6},
    {"id": "S6", "desc": "sheep 2-3 隻", "species": "sheep", "min_n": 2, "max_n": 3, "single_species_only": True, "n": 5},
    {"id": "S7", "desc": "zebra 2-3 隻", "species": "zebra", "min_n": 2, "max_n": 3, "single_species_only": True, "n": 8},
    {"id": "S8", "desc": "giraffe 2-3 隻", "species": "giraffe", "min_n": 2, "max_n": 3, "single_species_only": True, "n": 8},
    {"id": "S9", "desc": "elephant 2-3 隻", "species": "elephant", "min_n": 2, "max_n": 3, "single_species_only": True, "n": 6},
    {"id": "S10", "desc": "bird 2-3 隻", "species": "bird", "min_n": 2, "max_n": 3, "single_species_only": True, "n": 6},
    {"id": "S11", "desc": "中密度 4-9 隻 herd", "species_any": ["sheep", "cow", "horse", "giraffe", "zebra"], "min_n": 4, "max_n": 9, "single_species_only": True, "n": 10},
    {"id": "S12", "desc": "bird 5+ 隻密集", "species": "bird", "min_n": 5, "max_n": 99, "single_species_only": True, "n": 5},
    {"id": "S13", "desc": "10+ 極密集", "min_n": 10, "max_n": 999, "n": 5},
    {"id": "S14", "desc": "跨物種共存", "cross_species": True, "min_n": 2, "max_n": 4, "n": 12},
]


def load_animal_index() -> tuple[dict, dict, dict]:
    print(f"Loading {ANNOTATION_PATH}...")
    with open(ANNOTATION_PATH) as f:
        data = json.load(f)

    cat_id_to_name = {c["id"]: c["name"] for c in data["categories"]}
    name_to_cat_id = {v: k for k, v in cat_id_to_name.items()}
    animal_cat_ids = {name_to_cat_id[n] for n in ANIMAL_NAMES if n in name_to_cat_id}

    # image_id -> list of (cat_id, bbox_area, iscrowd)
    img_animals: dict[int, list[tuple[int, float, int]]] = defaultdict(list)
    for ann in data["annotations"]:
        if ann["category_id"] not in animal_cat_ids:
            continue
        if ann.get("iscrowd", 0):
            continue
        bbox_area = ann["bbox"][2] * ann["bbox"][3]
        img_animals[ann["image_id"]].append(
            (ann["category_id"], bbox_area, ann.get("iscrowd", 0))
        )

    images = {img["id"]: img for img in data["images"]}
    return img_animals, cat_id_to_name, images


def build_per_stratum_pool(
    img_animals: dict[int, list],
    cat_id_to_name: dict,
) -> dict[str, list[int]]:
    """Return stratum_id -> list of qualifying image_ids."""
    pools: dict[str, list[int]] = defaultdict(list)
    name_to_cat_id = {v: k for k, v in cat_id_to_name.items()}

    for img_id, animals in img_animals.items():
        if len(animals) < 2:
            continue

        species_present = {cat_id_to_name[a[0]] for a in animals}
        n_animals = len(animals)
        all_bbox_at_least_medium = all(a[1] >= 1024 for a in animals)
        single_species = len(species_present) == 1
        cross_species = len(species_present) >= 2

        for stratum in STRATA:
            n_low = stratum["min_n"]
            n_high = stratum["max_n"]
            if not (n_low <= n_animals <= n_high):
                continue

            if stratum.get("cross_species"):
                if cross_species:
                    pools[stratum["id"]].append(img_id)
                continue

            if stratum.get("single_species_only") and not single_species:
                continue

            if "species" in stratum:
                if stratum["species"] in species_present and single_species:
                    if all_bbox_at_least_medium or stratum["species"] in {"bird", "elephant"}:
                        pools[stratum["id"]].append(img_id)
            elif "species_any" in stratum:
                if single_species and species_present & set(stratum["species_any"]):
                    if all_bbox_at_least_medium:
                        pools[stratum["id"]].append(img_id)
            else:
                pools[stratum["id"]].append(img_id)

    return pools


def stratified_sample(pools: dict[str, list[int]], rng: np.random.Generator) -> list[tuple[str, int]]:
    """Sample n from each stratum. Returns [(stratum_id, image_id), ...]."""
    selected = []
    for stratum in STRATA:
        sid = stratum["id"]
        pool = pools.get(sid, [])
        n = stratum["n"]
        if not pool:
            print(f"  ⚠️  {sid} ({stratum['desc']}): pool 空，跳過")
            continue
        if len(pool) < n:
            print(f"  ⚠️  {sid} ({stratum['desc']}): pool={len(pool)} < 目標 {n}，全收")
            for img_id in pool:
                selected.append((sid, img_id))
            continue
        sampled = rng.choice(pool, size=n, replace=False)
        for img_id in sampled:
            selected.append((sid, int(img_id)))
        print(f"  ✓ {sid} ({stratum['desc']}): 從 {len(pool)} 抽 {n}")
    return selected


def download_image(img_meta: dict, dest: Path) -> bool:
    if dest.exists():
        return True
    url = img_meta.get("coco_url") or f"http://images.cocodataset.org/val2017/{img_meta['file_name']}"
    try:
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as e:
        print(f"  ✗ {dest.name}: {e}")
        return False


def main():
    img_animals, cat_id_to_name, images = load_animal_index()
    multi_animal_imgs = {k: v for k, v in img_animals.items() if len(v) >= 2}
    print(f"COCO val2017: 5000 張，含 ≥2 動物：{len(multi_animal_imgs)} 張")

    pools = build_per_stratum_pool(img_animals, cat_id_to_name)
    print("\n[Stratum pool sizes]")
    for stratum in STRATA:
        print(f"  {stratum['id']} ({stratum['desc']}): {len(pools.get(stratum['id'], []))}")

    print(f"\n[Sampling with seed={SEED}]")
    rng = np.random.default_rng(SEED)
    selected = stratified_sample(pools, rng)
    print(f"\nTotal selected: {len(selected)} 張")

    # Dedup: an image_id may appear in multiple strata. Keep first (deterministic).
    seen = set()
    unique = []
    for sid, img_id in selected:
        if img_id in seen:
            continue
        seen.add(img_id)
        unique.append((sid, img_id))
    if len(unique) < len(selected):
        print(f"Dedup: 移除 {len(selected) - len(unique)} 張重複")

    # CSV
    csv_path = OUT_DIR / "image_ids.csv"
    with open(csv_path, "w") as f:
        f.write("stratum,image_id,file_name,n_animals,species,bbox_areas\n")
        for sid, img_id in unique:
            img = images[img_id]
            animals = img_animals[img_id]
            species = "|".join(sorted({cat_id_to_name[a[0]] for a in animals}))
            areas = "|".join(f"{a[1]:.0f}" for a in animals)
            f.write(f"{sid},{img_id},{img['file_name']},{len(animals)},{species},{areas}\n")
    print(f"\n✓ CSV written: {csv_path}")

    # Download images
    print(f"\n[Downloading {len(unique)} images to {IMAGES_DIR}/...]")
    ok = 0
    for sid, img_id in unique:
        img = images[img_id]
        dest = IMAGES_DIR / img["file_name"]
        if download_image(img, dest):
            ok += 1
    print(f"\n✓ Downloaded: {ok}/{len(unique)}")


if __name__ == "__main__":
    main()
