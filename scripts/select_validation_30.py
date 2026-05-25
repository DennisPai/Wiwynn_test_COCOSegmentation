"""從 sanity_100 抽 30 張作為 cross-modal validation set。

策略：保持 14 stratum 比例（0.3x scale），seed=42 可重現。
輸出：samples/validation_30/image_ids.csv + symlink/copy images。
"""
from __future__ import annotations

import csv
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

SRC_CSV = Path("samples/sanity_100/image_ids.csv")
SRC_IMAGES = Path("samples/sanity_100/images")
OUT_DIR = Path("samples/validation_30")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_IMAGES = OUT_DIR / "images"
OUT_IMAGES.mkdir(exist_ok=True)
SEED = 42

# stratum: (count_in_100, target_in_30)
STRATUM_TARGETS = {
    "S1": 2,   # dog 2-3 隻
    "S2": 2,   # cat 2-3 隻
    "S3": 1,   # bear 2-3 隻
    "S4": 2,   # horse 2-3 隻
    "S5": 2,   # cow 2-3 隻
    "S6": 2,   # sheep 2-3 隻
    "S7": 2,   # zebra 2-3 隻
    "S8": 2,   # giraffe 2-3 隻
    "S9": 2,   # elephant 2-3 隻
    "S10": 2,  # bird 2-3 隻
    "S11": 3,  # 中密度 herd
    "S12": 2,  # bird 5+
    "S13": 2,  # 10+ 極密集
    "S14": 4,  # 跨物種
}
# Total = 30


def main():
    with open(SRC_CSV) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_stratum[row["stratum"]].append(row)

    rng = np.random.default_rng(SEED)
    selected: list[dict] = []
    for sid, target in STRATUM_TARGETS.items():
        pool = by_stratum.get(sid, [])
        if not pool:
            print(f"  ⚠️  {sid}: pool 空，跳過")
            continue
        if len(pool) <= target:
            print(f"  {sid}: pool={len(pool)} <= 目標 {target}，全收")
            selected.extend(pool)
            continue
        indices = rng.choice(len(pool), size=target, replace=False)
        for i in indices:
            selected.append(pool[i])
        print(f"  {sid}: 從 {len(pool)} 抽 {target}")

    print(f"\nTotal selected: {len(selected)} 張")

    # Write CSV
    out_csv = OUT_DIR / "image_ids.csv"
    fieldnames = ["stratum", "image_id", "file_name", "n_animals", "species", "bbox_areas"]
    with open(out_csv, "w") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in selected:
            writer.writerow({k: row[k] for k in fieldnames})
    print(f"✓ CSV: {out_csv}")

    # Copy / symlink images
    ok = 0
    for row in selected:
        src = SRC_IMAGES / row["file_name"]
        dst = OUT_IMAGES / row["file_name"]
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            ok += 1
        elif dst.exists():
            ok += 1
    print(f"✓ Images: {ok}/{len(selected)} copied to {OUT_IMAGES}/")


if __name__ == "__main__":
    main()
