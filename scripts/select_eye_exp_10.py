"""挑 10 張 stratified 給「眼睛偵測 ablation 實驗」用。

設計：保持物種多樣性 + 難度多樣性，與既有 validation_30 不完全重疊（seed=100）。

| 類別 | 數量 | 物種候選 |
|---|---|---|
| 前置眼 close-up（易）| 3 | cat, dog, bear |
| 側面眼 medium | 4 | cow, sheep, horse, zebra |
| 小目標/特殊姿勢（難）| 2 | bird, elephant |
| 跨物種 多隻 | 1 | giraffe / cross-species |
"""
from __future__ import annotations

import csv
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

SRC_CSV = Path("samples/sanity_100/image_ids.csv")
SRC_IMAGES = Path("samples/sanity_100/images")
OUT_DIR = Path("samples/eye_exp_10")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_IMAGES = OUT_DIR / "images"
OUT_IMAGES.mkdir(exist_ok=True)
SEED = 100  # 不同 seed 跟 validation_30 區分

# stratum: target count
STRATUM_TARGETS = {
    # 前置眼 close-up
    "S1": 1,  # dog 2-3 隻
    "S2": 1,  # cat 2-3 隻
    "S3": 1,  # bear 2-3 隻
    # 側面眼 medium
    "S4": 1,  # horse 2-3 隻
    "S5": 1,  # cow 2-3 隻
    "S6": 1,  # sheep 2-3 隻
    "S7": 1,  # zebra 2-3 隻
    # 小目標 / 特殊
    "S10": 1,  # bird 2-3 隻
    "S9": 1,   # elephant 2-3 隻
    # 跨物種
    "S14": 1,  # 跨物種共存
}
# Total = 10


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
            print(f"  ⚠️  {sid}: pool 空")
            continue
        indices = rng.choice(len(pool), size=min(target, len(pool)), replace=False)
        for i in indices:
            selected.append(pool[i])
        print(f"  {sid}: 從 {len(pool)} 抽 {target}")

    print(f"\nTotal selected: {len(selected)} 張")

    out_csv = OUT_DIR / "image_ids.csv"
    fieldnames = ["stratum", "image_id", "file_name", "n_animals", "species", "bbox_areas"]
    with open(out_csv, "w") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in selected:
            writer.writerow({k: row[k] for k in fieldnames})
    print(f"✓ CSV: {out_csv}")

    ok = 0
    for row in selected:
        src = SRC_IMAGES / row["file_name"]
        dst = OUT_IMAGES / row["file_name"]
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            ok += 1
        elif dst.exists():
            ok += 1
    print(f"✓ Images: {ok}/{len(selected)} copied")


if __name__ == "__main__":
    main()
