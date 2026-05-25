"""把 sub-agent 的 GT JSON 畫成 numbered overlay 圖。

每個眼睛 bbox 用紅框 + 編號 + side 標記。
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

GT_DIR = Path("samples/eye_exp_10/gt_raw")
IMAGE_DIR = Path("samples/eye_exp_10/images")
OUT_DIR = Path("samples/eye_exp_10/gt_overlay")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = [
    (0, 0, 255),   # red
    (0, 255, 0),   # green
    (255, 0, 0),   # blue
    (0, 255, 255), # yellow
    (255, 0, 255), # magenta
    (255, 255, 0), # cyan
]


def render(gt_json_path: Path):
    with open(gt_json_path) as f:
        gt = json.load(f)
    image_id = gt["image_id"]
    img_path = IMAGE_DIR / f"{image_id}.jpg"
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  ✗ {image_id} 讀檔失敗")
        return

    out = img.copy()
    eyes = gt.get("eyes", [])

    # title bar at top
    h, w = img.shape[:2]
    cv2.rectangle(out, (0, 0), (w, 30), (0, 0, 0), -1)
    title = f"{image_id} | {gt['expected_species']} | actual_visible={gt['actual_count_visible']} eyes={len(eyes)}"
    cv2.putText(out, title, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    for eye in eyes:
        x1, y1, x2, y2 = [int(v) for v in eye["bbox"]]
        color = COLORS[eye["eye_idx"] % len(COLORS)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"#{eye['eye_idx']} a{eye['animal_idx']} {eye['side']} c{eye['confidence']:.2f}"
        # label background for readability
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        ly = max(text_h + 4, y1 - 4)
        cv2.rectangle(out, (x1, ly - text_h - 4), (x1 + text_w + 4, ly + 2), color, -1)
        cv2.putText(out, label, (x1 + 2, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

    out_path = OUT_DIR / f"{image_id}.jpg"
    cv2.imwrite(str(out_path), out)
    print(f"  ✓ {out_path}")


def main():
    for gt_json in sorted(GT_DIR.glob("*.json")):
        render(gt_json)


if __name__ == "__main__":
    main()
