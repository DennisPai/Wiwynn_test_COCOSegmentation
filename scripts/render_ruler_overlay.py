"""為 10 張 cat/dog 圖加上 ruler overlay 幫懷特肉眼讀座標。

每張圖：
- 上 + 左加 ruler 軸（每 50px 一刻度，每 100px 數字）
- 5x5 sub-grid（每 50px 細格）
- 圖中央寫 image_id 與尺寸
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path("samples/cat_dog_10/images")
OUT_DIR = Path("samples/cat_dog_10/with_ruler")
OUT_DIR.mkdir(parents=True, exist_ok=True)

GRID_PX = 50  # grid spacing
RULER_W = 40  # left/top ruler margin


def render(img_path: Path):
    img = cv2.imread(str(img_path))
    if img is None:
        return
    h, w = img.shape[:2]

    # New canvas with ruler margins
    new_h = h + RULER_W
    new_w = w + RULER_W
    canvas = np.full((new_h, new_w, 3), 255, dtype=np.uint8)
    canvas[RULER_W:, RULER_W:] = img

    # Draw fine grid on image area
    overlay = canvas[RULER_W:, RULER_W:].copy()
    for x in range(0, w, GRID_PX):
        cv2.line(overlay, (x, 0), (x, h), (200, 200, 200), 1)
    for y in range(0, h, GRID_PX):
        cv2.line(overlay, (0, y), (w, y), (200, 200, 200), 1)
    canvas[RULER_W:, RULER_W:] = cv2.addWeighted(canvas[RULER_W:, RULER_W:], 0.7, overlay, 0.3, 0)

    # Top ruler
    for x in range(0, w + 1, GRID_PX):
        tx = RULER_W + x
        cv2.line(canvas, (tx, RULER_W - 8), (tx, RULER_W), (0, 0, 0), 1)
        if x % 100 == 0:
            cv2.putText(canvas, str(x), (tx - 12, RULER_W - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

    # Left ruler
    for y in range(0, h + 1, GRID_PX):
        ty = RULER_W + y
        cv2.line(canvas, (RULER_W - 8, ty), (RULER_W, ty), (0, 0, 0), 1)
        if y % 100 == 0:
            cv2.putText(canvas, str(y), (4, ty + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

    # Corner label
    img_id = img_path.stem
    cv2.putText(canvas, f"{img_id} ({w}x{h})", (RULER_W + 5, RULER_W + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{img_id} ({w}x{h})", (RULER_W + 5, RULER_W + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1, cv2.LINE_AA)

    out_path = OUT_DIR / img_path.name
    cv2.imwrite(str(out_path), canvas)
    print(f"  ✓ {out_path}")


def main():
    for img_path in sorted(SRC_DIR.glob("*.jpg")):
        render(img_path)


if __name__ == "__main__":
    main()
