#!/bin/bash
# 完整 100 張 sanity 套 4 方案 contour ablation 序列跑
# C1 YOLOv8x-seg (baseline, fastest) → C2 YOLO11x-seg → C3 Mask2Former → C4 Mask R-CNN

set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate

IMAGES_DIR=samples/sanity_100/images/
LOG_DIR=outputs/ablation/_logs
mkdir -p "$LOG_DIR"

for METHOD in C1 C2 C3 C4; do
  echo "[$(date -Iseconds)] === $METHOD start ==="
  PYTHONPATH=. python scripts/run_contour_ablation.py --method $METHOD \
      --images-dir "$IMAGES_DIR" \
      --output-dir outputs/ablation/contour_$METHOD/ \
      2>&1 | tee "$LOG_DIR/${METHOD}_full.log"
  echo "[$(date -Iseconds)] === $METHOD done ==="
done

echo "[$(date -Iseconds)] === ALL 4 CONTOUR ABLATIONS COMPLETE ==="
