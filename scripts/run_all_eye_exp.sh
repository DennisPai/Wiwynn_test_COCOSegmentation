#!/bin/bash
# Run all 16 combinations on cat_dog_2 (2 GT'd images)
# Total est: ~20-30 min CPU

set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=.

IMAGES_DIR=samples/cat_dog_2/images/
LOG_DIR=outputs/eye_exp/_logs
mkdir -p "$LOG_DIR"

DETECTORS=(D1 D2 D3 D4 D5 D6 D7 D8)
SAMS=(S1 S2)

for D in "${DETECTORS[@]}"; do
  for S in "${SAMS[@]}"; do
    COMBO="${D}_${S}"
    OUT="outputs/eye_exp/${COMBO}/"
    echo "[$(date -Iseconds)] === ${COMBO} start ==="
    python scripts/run_eye_exp.py --detector $D --sam $S \
        --images-dir "$IMAGES_DIR" \
        --output-dir "$OUT" \
        2>&1 | tee "$LOG_DIR/${COMBO}.log"
    echo "[$(date -Iseconds)] === ${COMBO} done ==="
  done
done

echo "[$(date -Iseconds)] === ALL 16 COMBOS COMPLETE ==="
