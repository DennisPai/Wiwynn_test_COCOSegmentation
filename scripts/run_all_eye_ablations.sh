#!/bin/bash
# 完整 100 張 sanity 套 4 方案 eye ablation 序列跑
# 預估總時間：~6 hours CPU（E4 12min + E1 85min + E2 108min + E3 169min）

set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate

IMAGES_DIR=samples/sanity_100/images/
LOG_DIR=outputs/ablation/_logs
mkdir -p "$LOG_DIR"

echo "[$(date -Iseconds)] === E4 Haar baseline start ==="
python scripts/run_eye_ablation.py --method E4 \
    --images-dir "$IMAGES_DIR" \
    --output-dir outputs/ablation/eye_E4/ \
    2>&1 | tee "$LOG_DIR/E4_full.log"
echo "[$(date -Iseconds)] === E4 done ==="

echo "[$(date -Iseconds)] === E1 ViTPose++ + SAM2 start ==="
python scripts/run_eye_ablation.py --method E1 \
    --images-dir "$IMAGES_DIR" \
    --output-dir outputs/ablation/eye_E1/ \
    2>&1 | tee "$LOG_DIR/E1_full.log"
echo "[$(date -Iseconds)] === E1 done ==="

echo "[$(date -Iseconds)] === E2 Florence-2 + SAM2 start ==="
python scripts/run_eye_ablation.py --method E2 \
    --images-dir "$IMAGES_DIR" \
    --output-dir outputs/ablation/eye_E2/ \
    2>&1 | tee "$LOG_DIR/E2_full.log"
echo "[$(date -Iseconds)] === E2 done ==="

echo "[$(date -Iseconds)] === E3 VLPart fallback start ==="
python scripts/run_eye_ablation.py --method E3 \
    --images-dir "$IMAGES_DIR" \
    --output-dir outputs/ablation/eye_E3/ \
    2>&1 | tee "$LOG_DIR/E3_full.log"
echo "[$(date -Iseconds)] === E3 done ==="

echo ""
echo "[$(date -Iseconds)] === ALL 4 ABLATIONS COMPLETE ==="
echo "Predictions saved to: outputs/ablation/eye_E{1,2,3,4}/predictions.json"
echo "Stats saved to:       outputs/ablation/eye_E{1,2,3,4}/runtime_stats.json"
