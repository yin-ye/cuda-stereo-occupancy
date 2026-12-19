#!/usr/bin/env bash
# Accuracy and speed on KITTI 2015 for the GPU, the CPU reference and OpenCV.
#
#   scripts/bench.sh data/kitti2015/training
#
# Logs go to bench/results/<gpu>_<date>/.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=${1:-data/kitti2015/training}
BIN=build/cso_eval_kitti
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
OUT="bench/results/${GPU}_$(date +%Y%m%d_%H%M)"
mkdir -p "$OUT"
nvidia-smi > "$OUT/nvidia-smi.txt"

echo "== GPU, 8 paths, all 200 pairs"
"$BIN" --root "$ROOT" --calib-root "$ROOT" --count 200 --paths 8 --csv "$OUT/gpu8.csv" | tail -4 | tee "$OUT/gpu8.txt"
echo "== GPU, 4 paths"
"$BIN" --root "$ROOT" --calib-root "$ROOT" --count 200 --paths 4 | tail -4 | tee "$OUT/gpu4.txt"
echo "== OpenCV StereoSGBM (CPU, MODE_HH), first 20 pairs"
"$BIN" --root "$ROOT" --calib-root "$ROOT" --count 20 --backend opencv | tail -4 | tee "$OUT/opencv.txt"
echo "== CPU reference (same algorithm, single thread), first 5 pairs"
"$BIN" --root "$ROOT" --calib-root "$ROOT" --count 5 --backend cpu | tail -4 | tee "$OUT/cpu.txt"
echo "Saved to $OUT"
