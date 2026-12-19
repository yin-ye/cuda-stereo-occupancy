#!/usr/bin/env bash
# Downloads the KITTI 2015 stereo benchmark (training images, ground truth and
# calibration) into data/kitti2015/.
#
# KITTI is licensed CC BY-NC-SA 3.0 and you should register at
# https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php before using it.
# About 2 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/kitti2015
cd data/kitti2015
BASE="https://s3.eu-central-1.amazonaws.com/avg-kitti"
for f in data_scene_flow.zip data_scene_flow_calib.zip; do
  if [[ ! -f "$f" ]]; then
    echo "Downloading $f"
    curl -L --fail -o "$f" "$BASE/$f"
  fi
  unzip -q -n "$f"
done
echo
echo "Done. Try:"
echo "  ./build/cso_run --left data/kitti2015/training/image_2/000000_10.png \\"
echo "                  --right data/kitti2015/training/image_3/000000_10.png \\"
echo "                  --gt data/kitti2015/training/disp_occ_0/000000_10.png \\"
echo "                  --calib data/kitti2015/training/calib_cam_to_cam/000000.txt --ply"
echo "  ./build/cso_eval_kitti --root data/kitti2015/training \\"
echo "                         --calib-root data/kitti2015/training --count 200"
