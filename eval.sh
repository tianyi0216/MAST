#!/bin/bash
# eval.sh — evaluate a detector: confidence / NMS thresholds tuned on the in-domain validation split, then
# precision, recall, F1, mean IoU and mAP on eval.report (test, temporal-OOD, site-OOD).
# Usage: bash eval.sh [config.yaml] [checkpoint] [--set key=value ...]   (default: <work_dir>/detector/best_model.pt)
#   e.g. bash eval.sh config.yaml runs/birdeep/self_train/round_2/stage2/best_model.pt
set -e
CONFIG=${1:-config.yaml}
CKPT=${2:-}
shift $(( $# < 2 ? $# : 2 ))
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 -m src.eval.evaluate --config "$CONFIG" ${CKPT:+--checkpoint "$CKPT"} "$@"
