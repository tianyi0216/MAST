#!/bin/bash
# self_train.sh — staged self-training starting from <work_dir>/detector/best_model.pt. Each round:
# pseudo-label the unlabeled pool -> Stage 1 (pseudo labels, confidence weighting) -> Stage 2 (expert labels).
# Outputs: <work_dir>/self_train/round_<r>/{pseudo, stage1, stage2}/
# Usage: bash self_train.sh [config.yaml] [stage] [round] [--teacher PATH] [--set key=value ...]
#   stage = all (self_train.rounds rounds, default) | pseudo | 1 | 2 (one stage of round `round`)
set -e
CONFIG=${1:-config.yaml}
STAGE=${2:-all}
ROUND=${3:-1}
shift $(( $# < 3 ? $# : 3 ))
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 -m src.train.self_train --config "$CONFIG" --stage "$STAGE" --round "$ROUND" "$@"
