#!/bin/bash
# train.sh — detector training on expert boxes (data.labeled, split=train), selected on split=val.
# Outputs: <work_dir>/detector/{best_model.pt, best_checkpoint.pt, checkpoint_latest.pt, training_results.json}
# Usage: bash train.sh [config.yaml] [--resume PATH] [--set key=value ...]
set -e
CONFIG=${1:-config.yaml}
shift || true
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 -m src.train.finetune --config "$CONFIG" "$@"
