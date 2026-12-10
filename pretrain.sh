#!/bin/bash
# pretrain.sh — masked audio pretraining of the ViT-B/16 encoder on the unlabeled pool (pretrain.sources),
# initialized from the AudioSet AudioMAE checkpoint. Checkpoints: <work_dir>/pretrain/checkpoints/{latest,best}.pth
# Usage: bash pretrain.sh [config.yaml] [--resume PATH] [--set key=value ...]
set -e
CONFIG=${1:-config.yaml}
shift || true
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 -m src.train.pretrain --config "$CONFIG" "$@"
