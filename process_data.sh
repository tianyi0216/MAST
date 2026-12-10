#!/bin/bash
# process_data.sh — download the open datasets and build the training data:
#   birdeep  BIRDeep audio + boxes -> labeled.hdf5 (train/val/test), temporal_ood.hdf5, site_ood.hdf5, unlabeled/
#   birdset  BirdSet XCM shards (prepare.birdset.num_shards) -> unlabeled fbank HDF5 for pretraining
#   stats    mean / std over the pretraining pool
#   noise    ESC-50 environmental noise -> fbank noise bank for background mixing
# Usage: bash process_data.sh [config.yaml] [steps] [--set key=value ...]   steps = all | comma-separated subset
#   e.g. bash process_data.sh config.yaml birdset --set prepare.birdset.num_shards=182
set -e
CONFIG=${1:-config.yaml}
STEPS=${2:-all}
shift $(( $# < 2 ? $# : 2 ))
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 -m data.prepare --config "$CONFIG" --steps "$STEPS" "$@"
