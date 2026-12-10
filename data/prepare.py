"""Data preparation dispatcher: download -> fbank HDF5 -> normalization statistics -> noise bank.

Usage: python -m data.prepare --config config.yaml [--steps birdeep,birdset,stats,noise]
"""
import argparse
import json
import os

from data.birdeep import prepare_birdeep
from data.birdset import prepare_birdset
from data.download import download_birdeep, download_esc50
from data.noise_bank import build_noise_bank
from src.data.sharded import list_hdf5
from src.data.stats import compute_stats
from src.utils.config import add_config_args, load_config, write_json

STEPS = ("birdeep", "birdset", "stats", "noise")


def main():
    p = argparse.ArgumentParser(description="Download and preprocess the open datasets.")
    add_config_args(p)
    p.add_argument("--steps", default="all", help="comma-separated subset of " + ",".join(STEPS))
    args = p.parse_args()
    cfg = load_config(args.config, args.set)
    prep, data = cfg['prepare'], cfg['data']
    steps = STEPS if args.steps == "all" else tuple(s.strip() for s in args.steps.split(","))

    if "birdeep" in steps:
        b = prep['birdeep']
        if b.get('download', True):
            download_birdeep(b['raw_dir'])
        counts = prepare_birdeep(b['raw_dir'], b['out_dir'], b['site_ood'], b['temporal_ood'], b['ignore_labels'],
                                 b['min_event_duration'], b['val_test_fraction'], b['seed'])
        write_json(os.path.join(b['out_dir'], 'summary.json'), counts)
        print(json.dumps(counts, indent=2))
    if "birdset" in steps and prep['birdset']['num_shards'] > 0:
        s = prep['birdset']
        prepare_birdset(s['raw_dir'], s['out_dir'], s['name'], s['num_shards'], s.get('keep_archives', False))
    if "stats" in steps:
        files = list_hdf5(cfg['pretrain']['sources'])
        print(f"Normalization statistics over {len(files)} files (pretraining pool)")
        compute_stats(files, data['stats'])
    if "noise" in steps:
        n = prep['noise_bank']
        build_noise_bank(download_esc50(n['raw_dir']), data['noise_bank'], n['categories'], n['samples_per_category'])


if __name__ == "__main__":
    main()
