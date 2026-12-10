"""ESC-50 environmental / anthropogenic noise -> 10.24 s fbank samples for background mixing.
Each sample concatenates random 5 s clips of one category (as the original noise bank) and is saved as
<out_dir>/<category>/<category>_<i>.npy with shape [1024, 128]."""
import csv
import os
import random

import numpy as np
import torch

from src.data.fbank import SAMPLE_RATE, kaldi_fbank, load_audio


def build_noise_bank(esc_dir: str, out_dir: str, categories, samples_per_category: int = 10, seed: int = 0):
    rng = random.Random(seed)
    with open(os.path.join(esc_dir, 'meta', 'esc50.csv')) as f:
        rows = list(csv.DictReader(f))
    target = int(10.24 * SAMPLE_RATE)
    total = 0
    for cat in categories:
        files = [os.path.join(esc_dir, 'audio', r['filename']) for r in rows if r['category'] == cat]
        if not files:
            print(f"Warning: ESC-50 has no category '{cat}'")
            continue
        os.makedirs(os.path.join(out_dir, cat), exist_ok=True)
        for i in range(samples_per_category):
            parts, length = [], 0
            while length < target:
                w = load_audio(rng.choice(files)).squeeze(0)
                parts.append(w)
                length += len(w)
            wave = torch.cat(parts)[:target].unsqueeze(0)
            np.save(os.path.join(out_dir, cat, f"{cat}_{i}.npy"), kaldi_fbank(wave).numpy().astype(np.float32))
            total += 1
    print(f"Noise bank: {total} samples in {out_dir}")
    return total
