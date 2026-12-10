"""Dataset-wide mean / std of raw fbank values (Welford's streaming algorithm over all HDF5 chunks)."""
import json
from typing import Dict, Iterable

import h5py
import numpy as np
from tqdm import tqdm


class StreamingStats:
    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, values):
        values = np.asarray(values, dtype=np.float64).flatten()
        n = len(values)
        if n == 0:
            return
        new_count = self.count + n
        delta = values - self.mean
        new_mean = self.mean + np.sum(delta) / new_count
        self.M2 += np.sum(delta * (values - new_mean))
        self.count = new_count
        self.mean = new_mean

    def get_stats(self):
        if self.count < 2:
            return self.mean, 0.0
        return self.mean, float(np.sqrt(self.M2 / (self.count - 1)))


def compute_stats(files: Iterable[str], output_path: str, chunk_size: int = 2000) -> Dict:
    """Streams every 'spectrogram' in `files` (in groups of `chunk_size` chunks) and writes {mean, std}."""
    stats = StreamingStats()
    n_specs = 0
    files = list(files)
    for path in files:
        with h5py.File(path, 'r') as f:
            keys = [k for k in f.keys() if 'spectrogram' in f[k]]
            buf = []
            for i, key in enumerate(tqdm(keys, desc=f"stats {path}")):
                buf.append(f[key]['spectrogram'][:].flatten())
                if len(buf) >= chunk_size or i == len(keys) - 1:
                    stats.update(np.concatenate(buf))
                    buf = []
            n_specs += len(keys)
    mean, std = stats.get_stats()
    out = {"mean": float(mean), "std": float(std), "count": int(stats.count), "num_spectrograms": n_specs,
           "files": files}
    with open(output_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {output_path}: mean={mean:.4f}, std={std:.4f} over {n_specs} spectrograms")
    return out
