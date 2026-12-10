"""Box table -> labeled HDF5 chunk files with in-domain train/val/test splits and OOD hold-outs.

The table has one row per annotated event: path (relative to the audio root), start_time, end_time (s),
low_frequency, high_frequency (Hz), label, site, date. Recordings without rows can be listed separately and
become chunks without boxes. Every recording is chunked like the unlabeled data (src.data.fbank).
"""
import csv
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Set

import h5py
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.data.boxes import boxes_for_chunk
from src.data.fbank import FbankChunker


def read_box_table(csv_path: str, columns: Dict[str, str]) -> List[dict]:
    """Rows with keys path, start, end, low, high, label, site, date. Over-long CSV lines are split into
    consecutive records (one BIRDeep split file has two records on one line)."""
    rows = []
    with open(csv_path, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        for raw in reader:
            while len(raw) >= len(header):
                rec = dict(zip(header, raw[:len(header)]))
                raw = raw[len(header):]
                rows.append({k: rec.get(v, '') for k, v in columns.items()})
            if raw and len(raw) == len(header) - 1:
                rec = dict(zip(header, raw + ['']))
                rows.append({k: rec.get(v, '') for k, v in columns.items()})
    return rows


def write_chunk(hdf, chunk_id, spec, rows, labels, attrs, compression=None):
    g = hdf.create_group(chunk_id)
    g.create_dataset('spectrogram', data=spec, compression=compression)
    g.create_dataset('bounding_boxes', data=np.asarray(rows, dtype=np.float32).reshape(-1, 5))
    g.create_dataset('box_labels', data=np.asarray([str(x) for x in labels], dtype=h5py.string_dtype()))
    for k, v in attrs.items():
        g.attrs[k] = v


def build(audio_root: str, events: List[dict], recordings: Iterable[str], out_dir: str,
          site_ood: Set[str], temporal_ood: Set[tuple], ignore_labels: Set[str] = frozenset(),
          min_event_duration: float = 0.1, max_freq_hz: float = 8000.0, val_test_fraction: float = 0.3,
          seed: int = 3407, unlabeled_extra: Iterable[str] = (), meta: Optional[Dict[str, dict]] = None):
    """Writes labeled.hdf5 (split attr train/val/test), site_ood.hdf5, temporal_ood.hdf5 and
    unlabeled/<name>.hdf5 (every recording plus `unlabeled_extra`). Returns per-file chunk/box counts."""
    os.makedirs(os.path.join(out_dir, 'unlabeled'), exist_ok=True)
    per_file = defaultdict(list)
    for e in events:
        if e['label'] in ignore_labels:
            continue
        per_file[e['path']].append((float(e['low']), float(e['high']), float(e['start']), float(e['end']), e['label']))
    meta = meta or {}
    chunker = FbankChunker()
    in_domain = []
    counts = defaultdict(lambda: [0, 0])
    paths = {k: os.path.join(out_dir, f'{k}.hdf5') for k in ('labeled', 'site_ood', 'temporal_ood')}
    with h5py.File(paths['site_ood'], 'w') as site_h, h5py.File(paths['temporal_ood'], 'w') as temp_h, \
            h5py.File(paths['labeled'], 'w') as lab_h, \
            h5py.File(os.path.join(out_dir, 'unlabeled', 'unlabeled.hdf5'), 'w') as unl_h:
        for rel in tqdm(sorted(recordings), desc="labeled recordings"):
            info = meta.get(rel, {})
            site, date = info.get('site', ''), info.get('date', '')
            stem = rel.replace('/', '_').rsplit('.', 1)[0]
            for c in chunker.process_file(os.path.join(audio_root, rel)):
                rows, labels = boxes_for_chunk(per_file.get(rel, []), c['start_time'], chunker.chunk_duration,
                                               min_event_duration, max_freq_hz)
                cid = f"{stem}_chunk_{c['chunk_index']:04d}"
                attrs = {'original_file': rel, 'chunk_index': c['chunk_index'], 'start_time': c['start_time'],
                         'end_time': c['end_time'], 'site': site, 'date': date, 'feature_type': 'kaldi_fbank'}
                write_chunk(unl_h, cid, c['spectrogram'], [], [], {**attrs, 'split': 'pretrain'})
                is_site, is_temp = site in site_ood, (site, date) in temporal_ood
                if is_site:
                    write_chunk(site_h, cid, c['spectrogram'], rows, labels, {**attrs, 'split': 'site_ood'})
                    counts['site_ood'][0] += 1
                    counts['site_ood'][1] += len(rows)
                if is_temp:
                    write_chunk(temp_h, cid, c['spectrogram'], rows, labels, {**attrs, 'split': 'temporal_ood'})
                    counts['temporal_ood'][0] += 1
                    counts['temporal_ood'][1] += len(rows)
                if not (is_site or is_temp):
                    write_chunk(lab_h, cid, c['spectrogram'], rows, labels, {**attrs, 'split': 'unassigned'})
                    in_domain.append((cid, len(rows)))
        for rel in tqdm(sorted(unlabeled_extra), desc="unlabeled-only recordings"):
            stem = rel.replace('/', '_').rsplit('.', 1)[0]
            for c in chunker.process_file(os.path.join(audio_root, rel)):
                write_chunk(unl_h, f"{stem}_chunk_{c['chunk_index']:04d}", c['spectrogram'], [], [],
                            {'original_file': rel, 'chunk_index': c['chunk_index'], 'start_time': c['start_time'],
                             'end_time': c['end_time'], 'split': 'pretrain', 'feature_type': 'kaldi_fbank'})
                counts['unlabeled_extra'][0] += 1

    # chunk-level 70 / 15 / 15 split of the in-domain pool (same calls as the paper's code)
    train, tmp = train_test_split(in_domain, test_size=val_test_fraction, random_state=seed)
    val, test = train_test_split(tmp, test_size=0.5, random_state=seed)
    with h5py.File(paths['labeled'], 'a') as h:
        for split, items in (('train', train), ('val', val), ('test', test)):
            for cid, _ in items:
                h[cid].attrs['split'] = split
            counts[split] = [len(items), sum(n for _, n in items)]
    with h5py.File(os.path.join(out_dir, 'unlabeled', 'unlabeled.hdf5'), 'r') as h:
        counts['unlabeled'] = [len(h.keys()), 0]
    return {k: {'chunks': v[0], 'boxes': v[1]} for k, v in counts.items()}
