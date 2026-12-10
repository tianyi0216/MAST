"""Labeled HDF5 chunks -> detection datasets.

File layout (one group per chunk): 'spectrogram' [1024, 128] raw fbank, 'bounding_boxes' [N, 5]
(freq_low_hz, freq_high_hz, time_start_s, time_end_s, offset_s; chunk-relative), 'box_labels' [N],
attrs 'split' (train / val / test), 'original_file', 'start_time', 'site', 'date'.
"""
import json
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .augmentation import FbankSpecAugmentation
from .boxes import convert_boxes_to_fbank_coordinates, convert_mel_to_detector_format


def load_labeled_hdf5(path: str, split: Optional[str] = None) -> Tuple[List[np.ndarray], List[list], List[str]]:
    """Spectrograms, boxes [[f_lo, f_hi, t0, t1, offset, label], ...] and chunk ids; split=None loads all."""
    specs, boxes, chunk_ids = [], [], []
    with h5py.File(path, "r") as hdf:
        for chunk_id in hdf.keys():
            group = hdf[chunk_id]
            if split is not None and group.attrs.get("split", "unknown") != split:
                continue
            specs.append(group['spectrogram'][:])
            chunk_ids.append(chunk_id)
            box_list = []
            if 'bounding_boxes' in group and 'box_labels' in group:
                coords_all = group['bounding_boxes'][:]
                labels_all = group['box_labels'][:]
                for coords, label in zip(coords_all, labels_all):
                    box_list.append([coords[0], coords[1], coords[2], coords[3], coords[4], label])
            boxes.append(box_list)
    print(f"Loaded {len(specs)} spectrograms from {path} ({split or 'all'})")
    return specs, boxes, chunk_ids


def load_dataset_stats(stats_path: str) -> Optional[Dict]:
    try:
        with open(stats_path) as f:
            stats = json.load(f)
        print(f"Normalization stats: mean={stats['mean']:.3f}, std={stats['std']:.3f}")
        return stats
    except Exception as e:
        print(f"Error loading dataset statistics from {stats_path}: {e}")
        return None


def normalize_spectrogram(spec, stats):
    if stats is None:
        return spec
    return (spec - stats['mean']) / stats['std']


def to_detector_boxes(box_list) -> List[List[float]]:
    """Stored Hz/s boxes -> [x1, y1, x2, y2] in spectrogram pixels."""
    if len(box_list) == 0:
        return []
    mel_boxes = convert_boxes_to_fbank_coordinates(box_list, sample_rate=16000, chunk_duration=10.24,
                                                   num_mel_bins=128, target_length=1024)
    return convert_mel_to_detector_format(mel_boxes)


class LabeledDetectionDataset(Dataset):
    """(spectrogram [1, 1024, 128], {'boxes': [N, 4], 'labels': [N]}); training chunks with boxes are augmented
    (noise bank for background mixing, a random second chunk for Mixup / CutMix) before normalization."""

    def __init__(self, specs, boxes, stats=None, use_augmentation=True, augmentation_prob=0.9,
                 noise_bank_dir=None, split="train"):
        self.specs = specs
        self.stats = stats
        self.split = split
        self.use_augmentation = use_augmentation and (split == "train")
        self.augmentation_prob = augmentation_prob
        if self.use_augmentation:
            self.augmenter = FbankSpecAugmentation(mel_bins=128, time_frames=1024, noise_bank_dir=noise_bank_dir)
        self.processed_boxes = [np.asarray(to_detector_boxes(b), dtype=np.float32).reshape(-1, 4) for b in boxes]

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, idx):
        spec = self.specs[idx]
        boxes = self.processed_boxes[idx]
        if self.use_augmentation and len(boxes) > 0:
            j = (idx + np.random.randint(1, len(self.specs))) % len(self.specs) if len(self.specs) > 1 else idx
            spec, boxes, _ = self.augmenter.augment_example(spec, boxes, partner=(self.specs[j], self.processed_boxes[j]),
                                                            prob=self.augmentation_prob)
        spec = torch.from_numpy(np.asarray(spec, dtype=np.float32))
        if self.stats is not None:
            spec = normalize_spectrogram(spec, self.stats)
        spec = spec.unsqueeze(0)
        boxes = torch.as_tensor(np.asarray(boxes, dtype=np.float32).reshape(-1, 4))
        return spec, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)}


def collate_detection(batch):
    return [item[0] for item in batch], [item[1] for item in batch]
