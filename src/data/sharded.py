"""Datasets that stream many HDF5 files in shards (groups of files), cycling shards across epochs.

PretrainHDF5Dataset: unlabeled spectrograms for masked audio pretraining (returns spec, label, id as the
AudioMAE training loop expects). ShardedDetectionDataset: pseudo-labeled or labeled chunks for self-training.
"""
import glob
import os
import random
from typing import Dict, Iterable, List

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from .augmentation import FbankSpecAugmentation
from .boxes import convert_boxes_to_fbank_coordinates


def list_hdf5(sources: Iterable[str]) -> List[str]:
    """HDF5 files from a list of files and/or directories."""
    files = []
    for src in ([sources] if isinstance(sources, str) else sources):
        if os.path.isdir(src):
            files += glob.glob(os.path.join(src, "*.hdf5")) + glob.glob(os.path.join(src, "*.h5"))
        elif os.path.isfile(src):
            files.append(src)
    return sorted(set(files))


class PretrainHDF5Dataset(Dataset):
    def __init__(self, sources, split="train", train_ratio=0.8, shard_size=10, current_shard=0,
                 shuffle_files=True, cache_file_keys=True, normalize=False, dataset_stats=None, seed=42):
        self.split = split
        self.train_ratio = train_ratio
        self.shard_size = shard_size
        self.current_shard = current_shard
        self.cache_file_keys = cache_file_keys
        self.normalize = normalize
        self.dataset_stats = dataset_stats
        self.seed = seed

        self.all_hdf5_files = list_hdf5(sources)
        if shuffle_files:
            random.seed(self.seed)
            random.shuffle(self.all_hdf5_files)
        self.all_hdf5_files = sorted(self.all_hdf5_files)
        if not self.all_hdf5_files:
            raise FileNotFoundError(f"No HDF5 files found in {sources}")
        self.file_shards = [self.all_hdf5_files[i:i + shard_size]
                            for i in range(0, len(self.all_hdf5_files), shard_size)]
        print(f"{len(self.all_hdf5_files)} HDF5 files, {len(self.file_shards)} shards (shard_size={shard_size})")
        self.file_keys_cache = {} if cache_file_keys else None
        self.current_spec_keys = []
        self.current_shard_files = []
        self._load_shard(current_shard)

    def _get_file_keys(self, hdf5_file: str) -> List[str]:
        if self.cache_file_keys and hdf5_file in self.file_keys_cache:
            return self.file_keys_cache[hdf5_file]
        keys = []
        try:
            with h5py.File(hdf5_file, 'r') as f:
                for key in f.keys():
                    try:
                        group = f[key]
                        if 'spectrogram' in group and len(group['spectrogram'].shape) in [2, 3]:
                            keys.append(key)
                    except Exception:
                        continue
        except Exception as e:
            print(f"Warning: error reading {hdf5_file}: {e}")
        if self.cache_file_keys:
            self.file_keys_cache[hdf5_file] = keys
        return keys

    def _load_shard(self, shard_idx: int):
        if shard_idx >= len(self.file_shards):
            shard_idx = 0
        self.current_shard = shard_idx
        self.current_shard_files = self.file_shards[shard_idx]
        all_spec_keys = []
        for hdf5_file in self.current_shard_files:
            all_spec_keys.extend((hdf5_file, key) for key in self._get_file_keys(hdf5_file))
        random.seed(self.seed + shard_idx)
        random.shuffle(all_spec_keys)
        split_idx = int(len(all_spec_keys) * self.train_ratio)
        if self.split == "train":
            self.current_spec_keys = all_spec_keys[:split_idx]
        elif self.split == "val":
            self.current_spec_keys = all_spec_keys[split_idx:]
        else:
            raise ValueError(f"Unknown split: {self.split}")
        print(f"Shard {shard_idx}/{len(self.file_shards)} ({self.split}): {len(self.current_spec_keys)} spectrograms")

    def next_shard(self):
        self._load_shard((self.current_shard + 1) % len(self.file_shards))

    def get_shard_info(self) -> Dict:
        return {'current_shard': self.current_shard, 'total_shards': len(self.file_shards),
                'shard_files': [os.path.basename(f) for f in self.current_shard_files],
                'shard_samples': len(self.current_spec_keys), 'files_in_shard': len(self.current_shard_files)}

    def __len__(self):
        return len(self.current_spec_keys)

    def __getitem__(self, idx):
        hdf5_file, group_key = self.current_spec_keys[idx]
        with h5py.File(hdf5_file, 'r') as f:
            spec = f[group_key]['spectrogram'][:]
        spec = torch.from_numpy(spec).float()
        if self.normalize and self.dataset_stats is not None:
            spec = (spec - self.dataset_stats['mean']) / self.dataset_stats['std']
        if spec.shape == (1024, 128):
            spec = spec.unsqueeze(0)
        elif spec.shape != (1, 1024, 128) and len(spec.shape) == 2 and spec.shape[1] == 128:
            if spec.shape[0] < 1024:
                spec = torch.cat([spec, torch.zeros(1024 - spec.shape[0], 128)], dim=0)
            else:
                spec = spec[:1024, :]
            spec = spec.unsqueeze(0)
        return spec, torch.zeros(1), f"{os.path.basename(hdf5_file)}:{group_key}"


class ShardedDataLoader:
    """Rebuilds a DataLoader per epoch and moves to the next shard every `epochs_per_shard` epochs."""

    def __init__(self, dataset, batch_size, num_workers=0, pin_memory=False, epochs_per_shard=1,
                 max_shards_per_training=None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.epochs_per_shard = epochs_per_shard
        self.max_shards_per_training = max_shards_per_training
        self.current_epoch = 0
        self.shards_used = 0

    def get_dataloader(self):
        return torch.utils.data.DataLoader(self.dataset, batch_size=self.batch_size, num_workers=self.num_workers,
                                           pin_memory=self.pin_memory, shuffle=True, drop_last=False)

    def advance_epoch(self):
        self.current_epoch += 1
        if self.current_epoch % self.epochs_per_shard == 0 and self.current_epoch > 0:
            if self.max_shards_per_training is None or self.shards_used < self.max_shards_per_training:
                self.dataset.next_shard()
                self.shards_used += 1

    def get_training_stats(self) -> Dict:
        return {'current_epoch': self.current_epoch, 'shards_used': self.shards_used,
                'current_shard_info': self.dataset.get_shard_info(), 'epochs_per_shard': self.epochs_per_shard,
                'max_shards': self.max_shards_per_training}


class ShardedDetectionDataset(Dataset):
    """Self-training data held in memory one shard at a time.

    data_type='pseudo': 'bounding_boxes' rows are [x1, y1, x2, y2, confidence] in spectrogram pixels.
    data_type='labeled': rows are Hz / seconds and are converted like the supervised pipeline (confidence 1).
    Targets carry the per-box confidences and 'weight', their mean over the example's boxes after augmentation
    (1 for an example without boxes), used for Stage 1 confidence weighting.
    """

    def __init__(self, hdf5_files, shard_size, stats, data_type='pseudo', use_augmentation=True,
                 augmentation_prob=0.9, noise_bank_dir=None, split=None):
        self.all_files = sorted(hdf5_files)
        self.shard_size = shard_size
        self.stats = stats
        self.data_type = data_type
        self.use_augmentation = use_augmentation
        self.augmentation_prob = augmentation_prob
        self.split = split
        if use_augmentation:
            self.augmenter = FbankSpecAugmentation(mel_bins=128, time_frames=1024, noise_bank_dir=noise_bank_dir)
        self.current_shard = 0
        self.total_shards = (len(self.all_files) + shard_size - 1) // shard_size
        self.shard_specs, self.shard_boxes, self.shard_confidences, self.shard_ids, self.shard_files = [], [], [], [], []
        print(f"ShardedDetectionDataset: {len(self.all_files)} files, {self.total_shards} shards, type={data_type}")
        self.load_shard(0)

    def load_shard(self, shard_idx):
        if shard_idx >= self.total_shards:
            shard_idx = 0
        self.shard_specs, self.shard_boxes, self.shard_confidences, self.shard_ids = [], [], [], []
        shard_files = self.all_files[shard_idx * self.shard_size:(shard_idx + 1) * self.shard_size]
        self.current_shard = shard_idx
        self.shard_files = shard_files
        for file_path in tqdm(shard_files, desc=f"Loading shard {shard_idx + 1}/{self.total_shards}"):
            try:
                with h5py.File(file_path, 'r') as hdf:
                    for chunk_id in hdf.keys():
                        group = hdf[chunk_id]
                        if self.split is not None and group.attrs.get('split', 'unknown') != self.split:
                            continue
                        spec = group['spectrogram'][:]
                        boxes = group['bounding_boxes'][:] if 'bounding_boxes' in group else np.zeros((0, 5))
                        if self.data_type == 'labeled':
                            if len(boxes) > 0:
                                if len(boxes.shape) == 1:
                                    boxes = boxes.reshape(1, -1)
                                converted = convert_boxes_to_fbank_coordinates(
                                    boxes.tolist(), sample_rate=16000, chunk_duration=10.24,
                                    num_mel_bins=128, target_length=1024)
                                detector_boxes = []
                                for box in converted:
                                    mel_low, mel_high, frame_start, frame_end = box[:4]
                                    if mel_low >= mel_high:
                                        mel_high = mel_low + 1
                                    if frame_start >= frame_end:
                                        frame_end = frame_start + 1
                                    detector_boxes.append([mel_low, frame_start, mel_high, frame_end])
                                boxes = np.array(detector_boxes, dtype=np.float32)
                                confidences = np.ones(len(boxes))
                            else:
                                boxes = np.zeros((0, 4), dtype=np.float32)
                                confidences = np.array([])
                        else:
                            if len(boxes) > 0:
                                confidences = boxes[:, 4]
                                boxes = boxes[:, :4]
                            else:
                                boxes = np.zeros((0, 4), dtype=np.float32)
                                confidences = np.array([])
                        self.shard_specs.append(spec)
                        self.shard_boxes.append(boxes)
                        self.shard_confidences.append(confidences)
                        self.shard_ids.append(f"{os.path.basename(file_path)}:{chunk_id}")
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
        indices = list(range(len(self.shard_specs)))
        random.shuffle(indices)
        self.shard_specs = [self.shard_specs[i] for i in indices]
        self.shard_boxes = [self.shard_boxes[i] for i in indices]
        self.shard_confidences = [self.shard_confidences[i] for i in indices]
        self.shard_ids = [self.shard_ids[i] for i in indices]
        print(f"Loaded {len(self.shard_specs)} samples")

    def next_shard(self):
        self.load_shard((self.current_shard + 1) % self.total_shards)

    def get_shard_info(self):
        return {'current_shard': self.current_shard, 'total_shards': self.total_shards,
                'shard_files': [os.path.basename(f) for f in self.shard_files],
                'shard_samples': len(self.shard_specs), 'files_in_shard': len(self.shard_files)}

    def __len__(self):
        return len(self.shard_specs)

    def __getitem__(self, idx):
        spec = self.shard_specs[idx]
        boxes = np.asarray(self.shard_boxes[idx], dtype=np.float32).reshape(-1, 4)
        confidences = np.asarray(self.shard_confidences[idx], dtype=np.float32).reshape(-1)
        if self.use_augmentation:
            n = len(self.shard_specs)
            j = (idx + random.randint(1, n - 1)) % n if n > 1 else idx
            partner = (self.shard_specs[j], self.shard_boxes[j], self.shard_confidences[j])
            spec, boxes, confidences = self.augmenter.augment_example(spec, boxes, confidences, partner=partner,
                                                                      prob=self.augmentation_prob)
        spec = (np.asarray(spec, dtype=np.float32) - self.stats['mean']) / self.stats['std']
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        confidences = np.asarray(confidences, dtype=np.float32).reshape(-1)
        target = {'boxes': torch.from_numpy(boxes), 'labels': torch.ones(len(boxes), dtype=torch.int64),
                  'confidences': torch.from_numpy(confidences),
                  'weight': torch.tensor(float(confidences.mean()) if len(confidences) else 1.0),
                  'source': self.data_type}
        return torch.from_numpy(spec).float().unsqueeze(0), target
