"""Pseudo-labels on unlabeled chunks (the operator Pi_q of the paper): detector boxes after class-agnostic NMS
with score >= q that pass a validity check (clipped to the spectrogram, at least `min_time_frames` frames and
`min_freq_bins` mel bins), at most `top_k` per chunk. Output HDF5 keeps the spectrogram and stores boxes as
[x1, y1, x2, y2, score] with x = mel bin and y = frame.
"""
import os
from typing import List

import h5py
import numpy as np
import torch
from torchvision.ops import nms
from tqdm import tqdm


class PseudoLabelGenerator:
    def __init__(self, model, stats, confidence_threshold=0.1, nms_threshold=0.5, top_k=50, device='cuda',
                 min_time_frames=10, min_freq_bins=2, image_size=(1024, 128)):
        self.model = model.to(device).eval()
        self.stats = stats
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self.min_time_frames = min_time_frames
        self.min_freq_bins = min_freq_bins
        self.image_size = image_size
        self.device = device
        self.model.score_threshold = confidence_threshold
        self.model.nms_threshold = nms_threshold

    def __call__(self, specs: List[np.ndarray]):
        batch = []
        for spec in specs:
            t = torch.from_numpy((spec - self.stats['mean']) / self.stats['std']).float()
            if t.dim() == 2:
                t = t.unsqueeze(0)
            if t.shape[1] == 128 and t.shape[2] == 1024:
                t = t.permute(0, 2, 1)
            batch.append(t.to(self.device))
        boxes_list, scores_list = [], []
        with torch.no_grad():
            for output in self.model(batch):
                boxes = output['boxes'].cpu().numpy()
                scores = output['scores'].cpu().numpy()
                valid = scores >= self.confidence_threshold
                boxes, scores = boxes[valid], scores[valid]
                if len(boxes) > 0:
                    keep = nms(torch.from_numpy(boxes).float(), torch.from_numpy(scores).float(),
                               self.nms_threshold).numpy()
                    boxes, scores = boxes[keep], scores[keep]
                boxes = boxes.reshape(-1, 4).copy()
                boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, self.image_size[1])
                boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, self.image_size[0])
                valid = ((boxes[:, 2] - boxes[:, 0]) >= self.min_freq_bins) & \
                        ((boxes[:, 3] - boxes[:, 1]) >= self.min_time_frames)
                boxes, scores = boxes[valid], scores[valid]
                if len(boxes) > self.top_k:
                    top = np.argsort(scores)[::-1][:self.top_k]
                    boxes, scores = boxes[top], scores[top]
                boxes_list.append(boxes)
                scores_list.append(scores)
        return boxes_list, scores_list


def pseudo_label_file(generator, input_path: str, output_path: str, batch_size: int = 16,
                      compression=None) -> dict:
    n_chunks = n_boxes = n_nonempty = 0
    with h5py.File(input_path, 'r') as src, h5py.File(output_path, 'w') as dst:
        keys = [k for k in src.keys() if 'spectrogram' in src[k]]
        for i in tqdm(range(0, len(keys), batch_size), desc=f"pseudo-label {os.path.basename(input_path)}"):
            batch_keys = keys[i:i + batch_size]
            specs = [src[k]['spectrogram'][:] for k in batch_keys]
            boxes_list, scores_list = generator(specs)
            for key, spec, boxes, scores in zip(batch_keys, specs, boxes_list, scores_list):
                g = dst.create_group(key)
                g.create_dataset('spectrogram', data=spec, compression=compression)
                if len(boxes) > 0:
                    g.create_dataset('bounding_boxes', data=np.column_stack([boxes, scores]))
                    g.create_dataset('box_labels', data=np.ones(len(boxes), dtype=np.int64))
                    g.create_dataset('confidence_scores', data=np.asarray(scores))
                else:
                    g.create_dataset('bounding_boxes', data=np.zeros((0, 5)))
                    g.create_dataset('box_labels', data=np.zeros((0,), dtype=np.int64))
                    g.create_dataset('confidence_scores', data=np.zeros((0,)))
                for attr in ('original_file', 'chunk_index', 'start_time', 'end_time'):
                    if attr in src[key].attrs:
                        g.attrs[attr] = src[key].attrs[attr]
                g.attrs['split'] = 'pseudo_labeled'
                g.attrs['num_boxes'] = len(boxes)
                g.attrs['mean_confidence'] = float(np.mean(scores)) if len(scores) > 0 else 0.0
                n_chunks += 1
                n_boxes += len(boxes)
                n_nonempty += int(len(boxes) > 0)
    print(f"{output_path}: {n_chunks} chunks, {n_nonempty} with boxes, {n_boxes} pseudo-boxes")
    return {'chunks': n_chunks, 'nonempty': n_nonempty, 'boxes': n_boxes}
