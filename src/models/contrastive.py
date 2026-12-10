"""Box-level contrastive loss (L_con in the paper).

For every ground-truth box of an image (the anchor), positives are spatially / temporally jittered copies of
the same box and negatives are boxes of the same image with low IoU to all ground truth (a share of them hard,
with IoU in [0.1, 0.5)). Box features are average-pooled with RoIAlign from the detector's adapter feature map,
projected by an MLP and L2-normalized. The multi-positive InfoNCE loss

    -log( sum_p exp(<z_i, p> / tau) / (sum_p exp(<z_i, p> / tau) + sum_n exp(<z_i, n> / tau)) )

is averaged over all anchors of the batch. The feature map comes from the detector's own forward pass, so the
loss trains the adapter (and any unfrozen encoder blocks) together with the detection loss.
"""
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou, roi_align


class BoxContrastiveLoss(nn.Module):
    def __init__(self, feature_dim: int = 256, projection_dim: int = 128, temperature: float = 0.1,
                 num_negatives: int = 32, num_positives: int = 2, jitter_scale: float = 0.1,
                 hard_negative_ratio: float = 0.3, hard_iou_range: Tuple[float, float] = (0.1, 0.5),
                 max_negative_iou: float = 0.3, pool_size: Tuple[int, int] = (4, 4)):
        super().__init__()
        self.temperature = temperature
        self.num_negatives = num_negatives
        self.num_positives = num_positives
        self.jitter_scale = jitter_scale
        self.hard_negative_ratio = hard_negative_ratio
        self.hard_iou_range = hard_iou_range
        self.max_negative_iou = max_negative_iou
        self.pool_size = pool_size
        self.projection = nn.Sequential(nn.Linear(feature_dim, feature_dim), nn.ReLU(inplace=True),
                                        nn.Linear(feature_dim, projection_dim))

    def forward(self, feature_map: torch.Tensor, targets: List[Dict[str, torch.Tensor]],
                image_size: Sequence[int]) -> torch.Tensor:
        """feature_map [B, C, Hf, Wf]; targets[b]['boxes'] [N, 4] as [x1, y1, x2, y2] in input pixels of an
        input of size image_size = (H, W)."""
        H, W = float(image_size[0]), float(image_size[1])
        Hf, Wf = feature_map.shape[-2:]
        to_feat = feature_map.new_tensor([Wf / W, Hf / H, Wf / W, Hf / H])
        losses = []
        for b, target in enumerate(targets):
            gt = target['boxes'].to(device=feature_map.device, dtype=torch.float32).reshape(-1, 4)
            gt = gt[(gt[:, 2] > gt[:, 0]) & (gt[:, 3] > gt[:, 1])]
            if len(gt) == 0:
                continue
            positives = self._jitter(gt, H, W)                      # [G, P, 4]
            negatives = self._sample_negatives(gt, H, W)            # [M, 4]
            G, P = positives.shape[:2]
            boxes = torch.cat([gt, positives.reshape(-1, 4), negatives]) * to_feat
            z = F.normalize(self.projection(self._pool(feature_map[b:b + 1], boxes)), dim=1)
            anchors, pos, neg = z[:G], z[G:G + G * P].reshape(G, P, -1), z[G + G * P:]
            pos_logits = (anchors[:, None, :] * pos).sum(-1) / self.temperature      # [G, P]
            neg_logits = anchors @ neg.t() / self.temperature                       # [G, M]
            losses.append(torch.logsumexp(torch.cat([pos_logits, neg_logits], 1), 1)
                          - torch.logsumexp(pos_logits, 1))
        if not losses:
            return feature_map.sum() * 0.0
        return torch.cat(losses).mean()

    def _pool(self, feature_map: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """Average feature inside each box (boxes in feature-map coordinates) -> [K, C]."""
        rois = torch.cat([boxes.new_zeros(len(boxes), 1), boxes], dim=1)
        pooled = roi_align(feature_map, rois, output_size=self.pool_size, spatial_scale=1.0,
                           sampling_ratio=2, aligned=True)
        return pooled.mean(dim=(2, 3))

    def _jitter(self, gt: torch.Tensor, H: float, W: float) -> torch.Tensor:
        """num_positives copies of each box with every edge moved by N(0, jitter_scale * box size)."""
        size = (gt[:, 2:] - gt[:, :2]).repeat(1, 2)                                   # [G, 4] = (w, h, w, h)
        boxes = gt[:, None, :] + torch.randn(len(gt), self.num_positives, 4, device=gt.device) \
            * self.jitter_scale * size[:, None, :]
        limit = gt.new_tensor([W, H])
        lo = torch.minimum(boxes[..., :2], boxes[..., 2:]).clamp(min=0)
        lo = torch.minimum(lo, limit - 1)
        hi = torch.minimum(torch.maximum(boxes[..., :2], boxes[..., 2:]), limit)
        return torch.cat([lo, torch.maximum(hi, lo + 1)], dim=-1)

    def _sample_negatives(self, gt: torch.Tensor, H: float, W: float) -> torch.Tensor:
        """num_negatives random boxes (5-50% of each side): a hard share with IoU in hard_iou_range, the rest
        with IoU < max_negative_iou; falls back to the lowest-IoU candidates in crowded chunks."""
        k, dev = 8 * self.num_negatives, gt.device
        w = torch.empty(k, device=dev).uniform_(0.05 * W, 0.5 * W)
        h = torch.empty(k, device=dev).uniform_(0.05 * H, 0.5 * H)
        x1 = torch.rand(k, device=dev) * (W - w)
        y1 = torch.rand(k, device=dev) * (H - h)
        cand = torch.stack([x1, y1, x1 + w, y1 + h], dim=1)
        iou = box_iou(cand, gt).max(dim=1).values
        n_hard = int(round(self.num_negatives * self.hard_negative_ratio))
        hard_idx = torch.nonzero((iou >= self.hard_iou_range[0]) & (iou < self.hard_iou_range[1])).flatten()[:n_hard]
        easy_mask = iou < self.max_negative_iou
        easy_mask[hard_idx] = False
        easy_idx = torch.nonzero(easy_mask).flatten()[:self.num_negatives - len(hard_idx)]
        idx = torch.cat([hard_idx, easy_idx])
        if len(idx) < self.num_negatives:
            used = torch.zeros(k, dtype=torch.bool, device=dev)
            used[idx] = True
            rest = torch.argsort(iou.masked_fill(used, float('inf')))[:self.num_negatives - len(idx)]
            idx = torch.cat([idx, rest])
        return cand[idx]
