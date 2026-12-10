"""FCOS-style detector for single-class time-frequency boxes on top of the MAST backbone.

Boxes are [x1, y1, x2, y2] = [freq_low, time_start, freq_high, time_end] in spectrogram pixels
(x: 128 mel bins, y: 1024 frames). The head predicts a classification logit and (l, t, r, b) box distances
at every location of every FPN level; positives are assigned with ATSS. Training loss (paper Sec. 3.2):

    L_det = w_cls * focal loss + w_box * L1 on box corners + w_iou * GIoU loss,

with corners normalized by the spectrogram width / height and every term divided by the number of positive
locations. Inference keeps locations with sigmoid score above a threshold, then applies class-agnostic NMS.
"""
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import AudioMAEBackbone


class ConvNormRelu(nn.Module):
    """
    Helper block: Conv2d → GroupNorm → ReLU.
    Uses GroupNorm to be batch-size agnostic.
    """

    def __init__(self, in_channels: int, out_channels: int, groups: int = 32):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.gn = nn.GroupNorm(num_groups=min(groups, out_channels), num_channels=out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.gn(x)
        x = self.relu(x)
        return x


class FCOSHead(nn.Module):
    """Shared head: classification tower -> 1 logit, regression tower -> 4 positive distances (l, t, r, b)."""

    def __init__(self, in_channels: int, head_channels: int = 256, num_convs: int = 4):
        super().__init__()
        cls_layers, reg_layers = [], []
        in_ch = in_channels
        for _ in range(num_convs):
            cls_layers.append(ConvNormRelu(in_ch, head_channels))
            reg_layers.append(ConvNormRelu(in_ch, head_channels))
            in_ch = head_channels
        self.classification_head = nn.Sequential(*cls_layers)
        self.classification_logits = nn.Conv2d(head_channels, 1, kernel_size=3, stride=1, padding=1)
        self.regression_head = nn.Sequential(*reg_layers)
        self.bbox_regression = nn.Conv2d(head_channels, 4, kernel_size=3, stride=1, padding=1)

        nn.init.constant_(self.classification_logits.bias, -2.2)  # low initial foreground probability
        for m in [self.classification_head, self.regression_head]:
            for layer in m.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.normal_(layer.weight, std=0.01)
                    if layer.bias is not None:
                        nn.init.constant_(layer.bias, 0)
        nn.init.normal_(self.bbox_regression.weight, std=0.01)
        nn.init.constant_(self.bbox_regression.bias, 0)

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.classification_logits(self.classification_head(features))            # [B, 1, H, W]
        bbox_deltas = F.softplus(self.bbox_regression(self.regression_head(features)))      # [B, 4, H, W]
        return {'objectness_logits': logits, 'bbox_deltas': bbox_deltas}


def compute_grid_locations(height: int, width: int, stride_y: int, stride_x: int, device: torch.device) -> torch.Tensor:
    """
    Compute per-cell center locations for a feature map.
    Returns tensor of shape [H*W, 2] with (x_center, y_center) in input-image coordinates.
    """
    # Note: x corresponds to width (freq), y to height (time)
    y_ranges = torch.arange(0, height, device=device, dtype=torch.float32)
    x_ranges = torch.arange(0, width, device=device, dtype=torch.float32)
    y_centers = (y_ranges + 0.5) * float(stride_y)
    x_centers = (x_ranges + 0.5) * float(stride_x)
    y_grid, x_grid = torch.meshgrid(y_centers, x_centers, indexing='ij')  # [H, W]
    locations = torch.stack([x_grid, y_grid], dim=-1)  # [H, W, 2]
    return locations.reshape(-1, 2)  # [H*W, 2]


def decode_boxes_from_deltas(locations: torch.Tensor, deltas: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    """
    Decode FCOS distances (l,t,r,b) back to [x1, y1, x2, y2].
    locations: [N, 2] in (x, y)
    deltas: [N, 4] as (l, t, r, b)
    image_size: (height, width)
    """
    x = locations[:, 0]
    y = locations[:, 1]
    l = deltas[:, 0]
    t = deltas[:, 1]
    r = deltas[:, 2]
    b = deltas[:, 3]
    x1 = x - l
    y1 = y - t
    x2 = x + r
    y2 = y + b
    h, w = image_size
    # Clamp to image bounds
    x1 = x1.clamp(0, w)
    y1 = y1.clamp(0, h)
    x2 = x2.clamp(0, w)
    y2 = y2.clamp(0, h)
    return torch.stack([x1, y1, x2, y2], dim=-1)


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'sum'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits, targets: shape [N]
        prob = torch.sigmoid(logits)
        ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t = targets * prob + (1 - targets) * (1 - prob)
        focal = (self.alpha * (1 - p_t) ** self.gamma) * ce_loss
        if self.reduction == 'sum':
            return focal.sum()
        elif self.reduction == 'mean':
            return focal.mean()
        else:
            return focal


def giou_loss(pred_boxes: torch.Tensor, target_boxes: torch.Tensor, reduction: str = 'sum') -> torch.Tensor:
    """
    Generalized IoU loss = 1 - GIoU for positive samples.
    """
    x1 = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
    y1 = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
    x2 = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
    y2 = torch.min(pred_boxes[:, 3], target_boxes[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_pred = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=0) * (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=0)
    area_tgt = (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=0) * (target_boxes[:, 3] - target_boxes[:, 1]).clamp(min=0)
    union = area_pred + area_tgt - inter + 1e-8
    iou = inter / union
    # Enclosing box
    cx1 = torch.min(pred_boxes[:, 0], target_boxes[:, 0])
    cy1 = torch.min(pred_boxes[:, 1], target_boxes[:, 1])
    cx2 = torch.max(pred_boxes[:, 2], target_boxes[:, 2])
    cy2 = torch.max(pred_boxes[:, 3], target_boxes[:, 3])
    c_area = (cx2 - cx1).clamp(min=0) * (cy2 - cy1).clamp(min=0) + 1e-8
    giou = iou - (c_area - union) / c_area
    loss = 1.0 - giou
    if reduction == 'sum':
        return loss.sum()
    elif reduction == 'mean':
        return loss.mean()
    return loss


def assign_targets_single_image(
    gt_boxes: torch.Tensor,
    locations: torch.Tensor,
    image_size: Tuple[int, int]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Assign targets for one image.
    gt_boxes: [M, 4] in (x1,y1,x2,y2)
    locations: [N, 2] (x_center, y_center) for feature cells
    Returns:
      - objectness_targets: [N] in {0,1}
      - bbox_targets_ltrb: [N,4] positive distances to the assigned GT (zeros for negatives)
      - positive_mask: [N] boolean
    """
    num_locs = locations.shape[0]
    if gt_boxes.numel() == 0:
        device = locations.device
        return (
            torch.zeros(num_locs, device=device, dtype=torch.float32),
            torch.zeros(num_locs, 4, device=device, dtype=torch.float32),
            torch.zeros(num_locs, dtype=torch.bool, device=device)
        )

    # Expand for broadcasting
    locs = locations.unsqueeze(1)  # [N, 1, 2]
    boxes = gt_boxes.unsqueeze(0)  # [1, M, 4]
    x = locs[:, :, 0]
    y = locs[:, :, 1]
    x1 = boxes[:, :, 0]
    y1 = boxes[:, :, 1]
    x2 = boxes[:, :, 2]
    y2 = boxes[:, :, 3]

    l = x - x1
    t = y - y1
    r = x2 - x
    b = y2 - y

    ltrb = torch.stack([l, t, r, b], dim=-1)  # [N, M, 4]
    inside_box = (ltrb.min(dim=-1).values > 0)  # [N, M]

    # Choose assignment by smallest box area among boxes that contain the location
    areas = (x2 - x1) * (y2 - y1)  # [1, M]
    areas = areas.expand_as(inside_box).masked_fill(~inside_box, float('inf'))  # [N, M]
    min_area, min_inds = areas.min(dim=1)  # [N]
    positive_mask = torch.isfinite(min_area)

    objectness_targets = torch.zeros(num_locs, device=locations.device, dtype=torch.float32)
    objectness_targets[positive_mask] = 1.0

    # Gather ltrb for assigned GTs
    assigned_ltrb = torch.zeros(num_locs, 4, device=locations.device, dtype=torch.float32)
    if positive_mask.any():
        rows = torch.nonzero(positive_mask, as_tuple=False).squeeze(1)
        cols = min_inds[positive_mask]
        assigned_ltrb[rows] = ltrb[rows, cols]

    return objectness_targets, assigned_ltrb, positive_mask


def assign_targets_single_image_atss(
    gt_boxes: torch.Tensor,
    level_locations: Dict[str, torch.Tensor],
    level_strides: Dict[str, Tuple[int, int]],
    level_order: List[str],
    image_size: Tuple[int, int],
    top_k: int = 9,
    ref_scale: float = 4.0,
    require_inside_gt: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    ATSS-like center-based assignment adapted for anchor-free FCOS.
    - For each GT, select top_k locations per level closest to the GT center.
    - Build small reference boxes at each candidate (centered on location) with size ~ ref_scale*stride.
    - Compute IoUs between candidates and GT; threshold = mean + std per-GT; assign positives where IoU >= threshold.
    - Optionally require the location center to be inside the GT box.
    Returns concatenated targets across levels like the standard assigner, plus the concatenated locations and strides arrays used downstream.
    """
    # Concatenate locations in level order and keep stride arrays per location
    device = next(iter(level_locations.values())).device if len(level_locations) > 0 else gt_boxes.device
    locations_list = []
    stride_y_list = []
    stride_x_list = []
    idx_slices = []
    start = 0
    for lvl in level_order:
        if lvl not in level_locations:
            continue
        locs = level_locations[lvl]
        sy, sx = level_strides[lvl]
        locations_list.append(locs)
        stride_y_list.append(torch.full((locs.shape[0],), float(sy), device=device))
        stride_x_list.append(torch.full((locs.shape[0],), float(sx), device=device))
        idx_slices.append((start, start + locs.shape[0]))
        start += locs.shape[0]
    if len(locations_list) == 0:
        num_locs = 0
        zeros = torch.zeros((0,), device=device)
        return zeros, torch.zeros((0, 4), device=device), torch.zeros((0,), dtype=torch.bool, device=device), torch.zeros((0, 2), device=device), torch.zeros((0, 2), device=device)

    locations_all = torch.cat(locations_list, dim=0)  # [N,2]
    stride_y_all = torch.cat(stride_y_list, dim=0)    # [N]
    stride_x_all = torch.cat(stride_x_list, dim=0)    # [N]
    num_locs = locations_all.shape[0]

    # Initialize outputs
    objectness_targets = torch.zeros(num_locs, device=device, dtype=torch.float32)
    assigned_ltrb = torch.zeros(num_locs, 4, device=device, dtype=torch.float32)
    positive_mask = torch.zeros(num_locs, dtype=torch.bool, device=device)
    best_iou_for_loc = torch.full((num_locs,), -1.0, device=device)
    assigned_gt_for_loc = torch.full((num_locs,), -1, dtype=torch.long, device=device)

    if gt_boxes.numel() == 0:
        return objectness_targets, assigned_ltrb, positive_mask, locations_all, torch.stack([stride_y_all, stride_x_all], dim=-1)

    # Process each GT
    for gt_idx in range(gt_boxes.shape[0]):
        x1, y1, x2, y2 = gt_boxes[gt_idx]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        candidate_indices = []
        # Select top-k nearest locations per level
        for (s, e), lvl in zip(idx_slices, level_order):
            if lvl not in level_locations:
                continue
            locs_lvl = locations_all[s:e]  # [N_l,2]
            if locs_lvl.numel() == 0:
                continue
            dx = locs_lvl[:, 0] - cx
            dy = locs_lvl[:, 1] - cy
            dist2 = dx * dx + dy * dy
            k = min(top_k, dist2.shape[0])
            # pick k nearest locations (smallest squared distance)
            _, topk_idx = torch.topk(dist2, k=k, largest=False)
            candidate_indices.append(topk_idx + s)
        if len(candidate_indices) == 0:
            continue
        cand_idx = torch.cat(candidate_indices, dim=0)  # [K_total]

        # Reference boxes centered at candidates with size ~ ref_scale * stride
        cand_locs = locations_all[cand_idx]  # [K,2]
        cy_all = stride_y_all[cand_idx]
        cx_all = stride_x_all[cand_idx]
        half_w = 0.5 * ref_scale * cx_all
        half_h = 0.5 * ref_scale * cy_all
        ref_x1 = cand_locs[:, 0] - half_w
        ref_y1 = cand_locs[:, 1] - half_h
        ref_x2 = cand_locs[:, 0] + half_w
        ref_y2 = cand_locs[:, 1] + half_h

        # IoU with GT
        ix1 = torch.max(ref_x1, x1)
        iy1 = torch.max(ref_y1, y1)
        ix2 = torch.min(ref_x2, x2)
        iy2 = torch.min(ref_y2, y2)
        inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
        area_ref = (ref_x2 - ref_x1).clamp(min=0) * (ref_y2 - ref_y1).clamp(min=0)
        area_gt = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        union = area_ref + area_gt - inter + 1e-8
        ious = inter / union  # [K]

        # Dynamic threshold
        thr = ious.mean() + ious.std()
        pos_cand_mask = ious >= thr
        if require_inside_gt:
            inside = (cand_locs[:, 0] >= x1) & (cand_locs[:, 0] <= x2) & (cand_locs[:, 1] >= y1) & (cand_locs[:, 1] <= y2)
            pos_cand_mask = pos_cand_mask & inside

        # Fallback: ensure at least one positive candidate for this GT
        if not pos_cand_mask.any():
            if require_inside_gt:
                inside = (cand_locs[:, 0] >= x1) & (cand_locs[:, 0] <= x2) & (cand_locs[:, 1] >= y1) & (cand_locs[:, 1] <= y2)
            else:
                inside = None
            if inside is not None and inside.any():
                # choose best IoU among inside candidates
                best_local_iou, rel_idx = torch.max(ious[inside], dim=0)
                pos_cand_mask = torch.zeros_like(pos_cand_mask)
                pos_indices_inside = torch.nonzero(inside, as_tuple=False).squeeze(1)
                pos_cand_mask[pos_indices_inside[rel_idx]] = True
            else:
                # choose global best IoU
                best_local_iou, rel_idx = torch.max(ious, dim=0)
                pos_cand_mask = torch.zeros_like(pos_cand_mask)
                pos_cand_mask[rel_idx] = True

        # Apply positives (original and/or fallback)
        pos_idx = cand_idx[pos_cand_mask]
        pos_ious = ious[pos_cand_mask]
        # Resolve conflicts: keep assignment with highest IoU per location
        update_mask = pos_ious > best_iou_for_loc[pos_idx]
        if update_mask.any():
            pos_idx_update = pos_idx[update_mask]
            positive_mask[pos_idx_update] = True
            best_iou_for_loc[pos_idx_update] = pos_ious[update_mask]
            assigned_gt_for_loc[pos_idx_update] = gt_idx

    # Build ltrb for assigned locations
    assigned_mask = positive_mask
    if assigned_mask.any():
        locs_pos = locations_all[assigned_mask]
        gts = gt_boxes[assigned_gt_for_loc[assigned_mask]]
        l = locs_pos[:, 0] - gts[:, 0]
        t = locs_pos[:, 1] - gts[:, 1]
        r = gts[:, 2] - locs_pos[:, 0]
        b = gts[:, 3] - locs_pos[:, 1]
        ltrb_pos = torch.stack([l, t, r, b], dim=-1)
        assigned_ltrb[assigned_mask] = ltrb_pos
        objectness_targets[assigned_mask] = 1.0

    # Return also locations/strides (packed) for downstream convenience
    strides_pack = torch.stack([stride_y_all, stride_x_all], dim=-1)
    return objectness_targets, assigned_ltrb, positive_mask, locations_all, strides_pack


class AudioMAEFCOS(nn.Module):
    """Pretrained encoder + adapter (+ FPN P2-P5) + FCOS-style head. Input [B, 1, 1024, 128] (time, freq)."""

    def __init__(
        self,
        checkpoint_path: str,
        freeze_encoder: bool = True,
        adapter_type: str = "base",
        neck_type: str = "none",  # 'none' or 'fpn'
        fpn_use_p2: bool = False,
        score_threshold: float = 0.05,
        nms_threshold: float = 0.4,
        detections_per_img: int = 300,
        loss_weights: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.backbone = AudioMAEBackbone(checkpoint_path=checkpoint_path, freeze_encoder=freeze_encoder,
                                         adapter_type=adapter_type)
        self.head = FCOSHead(in_channels=self.backbone.out_channels, head_channels=256, num_convs=4)
        self.neck_type = neck_type
        self.fpn_use_p2 = fpn_use_p2
        self.use_fpn = (neck_type == 'fpn')
        if self.use_fpn:
            self.backbone.neck_type = 'fpn'
            self.backbone.fpn_use_p2 = bool(fpn_use_p2)

        # strides of the adapter map (upsampling adapters reduce them) and of each FPN level
        self.stride_y = int(16 / getattr(self.backbone, 'time_upsample', 1))
        self.stride_x = int(16 / getattr(self.backbone, 'freq_upsample', 1))
        self.level_strides = None
        if self.use_fpn:
            sy, sx = self.stride_y, self.stride_x
            self.level_strides = {'P3': (sy, sx), 'P4': (sy * 2, sx * 2), 'P5': (sy * 4, sx * 4)}
            if fpn_use_p2:
                self.level_strides['P2'] = (max(1, sy // 2), max(1, sx // 2))
        self.level_order = (['P2', 'P3', 'P4', 'P5'] if fpn_use_p2 else ['P3', 'P4', 'P5']) if self.use_fpn else []
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.detections_per_img = detections_per_img
        self.use_atss = False  # set by create_fcos_detector
        self.loss_weights = {'cls': 1.0, 'box': 1.0, 'iou': 1.0, **(loss_weights or {})}
        self.focal_loss = FocalLoss(alpha=0.25, gamma=2.0, reduction='sum')
        if self.use_fpn:
            print("FCOS levels: " + ', '.join(f"{k}:{self.level_strides[k]}" for k in self.level_order))
        else:
            print(f"FCOS stride: (y={self.stride_y}, x={self.stride_x})")

    def forward(self, images: List[torch.Tensor], targets: Optional[List[Dict[str, torch.Tensor]]] = None,
                return_features: bool = False):
        """Train (targets given): loss dict {'loss_cls', 'loss_box', 'loss_iou'}, plus the adapter feature map
        if return_features (used by the box contrastive loss). targets[i] has 'boxes' [N, 4] and optionally
        'weight', a per-image loss weight (mean pseudo-label confidence in self-training Stage 1).
        Eval: list of {'boxes', 'scores', 'labels'} per image."""
        if isinstance(images, torch.Tensor):
            images = list(images)
        device = next(self.parameters()).device
        batch, image_sizes = [], []
        for img in images:
            if img.dim() != 3:
                raise ValueError(f"Each image must be [C,H,W]; got {img.shape}")
            if img.shape[0] != 1:
                img = img.mean(dim=0, keepdim=True)
            image_sizes.append((img.shape[1], img.shape[2]))  # (H, W)
            batch.append(img.to(device))
        batch = torch.stack(batch, dim=0)

        if self.use_fpn:
            adapter_features, pyramids = self.backbone.forward_fpn(batch)
            levels = [(lvl, pyramids[lvl], self.level_strides[lvl]) for lvl in self.level_order if lvl in pyramids]
        else:
            adapter_features = self.backbone(batch)
            levels = [('P', adapter_features, (self.stride_y, self.stride_x))]
        names, logits_l, deltas_l, locs_l = [], {}, {}, {}
        for lvl, feats, (sy, sx) in levels:
            out = self.head(feats)
            names.append(lvl)
            logits_l[lvl], deltas_l[lvl] = out['objectness_logits'], out['bbox_deltas']
            locs_l[lvl] = compute_grid_locations(feats.shape[2], feats.shape[3], sy, sx, device)

        def per_image(i):
            logits = torch.cat([logits_l[l][i].permute(1, 2, 0).reshape(-1) for l in names])
            deltas = torch.cat([deltas_l[l][i].permute(1, 2, 0).reshape(-1, 4) for l in names])
            return logits, deltas, torch.cat([locs_l[l] for l in names])

        if targets is not None:
            total_cls = adapter_features.new_zeros(())
            total_box = adapter_features.new_zeros(())
            total_iou = adapter_features.new_zeros(())
            total_pos = 0
            for i in range(batch.shape[0]):
                logits_i, deltas_i, locations_all = per_image(i)
                gt_boxes = targets[i].get('boxes', None)
                gt_boxes = (torch.zeros((0, 4), device=device) if gt_boxes is None
                            else gt_boxes.to(device=device, dtype=torch.float32).reshape(-1, 4))
                if self.use_atss and self.use_fpn:
                    obj_t, ltrb_t, pos_mask, locations_all, _ = assign_targets_single_image_atss(
                        gt_boxes, {l: locs_l[l] for l in names}, self.level_strides, self.level_order, image_sizes[i])
                else:
                    obj_t, ltrb_t, pos_mask = assign_targets_single_image(gt_boxes, locations_all, image_sizes[i])
                w_i = targets[i].get('weight', None)
                w_i = 1.0 if w_i is None else (w_i.to(device) if isinstance(w_i, torch.Tensor) else float(w_i))

                total_cls = total_cls + w_i * self.focal_loss(logits_i, obj_t)
                num_pos = int(pos_mask.sum().item())
                total_pos += num_pos
                if num_pos > 0:
                    locs = locations_all[pos_mask]
                    pred = decode_boxes_from_deltas(locs, deltas_i[pos_mask], image_sizes[i])
                    l, t, r, b = ltrb_t[pos_mask].unbind(dim=1)
                    target = torch.stack([locs[:, 0] - l, locs[:, 1] - t, locs[:, 0] + r, locs[:, 1] + b], dim=-1)
                    h, w = image_sizes[i]
                    corner_scale = pred.new_tensor([w, h, w, h])
                    total_box = total_box + w_i * ((pred - target).abs() / corner_scale).sum()
                    total_iou = total_iou + w_i * giou_loss(pred, target, reduction='sum')
            n = max(total_pos, 1)
            losses = {'loss_cls': self.loss_weights['cls'] * total_cls / n,
                      'loss_box': self.loss_weights['box'] * total_box / n,
                      'loss_iou': self.loss_weights['iou'] * total_iou / n}
            return (losses, adapter_features) if return_features else losses

        from torchvision.ops import nms
        results: List[Dict[str, torch.Tensor]] = []
        for i in range(batch.shape[0]):
            logits_i, deltas_i, locations_all = per_image(i)
            scores = torch.sigmoid(logits_i)
            keep = scores > self.score_threshold
            if keep.sum() == 0:
                results.append({'boxes': torch.zeros((0, 4), device=device), 'scores': torch.zeros((0,), device=device),
                                'labels': torch.zeros((0,), dtype=torch.int64, device=device)})
                continue
            scores = scores[keep]
            boxes = decode_boxes_from_deltas(locations_all[keep], deltas_i[keep], image_sizes[i])
            scores, top = scores.topk(min(self.detections_per_img * 3, boxes.shape[0]))
            boxes = boxes[top]
            keep_idx = nms(boxes, scores, self.nms_threshold)[: self.detections_per_img]
            results.append({'boxes': boxes[keep_idx], 'scores': scores[keep_idx],
                            'labels': torch.ones((len(keep_idx),), dtype=torch.int64, device=device)})
        return results


def create_fcos_detector(
    checkpoint_path: str,
    freeze_encoder: bool = True,
    adapter_type: str = "base",
    neck_type: str = "none",
    fpn_use_p2: bool = False,
    score_threshold: float = 0.05,
    nms_threshold: float = 0.4,
    detections_per_img: int = 300,
    use_atss: bool = False,
    loss_weights: Optional[Dict[str, float]] = None,
) -> AudioMAEFCOS:
    model = AudioMAEFCOS(checkpoint_path=checkpoint_path, freeze_encoder=freeze_encoder, adapter_type=adapter_type,
                         neck_type=neck_type, fpn_use_p2=fpn_use_p2, score_threshold=score_threshold,
                         nms_threshold=nms_threshold, detections_per_img=detections_per_img, loss_weights=loss_weights)
    model.use_atss = bool(use_atss)
    return model
