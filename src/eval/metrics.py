"""Detection metrics for binary time-frequency detection, computed per chunk and summed over a split.

Inside each chunk, predictions are matched greedily in order of decreasing score: a prediction is a true
positive if its IoU with a still unmatched ground-truth box of the same chunk is at least the threshold.
All other predictions are false positives (including every prediction in a chunk without ground truth),
and unmatched ground-truth boxes are false negatives. AP pools the per-chunk matches of all chunks into one
precision-recall curve (11-point interpolation).
"""
from typing import Dict, List, Sequence

import numpy as np

AP_THRESHOLDS = tuple(float(t) for t in np.round(np.arange(0.5, 0.96, 0.05), 2))


def box_iou(a, b) -> np.ndarray:
    """IoU matrix [N, M] for boxes [x1, y1, x2, y2] (any axis order, as long as both use the same)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match_chunk(pred_boxes, pred_scores, gt_boxes, iou_threshold: float):
    """Greedy matching inside one chunk. Returns (scores in decreasing order, TP flags, IoUs of the matches)."""
    scores = np.asarray(pred_scores, dtype=np.float64).reshape(-1)
    order = np.argsort(-scores, kind='stable')
    ious = box_iou(np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)[order], gt_boxes)
    tp = np.zeros(len(order), dtype=bool)
    matched_ious = []
    if ious.shape[1] > 0:
        free = np.ones(ious.shape[1], dtype=bool)
        for i in range(len(order)):
            cand = np.where(free, ious[i], -1.0)
            j = int(np.argmax(cand))
            if cand[j] >= iou_threshold:
                free[j] = False
                tp[i] = True
                matched_ious.append(float(cand[j]))
    return scores[order], tp, matched_ious


def average_precision(scores: np.ndarray, tp: np.ndarray, num_gt: int) -> float:
    """11-point interpolated AP of pooled (score, TP flag) pairs."""
    if num_gt == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind='stable')
    tp = tp[order]
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(~tp)
    recall = tp_cum / num_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1)
    ap = 0.0
    for t in np.linspace(0.0, 1.0, 11):
        p = precision[recall >= t]
        ap += (float(p.max()) if p.size else 0.0) / 11.0
    return ap


def detection_metrics(predictions: Sequence, scores: Sequence, targets: Sequence, iou_threshold: float = 0.5,
                      ap_thresholds: Sequence[float] = AP_THRESHOLDS, with_ap: bool = True) -> Dict:
    """predictions / targets: per-chunk box lists ([x1, y1, x2, y2]); scores: per-chunk confidence lists."""
    num_gt = int(sum(len(t) for t in targets))
    num_pred = int(sum(len(p) for p in predictions))
    thresholds = sorted(set(ap_thresholds) | {iou_threshold}) if with_ap else [iou_threshold]
    pooled = {t: ([], []) for t in thresholds}
    tp_total, matched_ious = 0, []
    for boxes, conf, gt in zip(predictions, scores, targets):
        for t in thresholds:
            s, tp, ious = match_chunk(boxes, conf, gt, t)
            pooled[t][0].append(s)
            pooled[t][1].append(tp)
            if t == iou_threshold:
                tp_total += int(tp.sum())
                matched_ious.extend(ious)
    precision = tp_total / num_pred if num_pred else 0.0
    recall = tp_total / num_gt if num_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    out = {
        'precision': float(precision), 'recall': float(recall), 'f1_score': float(f1),
        'mean_iou': float(np.mean(matched_ious)) if matched_ious else 0.0,
        'true_positives': tp_total, 'false_positives': num_pred - tp_total, 'false_negatives': num_gt - tp_total,
        'total_predictions': num_pred, 'total_targets': num_gt, 'total_samples': len(targets),
    }
    if with_ap:
        ap = {}
        for t in thresholds:
            s = np.concatenate(pooled[t][0]) if pooled[t][0] else np.zeros(0)
            tp = np.concatenate(pooled[t][1]) if pooled[t][1] else np.zeros(0, dtype=bool)
            ap[t] = average_precision(s, tp, num_gt)
        out['mAP@0.50'] = ap.get(0.5, 0.0)
        out['mAP@0.75'] = ap.get(0.75, 0.0)
        out['mAP@[.50:.95]'] = float(np.mean([ap[t] for t in ap_thresholds])) if ap_thresholds else 0.0
    return out
