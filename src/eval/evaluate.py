"""Evaluation of a trained detector: confidence / NMS thresholds tuned on the in-domain validation split, then
precision, recall, F1 and mean IoU of matches (IoU >= 0.5) and AP on the test and OOD sets. Predictions are
matched to ground truth inside each chunk and counts are summed over all chunks (src/eval/metrics.py).

Usage: python -m src.eval.evaluate --config config.yaml [--checkpoint PATH] [--set eval.nms_grid=[0.3,0.5]]
"""
import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm

from src.data.labeled import load_dataset_stats, load_labeled_hdf5, normalize_spectrogram, to_detector_boxes
from src.eval.metrics import detection_metrics
from src.utils.config import add_config_args, load_config, write_json


def calculate_iou(box1, box2):
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    union = (box1[2] - box1[0]) * (box1[3] - box1[1]) + (box2[2] - box2[0]) * (box2[3] - box2[1]) - inter
    return inter / union if union > 0 else 0.0


def calculate_best_iou(pred_box, target_boxes):
    return max((calculate_iou(pred_box, tb) for tb in target_boxes), default=0.0)


def evaluate_fcos(model, dataloader, device, confidence_threshold=0.5, nms_threshold=0.5, iou_thresh=0.5):
    """Validation during training: mean best IoU per prediction (model selection) and matched counts."""
    if hasattr(model, 'score_threshold'):
        model.score_threshold = confidence_threshold
    if hasattr(model, 'nms_threshold'):
        model.nms_threshold = nms_threshold
    model.eval()
    pred_best_ious = []
    total_predictions = total_targets = matched_count_total = 0
    matched_iou_sum = 0.0
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc="Validation", leave=False):
            images = [img.permute(0, 2, 1) if (img.shape[1] == 128 and img.shape[2] == 1024) else img
                      for img in images if img.dim() == 3]
            outputs = model([img.to(device) for img in images])
            for output, target in zip(outputs, targets):
                pred_boxes = output['boxes'].detach().cpu().numpy()
                target_boxes = target['boxes'].cpu().numpy()
                total_predictions += len(pred_boxes)
                total_targets += len(target_boxes)
                if len(target_boxes) > 0:
                    pred_best_ious.extend(calculate_best_iou(pb, target_boxes) for pb in pred_boxes)
                matched = set()
                for pb in pred_boxes:
                    best_iou, best_idx = 0.0, -1
                    for j, tb in enumerate(target_boxes):
                        if j in matched:
                            continue
                        iou_val = calculate_iou(pb, tb)
                        if iou_val > best_iou:
                            best_iou, best_idx = iou_val, j
                    if best_idx >= 0 and best_iou >= iou_thresh:
                        matched.add(best_idx)
                        matched_iou_sum += float(best_iou)
                matched_count_total += len(matched)
    return {
        'miou_pred_avg': float(np.mean(pred_best_ious)) if pred_best_ious else 0.0,
        'miou_target_avg': float(matched_iou_sum / max(total_targets, 1)),
        'accuracy': float(matched_count_total / max(total_targets, 1)),
        'box_not_found': int(total_targets - matched_count_total),
        'box_wrong_place': int(total_predictions - matched_count_total),
        'total_predictions': int(total_predictions),
        'total_targets': int(total_targets),
    }


def predict_chunks(model, specs, device, stats=None, confidence_threshold=0.5, nms_threshold=0.4):
    """Per-chunk predicted boxes [x1, y1, x2, y2] and scores (score >= confidence_threshold)."""
    model.eval()
    original_nms = getattr(model, 'nms_threshold', None)
    if original_nms is not None:
        model.nms_threshold = nms_threshold
    all_predictions, all_scores = [], []
    with torch.no_grad():
        for spec in tqdm(specs, desc="Inference", leave=False):
            spec_tensor = torch.from_numpy(spec).float()
            if stats:
                spec_tensor = normalize_spectrogram(spec_tensor, stats)
            if spec_tensor.dim() == 2:
                spec_tensor = spec_tensor.unsqueeze(0)
            if spec_tensor.shape[1] == 128 and spec_tensor.shape[2] == 1024:
                spec_tensor = spec_tensor.permute(0, 2, 1)
            output = model([spec_tensor.to(device)])[0]
            keep = output['scores'] >= confidence_threshold
            all_predictions.append(output['boxes'][keep].detach().cpu().numpy().tolist())
            all_scores.append(output['scores'][keep].detach().cpu().numpy().tolist())
    if original_nms is not None:
        model.nms_threshold = original_nms
    return all_predictions, all_scores


def score_chunks(predictions, scores, target_boxes_list, iou_threshold=0.5, with_ap=True) -> Dict:
    """Per-chunk matching, counts summed over every chunk of the split (chunks without ground truth included)."""
    return detection_metrics(predictions, scores, target_boxes_list, iou_threshold=iou_threshold, with_ap=with_ap)


def evaluate_set(model, specs, boxes_raw, device, stats=None, confidence_threshold=0.5, nms_threshold=0.4) -> Dict:
    targets = [to_detector_boxes(b) for b in boxes_raw]
    predictions, scores = predict_chunks(model, specs, device, stats, confidence_threshold, nms_threshold)
    return score_chunks(predictions, scores, targets)


def build_model_from_config(cfg, checkpoint_path: str, device):
    from src.models import create_fcos_detector

    d = cfg['detector']
    model = create_fcos_detector(
        checkpoint_path=cfg['pretrain']['checkpoint_for_detector'], freeze_encoder=True,
        adapter_type=d['adapter'], neck_type=d['neck'], fpn_use_p2=d['fpn_use_p2'],
        score_threshold=0.01, nms_threshold=d['nms_threshold'], detections_per_img=300,
        use_atss=d['use_atss'])
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if isinstance(state, dict) and 'model_state' in state:
        state = state['model_state']
    print(f"Loaded detector weights from {checkpoint_path}: {model.load_state_dict(state, strict=False)}")
    return model.to(device)


def main():
    p = argparse.ArgumentParser(description="Evaluate a MAST detector.")
    add_config_args(p)
    p.add_argument("--checkpoint", default="", help="detector weights (default: <work_dir>/detector/best_model.pt)")
    p.add_argument("--out", default="", help="output JSON (default: next to the checkpoint)")
    args = p.parse_args()
    cfg = load_config(args.config, args.set)
    ev, data = cfg['eval'], cfg['data']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = args.checkpoint or os.path.join(cfg['output']['work_dir'], 'detector', 'best_model.pt')
    stats = load_dataset_stats(data['stats'])
    model = build_model_from_config(cfg, ckpt, device)

    # 1) thresholds on the in-domain validation split
    val_specs, val_boxes, _ = load_labeled_hdf5(data['labeled'], split='val')
    best = None
    grid = []
    need_ap = ev['tune_metric'].startswith('mAP')
    targets = [to_detector_boxes(b) for b in val_boxes]
    raw = {}

    def keep_above(preds, scores, conf):
        return ([[b for b, s in zip(pb, ps) if s >= conf] for pb, ps in zip(preds, scores)],
                [[s for s in ps if s >= conf] for ps in scores])

    for nms in ev['nms_grid']:
        raw[nms] = predict_chunks(model, val_specs, device, stats, min(ev['conf_grid']), nms)
        for conf in ev['conf_grid']:
            m = score_chunks(*keep_above(*raw[nms], conf), targets, with_ap=need_ap)
            grid.append({'conf': conf, 'nms': nms, **m})
            if best is None or m[ev['tune_metric']] > best[ev['tune_metric']]:
                best = {'conf': conf, 'nms': nms, **m}
    print(f"Validation-tuned thresholds: conf={best['conf']}, nms={best['nms']} "
          f"({ev['tune_metric']}={best[ev['tune_metric']]:.4f})")

    # 2) report sets
    val = score_chunks(*keep_above(*raw[best['nms']], best['conf']), targets)
    results = {'checkpoint': ckpt, 'thresholds': {'conf': best['conf'], 'nms': best['nms']}, 'val': val}
    for name, entry in ev['report'].items():
        path, split = entry['path'], entry.get('split')
        if not os.path.isfile(path):
            print(f"Skipping {name}: {path} not found")
            continue
        specs, boxes, _ = load_labeled_hdf5(path, split=split)
        results[name] = evaluate_set(model, specs, boxes, device, stats, best['conf'], best['nms'])
    out = args.out or os.path.join(os.path.dirname(ckpt), 'eval.json')
    write_json(out, {**results, 'val_grid': grid})
    print("\n" + "=" * 78)
    print(f"{'set':14s} {'Prec.':>8s} {'Rec.':>8s} {'F1':>8s} {'mAP@0.5':>8s} {'mIoU':>8s}")
    for name in ['val'] + list(ev['report']):
        if name in results:
            r = results[name]
            print(f"{name:14s} {r['precision']:8.4f} {r['recall']:8.4f} {r['f1_score']:8.4f} {r['mAP@0.50']:8.4f} {r['mean_iou']:8.4f}")
    print("=" * 78 + f"\nSaved {out}")


if __name__ == "__main__":
    main()
