"""Supervised detector training on expert boxes: pretrained encoder + adapter + FPN + FCOS head, box
contrastive loss on the detector's adapter features, top-k encoder blocks unfrozen after an adapter warmup,
EMA of the weights, checkpoint selection on the in-domain validation split.

Usage: python -m src.train.finetune --config config.yaml [--resume PATH] [--set detector.epochs=100]
"""
import argparse
import os

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.labeled import LabeledDetectionDataset, collate_detection, load_dataset_stats, load_labeled_hdf5
from src.eval.evaluate import evaluate_fcos, evaluate_set
from src.models import BoxContrastiveLoss, create_fcos_detector
from src.train.common import ModelEMA, WarmupCosineLR, detector_param_groups
from src.train.unfreezing import GradualUnfreezing, block_schedule
from src.utils.config import add_config_args, load_config, write_json


def detection_step(model, images, targets, contrastive=None, contrastive_weight=0.0):
    """Detection losses (+ weighted box contrastive loss on the adapter features of the same forward pass)."""
    if contrastive is None:
        return model(images, targets)
    loss_dict, features = model(images, targets, return_features=True)
    loss_dict['loss_contrastive'] = contrastive_weight * contrastive(features, targets, images[0].shape[-2:])
    return loss_dict


def train_fcos_epoch(model, dataloader, optimizer, device, epoch, cfg, contrastive=None, ema=None):
    model.train()
    if contrastive is not None:
        contrastive.train()
    total_loss, num_batches = 0.0, 0
    components = {'loss_cls': 0.0, 'loss_box': 0.0, 'loss_iou': 0.0, 'loss_contrastive': 0.0}
    progress = tqdm(dataloader, desc=f"Epoch {epoch}")
    for images, targets in progress:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
        optimizer.zero_grad()
        loss_dict = detection_step(model, images, targets, contrastive, cfg['contrastive']['weight'])
        losses = sum(loss_dict.values())
        losses.backward()
        if cfg['gradient_clip'] > 0:
            params = list(model.parameters()) + (list(contrastive.parameters()) if contrastive is not None else [])
            torch.nn.utils.clip_grad_norm_(params, cfg['gradient_clip'])
        optimizer.step()
        if ema is not None:
            ema.update(model)
        total_loss += float(losses.item())
        for key in components:
            if key in loss_dict:
                components[key] += float(loss_dict[key].item())
        num_batches += 1
        progress.set_postfix({'loss': f'{losses.item():.4f}', 'avg': f'{total_loss / num_batches:.4f}'})
    return total_loss / max(num_batches, 1), {k: v / max(num_batches, 1) for k, v in components.items()}


def save_checkpoint(path, model, optimizer, scheduler, ema, epoch, best_metric, results, cfg, contrastive):
    torch.save({
        'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict(), 'ema_state': ema.state_dict() if ema is not None else None,
        'epoch': epoch, 'best_metric': best_metric, 'results': results, 'config': cfg,
        'trainable_param_names': [n for n, p in model.named_parameters() if p.requires_grad],
        'contrastive_state': contrastive.state_dict() if contrastive is not None else None,
    }, path)


def main():
    p = argparse.ArgumentParser(description="Train the MAST detector on labeled boxes.")
    add_config_args(p)
    p.add_argument("--resume", default="", help="full training checkpoint to resume from")
    args = p.parse_args()
    full_cfg = load_config(args.config, args.set)
    cfg, data = full_cfg['detector'], full_cfg['data']
    out_dir = os.path.join(full_cfg['output']['work_dir'], 'detector')
    os.makedirs(out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(int(cfg.get('seed', 0)))

    stats = load_dataset_stats(data['stats'])
    train_specs, train_boxes, _ = load_labeled_hdf5(data['labeled'], split='train')
    val_specs, val_boxes, _ = load_labeled_hdf5(data['labeled'], split='val')
    aug = cfg['augmentation']
    ood = {}
    for name, entry in (cfg.get('ood_monitor') or {}).items():
        if os.path.isfile(entry['path']):
            ood[name] = load_labeled_hdf5(entry['path'], split=entry.get('split'))[:2]

    train_ds = LabeledDetectionDataset(train_specs, train_boxes, stats=stats, use_augmentation=aug['enabled'],
                                       augmentation_prob=aug['prob'], noise_bank_dir=data['noise_bank'], split='train')
    val_ds = LabeledDetectionDataset(val_specs, val_boxes, stats=stats, use_augmentation=False, split='val')
    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True, collate_fn=collate_detection,
                              num_workers=int(cfg.get('num_workers', 0)))
    val_loader = DataLoader(val_ds, batch_size=cfg['batch_size'], shuffle=False, collate_fn=collate_detection)

    model = create_fcos_detector(
        checkpoint_path=full_cfg['pretrain']['checkpoint_for_detector'], freeze_encoder=cfg['freeze_encoder'],
        adapter_type=cfg['adapter'], neck_type=cfg['neck'], fpn_use_p2=cfg['fpn_use_p2'],
        score_threshold=max(0.01, cfg['confidence_threshold']), nms_threshold=cfg['nms_threshold'],
        detections_per_img=300, use_atss=cfg['use_atss'], loss_weights=cfg.get('loss_weights'),
    ).to(device)

    # encoder frozen at the start; the top `max_blocks` blocks become trainable after `warmup_epochs`
    unfreezer = None
    u = cfg['unfreeze']
    if cfg['freeze_encoder'] and u.get('enabled', False):
        schedule = block_schedule(len(model.backbone.audiomae.blocks), cfg['epochs'], u['warmup_epochs'],
                                  u['interval'], u['blocks_per_stage'], u.get('max_blocks'))
        unfreezer = GradualUnfreezing(model, schedule)
        print(f"Encoder unfreezing (epoch: top blocks trainable): {schedule}")

    contrastive = None
    c = cfg['contrastive']
    if c['enabled']:
        contrastive = BoxContrastiveLoss(feature_dim=c['feature_dim'], projection_dim=c['projection_dim'],
                                         temperature=c['temperature'], num_negatives=c['num_negatives']).to(device)

    base_lr, wd = cfg['base_learning_rate'], cfg['weight_decay']
    groups = detector_param_groups(model, base_lr, cfg['backbone_lr_mult'], cfg['head_lr_mult'])
    if contrastive is not None:
        groups.append({'params': list(contrastive.parameters()), 'lr': base_lr, 'name': 'contrastive'})
    optimizer = AdamW(groups, weight_decay=wd)
    warmup_epochs = max(1, int(0.05 * cfg['epochs']))
    scheduler = WarmupCosineLR(optimizer, total_epochs=cfg['epochs'], warmup_epochs=warmup_epochs, min_lr_factor=1e-6)
    ema = ModelEMA(model, cfg['ema']['decay']) if cfg['ema']['enabled'] else None
    results = {'training_loss': [], 'validation_metric': [], 'loss_components': [], 'val': [], 'ood': []}
    best_metric, start_epoch = 0.0, 0

    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model_state'], strict=False)
        names = set(state.get('trainable_param_names', []))
        for n, prm in model.named_parameters():
            prm.requires_grad = n in names
        if contrastive is not None and state.get('contrastive_state') is not None:
            contrastive.load_state_dict(state['contrastive_state'])
        try:
            optimizer.load_state_dict(state['optimizer_state'])
            scheduler.load_state_dict(state['scheduler_state'])
        except Exception as e:
            print(f"Optimizer/scheduler state not restored: {e}")
        if ema is not None and state.get('ema_state') is not None:
            ema.load_state_dict(state['ema_state'])
        results, best_metric, start_epoch = state['results'], float(state['best_metric']), int(state['epoch']) + 1
        if unfreezer is not None:
            unfreezer.num_unfrozen = -1  # re-apply the schedule up to the resumed epoch
        print(f"Resuming from epoch {start_epoch}")

    val_metric = 0.0
    for epoch in range(start_epoch, cfg['epochs']):
        if unfreezer is not None:
            unfreezer.step(epoch)
        train_loss, components = train_fcos_epoch(model, train_loader, optimizer, device, epoch, cfg, contrastive, ema)
        if epoch % cfg['eval_frequency'] == 0 or epoch == cfg['epochs'] - 1:
            stats_val = evaluate_fcos(model, val_loader, device, confidence_threshold=cfg['confidence_threshold'],
                                      nms_threshold=cfg['nms_threshold'])
            val_metric = stats_val['miou_pred_avg']
            results['val'].append({'epoch': epoch, **stats_val})
            print(f"Epoch {epoch} | loss {train_loss:.4f} | val mIoU(pred) {stats_val['miou_pred_avg']:.4f} | "
                  f"val acc {stats_val['accuracy']:.3f}")
            for name, (specs, boxes) in ood.items():
                m = evaluate_set(model, specs, boxes, device, stats, cfg['confidence_threshold'], cfg['nms_threshold'])
                results['ood'].append({'epoch': epoch, 'set': name, **m})
                print(f"  {name}: P {m['precision']:.4f} R {m['recall']:.4f} F1 {m['f1_score']:.4f} AP50 {m['mAP@0.50']:.4f}")
        scheduler.step()
        results['training_loss'].append(train_loss)
        results['validation_metric'].append(val_metric)
        results['loss_components'].append(components)

        if val_metric > best_metric:  # in-domain validation mIoU
            best_metric = val_metric
            torch.save(model.state_dict(), os.path.join(out_dir, 'best_model.pt'))
            save_checkpoint(os.path.join(out_dir, 'best_checkpoint.pt'), model, optimizer, scheduler, ema,
                            epoch, best_metric, results, full_cfg, contrastive)
            print(f"New best (val mIoU {best_metric:.4f}) saved to {out_dir}/best_model.pt")
        save_checkpoint(os.path.join(out_dir, 'checkpoint_latest.pt'), model, optimizer, scheduler, ema,
                        epoch, best_metric, results, full_cfg, contrastive)

    write_json(os.path.join(out_dir, 'training_results.json'), results)
    torch.save(model.state_dict(), os.path.join(out_dir, 'final_model.pt'))
    if ema is not None:
        torch.save({'model_state': ema.state_dict()}, os.path.join(out_dir, 'final_model_ema.pt'))
    print(f"Done. Best val mIoU {best_metric:.4f}. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
