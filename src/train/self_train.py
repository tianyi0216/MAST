"""Staged self-training (paper Sec. 3 and App. "Self-training Operator"). Each round: pseudo-label the unlabeled
pool with the current detector, Stage 1 on the pseudo-labeled chunks (each chunk's detection loss weighted by
its mean pseudo-box confidence), Stage 2 on the expert-labeled training split. Both stages add the box
contrastive loss and unfreeze the encoder's top blocks on their own schedule; checkpoints are selected on the
in-domain validation split.

Usage: python -m src.train.self_train --config config.yaml [--stage all|pseudo|1|2] [--round 1] [--rounds 2]
"""
import argparse
import gc
import os
import random

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.labeled import collate_detection, load_dataset_stats, load_labeled_hdf5
from src.data.sharded import ShardedDetectionDataset, list_hdf5
from src.eval.evaluate import evaluate_set
from src.models import BoxContrastiveLoss, create_fcos_detector
from src.train.common import ModelEMA, WarmupCosineLR, load_model_state, self_train_param_groups
from src.train.finetune import detection_step
from src.train.pseudo_label import PseudoLabelGenerator, pseudo_label_file
from src.train.unfreezing import GradualUnfreezing, block_schedule
from src.utils.config import add_config_args, load_config, write_json


def _loader(dataset, cfg):
    return DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True, num_workers=cfg['num_workers'],
                      pin_memory=torch.cuda.is_available(), collate_fn=collate_detection)


def train_epoch(model, dataset, optimizer, device, cfg, epoch, stage, contrastive=None, ema=None):
    """One epoch of Stage 1 or Stage 2. With confidence weighting (Stage 1), each chunk's detection loss is
    scaled by its 'weight' target (mean pseudo-box confidence); the contrastive term is not weighted."""
    model.train()
    if contrastive is not None:
        contrastive.train()
    weighted = cfg.get('confidence_weighting', False)
    total_loss, batches = 0.0, 0
    for images, targets in tqdm(_loader(dataset, cfg), desc=f"[Stage {stage}] epoch {epoch + 1}/{cfg['epochs']}"):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()
                    if weighted or k != 'weight'} for t in targets]
        loss_dict = detection_step(model, images, targets, contrastive, cfg['contrastive']['weight'])
        loss = sum(loss_dict.values())
        optimizer.zero_grad()
        loss.backward()
        if cfg.get('gradient_clip', 0) > 0:
            params = list(model.parameters()) + (list(contrastive.parameters()) if contrastive is not None else [])
            torch.nn.utils.clip_grad_norm_(params, cfg['gradient_clip'])
        optimizer.step()
        if ema is not None:
            ema.update(model)
        total_loss += float(loss.item())
        batches += 1
    return total_loss / max(batches, 1)


def build_detector(full_cfg, device, freeze_encoder=False):
    d = full_cfg['detector']
    return create_fcos_detector(
        checkpoint_path=full_cfg['pretrain']['checkpoint_for_detector'], freeze_encoder=freeze_encoder,
        adapter_type=d['adapter'], neck_type=d['neck'], fpn_use_p2=d['fpn_use_p2'],
        use_atss=d['use_atss'], loss_weights=d.get('loss_weights')).to(device)


def run_stage(stage, full_cfg, init_checkpoint, out_dir, pseudo_dir=None):
    cfg = dict(full_cfg['self_train'][f'stage{stage}'])
    st, data = full_cfg['self_train'], full_cfg['data']
    os.makedirs(out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    stats = load_dataset_stats(data['stats'])
    aug = dict(use_augmentation=cfg['augmentation_prob'] > 0, augmentation_prob=cfg['augmentation_prob'],
               noise_bank_dir=data['noise_bank'])
    if stage == 1:
        files = list_hdf5([pseudo_dir])
        random.shuffle(files)
        dataset = ShardedDetectionDataset(files, shard_size=st['shard_size'], stats=stats, data_type='pseudo', **aug)
    else:
        dataset = ShardedDetectionDataset([data['labeled']], shard_size=1, stats=stats, data_type='labeled',
                                          split=st.get('labeled_split', 'train'), **aug)
    val_specs, val_boxes, _ = load_labeled_hdf5(data['labeled'], split='val')
    ood = {n: load_labeled_hdf5(e['path'], split=e.get('split'))[:2]
           for n, e in (st.get('ood_monitor') or {}).items() if os.path.isfile(e['path'])}

    model_state, checkpoint = load_model_state(init_checkpoint)
    model = build_detector(full_cfg, device, freeze_encoder=False)
    model.load_state_dict(model_state, strict=False)

    # the encoder starts frozen and its top blocks are unfrozen on the stage's schedule
    unfreezer = None
    u = cfg['unfreezing']
    if u['enabled']:
        schedule = block_schedule(len(model.backbone.audiomae.blocks), cfg['epochs'], u['warmup_epochs'],
                                  u['interval'], u['blocks_per_stage'], u.get('max_blocks'))
        unfreezer = GradualUnfreezing(model, schedule)
        unfreezer.freeze_all()
        print(f"Stage {stage} encoder unfreezing (epoch: top blocks trainable): {schedule}")

    contrastive = None
    c = cfg['contrastive']
    if c['enabled']:
        contrastive = BoxContrastiveLoss(c['feature_dim'], c['projection_dim'], c['temperature'],
                                         c['num_negatives']).to(device)
        if checkpoint.get('contrastive_state') is not None:
            try:
                contrastive.load_state_dict(checkpoint['contrastive_state'])
            except RuntimeError as e:
                print(f"Contrastive head not restored: {e}")

    encoder_mult = u['unfrozen_backbone_lr_mult'] if u['enabled'] else cfg['backbone_lr_mult']
    lr = cfg['learning_rate']
    optimizer = torch.optim.AdamW(self_train_param_groups(model, contrastive, lr, encoder_mult,
                                                          cfg['adapter_lr_mult'], cfg['head_lr_mult']),
                                  weight_decay=cfg['weight_decay'])
    warmup_epochs = max(1, int(0.1 * cfg['epochs']))
    scheduler = WarmupCosineLR(optimizer, total_epochs=cfg['epochs'], warmup_epochs=warmup_epochs)
    ema = ModelEMA(model, cfg['ema_decay']) if cfg.get('ema_decay') else None

    results = {'training_loss': [], 'val': [], 'ood': []}
    best_metric = -1.0
    metric_key = st['selection_metric']
    for epoch in range(cfg['epochs']):
        if unfreezer is not None:
            unfreezer.step(epoch)
        if stage == 1 and epoch > 0 and epoch % st['epochs_per_shard'] == 0:
            dataset.next_shard()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        loss = train_epoch(model, dataset, optimizer, device, cfg, epoch, stage, contrastive, ema)
        scheduler.step()
        results['training_loss'].append(loss)
        print(f"[Stage {stage}] epoch {epoch + 1}: loss {loss:.4f}, lr {scheduler.get_last_lr()[0]:.2e}")

        if epoch % st['eval_frequency'] == 0 or epoch == cfg['epochs'] - 1:
            val = evaluate_set(model, val_specs, val_boxes, device, stats, st['eval_confidence_threshold'],
                               st['eval_nms_threshold'])
            results['val'].append({'epoch': epoch, **val})
            print(f"  val: P {val['precision']:.4f} R {val['recall']:.4f} F1 {val['f1_score']:.4f} "
                  f"{metric_key} {val[metric_key]:.4f}")
            for name, (specs, boxes) in ood.items():
                m = evaluate_set(model, specs, boxes, device, stats, st['eval_confidence_threshold'],
                                 st['eval_nms_threshold'])
                results['ood'].append({'epoch': epoch, 'set': name, **m})
            if val[metric_key] > best_metric:
                best_metric = val[metric_key]
                best = {'epoch': epoch, 'stage': stage, 'model_state': model.state_dict(),
                        'best_metric': best_metric, 'results': results, 'config': full_cfg,
                        'contrastive_state': contrastive.state_dict() if contrastive is not None else None}
                torch.save(best, os.path.join(out_dir, 'best_model.pt'))
                if ema is not None:
                    torch.save({'model_state': ema.state_dict()}, os.path.join(out_dir, 'best_model_ema.pt'))
                print(f"  new best (val {metric_key} {best_metric:.4f})")
        torch.save({'epoch': epoch, 'stage': stage, 'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(), 'scheduler_state': scheduler.state_dict(),
                    'results': results, 'config': full_cfg, 'ema_state': ema.state_dict() if ema is not None else None,
                    'contrastive_state': contrastive.state_dict() if contrastive is not None else None},
                   os.path.join(out_dir, 'latest_model.pt'))
    write_json(os.path.join(out_dir, 'training_results.json'), results)
    return os.path.join(out_dir, 'best_model.pt')


def run_pseudo(full_cfg, teacher, out_dir):
    st, data = full_cfg['self_train'], full_cfg['data']
    pcfg = st['pseudo']
    os.makedirs(out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    stats = load_dataset_stats(data['stats'])
    model = build_detector(full_cfg, device, freeze_encoder=True)
    model.load_state_dict(load_model_state(teacher)[0], strict=False)
    gen = PseudoLabelGenerator(model, stats, pcfg['confidence_threshold'], pcfg['nms_threshold'], pcfg['top_k'],
                               device, min_time_frames=pcfg.get('min_time_frames', 10),
                               min_freq_bins=pcfg.get('min_freq_bins', 2))
    summary = {}
    for path in list_hdf5(st['unlabeled']):
        out = os.path.join(out_dir, os.path.basename(path).rsplit('.', 1)[0] + '_pseudo.hdf5')
        summary[path] = pseudo_label_file(gen, path, out, batch_size=pcfg['batch_size'])
    write_json(os.path.join(out_dir, 'summary.json'), {'teacher': teacher, 'files': summary})
    return out_dir


def main():
    p = argparse.ArgumentParser(description="Two-stage self-training.")
    add_config_args(p)
    p.add_argument("--stage", default="all", choices=["all", "pseudo", "1", "2"])
    p.add_argument("--round", type=int, default=1, help="round to run for --stage pseudo|1|2")
    p.add_argument("--rounds", type=int, default=0, help="number of rounds for --stage all (default: config)")
    p.add_argument("--teacher", default="", help="detector used for round 1 (default: <work_dir>/detector/best_model.pt)")
    args = p.parse_args()
    full_cfg = load_config(args.config, args.set)
    root = os.path.join(full_cfg['output']['work_dir'], 'self_train')
    first_teacher = args.teacher or os.path.join(full_cfg['output']['work_dir'], 'detector', 'best_model.pt')

    def paths(r):
        d = os.path.join(root, f'round_{r}')
        return d, os.path.join(d, 'pseudo'), os.path.join(d, 'stage1'), os.path.join(d, 'stage2')

    def teacher_for(r):
        return first_teacher if r == 1 else os.path.join(paths(r - 1)[3], 'best_model.pt')

    rounds = range(1, (args.rounds or full_cfg['self_train']['rounds']) + 1) if args.stage == 'all' else [args.round]
    for r in rounds:
        _, pseudo_dir, s1_dir, s2_dir = paths(r)
        if args.stage in ('all', 'pseudo'):
            run_pseudo(full_cfg, teacher_for(r), pseudo_dir)
        if args.stage in ('all', '1'):
            run_stage(1, full_cfg, teacher_for(r), s1_dir, pseudo_dir=pseudo_dir)
        if args.stage in ('all', '2'):
            run_stage(2, full_cfg, os.path.join(s1_dir, 'best_model.pt'), s2_dir)
        print(f"Round {r} done: {os.path.join(s2_dir, 'best_model.pt')}")


if __name__ == "__main__":
    main()
