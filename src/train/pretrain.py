"""Masked audio pretraining (AudioMAE ViT-B/16, Swin-style decoder) on unlabeled fbank chunks,
initialized from the AudioSet checkpoint and streamed in shards of HDF5 files.

Usage: python -m src.train.pretrain --config config.yaml [--resume PATH] [--set pretrain.epochs=100]
"""
import argparse
import json
import math
import os
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from src.data.labeled import load_dataset_stats
from src.data.sharded import PretrainHDF5Dataset, ShardedDataLoader
from src.third_party.audiomae import models_mae
from src.third_party.audiomae.util import lr_sched, misc
from src.third_party.audiomae.util.misc import NativeScalerWithGradNormCount as NativeScaler
from src.utils.config import add_config_args, load_config


def add_weight_decay(model, weight_decay=1e-5, skip_list=()):
    """No weight decay on biases and 1-D parameters (as timm's add_weight_decay)."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:
            no_decay.append(param)
        else:
            decay.append(param)
    return [{'params': no_decay, 'weight_decay': 0.}, {'params': decay, 'weight_decay': weight_decay}]


def build_mae(cfg):
    return models_mae.__dict__[cfg['model']](
        img_size=(1024, 128), in_chans=1, audio_exp=True, norm_pix_loss=False,
        mask_t_prob=cfg['mask_t_prob'], mask_f_prob=cfg['mask_f_prob'], mask_2d=True, alpha=0.3, mode=0,
        use_custom_patch=False, split_pos=False, pos_trainable=False, use_nce=False, beta=0.02, decoder_mode=1,
    )


def train_one_epoch(model, data_loader, optimizer, device, epoch, loss_scaler, args):
    """AudioMAE's pretraining epoch with gradient clipping and NaN / inf batch skipping."""
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    accum_iter = args.accum_iter
    optimizer.zero_grad()
    model.epoch = epoch
    use_amp = loss_scaler is not None
    for step, (samples, _labels, _vids) in enumerate(metric_logger.log_every(data_loader, 200, f'Epoch: [{epoch}]')):
        if step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, step / len(data_loader) + epoch, args)
        samples = samples.to(device, non_blocking=True)
        if torch.isnan(samples).any() or torch.isinf(samples).any():
            print(f"Skipping batch {step}: NaN/inf input")
            continue
        with torch.autocast(device_type='cuda', enabled=use_amp and device.type == 'cuda'):
            loss, _, _, _ = model(samples, mask_ratio=args.mask_ratio)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            sys.exit(1)
        loss = loss / accum_iter
        clip_grad = args.clip_grad if args.clip_grad > 0 else None
        if use_amp:
            loss_scaler(loss, optimizer, clip_grad=clip_grad, parameters=model.parameters(),
                        update_grad=(step + 1) % accum_iter == 0)
        else:
            loss.backward()
            if (step + 1) % accum_iter == 0:
                if clip_grad:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                optimizer.step()
        if (step + 1) % accum_iter == 0:
            optimizer.zero_grad()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        metric_logger.update(loss=loss_value)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def main():
    p = argparse.ArgumentParser(description="Masked audio pretraining.")
    add_config_args(p)
    p.add_argument("--resume", default="", help="checkpoint to resume (e.g. <out>/checkpoints/latest.pth)")
    a = p.parse_args()
    full_cfg = load_config(a.config, a.set)
    cfg, data = full_cfg['pretrain'], full_cfg['data']
    out_dir = os.path.join(full_cfg['output']['work_dir'], 'pretrain')
    ckpt_dir = os.path.join(out_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    seed = int(cfg.get('seed', 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    stats = load_dataset_stats(data['stats'])
    dataset = PretrainHDF5Dataset(cfg['sources'], split='train', train_ratio=cfg['train_ratio'],
                                  shard_size=cfg['shard_size'], normalize=stats is not None, dataset_stats=stats)
    loader = ShardedDataLoader(dataset, batch_size=cfg['batch_size'], num_workers=cfg['num_workers'],
                               pin_memory=torch.cuda.is_available(), epochs_per_shard=cfg['epochs_per_shard'])

    model = build_mae(cfg).to(device)
    init = cfg.get('init_checkpoint')
    if init and os.path.isfile(init):
        checkpoint = torch.load(init, map_location='cpu', weights_only=False)
        state_dict = checkpoint.get('model', checkpoint)
        own = model.state_dict()
        filtered = {k: v for k, v in state_dict.items() if k in own and v.shape == own[k].shape}
        model.load_state_dict(filtered, strict=False)
        print(f"Initialized {len(filtered)}/{len(state_dict)} tensors from {init}")
    else:
        print(f"Warning: init checkpoint {init} not found; pretraining from scratch")

    args = SimpleNamespace(lr=cfg['blr'], min_lr=cfg['min_lr'], warmup_epochs=cfg['warmup_epochs'],
                           epochs=cfg['epochs'], accum_iter=cfg['accum_iter'], mask_ratio=cfg['mask_ratio'],
                           clip_grad=cfg['clip_grad'])
    optimizer = torch.optim.AdamW(add_weight_decay(model, cfg['weight_decay']), lr=cfg['blr'], betas=(0.9, 0.95))
    loss_scaler = NativeScaler() if cfg['use_amp'] else None

    start_epoch, best_loss = 0, float('inf')
    if a.resume:
        ck = torch.load(a.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        if loss_scaler is not None and 'scaler' in ck:
            loss_scaler.load_state_dict(ck['scaler'])
        start_epoch, best_loss = ck['epoch'] + 1, ck.get('best_loss', ck.get('loss', float('inf')))
        for _ in range(ck.get('shard_info', {}).get('current_shard', 0)):
            dataset.next_shard()
        print(f"Resuming from epoch {start_epoch}")

    start = time.time()
    for epoch in range(start_epoch, cfg['epochs']):
        loader.advance_epoch()
        stats_epoch = train_one_epoch(model, loader.get_dataloader(), optimizer, device, epoch, loss_scaler, args)
        loss = stats_epoch.get('loss', float('inf'))
        ck = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch, 'loss': loss,
              'best_loss': min(best_loss, loss), 'shard_info': dataset.get_shard_info(), 'config': cfg}
        if loss_scaler is not None:
            ck['scaler'] = loss_scaler.state_dict()
        torch.save(ck, os.path.join(ckpt_dir, 'latest.pth'))
        if loss < best_loss:  # lowest training reconstruction loss
            best_loss = loss
            shutil.copyfile(os.path.join(ckpt_dir, 'latest.pth'), os.path.join(ckpt_dir, 'best.pth'))
            print(f"New best loss {best_loss:.6f} (epoch {epoch})")
        if (epoch + 1) % cfg['save_every'] == 0:
            torch.save(ck, os.path.join(ckpt_dir, f'epoch_{epoch:04d}.pth'))
        with open(os.path.join(out_dir, 'training_log.jsonl'), 'a') as f:
            f.write(json.dumps({'epoch': epoch, 'shard': dataset.current_shard,
                                **{f'train_{k}': v for k, v in stats_epoch.items()}}) + '\n')
    torch.save({'model': model.state_dict(), 'epochs': cfg['epochs'], 'config': cfg},
               os.path.join(ckpt_dir, 'final.pth'))
    print(f"Done in {time.time() - start:.0f}s; best checkpoint: {os.path.join(ckpt_dir, 'best.pth')}")


if __name__ == '__main__':
    main()
