"""Shared training utilities: warmup + cosine schedule, EMA of the weights, parameter groups, checkpoints."""
import math

import torch
from torch.optim.lr_scheduler import _LRScheduler


class WarmupCosineLR(_LRScheduler):
    """Linear warmup over `warmup_epochs`, then cosine decay to `min_lr_factor * base_lr` (stepped per epoch)."""

    def __init__(self, optimizer, total_epochs, warmup_epochs=5, min_lr_factor=1e-6, last_epoch=-1):
        self.total_epochs = max(1, int(total_epochs))
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.min_lr_factor = float(min_lr_factor)
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        lrs = []
        epoch = self.last_epoch
        for base_lr in self.base_lrs:
            if epoch < self.warmup_epochs and self.warmup_epochs > 0:
                lrs.append(base_lr * (epoch + 1) / float(self.warmup_epochs))
            else:
                t = epoch - self.warmup_epochs
                T = max(1, self.total_epochs - self.warmup_epochs)
                cos = 0.5 * (1 + math.cos(math.pi * t / T))
                lrs.append((self.min_lr_factor * base_lr) + (1 - self.min_lr_factor) * base_lr * cos)
        return lrs


class ModelEMA:
    """Exponential moving average of the floating-point weights, updated after every optimizer step."""

    def __init__(self, model, decay: float):
        self.decay = float(decay)
        self.state = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model):
        current = model.state_dict()
        keys = list(self.state)
        ema = [self.state[k] for k in keys]
        torch._foreach_mul_(ema, self.decay)
        torch._foreach_add_(ema, [current[k].detach() for k in keys], alpha=1.0 - self.decay)

    def state_dict(self):
        return {k: v.detach().cpu() for k, v in self.state.items()}

    def load_state_dict(self, state):
        for k, v in (state or {}).items():
            if k in self.state:
                self.state[k].copy_(v.to(self.state[k].device))


def _remaining(model, groups):
    assigned = set(id(p) for g in groups for p in g['params'])
    return [p for p in model.parameters() if p.requires_grad and id(p) not in assigned]


def detector_param_groups(model, base_lr, backbone_lr_mult, head_lr_mult=1.0):
    """Encoder at base_lr * backbone_lr_mult (all of its parameters, frozen ones included, so blocks can be
    unfrozen later without rebuilding the optimizer), FCOS head at base_lr * head_lr_mult, adapter and FPN
    at base_lr."""
    groups = [{'params': list(model.backbone.audiomae.parameters()), 'lr': base_lr * float(backbone_lr_mult),
               'name': 'encoder'},
              {'params': list(model.head.parameters()), 'lr': base_lr * float(head_lr_mult), 'name': 'head'}]
    rest = _remaining(model, groups)
    if rest:
        groups.append({'params': rest, 'lr': base_lr, 'name': 'adapter_fpn'})
    return groups


def self_train_param_groups(model, contrastive_module, lr, encoder_lr_mult, adapter_lr_mult, head_lr_mult):
    """Encoder / adapter / head / contrastive projection / remaining (FPN) groups for the two stages."""
    groups = [{'params': list(model.backbone.audiomae.parameters()), 'lr': lr * float(encoder_lr_mult),
               'name': 'encoder'},
              {'params': list(model.backbone.feature_adapter.parameters()), 'lr': lr * float(adapter_lr_mult),
               'name': 'adapter'},
              {'params': list(model.head.parameters()), 'lr': lr * float(head_lr_mult), 'name': 'head'}]
    if contrastive_module is not None:
        groups.append({'params': list(contrastive_module.parameters()), 'lr': lr, 'name': 'contrastive'})
    rest = _remaining(model, groups)
    if rest:
        groups.append({'params': rest, 'lr': lr, 'name': 'fpn'})
    return groups


def load_model_state(path):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(state, dict) and 'model_state' in state:
        return state['model_state'], state
    return state, {}
