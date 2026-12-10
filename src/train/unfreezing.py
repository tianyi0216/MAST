"""Top-down unfreezing of the encoder's transformer blocks during detector training and self-training.

Blocks are unfrozen from the top (last block first) in stages; the final encoder LayerNorm is unfrozen with
the first stage. Patch / positional embeddings and the unused MAE decoder stay frozen. The encoder parameters
sit in the optimizer from the start, so unfreezing only flips requires_grad (frozen parameters get no
gradient and AdamW skips them).
"""
from typing import Dict, Optional


def block_schedule(num_blocks: int, epochs: int, warmup_epochs: int, interval: int, blocks_per_stage: int,
                   max_blocks: Optional[int] = None) -> Dict[int, int]:
    """{epoch: number of top blocks trainable from that epoch on}, e.g. 12 blocks, warmup 20, interval 10,
    3 per stage -> {20: 3, 30: 6, 40: 9, 50: 12}."""
    limit = num_blocks if max_blocks is None else min(num_blocks, int(max_blocks))
    schedule, epoch, n = {}, int(warmup_epochs), 0
    while n < limit and epoch < epochs:
        n = min(limit, n + int(blocks_per_stage))
        schedule[epoch] = n
        epoch += max(1, int(interval))
    return schedule


class GradualUnfreezing:
    def __init__(self, model, schedule: Dict[int, int]):
        self.encoder = model.backbone.audiomae
        self.blocks = self.encoder.blocks
        self.schedule = dict(schedule)
        self.num_unfrozen = 0

    def freeze_all(self):
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.num_unfrozen = 0

    def set_unfrozen(self, n: int):
        n = max(0, min(int(n), len(self.blocks)))
        first = len(self.blocks) - n
        for i, block in enumerate(self.blocks):
            for p in block.parameters():
                p.requires_grad = i >= first
        for p in self.encoder.norm.parameters():
            p.requires_grad = n > 0
        self.num_unfrozen = n

    def step(self, epoch: int) -> bool:
        """Applies the schedule up to `epoch` (also after a resume); True if the trainable set changed."""
        due = [n for e, n in self.schedule.items() if e <= epoch]
        target = max(due) if due else 0
        if target == self.num_unfrozen:
            return False
        self.set_unfrozen(target)
        print(f"Epoch {epoch}: top {target}/{len(self.blocks)} encoder blocks trainable")
        return True
