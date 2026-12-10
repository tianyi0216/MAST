# AudioMAE (vendored subset)

Source: [facebookresearch/AudioMAE](https://github.com/facebookresearch/AudioMAE) at commit
`bd60e29651285f80d32a6405082835ad26e6f19f`, licensed under
[CC BY-NC 4.0](LICENSE) (Copyright (c) Meta Platforms, Inc. and affiliates).
This folder keeps that license; the rest of this repository is MIT.

Files: `models_mae.py`, `swin_transformer.py` (from `timm_patch/`), `util/{pos_embed,patch_embed,misc,lr_sched}.py`.

Changes from the original, all for compatibility with current PyTorch / timm:

- imports made package-relative; `SwinTransformerBlock` taken from the vendored `swin_transformer.py` instead of a patched timm;
- `qk_scale=None` dropped from `timm` `Block(...)` calls (newer timm removed the argument; `None` was its default);
- `from torch._six import inf` replaced by `from math import inf`, and `np.float` by `np.float64` (removed in NumPy 1.24);
- `timm.models.layers` imports replaced by `timm.layers`;
- the unused contrastive loss placeholder in `MaskedAutoencoderViT.forward` is created on the input's device instead of `.cuda()`.
