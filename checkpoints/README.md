# Checkpoints

Masked audio pretraining starts from the AudioSet-2M AudioMAE checkpoint (ViT-B/16), released by the
AudioMAE authors under CC BY-NC 4.0:

| File | Source |
|------|--------|
| `checkpoints/audiomae_vitb_as2m_pretrained.pth` | [AudioMAE ViT-B AS-2M pretrained](https://drive.google.com/file/d/1ni_DV4dRf7GxM8k-Eirx71WP9Gg89wwu/view) ([AudioMAE](https://github.com/facebookresearch/AudioMAE)) |

```bash
pip install gdown
gdown 1ni_DV4dRf7GxM8k-Eirx71WP9Gg89wwu -O checkpoints/audiomae_vitb_as2m_pretrained.pth
```

The path is set by `pretrain.init_checkpoint`. Training then writes the pretrained encoder to
`<work_dir>/pretrain/checkpoints/best.pth` (`pretrain.checkpoint_for_detector`), which the detector loads.
Skipping `pretrain.sh` and pointing `pretrain.checkpoint_for_detector` at the AudioSet checkpoint gives the
generic-pretraining (AudioMAE) variant.
