"""ViT-B/16 masked audio encoder as a detection backbone, with an adapter and a small weighted FPN.

Input [B, 1, 1024, 128] (time, freq) -> 64x8 token grid -> adapter -> P3 (+ P2, P4, P5 with the FPN).
Adapters (paper names / code names): conv = "base", anisotropic = "max", upsampling = "unet" (default).
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.third_party.audiomae.models_mae import mae_vit_base_patch16

ADAPTER_ALIASES = {"conv": "base", "anisotropic": "max", "upsampling": "unet",
                   "base": "base", "max": "max", "unet": "unet"}


def load_encoder_state(path: str):
    """State dict of a MAE checkpoint (AudioMAE release or our pretraining) without decoder weights."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    return {k: v for k, v in state_dict.items() if not k.startswith("decoder")}


class AudioMAEBackbone(nn.Module):
    def __init__(self, checkpoint_path: str, freeze_encoder: bool = True, adapter_type: str = "unet"):
        super().__init__()
        self.checkpoint_path = checkpoint_path
        self.freeze_encoder = freeze_encoder
        self.adapter_type = ADAPTER_ALIASES[adapter_type]

        self.audiomae = self._load_audiomae_model()
        self.embed_dim = self.audiomae.embed_dim    # 768
        self.patch_size = self.audiomae.patch_size  # 16
        self.spatial_height = 1024 // self.patch_size  # 64 (time)
        self.spatial_width = 128 // self.patch_size    # 8 (freq)

        def make_gn(channels: int) -> nn.GroupNorm:
            return nn.GroupNorm(num_groups=min(32, channels), num_channels=channels)

        if self.adapter_type == "base":
            # conv adapter: three 3x3 convs, resolution stays 64x8
            self.feature_adapter = nn.ModuleDict({
                'conv1': nn.Conv2d(self.embed_dim, 512, 3, padding=1),
                'conv2': nn.Conv2d(512, 256, 3, padding=1),
                'conv3': nn.Conv2d(256, 256, 3, padding=1),
            })
            self.time_upsample, self.freq_upsample = 1, 1
        elif self.adapter_type == "max":
            # anisotropic adapter: residual blocks + 3x1 / 1x3 convs, frequency upsampled 8 -> 32
            self.feature_adapter = nn.ModuleDict({
                'stem_conv': nn.Conv2d(self.embed_dim, 512, kernel_size=3, padding=1, bias=False),
                'stem_gn': make_gn(512),
                'res1_conv1': nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
                'res1_gn1': make_gn(512),
                'res1_conv2': nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
                'res1_gn2': make_gn(512),
                'aniso_t': nn.Conv2d(512, 512, kernel_size=(3, 1), padding=(1, 0), bias=False),
                'aniso_t_gn': make_gn(512),
                'aniso_f': nn.Conv2d(512, 512, kernel_size=(1, 3), padding=(0, 1), bias=False),
                'aniso_f_gn': make_gn(512),
                'reduce_conv': nn.Conv2d(512, 256, kernel_size=3, padding=1, bias=False),
                'reduce_gn': make_gn(256),
                'res2_conv1': nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                'res2_gn1': make_gn(256),
                'res2_conv2': nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                'res2_gn2': make_gn(256),
            })
            self.time_upsample, self.freq_upsample = 1, 4
        else:
            # upsampling adapter: 1x1 reduce -> residual -> transposed convs (time x2, freq x4)
            # -> anisotropic refinement -> 3x3 refinement; output 128x32, strides 8x4
            self.feature_adapter = nn.ModuleDict({
                'reduce_conv': nn.Conv2d(self.embed_dim, 256, kernel_size=1, padding=0, bias=False),
                'reduce_gn': make_gn(256),
                'res_conv1': nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                'res_gn1': make_gn(256),
                'res_conv2': nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                'res_gn2': make_gn(256),
                'up_t': nn.ConvTranspose2d(256, 256, kernel_size=(2, 1), stride=(2, 1), bias=False),
                'up_t_gn': make_gn(256),
                'up_f': nn.ConvTranspose2d(256, 256, kernel_size=(1, 4), stride=(1, 4), bias=False),
                'up_f_gn': make_gn(256),
                'ref_aniso_t': nn.Conv2d(256, 256, kernel_size=(3, 1), padding=(1, 0), bias=False),
                'ref_aniso_t_gn': make_gn(256),
                'ref_aniso_f': nn.Conv2d(256, 256, kernel_size=(1, 3), padding=(0, 1), bias=False),
                'ref_aniso_f_gn': make_gn(256),
                'refine_conv1': nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                'refine_gn1': make_gn(256),
                'refine_conv2': nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                'refine_gn2': make_gn(256),
            })
            self.time_upsample, self.freq_upsample = 2, 4
        self.out_channels = 256

        # FPN: P4/P5 by stride-2 convs from the adapter output (P3), weighted top-down fusion
        self.fpn_lat3 = nn.Conv2d(256, 256, kernel_size=1)
        self.fpn_lat4 = nn.Conv2d(256, 256, kernel_size=1)
        self.fpn_lat5 = nn.Conv2d(256, 256, kernel_size=1)
        self.fpn_down4 = nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1)
        self.fpn_down5 = nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1)

        def smooth_block():
            return nn.Sequential(
                nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups=32, num_channels=256),
                nn.SiLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=(3, 1), padding=(1, 0), bias=False),
                nn.GroupNorm(num_groups=32, num_channels=256),
                nn.SiLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=(1, 3), padding=(0, 1), bias=False),
                nn.GroupNorm(num_groups=32, num_channels=256),
                nn.SiLU(inplace=True),
            )
        self.fpn_smooth3 = smooth_block()
        self.fpn_smooth4 = smooth_block()
        self.fpn_smooth5 = smooth_block()
        self.fpn_smooth2 = smooth_block()
        self.fpn_w_p4_td = nn.Parameter(torch.ones(2))  # lat4, up(P5)
        self.fpn_w_p3_td = nn.Parameter(torch.ones(2))  # lat3, up(P4)

        if self.freeze_encoder:
            self._freeze_encoder()
        print(f"Backbone: adapter={self.adapter_type} (upsample t x{self.time_upsample}, f x{self.freq_upsample}), "
              f"encoder frozen={self.freeze_encoder}")

    def _load_audiomae_model(self):
        model = mae_vit_base_patch16(
            img_size=(1024, 128), in_chans=1, audio_exp=True, alpha=0.0, use_custom_patch=False,
            split_pos=False, pos_trainable=False, use_nce=False, beta=4.0, decoder_mode=0,
            mask_t_prob=0.6, mask_f_prob=0.5, mask_2d=False, epoch=0, no_shift=False,
        )
        if self.checkpoint_path and os.path.exists(self.checkpoint_path):
            msg = model.load_state_dict(load_encoder_state(self.checkpoint_path), strict=False)
            print(f"Loaded encoder weights from {self.checkpoint_path} "
                  f"(missing={len(msg.missing_keys)}, unexpected={len(msg.unexpected_keys)})")
        else:
            print(f"Warning: encoder checkpoint not found at {self.checkpoint_path}; using random initialization")
        return model

    def _freeze_encoder(self):
        for param in self.audiomae.parameters():
            param.requires_grad = False
        for param in self.feature_adapter.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 1, 1024, 128] -> adapter features [B, 256, H, W]."""
        batch_size = x.shape[0]
        features = self.audiomae.forward_encoder_no_mask(x)  # [B, 1 + 512, 768]
        features = features[:, 1:, :].transpose(1, 2)
        features = features.reshape(batch_size, self.embed_dim, self.spatial_height, self.spatial_width)

        a = self.feature_adapter
        if self.adapter_type == "base":
            features = F.relu(a['conv1'](features))
            features = F.relu(a['conv2'](features))
            features = F.relu(a['conv3'](features))
        elif self.adapter_type == "max":
            x = F.relu(a['stem_gn'](a['stem_conv'](features)))
            r = F.relu(a['res1_gn1'](a['res1_conv1'](x)))
            r = a['res1_gn2'](a['res1_conv2'](r))
            x = F.relu(x + r)
            x = F.relu(a['aniso_t_gn'](a['aniso_t'](x)))
            x = F.relu(a['aniso_f_gn'](a['aniso_f'](x)))
            x = F.relu(a['reduce_gn'](a['reduce_conv'](x)))
            r2 = F.relu(a['res2_gn1'](a['res2_conv1'](x)))
            r2 = a['res2_gn2'](a['res2_conv2'](r2))
            x = F.relu(x + r2)
            if self.freq_upsample > 1 or self.time_upsample > 1:
                new_h = self.spatial_height * self.time_upsample
                new_w = self.spatial_width * self.freq_upsample
                x = F.interpolate(x, size=(new_h, new_w), mode='bilinear', align_corners=False)
            features = x
        else:
            x = F.relu(a['reduce_gn'](a['reduce_conv'](features)))
            r = F.relu(a['res_gn1'](a['res_conv1'](x)))
            r = a['res_gn2'](a['res_conv2'](r))
            x = F.relu(x + r)
            x = F.relu(a['up_t_gn'](a['up_t'](x)))
            x = F.relu(a['up_f_gn'](a['up_f'](x)))
            x = F.relu(a['ref_aniso_t_gn'](a['ref_aniso_t'](x)))
            x = F.relu(a['ref_aniso_f_gn'](a['ref_aniso_f'](x)))
            x = F.relu(a['refine_gn1'](a['refine_conv1'](x)))
            x = F.relu(a['refine_gn2'](a['refine_conv2'](x)))
            features = x
        return features

    def forward_fpn(self, x: torch.Tensor):
        """Returns (adapter features, {'P3', 'P4', 'P5'[, 'P2']})."""
        c3 = self.forward(x)
        c4 = self.fpn_down4(c3)
        c5 = self.fpn_down5(c4)
        lat3, lat4, lat5 = self.fpn_lat3(c3), self.fpn_lat4(c4), self.fpn_lat5(c5)

        p5 = self.fpn_smooth5(lat5)
        up_p5 = F.interpolate(p5, size=(lat4.shape[2], lat4.shape[3]), mode='bilinear', align_corners=False)
        w = F.relu(self.fpn_w_p4_td)
        p4 = self.fpn_smooth4((w[0] * lat4 + w[1] * up_p5) / (w.sum() + 1e-6))
        up_p4 = F.interpolate(p4, size=(lat3.shape[2], lat3.shape[3]), mode='bilinear', align_corners=False)
        w2 = F.relu(self.fpn_w_p3_td)
        p3 = self.fpn_smooth3((w2[0] * lat3 + w2[1] * up_p4) / (w2.sum() + 1e-6))

        pyramids = {'P3': p3, 'P4': p4, 'P5': p5}
        if getattr(self, 'fpn_use_p2', False):
            p2_up = F.interpolate(p3, scale_factor=(2.0, 2.0), mode='bilinear', align_corners=False)
            pyramids['P2'] = self.fpn_smooth2(p2_up)
        return c3, pyramids
