<div align="center">

  <h3>MAST: Label-Efficient, Robust, and Generalizable Sound Detection for Biodiversity Monitoring via Masked Audio Pretraining and Self-Training</h3>

  <p>
    <a href="https://tianyi0216.github.io/">Tianyi Xu</a><sup>1</sup>&nbsp;&middot;&nbsp;
    <a href="https://danielpimentel.github.io/index.html">Daniel Pimentel-Alarc&oacute;n</a><sup>1</sup>&nbsp;&middot;&nbsp;
    <a href="https://www.soundforestlab.org/">Zuzana Bu&#345;ivalov&aacute;</a><sup>1</sup>&nbsp;&middot;&nbsp;
    <a href="https://solislemuslab.github.io/">Claudia Sol&iacute;s-Lemus</a><sup>1&#9993;</sup>
  </p>

  <p><sup>1</sup> University of Wisconsin&ndash;Madison</p>

  <p><sup>&#9993;</sup> Corresponding author</p>

  <p>
    <a href="https://arxiv.org/abs/2609.15221">
      <img src="https://img.shields.io/badge/arXiv-2609.15221-B31B1B?style=flat-square&logo=arxiv" alt="arXiv">
    </a>
    <a href="https://github.com/tianyi0216/MAST">
      <img src="https://img.shields.io/badge/Code-GitHub-181717?style=flat-square&logo=github" alt="Code">
    </a>
    <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License">
    <img src="https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python" alt="Python">
  </p>

</div>

---

## Overview

<p align="center">
  <img src="assets/pipeline.png" alt="MAST pipeline" width="100%">
</p>

Passive acoustic monitoring records far more audio than experts can annotate with time&ndash;frequency boxes, and detectors trained on one annotated site and day degrade on new days and sites. MAST detects "any animal sound" as boxes on log-mel spectrograms in three stages. **(A) Masked audio pretraining**: an AudioMAE ViT-B/16 encoder, initialized from AudioSet, is pretrained further on unlabeled recordings of the target domain by masked spectrogram reconstruction. **(B) Detector training**: the pretrained encoder feeds an audio-aware adapter, an FPN and an FCOS head trained on expert boxes, with only the top encoder blocks fine-tuned and a box-level contrastive loss that separates events from background. **(C) Staged self-training**: the detector pseudo-labels the unlabeled pool, Stage 1 trains on the pseudo-boxes with confidence weighting, Stage 2 refines on the expert boxes, and the refined detector labels the next round.

Paper: [arXiv:2609.15221](https://arxiv.org/abs/2609.15221). This repository contains the pipeline (`src/`) and an open-data example (`data/`) that follows the paper's bird domain: [BIRDeep](https://huggingface.co/datasets/GrunCrow/BIRDeep_AudioAnnotations) supplies the expert boxes and the in-domain, temporal-OOD and site-OOD splits, [BirdSet](https://huggingface.co/datasets/DBD-research-group/BirdSet) XCM (Xeno-Canto) adds unlabeled pretraining audio, and [ESC-50](https://github.com/karoldvl/ESC-50) provides the background-noise bank. The paper's rainforest recordings are not public; any audio with boxes in the format described in [data/README.md](data/README.md) can take their place.

## Setup

```bash
conda create -n mast python=3.10 -y
conda activate mast
pip install -r requirements.txt     # install the torch / torchaudio build for your CUDA version first
```

Masked pretraining starts from the AudioSet-2M AudioMAE checkpoint (ViT-B/16, CC BY-NC 4.0); see [checkpoints/README.md](checkpoints/README.md):

```bash
pip install gdown
gdown 1ni_DV4dRf7GxM8k-Eirx71WP9Gg89wwu -O checkpoints/audiomae_vitb_as2m_pretrained.pth
```

The paper's experiments ran on a single NVIDIA A100 (80 GB). Data preparation runs on CPU.

## Quick start

```bash
# 1. Download BIRDeep, 10 BirdSet XCM shards and ESC-50, then build the fbank HDF5 files,
#    normalization statistics and noise bank (about 40 GB on disk).
bash process_data.sh

# 2. Masked audio pretraining on BIRDeep audio + BirdSet XCM.
bash pretrain.sh

# 3. Detector training on the BIRDeep training split.
bash train.sh

# 4. Two rounds of staged self-training on the unlabeled BIRDeep audio.
bash self_train.sh

# 5. Thresholds tuned on in-domain validation; metrics on test, temporal-OOD and site-OOD.
bash eval.sh config.yaml runs/birdeep/self_train/round_2/stage2/best_model.pt
```

Every launcher takes an optional config path, its positional options, and `--set key=value` overrides of any config entry:

```bash
bash process_data.sh config.yaml birdeep,stats                    # steps: birdeep | birdset | stats | noise
bash process_data.sh config.yaml birdset,stats --set prepare.birdset.num_shards=182   # full XCM, as in the paper
bash pretrain.sh     config.yaml --resume runs/birdeep/pretrain/checkpoints/latest.pth
bash train.sh        config.yaml --set detector.adapter=anisotropic --set output.work_dir=runs/birdeep_aniso
bash self_train.sh   config.yaml 2 1                               # one stage (pseudo | 1 | 2) of one round
bash eval.sh         config.yaml runs/birdeep_aniso/detector/best_model.pt --set detector.adapter=anisotropic
```

`eval.sh` rebuilds the detector from the config, so pass it the model overrides used for training. The launchers wrap module CLIs that can also be called from the repository root:

```bash
python -m data.prepare         --config config.yaml --steps birdeep,birdset,stats,noise
python -m src.train.pretrain   --config config.yaml [--resume PATH]
python -m src.train.finetune   --config config.yaml [--resume PATH]
python -m src.train.self_train --config config.yaml --stage all [--rounds 2] [--teacher PATH]
python -m src.eval.evaluate    --config config.yaml [--checkpoint PATH] [--out PATH]
```

A run writes under `output.work_dir` (`runs/birdeep`):

```
pretrain/checkpoints/{latest,best,final,epoch_XXXX}.pth, pretrain/training_log.jsonl
detector/best_model.pt                 detector selected on validation (+ best_checkpoint.pt, checkpoint_latest.pt,
                                       final_model.pt, final_model_ema.pt, training_results.json)
self_train/round_<r>/pseudo/           pseudo-labeled HDF5 files and summary.json
self_train/round_<r>/stage{1,2}/       best_model.pt (+ best_model_ema.pt, latest_model.pt, training_results.json)
```

`eval.sh` saves `eval.json` next to the evaluated checkpoint.

## Repository layout

```
MAST/
├── config.yaml                 default run: BIRDeep + BirdSet XCM with the paper's hyperparameters
├── configs/birdeep.yaml        the same settings under the dataset's name
├── process_data.sh             bash process_data.sh [config.yaml] [steps]
├── pretrain.sh                 bash pretrain.sh [config.yaml]
├── train.sh                    bash train.sh [config.yaml]
├── self_train.sh               bash self_train.sh [config.yaml] [stage] [round]
├── eval.sh                     bash eval.sh [config.yaml] [checkpoint]
├── data/
│   ├── prepare.py              dispatcher: birdeep -> birdset -> stats -> noise
│   ├── download.py             BIRDeep and BirdSet (Hugging Face), ESC-50 (GitHub), safe archive extraction
│   ├── birdeep.py              BIRDeep folders and annotation table -> recordings, sites, dates, boxes
│   ├── build_labeled.py        box table -> labeled (train / val / test), OOD and unlabeled HDF5 files
│   ├── birdset.py              BirdSet shards -> unlabeled fbank HDF5
│   └── noise_bank.py           ESC-50 categories -> fbank noise samples
├── src/
│   ├── data/                   fbank chunking, box conversion, augmentation, HDF5 datasets, statistics
│   ├── models/                 AudioMAE backbone with adapters and FPN, FCOS head, box contrastive loss
│   ├── train/                  pretrain.py, finetune.py, pseudo_label.py, self_train.py, schedules, EMA
│   ├── eval/                   metrics.py (precision / recall / F1 / IoU / AP), evaluate.py
│   ├── utils/config.py         YAML config with --set overrides
│   └── third_party/audiomae/   AudioMAE model code (Meta, CC BY-NC 4.0)
├── assets/pipeline.png
└── checkpoints/                AudioMAE checkpoint (git-ignored; see checkpoints/README.md)
```

## Configuration

One YAML file drives every step (`config.yaml` by default). Top-level groups:

| Key | Purpose |
|-----|---------|
| `data.{labeled,stats,noise_bank}` | Labeled HDF5 (chunk attribute `split` = train / val / test), normalization statistics, noise-bank folder |
| `prepare.birdeep.{site_ood,temporal_ood,ignore_labels,min_event_duration,val_test_fraction,seed}` | BIRDeep download and split rules |
| `prepare.birdset.{name,num_shards}`, `prepare.noise_bank.{categories,samples_per_category}` | BirdSet subset and shard count, ESC-50 noise categories |
| `pretrain.{sources,init_checkpoint,checkpoint_for_detector,epochs,batch_size,blr,mask_t_prob,mask_f_prob,...}` | Masked audio pretraining and the encoder handed to the detector |
| `detector.{adapter,neck,fpn_use_p2,use_atss,loss_weights,freeze_encoder,unfreeze,contrastive,augmentation,ema,...}` | Detector architecture and training |
| `self_train.{rounds,unlabeled,pseudo,selection_metric,stage1,stage2}` | Pseudo-labeling and the two training stages |
| `eval.{conf_grid,nms_grid,tune_metric,report}` | Threshold grid, tuning metric and reported sets |
| `output.work_dir` | Run directory |

The defaults are the paper's. Pretraining runs 400 epochs at batch size 64 and peak learning rate 5e-5 with 2-D masking (time 0.6, frequency 0.3). The detector uses the upsampling adapter, FPN levels P2&ndash;P5 and an FCOS-style head with ATSS assignment, trained with focal loss, L1 on box corners and GIoU loss at unit weights for 200 epochs at 3e-4 with contrastive weight 0.5 and temperature 0.1; the encoder stays frozen for 20 epochs, then its top 4 blocks train at 0.1&times; the base rate. The paper does not state how many blocks k are fine-tuned, so `detector.unfreeze.max_blocks` sets it. Self-training runs two rounds with pseudo-labels at confidence 0.10, NMS 0.5 and at most 50 boxes per chunk. Stage 1 runs 80 epochs at 1e-4 and unfreezes 3 more top blocks every 10 epochs from epoch 20 at 0.005&times;; Stage 2 runs 40 epochs at 5e-5 and unfreezes 6 more every 6 epochs from epoch 3 at 0.05&times;.

## Datasets

| Dataset | Role | Content | License | Download | Processed |
|---------|------|---------|---------|----------|-----------|
| [BIRDeep](https://huggingface.co/datasets/GrunCrow/BIRDeep_AudioAnnotations) | Expert boxes, in-domain and OOD splits, unlabeled pool | 641 one-minute recordings from 9 AudioMoth sites in Do&ntilde;ana National Park, Spain (471 site recordings and 170 augmented background copies), 3,579 annotated bird events | MIT | 2.3 GB | 6.2 GB |
| [BirdSet](https://huggingface.co/datasets/DBD-research-group/BirdSet) XCM | Unlabeled pretraining audio (labels unused) | 89,795 Xeno-Canto recordings in 182 shards | CC BY-NC 4.0, recordings under their Xeno-Canto licenses | 0.5 GB per shard, deleted after processing | 2.9 GB (about 5,400 chunks) per shard |
| [ESC-50](https://github.com/karoldvl/ESC-50) | Background-noise bank | 2,000 five-second clips in 50 classes, 12 noise classes used | CC BY-NC 3.0 | 0.6 GB | 120 samples |

The paper pretrains on the full XCM subset (about 900k chunks). All 182 shards take roughly 0.5 TB as float32 HDF5, so the default of 10 shards keeps the example near 30 GB. `process_data.sh` follows the paper's BIRDeep split: sites AM4 (low shrubland) and AM15 (marshland) form site-OOD, two held-out recording dates form temporal-OOD, and the remaining recordings of the other seven sites are split 70/15/15 at chunk level. All 641 recordings also form the unlabeled pool (7,051 chunks, as in the paper). See [data/README.md](data/README.md) for the file formats, the split counts and how to bring your own annotated audio.

## Pipeline

1. **Features** (`src/data/fbank.py`): 16 kHz mono audio is cut into 10.24 s chunks with a 5.12 s hop, and each chunk becomes a 1024 &times; 128 Kaldi log-mel filterbank (25 ms Hanning window, 10 ms shift), normalized with the mean and standard deviation of the pretraining pool.
2. **Masked audio pretraining** (`src/train/pretrain.py`): AudioMAE ViT-B/16 with a local (Swin) decoder, 2-D time&ndash;frequency masking and MSE reconstruction, initialized from AudioSet-2M and trained on `pretrain.sources`. The checkpoint with the lowest training loss (`best.pth`) initializes the detector.
3. **Detector** (`src/models/`, `src/train/finetune.py`): the encoder's 64 &times; 8 patch grid (mean of the last three blocks' normalized outputs) passes through an adapter (upsampling with &times;2 time and &times;4 frequency resolution by default; anisotropic and conv variants) into an FPN with levels P2&ndash;P5 and an FCOS-style head that predicts a foreground score and box distances at every location. Positive locations come from ATSS, and the detection loss is the paper's sum of focal loss, L1 on the box corners and GIoU loss. The box contrastive loss pools adapter features inside each ground-truth box (anchor), inside jittered copies of it (positives) and inside low-IoU boxes of the same chunk (negatives), and adds the multi-positive InfoNCE loss to the detection loss, so it trains the adapter and the unfrozen blocks. Training chunks get a random subset of up to three box-consistent augmentations (time and frequency shift, time warp, frequency and time masking, Gaussian noise, volume scaling, noise-bank mixing, Mixup or CutMix with a second chunk). Training uses AdamW with a warmup-cosine schedule and an EMA of the weights, and keeps the checkpoint whose validation predictions have the highest mean IoU with their best-matching box.
4. **Self-training** (`src/train/pseudo_label.py`, `src/train/self_train.py`): the current detector labels every unlabeled chunk (NMS 0.5, confidence &ge; 0.10, at least 0.1 s and 2 mel bins, top 50 boxes). Stage 1 trains on the pseudo-boxes and weights each chunk's detection loss by its mean pseudo-box confidence; Stage 2 trains on the expert training split at a lower learning rate. Both stages add the contrastive loss, start with a frozen encoder and unfreeze its top blocks on their own schedule. Each stage keeps the checkpoint with the best in-domain validation mAP@[.50:.95], and the Stage 2 detector of round *r* labels round *r*+1.

### Evaluation

`bash eval.sh` selects the confidence threshold and NMS IoU on the in-domain validation split (grid `eval.conf_grid` &times; `eval.nms_grid`, maximizing F1) and applies them to the test, temporal-OOD and site-OOD sets. Inside each chunk, predictions are matched to ground-truth boxes in order of decreasing score, and a prediction is a true positive if its IoU with a still unmatched box is at least 0.5. The remaining predictions are false positives, including every prediction in a chunk without ground truth, and unmatched boxes are false negatives. Counts are summed over all chunks of a split to give precision, recall, F1 and the mean IoU of matched boxes. AP uses the same per-chunk matching pooled over the split, with 11-point interpolation, at IoU 0.5, at 0.75 and averaged over 0.50:0.95.

## Citation

```bibtex
@misc{xu2026mast,
      title={MAST: Label-Efficient, Robust, and Generalizable Sound Detection for Biodiversity Monitoring via Masked Audio Pretraining and Self-Training},
      author={Tianyi Xu and Daniel Pimentel-Alarc{\'o}n and Zuzana Bu{\v{r}}ivalov{\'a} and Claudia Sol{\'\i}s-Lemus},
      year={2026},
      eprint={2609.15221},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2609.15221},
}
```

## Acknowledgements and license

The encoder and masked pretraining code come from [AudioMAE](https://github.com/facebookresearch/AudioMAE) (Meta), vendored in `src/third_party/audiomae/` under its CC BY-NC 4.0 license; the AudioSet checkpoint carries the same license, so running the full pipeline falls under AudioMAE's non-commercial terms. The examples use [BIRDeep](https://huggingface.co/datasets/GrunCrow/BIRDeep_AudioAnnotations) (Márquez-Rodríguez et al., MIT), [BirdSet](https://huggingface.co/datasets/DBD-research-group/BirdSet) (Rauch et al., CC BY-NC 4.0, with per-recording [Xeno-Canto](https://xeno-canto.org) licenses) and [ESC-50](https://github.com/karoldvl/ESC-50) (Piczak, CC BY-NC 3.0). The rest of this repository is released under the MIT License, see [LICENSE](LICENSE).
