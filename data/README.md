# Data

```
data/
├── prepare.py          python -m data.prepare --config C [--steps birdeep,birdset,stats,noise]
├── download.py         Hugging Face (BIRDeep, BirdSet) and GitHub (ESC-50) downloads
├── birdeep.py          BIRDeep -> recordings with site and date, box table
├── build_labeled.py    box table -> labeled, OOD and unlabeled HDF5 files
├── birdset.py          BirdSet shards -> unlabeled HDF5 files
├── noise_bank.py       ESC-50 -> noise bank
├── raw/                downloads (git-ignored)
└── processed/          HDF5 files, statistics, noise bank (git-ignored)
```

## Steps

`bash process_data.sh [config.yaml] [steps]` runs the steps in this order; paths come from `prepare.*` and `data.*`.

| Step | Output |
|------|--------|
| `birdeep` | `processed/birdeep/{labeled,temporal_ood,site_ood}.hdf5`, `processed/birdeep/unlabeled/unlabeled.hdf5`, and `summary.json` with chunk and box counts |
| `birdset` | `processed/birdset_xcm/XCM_shard_XXXX.hdf5`, one file per shard. Converted shards are skipped, so the step can be resumed or extended |
| `stats` | `processed/stats_birdeep_xcm.json`: mean and standard deviation over every HDF5 file under `pretrain.sources` |
| `noise` | `processed/noise_bank/<category>/<category>_<i>.npy` |

Each BirdSet shard (about 0.5 GB) is downloaded, extracted into its own folder with path checks, converted, and deleted; `prepare.birdset.keep_archives: true` keeps the archive.

## Spectrogram chunks

Audio is resampled to 16 kHz mono and cut into 10.24 s chunks with a 5.12 s hop. A trailing remainder of at least 5.12 s is zero-padded into a last chunk and shorter remainders are dropped; a recording shorter than one chunk is zero-padded. Each chunk is mean-centered, converted with `torchaudio.compliance.kaldi.fbank` (128 HTK mel bins over 20 Hz to 8 kHz, 25 ms Hanning window, 10 ms shift, no dither) and padded or truncated to 1024 frames. Spectrograms are stored unnormalized as `[1024, 128]` float32 arrays (time × frequency), about 0.5 MB per chunk; the normalization statistics are applied at training time.

## HDF5 files

Every file holds one group per chunk, named `<recording>_chunk_<index>`, with a `spectrogram` dataset and the attributes `original_file`, `chunk_index`, `start_time`, `end_time` and `split`.

| File | `bounding_boxes` | Other content |
|------|------------------|---------------|
| Labeled and OOD: `labeled.hdf5`, `temporal_ood.hdf5`, `site_ood.hdf5` | `[N, 5]` float32: low frequency (Hz), high frequency (Hz), start (s), end (s), 0, with times relative to the chunk | `box_labels` `[N]` with species names (unused by the binary detector); attributes `site`, `date` and `split` = train / val / test / temporal_ood / site_ood |
| Unlabeled: `unlabeled/*.hdf5`, `XCM_shard_*.hdf5` | absent or empty | `split` = pretrain |
| Pseudo-labeled: `self_train/round_<r>/pseudo/*.hdf5` | `[N, 5]`: x1, y1, x2, y2 in spectrogram pixels (x = mel bin, y = frame) and the confidence | `confidence_scores`; attributes `num_boxes`, `mean_confidence` and `split` = pseudo_labeled |

Annotated events are clipped to every chunk they overlap. Events whose low frequency is at or above 8 kHz (the upper edge of the filterbank) are dropped, high frequencies are capped at 8 kHz, and clipped events shorter than `prepare.birdeep.min_event_duration` (0.1 s) are dropped. Training converts Hz and seconds to mel bins and frames on the fly (`src/data/boxes.py`).

## BIRDeep splits

BIRDeep has 471 one-minute site recordings (32 kHz) and 170 augmented copies of background-only recordings (22.05 kHz, folder `Data Augmentation/`). `dataset.csv` has 3,749 annotation rows, 170 of which are "No bird" markers rather than boxes. The `birdeep` step builds the splits of the paper:

| Split | Rule | Chunks | Boxes | Paper chunks / boxes |
|-------|------|-------:|------:|----------------------|
| Train | remaining recordings of AM1, AM2, AM3, AM8, AM10, AM11, AM16, split 70/15/15 at chunk level (seed 3407) | 2,702 | 4,191 | 3,558 / 4,362 |
| Val | same pool | 579 | 1,000 | 762 / 902 |
| Test | same pool | 580 | 844 | 762 / 990 |
| Temporal-OOD | recordings of AM4 on 2023-05-31 and AM8 on 2023-03-04 | 462 | 1,551 | 671 / 1,716 |
| Site-OOD | every recording of AM4 and AM15 | 1,199 | 1,425 | 1,309 / 1,613 |
| Unlabeled | all 641 recordings, boxes ignored | 7,051 | – | 7,051 / – |

The AM4 recordings of 2023-05-31 belong to both OOD sets, as in the paper, and the augmented copies only enter the unlabeled pool. The unlabeled pool matches the paper exactly. The paper does not list its two temporal-OOD dates or which recordings entered its labeled pool, so the other counts differ. The defaults hold out the only AM4 and AM8 dates that no other site shares; `prepare.birdeep.temporal_ood` and `prepare.birdeep.site_ood` select other hold-outs.

## Your own data

To train on other annotated audio, write a box table with one row per event and call `build`:

```python
from data.build_labeled import build, read_box_table

columns = {'path': 'file', 'start': 'begin_s', 'end': 'end_s', 'low': 'low_hz', 'high': 'high_hz',
           'label': 'label', 'site': 'site', 'date': 'date'}          # field -> column name in your CSV
events = read_box_table('my_boxes.csv', columns)                     # paths relative to the audio folder
recordings = sorted({e['path'] for e in events})                     # add unannotated recordings for empty chunks
meta = {e['path']: {'site': e['site'], 'date': e['date']} for e in events}   # site and date of every recording
build('my_audio', events, recordings, 'data/processed/mine', site_ood={'S3'},
      temporal_ood={('S1', '2024-05-01')}, meta=meta)
```

Extra unlabeled audio for pretraining or self-training goes through `src.data.fbank.write_unlabeled_hdf5(files, 'data/processed/mine/extra.hdf5')`. Point `data.labeled`, `pretrain.sources`, `self_train.unlabeled` and `eval.report` at the new files in a copy of `config.yaml`, then run `bash process_data.sh my_config.yaml stats` before training.

## Noise bank

Each noise sample concatenates random clips of one ESC-50 category to 10.24 s and stores its filterbank as a `[1024, 128]` float32 array. The defaults draw 10 samples for each of rain, thunderstorm, wind, water drops, pouring water, airplane, helicopter, train, engine, chainsaw, siren and car horn. Any folder of `<category>/*.npy` arrays in the same format can replace it.

BIRDeep is released under MIT, BirdSet under CC BY-NC 4.0 with per-recording Xeno-Canto licenses, and ESC-50 under CC BY-NC 3.0; check these terms before redistributing processed files.
