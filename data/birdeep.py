"""BIRDeep (Doñana National Park, 9 AudioMoth sites) -> labeled / OOD / unlabeled fbank HDF5.

Splits follow the paper: sites AM4 and AM15 are held out as site-OOD; the recordings of two held-out dates
at the temporal-OOD sites form temporal-OOD (AM4 appears in both); the remaining recordings are split
70/15/15 at chunk level. 'No bird' / 'No audio' rows are not bird vocalizations and are not used as boxes.
The 'Data Augmentation' background clips only enter the unlabeled pool.
"""
import glob
import os

from data.build_labeled import build, read_box_table

COLUMNS = {'path': 'path', 'start': 'start_time', 'end': 'end_time', 'low': 'low_frequency',
           'high': 'high_frequency', 'label': 'specie', 'site': 'recorder', 'date': 'date'}


def prepare_birdeep(raw_dir: str, out_dir: str, site_ood, temporal_ood, ignore_labels,
                    min_event_duration=0.1, val_test_fraction=0.3, seed=3407):
    audio_root = os.path.join(raw_dir, 'Audios')
    events = read_box_table(os.path.join(raw_dir, 'dataset.csv'), COLUMNS)
    recordings, extra, meta = [], [], {}
    for path in sorted(glob.glob(os.path.join(audio_root, '**', '*.*'), recursive=True)):
        if not path.lower().endswith(('.wav', '.flac', '.mp3', '.ogg')):
            continue
        rel = os.path.relpath(path, audio_root).replace(os.sep, '/')
        if rel.startswith('Data Augmentation/'):
            extra.append(rel)
            continue
        site, day = rel.split('/')[0], rel.split('/')[1].replace('_', '-')
        recordings.append(rel)
        meta[rel] = {'site': site, 'date': day}
    if not recordings:
        raise FileNotFoundError(f"No BIRDeep audio under {audio_root}; run `bash process_data.sh` first")
    print(f"BIRDeep: {len(recordings)} site recordings, {len(extra)} background clips, {len(events)} annotations")
    return build(audio_root, events, recordings, out_dir, site_ood=set(site_ood),
                 temporal_ood={tuple(x) for x in temporal_ood}, ignore_labels=set(ignore_labels),
                 min_event_duration=min_event_duration, val_test_fraction=val_test_fraction, seed=seed,
                 unlabeled_extra=extra, meta=meta)
