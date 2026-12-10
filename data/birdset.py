"""BirdSet Xeno-Canto subsets (XCM by default) -> unlabeled fbank HDF5, one file per downloaded shard.
Only the audio is used (no species labels), matching the label-free pretraining of the paper."""
import os
import shutil

from data.download import download_birdset_metadata, download_birdset_shard, safe_extract_tar
from src.data.fbank import write_unlabeled_hdf5

AUDIO_EXT = ('.ogg', '.wav', '.flac', '.mp3')


def prepare_birdset(raw_dir: str, out_dir: str, name: str = "XCM", num_shards: int = 10,
                    keep_archives: bool = False):
    os.makedirs(out_dir, exist_ok=True)
    download_birdset_metadata(raw_dir, name)
    totals = {}
    for i in range(1, num_shards + 1):
        out = os.path.join(out_dir, f"{name}_shard_{i:04d}.hdf5")
        if os.path.isfile(out):
            print(f"{out} exists, skipping")
            continue
        archive = download_birdset_shard(raw_dir, name, i)
        tmp = os.path.join(raw_dir, f"{name}_shard_{i:04d}_audio")
        files = sorted(f for f in safe_extract_tar(archive, tmp) if f.lower().endswith(AUDIO_EXT))
        totals[os.path.basename(out)] = write_unlabeled_hdf5(files, out + ".part", prefix=f"{name}{i:04d}_",
                                                             relative_to=tmp)
        os.replace(out + ".part", out)
        shutil.rmtree(tmp, ignore_errors=True)
        if not keep_archives:
            os.remove(archive)
        print(f"{name} shard {i}: {len(files)} recordings -> {totals[os.path.basename(out)]} chunks")
    return totals
