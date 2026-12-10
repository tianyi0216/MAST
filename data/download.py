"""Downloads of the open datasets used in the examples: BIRDeep (labeled boxes), BirdSet XCM (unlabeled
Xeno-Canto audio for pretraining) and ESC-50 (environmental noise for background mixing)."""
import os
import tarfile
import urllib.request
import zipfile

BIRDEEP_REPO = "GrunCrow/BIRDeep_AudioAnnotations"
BIRDSET_REPO = "DBD-research-group/BirdSet"
ESC50_URL = "https://github.com/karoldvl/ESC-50/archive/master.zip"


def download_birdeep(root: str) -> str:
    """Audio (site recordings + 'Data Augmentation' background clips) and annotation CSVs, ~2.3 GB."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=BIRDEEP_REPO, repo_type="dataset", local_dir=root,
                             allow_patterns=["Audios/**", "*.csv", "*.md", "METADATA.txt", "RecordersMetadata.txt"])
    print(f"BIRDeep downloaded to {path}")
    return path


def download_birdset_shard(root: str, name: str = "XCM", index: int = 1) -> str:
    """One tar.gz audio shard of a BirdSet Xeno-Canto subset (~0.5 GB each; XCM has 182)."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=BIRDSET_REPO, repo_type="dataset", revision="data",
                           filename=f"{name}/{name}_shard_{index:04d}.tar.gz", local_dir=root)


def download_birdset_metadata(root: str, name: str = "XCM") -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=BIRDSET_REPO, repo_type="dataset", revision="data",
                           filename=f"{name}/{name}_metadata.parquet", local_dir=root)


def safe_extract_tar(path: str, out_dir: str) -> list:
    """Extracts regular files only, refusing absolute paths and '..' components; returns extracted paths."""
    os.makedirs(out_dir, exist_ok=True)
    out_root = os.path.realpath(out_dir)
    extracted = []
    with tarfile.open(path, "r:*") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            target = os.path.realpath(os.path.join(out_dir, member.name))
            if not target.startswith(out_root + os.sep):
                raise ValueError(f"Unsafe path in {path}: {member.name}")
            tar.extract(member, out_dir)
            extracted.append(target)
    return extracted


def download_esc50(root: str) -> str:
    """ESC-50 (CC BY-NC 3.0), ~0.6 GB zip; returns the extracted ESC-50-master folder."""
    os.makedirs(root, exist_ok=True)
    folder = os.path.join(root, "ESC-50-master")
    if os.path.isfile(os.path.join(folder, "meta", "esc50.csv")):
        return folder
    zip_path = os.path.join(root, "ESC-50-master.zip")
    if not os.path.isfile(zip_path):
        print(f"Downloading {ESC50_URL}")
        urllib.request.urlretrieve(ESC50_URL, zip_path)
    root_real = os.path.realpath(root)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not os.path.realpath(os.path.join(root, name)).startswith(root_real + os.sep):
                raise ValueError(f"Unsafe path in {zip_path}: {name}")
        z.extractall(root)
    return folder
