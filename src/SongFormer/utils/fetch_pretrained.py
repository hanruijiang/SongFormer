"""Download the pretrained models for inference."""

import hashlib
import os
import shutil

from huggingface_hub import hf_hub_download, snapshot_download


CKPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ckpts")
MUQ_REPO_ID = "OpenMuQ/MuQ-large-msd-iter"
MUQ_REVISION = "0562a57814f6f8bbd9fdea0a25921a2fce1a841a"
MUQ_FILES = ("config.json", "model.safetensors")

FILES = {
    "MusicFM/msd_stats.json": (
        "minzwon/MusicFM", "msd_stats.json",
        "4513b38bc25ad1d227b1980819b9691ba97f4d87",
    ),
    "MusicFM/pretrained_msd.pt": (
        "minzwon/MusicFM", "pretrained_msd.pt",
        "4513b38bc25ad1d227b1980819b9691ba97f4d87",
    ),
    "SongFormer.safetensors": (
        "ASLP-lab/SongFormer", "SongFormer.safetensors",
        "a75880ed1b7375ac71860ec6c4fc9c899cf99515",
    ),
}


def md5sum(path):
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_muq(local_files_only=False):
    snapshot = snapshot_download(
        repo_id=MUQ_REPO_ID,
        revision=MUQ_REVISION,
        allow_patterns=list(MUQ_FILES),
        local_files_only=local_files_only,
    )
    for filename in MUQ_FILES:
        if not os.path.isfile(os.path.join(snapshot, filename)):
            raise FileNotFoundError(os.path.join(snapshot, filename))
    return snapshot


def download_verified(relative_path, repo_id, filename, revision, expected):
    target = os.path.join(CKPT_DIR, relative_path)
    if os.path.isfile(target) and md5sum(target) == expected:
        print(f"Checkpoint ready: {target}")
        return
    os.makedirs(os.path.dirname(target), exist_ok=True)
    kwargs = dict(repo_id=repo_id, filename=filename, revision=revision)
    cached = hf_hub_download(**kwargs)
    if md5sum(cached) != expected:
        cached = hf_hub_download(**kwargs, force_download=True)
        if md5sum(cached) != expected:
            raise ValueError(f"MD5 mismatch for {repo_id}/{filename}")

    temporary = f"{target}.{os.getpid()}.tmp"
    try:
        shutil.copyfile(cached, temporary)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    print(f"Checkpoint ready: {target}")


def download_all():
    with open(os.path.join(CKPT_DIR, "md5sum.txt"), encoding="utf-8") as f:
        checksums = {
            filename: digest
            for digest, filename in (line.split() for line in f if line.strip())
        }
    for relative_path, (repo_id, filename, revision) in FILES.items():
        download_verified(
            relative_path, repo_id, filename, revision, checksums[relative_path]
        )
    print(f"MuQ checkpoint ready: {prepare_muq()}")


if __name__ == "__main__":
    download_all()
