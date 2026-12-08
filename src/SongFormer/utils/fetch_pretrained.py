"""Fetch and verify the original inference checkpoints."""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download


CKPT_DIR = Path(__file__).resolve().parents[1] / "ckpts"
# Pin the source snapshots; the manifest also checks the downloaded bytes.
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
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_verified(relative_path, repo_id, filename, revision, expected):
    target = CKPT_DIR / relative_path
    if target.is_file() and md5sum(target) == expected:
        print(f"Verified existing checkpoint: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    # The Hub client checks HTTP responses, honors HF_ENDPOINT/HF_HOME,
    # and handles network timeouts and incomplete cached downloads.
    kwargs = dict(repo_id=repo_id, filename=filename, revision=revision)
    cached = Path(hf_hub_download(**kwargs))
    if md5sum(cached) != expected:
        cached = Path(hf_hub_download(**kwargs, force_download=True))
        if md5sum(cached) != expected:
            raise ValueError(f"MD5 mismatch for {repo_id}/{filename}")

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.name}.",
            suffix=".tmp", delete=False
        ) as f:
            temporary = Path(f.name)
        shutil.copyfile(cached, temporary)
        if md5sum(temporary) != expected:
            raise ValueError(f"MD5 mismatch while copying {target}")
        os.replace(temporary, target)
        print(f"Verified checkpoint: {target}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def download_all():
    with (CKPT_DIR / "md5sum.txt").open(encoding="utf-8") as f:
        checksums = {
            filename: digest
            for digest, filename in (line.split() for line in f if line.strip())
        }
    if set(checksums) != set(FILES):
        raise ValueError("Checkpoint manifest and download list differ")
    for relative_path, (repo_id, filename, revision) in FILES.items():
        download_verified(
            relative_path, repo_id, filename, revision, checksums[relative_path]
        )


if __name__ == "__main__":
    download_all()
