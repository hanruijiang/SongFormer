# SongFormer — Inference

Inference-only adaptation of [ASLP-lab/SongFormer](https://github.com/ASLP-lab/SongFormer)
for music structure analysis. Given audio files, it outputs labeled time segments
as JSON. Training, dataset preparation, evaluation and the Gradio demo are not
included. MusicFM's inference frontend and encoder are vendored in
[`src/SongFormer/models/musicfm`](src/SongFormer/models/musicfm); MuQ is installed
from PyPI. No Git submodules are required.

## Setup

Python 3.10 and a CUDA-capable NVIDIA GPU are required. Install a CUDA-enabled
PyTorch build compatible with your driver if necessary.

```bash
git clone --branch cleanup/inference-only https://github.com/hanruijiang/SongFormer.git
cd SongFormer
conda create -n songformer python=3.10 -y
conda activate songformer
pip install -r requirements.txt
python src/SongFormer/utils/fetch_pretrained.py
```

The downloader verifies the three required local checkpoint files against
`src/SongFormer/ckpts/md5sum.txt`, re-downloads missing or corrupt files, and
only replaces a file after verification. MuQ's pretrained weights are fetched
from Hugging Face on first use. Set `HF_HOME` to customize the Hub cache or
`HF_ENDPOINT` to use a compatible mirror for both downloads and MuQ.

Optional manual verification:

```bash
(cd src/SongFormer/ckpts && md5sum -c md5sum.txt)
```

## Run inference

Create an SCP text file with one absolute audio path per line. From the
repository root:

```bash
printf '%s\n' /absolute/path/song.wav > songs.scp
CUDA_VISIBLE_DEVICES=0 bash src/SongFormer/infer.sh \
  -i "$PWD/songs.scp" -o "$PWD/results" -gn 1 -tn 1
```

`-gn` specifies the number of visible GPUs to use; `-tn` specifies processes
per GPU. Each worker loads its own models. `--debug` processes only the first
pending audio file without spawning workers. The process returns a nonzero exit
status if any input fails or a worker cannot initialize.

The default model is `SongFormer`; the default checkpoint and configuration
are `SongFormer.safetensors` and `SongFormer.yaml`. Use `--checkpoint` and
`--config_path` with absolute paths or paths relative to
`src/SongFormer/ckpts` and `src/SongFormer/configs`, respectively.
The architecture and label IDs must remain compatible with the checkpoint.
Custom `--model` modules must implement the current `Model.predict_logits`
interface. The original `.pt` checkpoint format is also supported, but only
load trusted PyTorch checkpoint files. Use `--no_rule_post_processing` to
disable the optional rule-based postprocessing.

For direct Python invocation, from the repository root:

```bash
PYTHONPATH="$PWD/src/SongFormer${PYTHONPATH:+:$PYTHONPATH}" \
  python src/SongFormer/infer/infer.py -i "$PWD/songs.scp" -o "$PWD/results"
```

## Output

Each audio file produces `results/<audio-stem>.json`, a list of labeled
segments with `label`, `start` and `end` (seconds). The eight possible
labels are `intro`, `verse`, `chorus`, `bridge`, `inst`, `outro`,
`silence` and `pre-chorus`. Valid existing output files are skipped; invalid
files are regenerated. Duplicate input paths are deduplicated, and different
inputs with the same stem are rejected to prevent output collisions.
Audio is processed in non-overlapping 420-second chunks with 30-second
local embeddings and one full-song postprocessing pass. Times are derived
from the aligned model output frames, not exact waveform sample boundaries.

## Attribution and license

Original work: Chunbo Hao, Ruibin Yuan, Jixun Yao, Qixin Deng, Xinyi Bai,
Yanbo Wang, Wei Xue, and Lei Xie,
[SongFormer: Scaling Music Structure Analysis with Heterogeneous Supervision](https://arxiv.org/abs/2510.02797),
2026.

This repository has been modified to retain inference only. Original
SongFormer code is licensed under [CC BY 4.0](LICENSE).

MusicFM is adapted from [minzwon/musicfm](https://github.com/minzwon/musicfm)
at commit `b83ebedb401bcef639b26b05c0c8bee1dc2dfe71`. Its MIT-licensed code
and the Apache-2.0 Conformer configuration retain their respective licenses;
see the [vendored source notes and license](src/SongFormer/models/musicfm/README.md).
MuQ is provided by [tencent-ailab/MuQ](https://github.com/tencent-ailab/MuQ).
Third-party checkpoints remain external and retain their respective licenses.
