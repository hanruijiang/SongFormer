# SongFormer

SongFormer analyzes music structure and outputs labeled time segments as JSON.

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

The downloader prepares SongFormer, MusicFM and MuQ. SongFormer and MusicFM
checkpoints are verified against `src/SongFormer/ckpts/md5sum.txt`. MuQ is
downloaded at a pinned revision into the Hugging Face cache. Inference loads
all models locally after setup. Set `HF_HOME` to customize the cache or
`HF_ENDPOINT` to use a mirror. Use the same cache for setup and inference.

WAV, FLAC, OGG and MP3 are generally supported by SoundFile. For other
formats such as M4A and AAC, install FFmpeg and make it available on PATH:

```bash
conda install -c conda-forge ffmpeg
```

## Inference

Create an SCP text file with one audio path per line. From the repository root:

```bash
printf '%s\n' /absolute/path/song.wav > songs.scp
CUDA_VISIBLE_DEVICES=0 bash src/SongFormer/infer.sh \
  -i "$PWD/songs.scp" -o "$PWD/results" -gn 1 -tn 1
```

| Option | Description |
| --- | --- |
| `-i`, `--input_path` | Input SCP file |
| `-o`, `--output_path` | Output directory |
| `-gn`, `--gpu_num` | Number of visible GPUs (default: 1) |
| `-tn`, `--num_thread_per_gpu` | Processes per GPU (default: 1) |
| `--model` | Model module (default: SongFormer) |
| `--checkpoint` | Checkpoint (default: SongFormer.safetensors) |
| `--config_path` | Configuration (default: SongFormer.yaml) |
| `--no_rule_post_processing` | Disable rule-based postprocessing |
| `--overwrite` | Regenerate existing outputs |
| `--debug` | Process only the first pending audio file |

Checkpoint and configuration paths may be absolute or relative to
`src/SongFormer/ckpts` and `src/SongFormer/configs`, respectively.
Checkpoints may use the `.safetensors` or trusted `.pt` format.
Custom model modules must implement `Model.predict_logits`.

Each worker loads its own models. Inference exits with a nonzero status if
an input or worker fails.

For direct Python invocation:

```bash
PYTHONPATH="$PWD/src/SongFormer${PYTHONPATH:+:$PYTHONPATH}" \
  python src/SongFormer/infer/infer.py -i "$PWD/songs.scp" -o "$PWD/results"
```

## Output

Each audio file produces `results/<audio-stem>.json`, a list of segments
with `label`, `start` and `end` (seconds). Labels are `intro`, `verse`,
`chorus`, `bridge`, `inst`, `outro`, `silence` and `pre-chorus`.

Audio is processed in 420-second chunks with 30-second local embeddings
and full-song postprocessing. Times are derived from model output frames.
Valid existing outputs are skipped by default. Use `--overwrite` after
changing inputs, model settings or postprocessing options. Input filenames
must have distinct stems.

## Attribution and license

Inference adaptation of [ASLP-lab/SongFormer](https://github.com/ASLP-lab/SongFormer):
Chunbo Hao, Ruibin Yuan, Jixun Yao, Qixin Deng, Xinyi Bai, Yanbo Wang,
Wei Xue, and Lei Xie,
[SongFormer: Scaling Music Structure Analysis with Heterogeneous Supervision](https://arxiv.org/abs/2510.02797).
Licensed under [CC BY 4.0](LICENSE).

MusicFM: [source and licenses](src/SongFormer/models/musicfm/README.md).
MuQ: [tencent-ailab/MuQ](https://github.com/tencent-ailab/MuQ).
Pretrained checkpoints retain their respective licenses.
