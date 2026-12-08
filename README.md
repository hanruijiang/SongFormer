# SongFormer

SongFormer analyzes music structure and outputs labeled time segments as JSON.

## Setup

Python 3.10 and a CUDA-capable NVIDIA GPU are required. Install a CUDA-enabled
PyTorch build compatible with your driver.

```bash
git clone --branch cleanup/inference-only https://github.com/hanruijiang/SongFormer.git
cd SongFormer
conda create -n songformer python=3.10 -y
conda activate songformer
pip install -r requirements.txt
python src/SongFormer/utils/fetch_pretrained.py
```

Inference uses the official pretrained SongFormer, MusicFM (MSD), and MuQ
(MuQ-large-msd-iter) checkpoints. The downloader prepares all three models at
fixed revisions. Inference loads them locally. Set `HF_HOME` to customize
the cache or `HF_ENDPOINT` to use a mirror.

WAV, FLAC, OGG and MP3 are supported through librosa and SoundFile. For formats
such as M4A and AAC, install FFmpeg:

```bash
conda install -c conda-forge ffmpeg
```

## Inference

Create an SCP text file with one audio path per line:

```bash
printf '%s\n' /absolute/path/song.wav > songs.scp
CUDA_VISIBLE_DEVICES=0 bash src/SongFormer/infer.sh \
  -i songs.scp -o results -gn 1 -tn 1
```

| Option | Description |
| --- | --- |
| `-i`, `--input_path` | Input SCP file |
| `-o`, `--output_path` | Output directory |
| `-gn`, `--gpu_num` | Number of visible GPUs (default: 1) |
| `-tn`, `--num_thread_per_gpu` | Processes per GPU (default: 1) |
| `--precision` | CUDA autocast: auto (default), bf16, fp16 or fp32 |
| `--attention` | PyTorch SDPA backend: auto (default) or math |
| `--ssl_batch_size` | Batch size for full 30-second SSL windows (default: 1) |
| `--muq_fp32` | Run MuQ in FP32 |
| `--no_rule_post_processing` | Disable rule-based postprocessing |
| `--overwrite` | Regenerate existing outputs |
| `--debug` | Process only the first pending audio file |

Automatic precision uses BF16 on supported Ampere or newer GPUs, FP16 on
other GPUs with compute capability 7 or higher, and FP32 otherwise.
Attention uses native PyTorch SDPA. Audio preprocessing runs in FP32.

MusicFM and MuQ load their official checkpoints and retain the first 10
Conformer layers for feature extraction. Short and long windows share
embeddings when identical. Increase `--ssl_batch_size` to batch full
30-second windows when GPU memory permits. Each worker loads its own models.
For full-precision inference, use `--precision fp32 --attention math`.

## Output

Each audio file produces `results/<audio-stem>.json`, a list of segments
with `label`, `start` and `end` (seconds). Labels are `intro`, `verse`,
`chorus`, `bridge`, `inst`, `outro`, `silence` and `pre-chorus`.

Audio is processed in 420-second chunks with 30-second local embeddings
and full-song postprocessing. Times are derived from output frames.
Final windows too short for downsampling are skipped.

Structurally valid existing JSON files are skipped. Use `--overwrite`
after changing the audio or inference settings. Input filenames must have
distinct stems.

## Attribution and license

[SongFormer](https://github.com/ASLP-lab/SongFormer):
Chunbo Hao, Ruibin Yuan, Jixun Yao, Qixin Deng, Xinyi Bai, Yanbo Wang,
Wei Xue, and Lei Xie,
[SongFormer: Scaling Music Structure Analysis with Heterogeneous Supervision](https://arxiv.org/abs/2510.02797).
Licensed under [CC BY 4.0](LICENSE).

MusicFM: [source and licenses](src/SongFormer/models/musicfm/README.md).
MuQ: [tencent-ailab/MuQ](https://github.com/tencent-ailab/MuQ).
See [third-party licenses](THIRD_PARTY_LICENSES.md) for all-in-one and Transformers.
Pretrained checkpoints retain their respective licenses.
