# SongFormer — Inference

Inference-only adaptation of [ASLP-lab/SongFormer](https://github.com/ASLP-lab/SongFormer), for music structure analysis from audio. Outputs labeled time segments as JSON. Training, dataset preparation, evaluation and the Gradio demo are not included.

## Setup

Python 3.10 and a CUDA-capable NVIDIA GPU are required for the existing CLI. Install a CUDA-enabled PyTorch build compatible with your driver if necessary.

```bash
git clone --recurse-submodules https://github.com/hanruijiang/SongFormer.git
cd SongFormer
conda create -n songformer python=3.10 -y
conda activate songformer
pip install -r requirements.txt
cd src/SongFormer
python utils/fetch_pretrained.py
```

MusicFM is provided by the pinned Git submodule; MuQ is installed from PyPI and its weights are fetched from Hugging Face on first use. If needed, set `HF_HOME` or `HF_ENDPOINT` for the Hugging Face cache or mirror. The checkpoint checksums are in `ckpts/md5sum.txt` (paths are relative to `ckpts/`).

## Run inference

Create an SCP text file with one absolute audio path per line. From the repository root:

```bash
printf '%s\n' /absolute/path/song.wav > songs.scp
CUDA_VISIBLE_DEVICES=0 bash src/SongFormer/infer.sh \
  -i "$PWD/songs.scp" -o "$PWD/results" -gn 1 -tn 1
```

The default checkpoint is `ckpts/SongFormer.safetensors` and configuration is `configs/SongFormer.yaml`, relative to `src/SongFormer`. `--model`, `--checkpoint`, `--config_path`, `--debug` and `--no_rule_post_processing` remain available. `-gn` specifies visible GPUs and `-tn` specifies processes per GPU.

For direct Python invocation, run from `src/SongFormer`:

```bash
PYTHONPATH="$PWD:$PWD/../third_party${PYTHONPATH:+:$PYTHONPATH}" \
  python infer/infer.py -i /absolute/path/songs.scp -o /absolute/path/results
```

Each audio file produces `results/<audio-stem>.json` with entries containing `label`, `start` and `end` (seconds). Existing output filenames are skipped. Use unique audio stems to avoid collisions. The original CLI uses the eight-class label mask.

## Attribution and license

Original work: Chunbo Hao, Ruibin Yuan, Jixun Yao, Qixin Deng, Xinyi Bai, Yanbo Wang, Wei Xue, and Lei Xie, [SongFormer: Scaling Music Structure Analysis with Heterogeneous Supervision](https://arxiv.org/abs/2510.02797), 2026.

This repository has been modified to retain inference only. Original code is licensed under [CC BY 4.0](LICENSE). Third-party code and checkpoints retain their respective licenses.
