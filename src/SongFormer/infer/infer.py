import argparse
import importlib
import json
import math
import multiprocessing as mp
import os
from queue import Empty

import librosa
import torch
from ema_pytorch import EMA
from loguru import logger
from muq import MuQ
from omegaconf import OmegaConf
from tqdm import tqdm

from labels import ALLOWED_LABEL_IDS, DATASET_ID, ID_TO_LABEL
from models.musicfm import MusicFM
from postprocessing.functional import SSL_FRAME_RATE, postprocess_functional_structure
from utils.fetch_pretrained import prepare_muq


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(PROJECT_DIR, "ckpts")
INPUT_SAMPLING_RATE = 24000
LONG_WINDOW_SECONDS = 420
SHORT_WINDOW_SECONDS = 30


def valid_output(path):
    """Only skip complete, structurally valid segment files."""
    try:
        with open(path, encoding="utf-8") as f:
            segments = json.load(f)
        if not isinstance(segments, list) or not segments:
            return False
        previous = 0.0
        for segment in segments:
            if not isinstance(segment, dict):
                return False
            if segment.get("label") not in ID_TO_LABEL.values():
                return False
            start, end = segment.get("start"), segment.get("end")
            if not all(
                type(v) in (int, float) and math.isfinite(v)
                for v in (start, end)
            ):
                return False
            if not math.isclose(start, previous, abs_tol=1e-6) or end <= start:
                return False
            previous = end
        return True
    except (OSError, ValueError, TypeError, OverflowError):
        return False


def get_processing_ids(input_path, output_dir, overwrite=False):
    """Deduplicate paths and reject ambiguous output filenames."""
    paths = {}
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            path = os.path.abspath(os.path.expanduser(line.strip()))
            stem = os.path.splitext(os.path.basename(path))[0]
            if stem in paths and os.path.realpath(paths[stem]) != os.path.realpath(path):
                raise ValueError(f"Different inputs share output stem {stem!r}")
            paths.setdefault(stem, path)
    return [
        path
        for stem, path in paths.items()
        if overwrite or not valid_output(os.path.join(output_dir, f"{stem}.json"))
    ]


def load_checkpoint(checkpoint_path):
    suffix = os.path.splitext(checkpoint_path)[1]
    if suffix == ".pt":
        # Only load trusted PyTorch checkpoints.
        return torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if suffix == ".safetensors":
        from safetensors.torch import load_file

        return {"model_ema": load_file(checkpoint_path, device="cpu")}
    raise ValueError("Unsupported checkpoint format. Use .pt or .safetensors")


def rule_post_processing(msa_list):
    if len(msa_list) <= 2:
        return msa_list

    result = msa_list.copy()

    while len(result) > 2:
        first_duration = result[1][0] - result[0][0]
        if first_duration < 1.0 and len(result) > 2:
            result[0] = (result[0][0], result[1][1])
            result = [result[0]] + result[2:]
        else:
            break

    while len(result) > 2:
        last_label_duration = result[-1][0] - result[-2][0]
        if last_label_duration < 1.0:
            result = result[:-2] + [result[-1]]
        else:
            break

    while len(result) > 2:
        if result[0][1] == result[1][1] and result[1][0] <= 10.0:
            result = [(result[0][0], result[0][1])] + result[2:]
        else:
            break

    while len(result) > 2:
        last_duration = result[-1][0] - result[-2][0]
        if result[-2][1] == result[-3][1] and last_duration <= 10.0:
            result = result[:-2] + [result[-1]]
        else:
            break

    return result


def load_models(rank, args):
    device = f"cuda:{rank}"
    torch.cuda.set_device(rank)
    hp = OmegaConf.load(args.config_path)
    if hp.num_classes != 128 or hp.num_dataset_classes != 64:
        raise ValueError("The pretrained model requires 128 classes and 64 dataset IDs")

    muq = MuQ.from_pretrained(args.muq_path, local_files_only=True).to(device).eval()
    musicfm = MusicFM(
        stat_path=os.path.join(CKPT_DIR, "MusicFM", "msd_stats.json"),
        model_path=os.path.join(CKPT_DIR, "MusicFM", "pretrained_msd.pt"),
    ).to(device).eval()
    module = importlib.import_module("models." + args.model)
    model = module.Model(hp)
    ckpt = load_checkpoint(args.checkpoint)
    if ckpt.get("model_ema") is not None:
        logger.info("Loading EMA model parameters")
        model_ema = EMA(model, include_online_model=False)
        model_ema.load_state_dict(ckpt["model_ema"], strict=True)
        model.load_state_dict(model_ema.ema_model.state_dict(), strict=True)
        del model_ema
    else:
        logger.info("Loading model parameters")
        model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    model = model.to(device).eval()
    dataset_ids = torch.tensor([DATASET_ID], dtype=torch.long, device=device)
    label_id_masks = torch.ones((1, 1, hp.num_classes), dtype=torch.bool, device=device)
    label_id_masks[..., list(ALLOWED_LABEL_IDS)] = False
    return device, hp, muq, musicfm, model, dataset_ids, label_id_masks


@torch.no_grad()
def infer_audio(item, runtime, no_rule_post_processing):
    device, hp, muq, musicfm, model, dataset_ids, label_id_masks = runtime
    wav, _ = librosa.load(item, sr=INPUT_SAMPLING_RATE)
    audio = torch.tensor(wav).to(device)
    if audio.numel() <= 1024:
        raise ValueError("Audio is too short for inference")
    if not torch.isfinite(audio).all():
        raise ValueError("Audio contains non-finite samples")

    long_samples = LONG_WINDOW_SECONDS * INPUT_SAMPLING_RATE
    short_samples = SHORT_WINDOW_SECONDS * INPUT_SAMPLING_RATE
    chunks = []
    for start in range(0, audio.numel(), long_samples):
        segment = audio[start : start + long_samples]
        if segment.numel() <= 1024:
            break

        muq_long = muq(segment.unsqueeze(0), output_hidden_states=True)["hidden_states"][10]
        torch.cuda.empty_cache()
        musicfm_long = musicfm(segment.unsqueeze(0), layer=10)
        torch.cuda.empty_cache()

        muq_short, musicfm_short = [], []
        for offset in range(0, segment.numel(), short_samples):
            part = segment[offset : offset + short_samples]
            if part.numel() <= 1024:
                continue
            muq_short.append(
                muq(part.unsqueeze(0), output_hidden_states=True)["hidden_states"][10]
            )
            torch.cuda.empty_cache()
            musicfm_short.append(musicfm(part.unsqueeze(0), layer=10))
            torch.cuda.empty_cache()
        if not muq_short or not musicfm_short:
            raise ValueError("No short-window embeddings")

        embeddings = [
            torch.cat(musicfm_short, dim=1),
            torch.cat(muq_short, dim=1),
            musicfm_long,
            muq_long,
        ]
        lengths = [x.shape[1] for x in embeddings]
        if max(lengths) - min(lengths) > 4:
            raise ValueError(f"Embedding shapes differ too much: {lengths}")
        length = min(lengths)
        if length < hp.down_sample_conv_kernel_size:
            raise ValueError("Not enough embedding frames for downsampling")
        fused = torch.cat([x[:, :length, :] for x in embeddings], dim=-1)
        if fused.shape[-1] != hp.input_dim_raw:
            raise ValueError(f"Unexpected fused feature dimension: {fused.shape[-1]}")

        logits = model.predict_logits(fused, dataset_ids, label_id_masks)
        boundary = logits["boundary_logits"]
        functions = logits["function_logits"]
        expected = (
            length + 2 * hp.down_sample_conv_padding - hp.down_sample_conv_kernel_size
        ) // hp.down_sample_conv_stride + 1
        if (
            boundary.shape != (1, expected)
            or functions.shape != (1, expected, hp.num_classes)
            or expected <= 0
        ):
            raise ValueError("Unexpected SongFormer output shape")
        if segment.numel() == long_samples:
            nominal_frames = LONG_WINDOW_SECONDS * SSL_FRAME_RATE
            nominal_output = (
                nominal_frames + 2 * hp.down_sample_conv_padding
                - hp.down_sample_conv_kernel_size
            ) // hp.down_sample_conv_stride + 1
            if expected != nominal_output:
                logger.warning(
                    f"Full window at sample {start} has {expected} output frames "
                    f"(nominal {nominal_output}); retaining actual aligned frames"
                )
        if not torch.isfinite(boundary).all() or not torch.isfinite(
            functions[..., list(ALLOWED_LABEL_IDS)]
        ).all():
            raise ValueError("Non-finite model logits")
        chunks.append({
            "boundary_logits": boundary.to(device="cpu", dtype=torch.float64),
            "function_logits": functions.to(device="cpu", dtype=torch.float64),
        })
        del embeddings, fused, logits, boundary, functions
        del muq_long, musicfm_long, muq_short, musicfm_short
    if not chunks:
        raise ValueError("Audio is too short for inference")

    logits = {
        key: torch.cat([chunk[key] for chunk in chunks], dim=1)
        for key in ("boundary_logits", "function_logits")
    }
    msa = postprocess_functional_structure(logits, hp)
    if msa[-1][1] != "end":
        raise ValueError("Postprocessing returned no end marker")
    if not no_rule_post_processing:
        msa = rule_post_processing(msa)
    return [
        {"label": label, "start": start, "end": msa[i + 1][0]}
        for i, (start, label) in enumerate(msa[:-1])
    ]


def write_output(item, output_dir, segments):
    stem = os.path.splitext(os.path.basename(item))[0]
    target = os.path.join(output_dir, f"{stem}.json")
    temporary = f"{target}.{os.getpid()}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump(segments, f, indent=4, ensure_ascii=False, allow_nan=False)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def inference(rank, worker_id, queue_input, queue_output, args):
    try:
        runtime = load_models(rank, args)
    except Exception:
        logger.exception(f"Worker {worker_id} initialization failed")
        queue_output.put(("worker_error", worker_id, None))
        return
    queue_output.put(("worker_ready", worker_id, None))
    while True:
        item = queue_input.get()
        if item is None:
            queue_output.put(("worker_done", worker_id, None))
            return
        try:
            segments = infer_audio(item, runtime, args.no_rule_post_processing)
            write_output(item, args.output_path, segments)
        except Exception:
            logger.exception(f"Worker {worker_id} failed on {item}")
            queue_output.put(("error", worker_id, item))
            torch.cuda.empty_cache()
        else:
            queue_output.put(("success", worker_id, item))


def receive(queue_output, processes, done):
    while True:
        try:
            return queue_output.get(timeout=1)
        except Empty:
            for worker_id, process in enumerate(processes):
                if process.exitcode not in (None, 0):
                    raise RuntimeError(
                        f"Worker {worker_id} exited unexpectedly ({process.exitcode})"
                    )
                if process.exitcode == 0 and worker_id not in done:
                    raise RuntimeError(
                        f"Worker {worker_id} exited without reporting completion"
                    )
            if all(p.exitcode is not None for p in processes):
                raise RuntimeError("All workers exited before reporting all results")
            # The timeout polls worker status; it is not an inference deadline.


def deal_with_output(queue_output, processes, length):
    completed = failed = 0
    done = set()
    with tqdm(total=length, desc="getting inference output") as progress:
        while completed < length or len(done) < len(processes):
            status, worker_id, item = receive(queue_output, processes, done)
            if status == "worker_done":
                done.add(worker_id)
            elif status in ("success", "error"):
                completed += 1
                failed += status == "error"
                progress.update(1)
            else:
                raise RuntimeError(f"Unexpected worker message: {status}")
            if len(done) == len(processes) and completed != length:
                raise RuntimeError("Workers exited with unfinished tasks")
    logger.info(f"Total: {length}; succeeded: {completed - failed}; failed: {failed}")
    return int(failed > 0)


def main(args):
    args.input_path = os.path.abspath(os.path.expanduser(args.input_path))
    args.output_path = os.path.abspath(os.path.expanduser(args.output_path))
    os.makedirs(args.output_path, exist_ok=True)
    processing_ids = get_processing_ids(
        args.input_path, args.output_path, overwrite=args.overwrite
    )
    if not processing_ids:
        logger.info("No pending audio files")
        return 0

    if args.gpu_num <= 0 or args.num_thread_per_gpu <= 0:
        raise ValueError("GPU and process counts must be positive")
    if args.gpu_num > torch.cuda.device_count():
        raise ValueError("Requested GPU count exceeds visible CUDA devices")
    args.checkpoint = os.path.abspath(os.path.join(CKPT_DIR, args.checkpoint))
    args.config_path = os.path.abspath(os.path.join(PROJECT_DIR, "configs", args.config_path))
    for path in (
        args.checkpoint, args.config_path,
        os.path.join(CKPT_DIR, "MusicFM", "msd_stats.json"),
        os.path.join(CKPT_DIR, "MusicFM", "pretrained_msd.pt"),
    ):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
    try:
        args.muq_path = prepare_muq(local_files_only=True)
    except OSError as exc:
        raise RuntimeError("Run src/SongFormer/utils/fetch_pretrained.py to prepare MuQ") from exc

    if args.debug:
        runtime = load_models(0, args)
        item = processing_ids[0]
        segments = infer_audio(item, runtime, args.no_rule_post_processing)
        write_output(item, args.output_path, segments)
        return 0

    context = mp.get_context("spawn")
    queue_input = context.Queue()
    queue_output = context.Queue()
    processes = []
    finished = False
    # No more workers than pending inputs.
    count = min(len(processing_ids), args.gpu_num * args.num_thread_per_gpu)
    try:
        for worker_id in range(count):
            process = context.Process(
                target=inference,
                args=(worker_id % args.gpu_num, worker_id, queue_input, queue_output, args),
            )
            process.start()
            processes.append(process)
        ready = set()
        while len(ready) < count:
            status, worker_id, _ = receive(queue_output, processes, set())
            if status != "worker_ready":
                raise RuntimeError(f"Worker {worker_id} initialization failed ({status})")
            ready.add(worker_id)
        for item in processing_ids:
            queue_input.put(item)
        for _ in processes:
            queue_input.put(None)

        result = deal_with_output(queue_output, processes, len(processing_ids))
        for process in processes:
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(f"Worker exited with code {process.exitcode}")
        finished = True
        return result
    finally:
        if not finished:
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join()
            queue_input.cancel_join_thread()
            queue_output.cancel_join_thread()
        queue_input.close()
        queue_output.close()
        if finished:
            queue_input.join_thread()
            queue_output.join_thread()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SongFormer audio structure inference")
    parser.add_argument("--input_path", "-i", required=True, help="Input SCP file")
    parser.add_argument("--output_path", "-o", required=True, help="Output directory")
    parser.add_argument("--gpu_num", "-gn", type=int, default=1)
    parser.add_argument("--num_thread_per_gpu", "-tn", type=int, default=1)
    parser.add_argument("--model", default="SongFormer")
    parser.add_argument("--checkpoint", default="SongFormer.safetensors")
    parser.add_argument("--config_path", default="SongFormer.yaml")
    parser.add_argument("--no_rule_post_processing", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing outputs")
    parser.add_argument("--debug", action="store_true")
    try:
        raise SystemExit(main(parser.parse_args()))
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception:
        logger.exception("Inference failed")
        raise SystemExit(1)
