"""Generate one-shot samples for Emilia clips with checkpoints of a train_from_scratch.py run.

For every chosen speaker of the train and val protos (see tools/emilia/convert.py), one clip is the prompt
and another clip of the same speaker is the target: the model gets the prompt's transcript and codes and the
target's transcript, and speaks the target. Generation is the one of Fish-Speech 1.5, generate_long() of
fish_speech/models/text2semantic/inference.py with the sampling defaults of its CLI, but the target text is
not split into chunks (--iterative-prompt to split it). The codes are decoded with the firefly codec. All
checkpoints get the same clips and the same seeds.

Run it from the fish-speech folder, on a GPU:

    python tools/llama/generate_emilia.py --run results/emilia_en_9ep
    python tools/llama/generate_emilia.py --run results/emilia_en_9ep --num-speakers 20 \
        --checkpoints results/emilia_en_9ep/checkpoints/best/step_000009250.ckpt

On SLURM, generate_emilia.sh checks the setup on the login node and submits the job:

    bash tools/llama/generate_emilia.sh --run results/emilia_en_9ep
    DATASET=emilia_de bash tools/llama/generate_emilia.sh --run results/emilia_de_9ep

Without --checkpoints every .ckpt under <run>/checkpoints is used. The model config and tokenizer are read
from <run>/model, which train_from_scratch.py writes. The clips are taken from --data (default
data/emilia_en). Output, unless --output is given, in <run>/samples for data/emilia_en and in
<run>/samples_<name> for another --data, such as <run>/samples_emilia_de:

    references/<split>_<k>_prompt.wav   the prompt clip, decoded from its codes
    references/<split>_<k>_target.wav   the target clip, decoded from its codes (the codec's upper bound)
    <checkpoint>/<split>_<k>.wav        generated, <checkpoint> is e.g. step_000009250_best
    samples.jsonl                       the clips: speaker, transcripts, durations
    results.csv                         one row per checkpoint and clip: generated duration, time
    index.html                          all of it in one table, to listen in a browser
"""

import csv
import html
import json
import random
import re
import time
from pathlib import Path

import click
import numpy as np
import pyrootutils
import soundfile as sf
import torch
from loguru import logger

pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from fish_speech.datasets.protos.text_data_pb2 import TextData
from fish_speech.datasets.protos.text_data_stream import split_pb_stream
from fish_speech.models.text2semantic.inference import (
    decode_one_token_ar,
    generate_long,
)
from fish_speech.models.text2semantic.llama import BaseTransformer
from fish_speech.models.vqgan.inference import load_model as load_codec
from fish_speech.text.clean import clean_text

FRAME_RATE = 44100 / 2048  # codec frames per second
DEFAULT_DATA = Path("data/emilia_en")


# ----------------------------------------------------------------------------
# Clips
# ----------------------------------------------------------------------------


def seconds(sentence) -> float:
    return len(sentence.semantics[0].values) / FRAME_RATE


def choose_pair(group: TextData, rng: random.Random, prompt_range, target_range):
    """Indices of a prompt and a target clip of one speaker, or None."""

    def fits(i, low, high):
        sentence = group.sentences[i]
        return low <= seconds(sentence) <= high and clean_text(sentence.texts[0]).strip()

    indices = range(len(group.sentences))
    prompts = [i for i in indices if fits(i, *prompt_range)]
    targets = [i for i in indices if fits(i, *target_range)]
    rng.shuffle(prompts)

    for prompt in prompts:
        others = [i for i in targets if i != prompt]
        if others:
            return prompt, rng.choice(others)

    return None


def choose_clips(data: Path, split: str, num_speakers: int, rng, prompt_range, target_range):
    """One prompt and target pair for each of num_speakers speakers, each from a different file if possible."""

    files = sorted((data / split).glob("*.protos"))
    if not files:
        raise click.ClickException(f"No .protos files in {data / split}")
    rng.shuffle(files)

    clips, used = [], set()

    # First one speaker per file, then more per file if there are too few files
    for _ in range(2):
        for path in files:
            if len(clips) == num_speakers:
                return clips

            with open(path, "rb") as f:
                groups = list(split_pb_stream(f))
            order = list(range(len(groups)))
            rng.shuffle(order)

            for g in order:
                if (path.name, g) in used:
                    continue
                group = TextData()
                group.ParseFromString(groups[g][4:])  # without the length header
                pair = choose_pair(group, rng, prompt_range, target_range)
                used.add((path.name, g))
                if pair is None:
                    continue

                prompt, target = (group.sentences[i] for i in pair)
                clips.append(
                    dict(
                        id=f"{split}_{len(clips):02d}",
                        split=split,
                        file=path.name,
                        speaker=group.name,
                        prompt_index=pair[0],
                        target_index=pair[1],
                        prompt_text=prompt.texts[0],
                        target_text=target.texts[0],
                        prompt_seconds=round(seconds(prompt), 2),
                        target_seconds=round(seconds(target), 2),
                        prompt_codes=[list(x.values) for x in prompt.semantics],
                        target_codes=[list(x.values) for x in target.semantics],
                    )
                )
                break

    if len(clips) < num_speakers:
        logger.warning(f"{split}: only {len(clips)} of {num_speakers} speakers with a usable pair")
    return clips


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------


def find_checkpoints(run: Path) -> list[Path]:
    found = sorted((run / "checkpoints").rglob("*.ckpt"))
    if not found:
        raise click.ClickException(f"No .ckpt files in {run / 'checkpoints'}")
    return sorted(found, key=lambda p: (step_of(p), str(p)))


def step_of(path: Path) -> int:
    match = re.search(r"step_(\d+)", path.name)
    return int(match.group(1)) if match else -1


def checkpoint_tag(path: Path) -> str:
    """step_000009250_best for checkpoints/best/step_000009250.ckpt, the file stem for the latest ones."""

    tag = path.name if path.is_dir() else path.stem
    if path.parent.name in ("best", "spaced"):
        tag += f"_{path.parent.name}"
    return re.sub(r"[^\w.-]+", "_", tag)


def load_weights(model: torch.nn.Module, path: Path) -> None:
    """Load a Lightning checkpoint (full training state or weights only) or a model.pth into model."""

    if path.is_dir():
        path = path / "model.pth"

    weights = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    weights = weights.get("state_dict", weights)
    if all(k.startswith("model.") for k in weights):
        weights = {k[len("model.") :]: v for k, v in weights.items()}  # TextToSemantic prefix

    result = model.load_state_dict(weights, strict=False)
    parameters = {name for name, _ in model.named_parameters()}
    missing = [k for k in result.missing_keys if k in parameters]
    if missing:
        raise RuntimeError(f"{path}: no weights for {missing[:5]} and {max(0, len(missing) - 5)} more")
    if result.unexpected_keys:
        logger.warning(f"{path}: unused weights {result.unexpected_keys[:5]}")


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------


@torch.inference_mode()
def decode(codec, codes: torch.Tensor) -> np.ndarray:
    codes = codes.to(codec.device).long()

    # The codec has 1000 codes per codebook (FSQ levels 8, 5, 5, 5), the model 1024. An undertrained model can
    # sample the other 24, which the codec cannot decode
    size = min(rvq.codebook_size for rvq in codec.quantizer.residual_fsq.rvqs)
    invalid = int((codes >= size).sum())
    if invalid:
        logger.warning(f"{invalid} of {codes.numel()} codes >= {size}, set to {size - 1}")
        codes = codes.clamp(max=size - 1)

    lengths = torch.tensor([codes.shape[1]], device=codec.device)
    audio, _ = codec.decode(indices=codes[None], feature_lengths=lengths)
    return audio[0, 0].float().cpu().numpy()


def write_index(output: Path, clips: list[dict], tags: list[str], results: dict) -> None:
    def player(path: str) -> str:
        return f'<audio controls preload="none" src="{html.escape(path)}"></audio>' if (output / path).is_file() else ""

    head = "".join(f"<th>{html.escape(t)}</th>" for t in ["clip", "target text", "prompt", "ground truth", *tags])
    rows = []
    for clip in clips:
        id = clip["id"]
        cells = [
            f"<td><b>{id}</b><br><small>{html.escape(clip['speaker'])}</small></td>",
            f"<td class=text>{html.escape(clip['target_text'])}<br><small>prompt: "
            f"{html.escape(clip['prompt_text'])}</small></td>",
            f"<td>{player(f'references/{id}_prompt.wav')}<br><small>{clip['prompt_seconds']} s</small></td>",
            f"<td>{player(f'references/{id}_target.wav')}<br><small>{clip['target_seconds']} s</small></td>",
        ]
        for tag in tags:
            r = results.get((tag, id))
            note = ""
            if r:
                note = f"{r['generated_seconds']} s" + (" (max tokens)" if r["hit_max_new_tokens"] else "")
            cells.append(f"<td>{player(f'{tag}/{id}.wav')}<br><small>{note}</small></td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")

    (output / "index.html").write_text(
        "<!DOCTYPE html><html><head><meta charset=utf-8><title>One-shot samples</title><style>"
        "body{font-family:sans-serif;font-size:14px}table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;padding:4px;vertical-align:top}td.text{max-width:28em}"
        "audio{width:200px}</style></head><body><table>"
        f"<tr>{head}</tr>{''.join(rows)}</table></body></html>",
        encoding="utf-8",
    )


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


@click.command()
@click.option("--run", type=click.Path(path_type=Path, exists=True, file_okay=False), required=True,
              help="Folder of the training run, results/<project>")
@click.option("--checkpoints", "-c", type=click.Path(path_type=Path, exists=True), multiple=True,
              help="Checkpoints to use, default all .ckpt under <run>/checkpoints")
@click.option("--model-dir", type=click.Path(path_type=Path, exists=True, file_okay=False), default=None,
              help="config.json and tokenizer.tiktoken, default <run>/model")
@click.option("--data", type=click.Path(path_type=Path, exists=True, file_okay=False), default=DEFAULT_DATA,
              help="Folder with the split subfolders of .protos files")
@click.option("--splits", default="train,val", help="Comma separated subfolders of --data")
@click.option("--num-speakers", type=int, default=10, help="Per split, one clip pair each")
@click.option("--prompt-seconds", type=(float, float), default=(4.0, 10.0), help="Duration range of a prompt")
@click.option("--target-seconds", type=(float, float), default=(3.0, 15.0), help="Duration range of a target")
@click.option("--output", type=click.Path(path_type=Path), default=None,
              help="Default <run>/samples, or <run>/samples_<name of --data> for another --data")
@click.option("--codec-checkpoint", type=click.Path(path_type=Path, exists=True),
              default="checkpoints/fish-speech-1.5/firefly-gan-vq-fsq-8x1024-21hz-generator.pth")
# Sampling, as in the CLI of inference.py
@click.option("--max-new-tokens", type=int, default=1024,
              help="Per text chunk, 0 for up to max_seq_len. 1024 frames are 47 s")
@click.option("--top-p", type=float, default=0.7)
@click.option("--repetition-penalty", type=float, default=1.2)
@click.option("--temperature", type=float, default=0.7)
@click.option("--iterative-prompt/--no-iterative-prompt", default=False,
              help="Split the target text into chunks of --chunk-length, as the 1.5 CLI does. Off by default: "
              "every target is one Emilia clip, as in training")
@click.option("--chunk-length", type=int, default=100)
@click.option("--seed", type=int, default=42, help="For the choice of the clips and for sampling")
@click.option("--device", default="cuda")
@click.option("--half/--no-half", default=False, help="float16 instead of bfloat16")
@click.option("--compile/--no-compile", default=False)
@click.option("--check", is_flag=True, help="Check the paths and choose the clips, without loading a model")
def main(run, checkpoints, model_dir, data, splits, num_speakers, prompt_seconds, target_seconds, output,
         codec_checkpoint, max_new_tokens, top_p, repetition_penalty, temperature, iterative_prompt,
         chunk_length, seed, device, half, compile, check):
    model_dir = model_dir or run / "model"
    if output is None:  # samples of another dataset do not overwrite those of the default one
        same = data.resolve() == DEFAULT_DATA.resolve()
        output = run / ("samples" if same else f"samples_{data.resolve().name}")
    checkpoints = list(checkpoints) or find_checkpoints(run)
    tags = [checkpoint_tag(p) for p in checkpoints]
    if len(set(tags)) != len(tags):
        raise click.ClickException(f"Two checkpoints with the same name: {tags}")
    for name in ("config.json", "tokenizer.tiktoken"):
        if not (model_dir / name).is_file():
            raise click.ClickException(f"No {name} in {model_dir}, pass --model-dir")

    # Clips
    rng = random.Random(seed)
    clips = []
    for split in splits.split(","):
        clips += choose_clips(data, split, num_speakers, rng, prompt_seconds, target_seconds)
    if not clips:
        raise click.ClickException(f"No usable clip pairs in {data} for --splits {splits}")
    logger.info(f"{len(clips)} clips, {len(checkpoints)} checkpoints: {', '.join(tags)}")
    if check:
        logger.info(f"Check passed, output would go to {output}")
        return

    output.mkdir(parents=True, exist_ok=True)
    (output / "references").mkdir(exist_ok=True)
    with open(output / "samples.jsonl", "w", encoding="utf-8") as f:
        for clip in clips:
            f.write(json.dumps({k: v for k, v in clip.items() if not k.endswith("_codes")}, ensure_ascii=False) + "\n")

    codec = load_codec("firefly_gan_vq", str(codec_checkpoint), device=device)
    sample_rate = codec.spec_transform.sample_rate
    for clip in clips:
        for part in ("prompt", "target"):
            audio = decode(codec, torch.tensor(clip[f"{part}_codes"]))
            sf.write(output / "references" / f"{clip['id']}_{part}.wav", audio, sample_rate)

    # The model is built once, every checkpoint is loaded into it. Same as load_model() of inference.py,
    # which only reads <dir>/model.pth
    precision = torch.half if half else torch.bfloat16
    model = BaseTransformer.from_pretrained(str(model_dir), load_weights=False)
    model = model.to(device=device, dtype=precision).eval()
    with torch.device(device):
        model.setup_caches(max_batch_size=1, max_seq_len=model.config.max_seq_len, dtype=precision)

    decode_one_token = decode_one_token_ar
    if compile:
        decode_one_token = torch.compile(
            decode_one_token_ar, fullgraph=True, backend="inductor", mode="reduce-overhead"
        )

    results = {}
    for path, tag in zip(checkpoints, tags):
        logger.info(f"Loading {path}")
        load_weights(model, path)
        (output / tag).mkdir(exist_ok=True)

        for k, clip in enumerate(clips):
            torch.manual_seed(seed + k)  # the same for every checkpoint
            t0 = time.perf_counter()
            chunks = []
            for response in generate_long(
                model=model,
                device=device,
                decode_one_token=decode_one_token,
                text=clip["target_text"],
                num_samples=1,
                max_new_tokens=max_new_tokens,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                compile=compile,
                iterative_prompt=iterative_prompt,
                chunk_length=chunk_length,
                prompt_text=clip["prompt_text"],
                prompt_tokens=torch.tensor(clip["prompt_codes"], dtype=torch.int),
            ):
                if response.action == "sample":
                    chunks.append(response.codes)

            codes = torch.cat(chunks, dim=1)
            audio = decode(codec, codes)
            sf.write(output / tag / f"{clip['id']}.wav", audio, sample_rate)

            # generate() stops at max_new_tokens when the model never ends the utterance
            hit_max = max_new_tokens > 0 and any(c.shape[1] >= max_new_tokens - 1 for c in chunks)
            results[(tag, clip["id"])] = dict(
                checkpoint=tag,
                step=step_of(path),
                clip=clip["id"],
                split=clip["split"],
                target_seconds=clip["target_seconds"],
                generated_seconds=round(codes.shape[1] / FRAME_RATE, 2),
                chunks=len(chunks),
                hit_max_new_tokens=hit_max,
                time_seconds=round(time.perf_counter() - t0, 1),
            )
            logger.info(f"{tag} {clip['id']}: {results[(tag, clip['id'])]}")

        # Written after every checkpoint, so that an interrupted run leaves something to listen to
        with open(output / "results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(next(iter(results.values()))))
            writer.writeheader()
            writer.writerows(results.values())
        write_index(output, clips, tags, results)

    logger.info(f"Done, open {output / 'index.html'}")


if __name__ == "__main__":
    main()
