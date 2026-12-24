"""Audio completion in skip-text mode: training checkpoints against Fish-Speech 1.5.

For every chosen speaker of a folder of .protos files, one clip is the prompt and another clip of the same
speaker is the target, as in generate_emilia.py. The model gets the prompt's transcript and codes, then a
target turn whose transcript is replaced by <|skip_text|> and whose audio is only the first half of the
target's frames, and continues the audio until it ends the turn:

    <|im_start|>system\\nSpeak out the provided text.<|im_end|>
    <|im_start|>user\\n{prompt transcript}<|im_end|><|im_start|>assistant\\n<|voice|>{prompt frames}<|im_end|>
    <|im_start|>user\\n<|skip_text|><|im_end|><|im_start|>assistant\\n<|voice|>{first half of the target frames}
                                                                                 ... generated until <|im_end|>

This is the training encoding (PretrainDataset.encode of fish_speech/datasets/pretrain.py) with
skip_text_prob applied to the target. <|skip_text|> is not a special token of the 1.5 tokenizer, so it is
8 plain text tokens, as in training. The continuation can only come from the audio: the voice, the
prosody, and the words the first half has begun. --target-text text gives the target's transcript instead
(a control: then the words are known), --target-text empty an empty transcript.

The same clips, seeds and sampling are used for every model. Sampling is that of Fish-Speech 1.5,
generate() of fish_speech/models/text2semantic/inference.py with the defaults of its CLI (temperature 0.7,
top-p 0.7, repetition penalty 1.2). The given half and the continuation are decoded together with the
firefly codec, so a sample plays the given half, then the model's continuation.

    python tools/llama/checkpoint_completion.py data/emilia_en/val --runs results/emilia_en_9ep
    python tools/llama/checkpoint_completion.py data/emilia_de/val --runs results/emilia_de_9ep
    python tools/llama/checkpoint_completion.py data/emilia_en/val --kind best --num-clips 4   # a quick test

On SLURM, tools/llama/checkpoint_completion.sh checks the arguments on the login node and submits the job.

Checkpoints are taken from results/<run>/checkpoints/<kind> (--kind, default spaced), the model config and
tokenizer from results/<run>/model, as in checkpoint_surprisal.py.

Outputs in --out (default results/completion/<parent>_<name>_<target text> of the protos folder)
------------------------------------------------------------------------------------------------
    references/<clip>_prompt.wav   the prompt clip, decoded from its codes
    references/<clip>_given.wav    the first half of the target, as given to the models
    references/<clip>_target.wav   the whole target (the codec's upper bound)
    <label>/<clip>.wav             the given half followed by the model's continuation
    clips.jsonl                    the clips: speaker, transcripts, durations
    results.csv                    one row per model and clip: seconds generated and in the real rest of the
                                   target, whether the model ended the turn, non-audio tokens, time
    summary.csv                    one row per model
    index.html                     everything in one table, to listen in a browser
    settings.json                  the settings the results were generated with

<label> is fish-speech-1.5 (--reference-label) or <run>_step_<step>. Models already in --out are skipped
when the settings are the same, so run the same command again to continue after a timeout. Results with
other settings stop the script; pass --overwrite or choose another --out.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
# generate_emilia sets up the fish-speech root on sys.path
from generate_emilia import FRAME_RATE, choose_clips, decode, load_weights  # noqa: E402
from checkpoint_surprisal import (  # noqa: E402
    DEFAULT_REFERENCE,
    DEFAULT_RESULTS,
    SYSTEM_PROMPT,
    TOKENIZER_FILES,
    Model,
    check_folder,
    find_checkpoints,
)

from fish_speech.conversation import Conversation, Message, TextPart, VQPart  # noqa: E402
from fish_speech.datasets.pretrain import SKIP_TEXT  # noqa: E402
from fish_speech.text.clean import clean_text  # noqa: E402

TARGET_TEXTS = ("skip_text", "empty", "text")


# ----------------------------------------------------------------------------
# Prompt
# ----------------------------------------------------------------------------
def given_frames(clip: dict, fraction: float) -> int:
    return max(1, int(len(clip["target_codes"][0]) * fraction))


def build_prompt(tokenizer, num_codebooks: int, clip: dict, fraction: float, target_text: str) -> torch.Tensor:
    """[1 + num_codebooks, T] tokens: the training encoding, the target turn open after its given frames.

    encode_for_inference, as in inference.py, wants int32 codes
    """

    text = {"skip_text": SKIP_TEXT, "empty": "", "text": clean_text(clip["target_text"])}[target_text]
    given = torch.tensor(clip["target_codes"], dtype=torch.int)[:num_codebooks, : given_frames(clip, fraction)]
    messages = [
        Message(role="system", parts=[TextPart(text=SYSTEM_PROMPT)]),
        Message(role="user", parts=[TextPart(text=clean_text(clip["prompt_text"]))]),
        Message(role="assistant", parts=[VQPart(codes=torch.tensor(clip["prompt_codes"], dtype=torch.int)[:num_codebooks])],
                modality="voice"),
        Message(role="user", parts=[TextPart(text=text)]),
        Message(role="assistant", parts=[VQPart(codes=given)], modality="voice", add_im_end=False),
    ]
    return Conversation(messages=messages).encode_for_inference(tokenizer=tokenizer, num_codebooks=num_codebooks)


# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------
class Generator:
    """One model in memory with its caches; checkpoints with the same architecture are loaded into it."""

    def __init__(self, device: str, dtype: torch.dtype):
        self.device, self.dtype = device, dtype
        self.model, self.config_key = None, None

    def load(self, m: Model):
        from fish_speech.models.text2semantic.llama import BaseTransformer

        config = json.loads((m.folder / "config.json").read_text(encoding="utf-8"))
        key = json.dumps({k: v for k, v in config.items() if k != "use_gradient_checkpointing"}, sort_keys=True)
        if key != self.config_key:
            self.model = None
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
            model = BaseTransformer.from_pretrained(str(m.folder), load_weights=False)
            model = model.to(device=self.device, dtype=self.dtype).eval()
            with torch.device(self.device):
                model.setup_caches(max_batch_size=1, max_seq_len=model.config.max_seq_len, dtype=self.dtype)
            self.model, self.config_key = model, key
        load_weights(self.model, m.weights)
        return self.model


@torch.inference_mode()
def complete(model, prompt: torch.Tensor, max_new_tokens: int, sampling: dict) -> tuple[torch.Tensor, dict]:
    """The generated frames [num_codebooks, n] without the closing <|im_end|>, and what happened."""

    from fish_speech.models.text2semantic.inference import decode_one_token_ar, generate

    tokenizer = model.tokenizer
    device = next(model.parameters()).device
    y = generate(model=model, prompt=prompt.to(device), max_new_tokens=max_new_tokens,
                 decode_one_token=decode_one_token_ar,
                 **{k: torch.tensor(v, device=device, dtype=torch.float) for k, v in sampling.items()})
    new = y[:, prompt.shape[1]:].cpu()
    ended = bool(new.shape[1]) and int(new[0, -1]) == tokenizer.get_token_id("<|im_end|>")
    if ended:
        new = new[:, :-1]
    first, last = tokenizer.semantic_begin_id, tokenizer.semantic_end_id
    non_audio = int(((new[0] < first) | (new[0] > last)).sum())
    return new[1:], dict(ended=ended, non_audio_tokens=non_audio)


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def summarize(rows: list[dict]) -> dict:
    ratio = np.array([r["generated_seconds"] / r["rest_seconds"] for r in rows if r["rest_seconds"] > 0])
    ended = [r for r in rows if r["ended"]]
    ratio_ended = np.array([r["generated_seconds"] / r["rest_seconds"] for r in ended if r["rest_seconds"] > 0])
    return dict(
        clips=len(rows),
        ended=round(len(ended) / len(rows), 3),
        median_length_ratio=round(float(np.median(ratio)), 3) if len(ratio) else None,
        median_length_ratio_ended=round(float(np.median(ratio_ended)), 3) if len(ratio_ended) else None,
        mean_abs_log2_ratio_ended=round(float(np.mean(np.abs(np.log2(np.maximum(ratio_ended, 1e-3))))), 3)
        if len(ratio_ended) else None,
        clips_with_non_audio_tokens=sum(r["non_audio_tokens"] > 0 for r in rows),
        mean_generated_seconds=round(float(np.mean([r["generated_seconds"] for r in rows])), 2),
        mean_rest_seconds=round(float(np.mean([r["rest_seconds"] for r in rows])), 2),
        seconds=round(sum(r["time_seconds"] for r in rows), 1),
    )


def write_tables(out: Path, models: list[Model], results: dict, clips: list[dict]):
    rows = [results[(m.label, c["id"])] for m in models for c in clips if (m.label, c["id"]) in results]
    if not rows:
        return
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for m in models:
        done = [r for r in rows if r["label"] == m.label]
        if done:
            summary.append(dict(label=m.label, run=m.run or "", step="" if m.step is None else m.step,
                                **summarize(done)))
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary


def write_index(out: Path, clips: list[dict], models: list[Model], results: dict, target_text: str):
    def player(path: str) -> str:
        if not (out / path).is_file():
            return ""
        return f'<audio controls preload="none" src="{html.escape(path)}"></audio>'

    labels = [m.label for m in models]
    head = "".join(f"<th>{html.escape(t)}</th>" for t in ["clip", "texts", "prompt", "given", "ground truth", *labels])
    rows = []
    for clip in clips:
        id = clip["id"]
        cells = [
            f"<td><b>{id}</b><br><small>{html.escape(clip['speaker'])}</small></td>",
            f"<td class=text>{html.escape(clip['target_text'])}<br><small>prompt: "
            f"{html.escape(clip['prompt_text'])}</small></td>",
            f"<td>{player(f'references/{id}_prompt.wav')}<br><small>{clip['prompt_seconds']} s</small></td>",
            f"<td>{player(f'references/{id}_given.wav')}<br><small>{clip['given_seconds']} s</small></td>",
            f"<td>{player(f'references/{id}_target.wav')}<br><small>{clip['target_seconds']} s, rest "
            f"{clip['rest_seconds']} s</small></td>",
        ]
        for label in labels:
            r = results.get((label, id))
            note = ""
            if r:
                note = f"+{r['generated_seconds']} s" + ("" if r["ended"] else " (max tokens)")
                if r["non_audio_tokens"]:
                    note += f", {r['non_audio_tokens']} non-audio"
            cells.append(f"<td>{player(f'{label}/{id}.wav')}<br><small>{note}</small></td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")

    (out / "index.html").write_text(
        "<!DOCTYPE html><html><head><meta charset=utf-8><title>Audio completion</title><style>"
        "body{font-family:sans-serif;font-size:14px}table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;padding:4px;vertical-align:top}td.text{max-width:28em}"
        "audio{width:200px}</style></head><body>"
        f"<p>Target transcript: <b>{html.escape(target_text)}</b>. Each sample plays the given first half of the "
        "target, then the model's continuation; + is the generated length, rest the length of the real rest.</p>"
        f"<table><tr>{head}</tr>{''.join(rows)}</table></body></html>",
        encoding="utf-8",
    )


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("protos", type=Path, help="Folder of .protos files, e.g. data/emilia_en/val")
    parser.add_argument("--runs", type=Path, nargs="+", default=None,
                        help="Run folders (default: every folder in results/ with checkpoints of --kind)")
    parser.add_argument("--kind", nargs="+", default=["spaced"], choices=["spaced", "best"],
                        help="Checkpoint folders of each run (default: %(default)s)")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE,
                        help="Fish-Speech 1.5 folder (model.pth, config.json, tokenizer)")
    parser.add_argument("--reference-label", default="fish-speech-1.5")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output folder (default: results/completion/<parent>_<name>_<target text>)")
    parser.add_argument("--target-text", default="skip_text", choices=TARGET_TEXTS,
                        help="The target's transcript: <|skip_text|> (default), empty, or the real text (control)")
    parser.add_argument("--given", type=float, default=0.5, help="Fraction of the target frames given")
    parser.add_argument("--num-clips", type=int, default=20, help="One prompt and target pair per speaker")
    parser.add_argument("--prompt-seconds", type=float, nargs=2, default=(4.0, 10.0),
                        help="Duration range of a prompt clip")
    parser.add_argument("--target-seconds", type=float, nargs=2, default=(6.0, 15.0),
                        help="Duration range of a target clip; the given half is half of it")
    parser.add_argument("--seed", type=int, default=42, help="For the choice of the clips and for sampling")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Frames per continuation, 1024 are 47 s")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.7)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--codec-checkpoint", type=Path, default=None,
                        help="Default: the firefly generator in the --reference folder")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"],
                        help="bfloat16 as in generate_emilia.py; float32 on a CPU")
    parser.add_argument("--overwrite", action="store_true", help="Generate again results with other settings")
    parser.add_argument("--check", action="store_true",
                        help="Check the checkpoints, the clips and the results in --out, and exit without loading "
                             "a model (used by checkpoint_completion.sh on the login node)")
    args = parser.parse_args()

    protos = args.protos.resolve()
    if not protos.is_dir() or not any(protos.glob("*.protos")):
        parser.error(f"{args.protos}: no .protos files")
    if not 0 < args.given < 1:
        parser.error("--given must be between 0 and 1")
    missing = [f for f in ("model.pth", "config.json", *TOKENIZER_FILES) if not (args.reference / f).is_file()]
    if missing:
        parser.error(f"{args.reference}: {', '.join(missing)} not found")
    codec_checkpoint = args.codec_checkpoint or args.reference / "firefly-gan-vq-fsq-8x1024-21hz-generator.pth"
    if not codec_checkpoint.is_file():
        parser.error(f"{codec_checkpoint} not found, pass --codec-checkpoint")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = args.out or DEFAULT_RESULTS / "completion" / f"{protos.parent.name}_{protos.name}_{args.target_text}"

    # Models: the reference first
    runs = args.runs
    if runs is None:
        runs = sorted(p for p in DEFAULT_RESULTS.iterdir()
                      if p.is_dir() and any((p / "checkpoints" / k).glob("*.ckpt") for k in args.kind))
    checkpoints = find_checkpoints(runs, args.kind)
    if not checkpoints:
        parser.error(f"no checkpoints in checkpoints/{{{','.join(args.kind)}}} of {[str(r) for r in runs]}")
    for m in checkpoints:
        check_folder(m, args.reference)
    reference = Model(args.reference_label, None, None, args.reference / "model.pth", args.reference)
    models = [reference, *checkpoints]
    print(f"Reference: {args.reference}")
    print(f"{len(checkpoints)} checkpoints:")
    for m in checkpoints:
        print(f"  {m.run} step {m.step}: {m.weights}")

    # Clips, as in generate_emilia.py
    rng = random.Random(args.seed)
    clips = choose_clips(protos.parent, protos.name, args.num_clips, rng, args.prompt_seconds, args.target_seconds)
    if not clips:
        parser.error(f"no speaker in {args.protos} with a prompt of {args.prompt_seconds} s and a target of "
                     f"{args.target_seconds} s")
    for clip in clips:
        n = len(clip["target_codes"][0])
        given = given_frames(clip, args.given)
        clip["given_seconds"] = round(given / FRAME_RATE, 2)
        clip["rest_seconds"] = round((n - given) / FRAME_RATE, 2)
    print(f"{len(clips)} clips from {args.protos}")

    # Results with other settings in --out
    settings = dict(
        protos=str(protos), clips=[[c["file"], c["speaker"], c["prompt_index"], c["target_index"]] for c in clips],
        **{k: getattr(args, k) for k in ("target_text", "given", "seed", "max_new_tokens", "temperature", "top_p",
                                         "repetition_penalty", "dtype")},
        prompt_seconds=list(args.prompt_seconds), target_seconds=list(args.target_seconds),
    )
    previous = {}
    if (out / "settings.json").is_file():
        old = json.loads((out / "settings.json").read_text(encoding="utf-8"))
        if old != settings and not args.overwrite:
            differ = sorted(k for k in set(old) | set(settings) if old.get(k) != settings.get(k))
            raise SystemExit(f"{out} has results generated with other settings ({', '.join(differ)}); "
                             "pass --overwrite or choose another --out")
        if old == settings and (out / "results.csv").is_file():
            with open(out / "results.csv", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    for k in ("given_seconds", "rest_seconds", "generated_seconds", "time_seconds"):
                        r[k] = float(r[k])
                    r["ended"] = r["ended"] == "True"
                    r["non_audio_tokens"] = int(r["non_audio_tokens"])
                    previous[(r["label"], r["clip"])] = r
    done = lambda m: all((m.label, c["id"]) in previous and (out / m.label / f"{c['id']}.wav").is_file()
                         for c in clips)
    todo = [m for m in models if not done(m)]

    if args.check:
        print(f"Check passed: {len(todo)} of {len(models)} models to generate, output in {out}")
        return

    out.mkdir(parents=True, exist_ok=True)
    (out / "references").mkdir(exist_ok=True)
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    with open(out / "clips.jsonl", "w", encoding="utf-8") as f:
        for clip in clips:
            f.write(json.dumps({k: v for k, v in clip.items() if not k.endswith("_codes")}, ensure_ascii=False) + "\n")

    from fish_speech.models.vqgan.inference import load_model as load_codec
    import soundfile as sf

    codec = load_codec("firefly_gan_vq", str(codec_checkpoint), device=device)
    sample_rate = codec.spec_transform.sample_rate
    for clip in clips:
        target = torch.tensor(clip["target_codes"])
        parts = dict(prompt=torch.tensor(clip["prompt_codes"]), target=target,
                     given=target[:, : given_frames(clip, args.given)])
        for name, codes in parts.items():
            sf.write(out / "references" / f"{clip['id']}_{name}.wav", decode(codec, codes), sample_rate)

    sampling = dict(temperature=args.temperature, top_p=args.top_p, repetition_penalty=args.repetition_penalty)
    generator = Generator(device, getattr(torch, args.dtype))
    results = dict(previous)
    for m in todo:
        print(f"\n{m.label}: {m.weights}")
        model = generator.load(m)
        (out / m.label).mkdir(exist_ok=True)
        for k, clip in enumerate(clips):
            prompt = build_prompt(model.tokenizer, model.config.num_codebooks, clip, args.given, args.target_text)
            torch.manual_seed(args.seed + k)  # the same for every model
            t0 = time.perf_counter()
            codes, info = complete(model, prompt, args.max_new_tokens, sampling)
            seconds = time.perf_counter() - t0

            given = torch.tensor(clip["target_codes"])[: codes.shape[0], : given_frames(clip, args.given)]
            audio = decode(codec, torch.cat([given, codes.to(given.dtype)], dim=1))
            sf.write(out / m.label / f"{clip['id']}.wav", audio, sample_rate)
            results[(m.label, clip["id"])] = r = dict(
                label=m.label, run=m.run or "", step="" if m.step is None else m.step, clip=clip["id"],
                speaker=clip["speaker"], given_seconds=clip["given_seconds"], rest_seconds=clip["rest_seconds"],
                generated_seconds=round(codes.shape[1] / FRAME_RATE, 2), **info, time_seconds=round(seconds, 1),
            )
            notes = [] if r["ended"] else ["max tokens"]
            if r["non_audio_tokens"]:
                notes.append(f"{r['non_audio_tokens']} non-audio tokens")
            print(f"  {clip['id']}: +{r['generated_seconds']} s (rest {r['rest_seconds']} s), "
                  f"{', '.join(notes + [str(r['time_seconds']) + ' s'])}")

        # Written after every model, so that an interrupted run leaves something to listen to
        write_tables(out, models, results, clips)
        write_index(out, clips, models, results, args.target_text)

    summary = write_tables(out, models, results, clips)
    write_index(out, clips, models, results, args.target_text)
    if summary:
        keys = ["label", "ended", "median_length_ratio_ended", "mean_abs_log2_ratio_ended",
                "clips_with_non_audio_tokens"]
        print("\n" + "  ".join(f"{k:>26}" if k != "label" else f"{k:<30}" for k in keys))
        for s in summary:
            print("  ".join(f"{str(s[k]):>26}" if k != "label" else f"{s[k]:<30}" for k in keys))
    print(f"\nDone, open {out / 'index.html'}")


if __name__ == "__main__":
    main()
