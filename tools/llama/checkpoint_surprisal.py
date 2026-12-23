"""CAS, MAS and PMI of the acoustic tokens for training checkpoints, against Fish-Speech 1.5 as ground truth.

For every acoustic (codebook) token of the utterances in a folder of .protos files:

    CAS  conditional acoustic surprisal, -log p(a | text), with the transcript in the prompt
    MAS  marginal acoustic surprisal,    -log p(a), with the transcript replaced by <|skip_text|>
    PMI  MAS - CAS = log p(a | text) - log p(a), in nats, positive where the text helps

are computed with the official Fish-Speech 1.5 release and with the checkpoints of the training runs in
results/ (tools/llama/train_from_scratch.py). Each checkpoint is then compared with Fish-Speech 1.5: mean
CAS / MAS / PMI, and their Pearson and Spearman correlation with Fish-Speech 1.5 per codebook token, per
frame (mean of the 8 codebooks) and per utterance (mean of all its tokens).

    python tools/llama/checkpoint_surprisal.py data/emilia_en/val --runs results/emilia_en_9ep
    python tools/llama/checkpoint_surprisal.py data/emilia_de/val --runs results/emilia_de_9ep --max-utterances 2000
    python tools/llama/checkpoint_surprisal.py data/emilia_en/val --kind best      # checkpoints/best only

On SLURM, tools/llama/checkpoint_surprisal.sh checks the arguments on the login node and submits the job.
The figures need matplotlib. Without it the job writes everything else; draw them later from the output folder,
for example after copying it from the cluster (no model or protos needed):

    python tools/llama/checkpoint_surprisal.py --plot results/surprisal/emilia_en_val

Checkpoints are taken from results/<run>/checkpoints/<kind> (--kind, default spaced), the model config and
tokenizer from results/<run>/model. A checkpoint of checkpoints/best with the same step as one in spaced is
scored once.

Scoring, the same for all models
--------------------------------
Every sequence is encoded as in training, by PretrainDataset.encode of fish_speech/datasets/pretrain.py:

    <|im_start|>system\\nSpeak out the provided text.<|im_end|>
    <|im_start|>user\\n{transcript}<|im_end|><|im_start|>assistant\\n<|voice|>{frames}<|im_end|>
    ...

The transcript is cleaned as in training (fish_speech.text.clean.clean_text). For MAS it is replaced by
<|skip_text|>, which the 1.5 tokenizer encodes as 8 plain text tokens, as the training does with
skip_text_prob. Position t predicts frame t + 1: codebook 0 from the slow transformer's hidden state, and
codebook k from the fast transformer, teacher-forced with codebooks 0 .. k-1 of that frame. These are the
codebook logits of the training loss (lit_module.py) and of tools/llama/npy_surprisal.py.

By default each utterance is scored on its own (system prompt + one utterance). This is in the training
distribution for both conditions: there, the first utterance of a sequence has no context and is skipped
with skip_text_prob. With --pack, consecutive utterances of a speaker (a group of the .protos) are packed
into sequences of up to --max-len tokens, as in training, and scored in one pass each; every utterance is
scored once, with the earlier utterances of its sequence as context. For MAS all transcripts of the
sequence are skipped, as in npy_surprisal.py --skip-text. A sequence with every transcript skipped is rare
in training (skip_text_prob per utterance), so MAS with --pack is further from the training distribution.

Outputs in --out (default results/surprisal/<parent>_<name> of the protos folder)
--------------------------------------------------------------------------------
    utterances.csv            one row per utterance: group, file, index in the group, frames, frame_offset,
                              text. frame_offset is its first row in the arrays below
    <label>/cas.npy, mas.npy  surprisal [total frames, 8] in nats, float32, utterances in utterances.csv order
    <label>/info.json         checkpoint, step, settings, means and scoring time
    comparison.csv            one row per checkpoint, measure (cas, mas, pmi), level (token, frame,
                              utterance) and codebook (all, or 0-7 for the token level)
    comparison_<run>.png      means (top) and correlations with Fish-Speech 1.5 (bottom) over the steps

<label> is fish-speech-1.5 (--reference-label) or <run>_step_<step>. Results already in --out are reused
when they were scored from the same utterances with the same --pack, --max-len, --system-prompt and
--dtype. Results with other settings stop the script; pass --overwrite or choose another --out.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

FISH_SPEECH_ROOT = Path(__file__).resolve().parents[2]
if str(FISH_SPEECH_ROOT) not in sys.path:
    sys.path.insert(0, str(FISH_SPEECH_ROOT))

DEFAULT_REFERENCE = FISH_SPEECH_ROOT / "checkpoints" / "fish-speech-1.5"
DEFAULT_RESULTS = FISH_SPEECH_ROOT / "results"
SYSTEM_PROMPT = "Speak out the provided text."
TOKENIZER_FILES = ("tokenizer.tiktoken", "special_tokens.json")
STEP_IN_NAME = re.compile(r"step_(\d+)")

MEASURES = {"cas": "CAS: surprisal with text", "mas": "MAS: surprisal without text", "pmi": "PMI = MAS − CAS"}
LEVELS = ("token", "frame", "utterance")
# Static light-mode figure: categorical slots 1-3 of the dataviz reference palette (validated all-pairs)
LEVEL_COLORS = {"token": "#257de0", "frame": "#f47230", "utterance": "#00b894"}
LEVEL_LABELS = {"token": "per codebook token", "frame": "per frame (mean of 8 codebooks)",
                "utterance": "per utterance"}
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e4e3df"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@dataclass
class Utterance:
    group: str  # <protos file stem>/<group name>, unique
    file: str  # .protos file relative to the protos argument
    index: int  # position in its group
    text: str  # cleaned transcript
    codes: np.ndarray  # [num_codebooks, frames]


def find_protos(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.suffix in (".proto", ".protos") and p.is_file())


def load_groups(path: Path, num_codebooks: int) -> list[list[Utterance]]:
    """One list of utterances per group (speaker) of the .protos files, in file order."""
    from fish_speech.datasets.protos.text_data_stream import read_pb_stream
    from fish_speech.text.clean import clean_text

    groups = []
    for file in find_protos(path):
        rel = file.name if path.is_file() else str(file.relative_to(path)).replace("\\", "/")
        with open(file, "rb") as f:
            for g, text_data in enumerate(read_pb_stream(f)):
                key = f"{Path(rel).with_suffix('')}/{text_data.name or g}"
                utterances = []
                for i, sentence in enumerate(text_data.sentences):
                    codes = np.array([list(s.values) for s in sentence.semantics], dtype=np.int64)
                    if codes.ndim != 2 or codes.shape[0] != num_codebooks:
                        raise ValueError(f"{key} #{i}: expected {num_codebooks} codebooks, got {codes.shape}")
                    # Training draws one of the texts at random; Emilia has one per sentence
                    utterances.append(Utterance(key, rel, i, clean_text(sentence.texts[0]), codes))
                if utterances:
                    groups.append(utterances)
    keys = [g[0].group for g in groups]
    if len(set(keys)) != len(keys):
        raise ValueError("two groups of the same .protos file have the same name")
    return groups


def select(groups: list[list[Utterance]], max_utterances: int | None, seed: int) -> list[list[Utterance]]:
    """Whole groups in a random order until max_utterances, the last one cut to its first utterances.

    Groups stay contiguous, so --pack sees consecutive utterances. The selection keeps the file order.
    """
    if max_utterances is None or max_utterances >= sum(map(len, groups)):
        return groups
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    chosen, total = {}, 0
    for i in order:
        take = min(len(groups[i]), max_utterances - total)
        chosen[i] = groups[i][:take]
        total += take
        if total == max_utterances:
            break
    return [chosen[i] for i in sorted(chosen)]


class Encoder:
    """Sequences of utterances -> training inputs and labels, with PretrainDataset.encode."""

    def __init__(self, tokenizer, num_codebooks: int, system_prompt: str):
        import fish_speech.datasets.pretrain as pretrain
        from fish_speech.conversation import Message, TextPart
        from fish_speech.datasets.pretrain import PretrainDataset

        pretrain.SYSTEM_PROMPT = system_prompt  # read by encode() when it is called
        self.dataset = PretrainDataset(proto_files=[], tokenizer=tokenizer, num_codebooks=num_codebooks,
                                       transcript_loss=False)
        self.tokenizer = tokenizer
        # Unshifted tokens of the system message; encode() drops the last token of a sequence
        self.prompt_len = len(Message(role="system", parts=[TextPart(text=system_prompt)]).encode(tokenizer).tokens)

    def encode(self, utterances: list[Utterance], skip_text: bool):
        items = [(u.text, torch.from_numpy(u.codes), skip_text) for u in utterances]
        tokens, labels = self.dataset.encode(items)
        labels[1:, -1] = -100  # as in PretrainDataset.augment; it is <|im_end|>, never a frame
        return tokens, labels

    def turn_length(self, utterance: Utterance) -> int:
        """Tokens one utterance adds to a sequence, with or without its transcript (the longer)."""
        return max(len(self.encode([utterance], s)[0][0]) for s in (False, True)) + 1 - self.prompt_len


def make_sequences(groups, encoder: Encoder, pack: bool, max_len: int):
    """Sequences of utterances to score, and the utterances that do not fit into max_len tokens."""
    sequences, too_long = [], []
    for group in groups:
        current, length = [], encoder.prompt_len - 1
        for u in group:
            n = encoder.turn_length(u)
            if encoder.prompt_len - 1 + n > max_len:
                too_long.append(u)
                continue
            if not pack:
                sequences.append([u])
                continue
            if current and length + n > max_len:
                sequences.append(current)
                current, length = [], encoder.prompt_len - 1
            current.append(u)
            length += n
        if current:
            sequences.append(current)
    return sequences, too_long


def fingerprint(utterances: list[Utterance], args) -> str:
    h = hashlib.sha1()
    h.update(json.dumps([args.pack, args.max_len, args.system_prompt, args.dtype]).encode())
    for u in utterances:
        h.update(f"{u.group}\0{u.index}\0{u.text}\0".encode())
        h.update(np.ascontiguousarray(u.codes).tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
@dataclass
class Model:
    label: str
    run: str | None  # None for the reference
    step: int | None
    weights: Path  # model.pth or a Lightning .ckpt
    folder: Path  # config.json and tokenizer


def checkpoint_step(path: Path) -> int:
    match = STEP_IN_NAME.search(path.stem)
    if match:
        return int(match.group(1))
    return int(torch.load(path, map_location="cpu", weights_only=False, mmap=True)["global_step"])


def find_checkpoints(runs: list[Path], kinds: list[str]) -> list[Model]:
    models = {}
    for run in runs:
        for kind in kinds:
            for path in sorted((run / "checkpoints" / kind).glob("*.ckpt")):
                step = checkpoint_step(path)
                models.setdefault((run.name, step), Model(f"{run.name}_step_{step:09d}", run.name, step, path,
                                                          run / "model"))
    return sorted(models.values(), key=lambda m: (m.run, m.step))


def check_folder(model: Model, reference: Path):
    missing = [f for f in ("config.json", *TOKENIZER_FILES) if not (model.folder / f).is_file()]
    if missing:
        raise SystemExit(f"{model.folder}: {', '.join(missing)} not found")
    # The sequences are encoded once, with the reference tokenizer. save_pretrained renames unused special
    # tokens (<|phoneme_start|> -> <|placeholder:0|>), so only the special tokens of the encoding must agree
    if (model.folder / "tokenizer.tiktoken").read_bytes() != (reference / "tokenizer.tiktoken").read_bytes():
        raise SystemExit(f"{model.folder / 'tokenizer.tiktoken'} differs from the Fish-Speech 1.5 tokenizer")
    ours, theirs = (json.loads((f / "special_tokens.json").read_text(encoding="utf-8")) for f in (model.folder, reference))
    used = [t for t in theirs if t in ("<|end_of_text|>", "<|im_start|>", "<|im_end|>", "<|voice|>")
            or t.startswith("<|semantic:")]
    if differ := [t for t in used if ours.get(t) != theirs[t]]:
        raise SystemExit(f"{model.folder / 'special_tokens.json'}: ids of {differ[:5]} differ from Fish-Speech 1.5")


class _NoTokenLogits(nn.Module):
    """Stands in for the output layer: the vocabulary logits (~100k per position) are not needed."""

    def forward(self, x):
        return x[..., :0]


def load_model(model: Model, device: str, dtype: str):
    from fish_speech.models.text2semantic.llama import BaseModelArgs, DualARTransformer
    from fish_speech.tokenizer import FishTokenizer

    config = BaseModelArgs.from_pretrained(str(model.folder / "config.json"))
    config.use_gradient_checkpointing = False
    net = DualARTransformer(config, FishTokenizer.from_pretrained(str(model.folder)))
    if model.weights.suffix == ".ckpt":  # Lightning checkpoint of TextToSemantic: weights under model.
        state = torch.load(model.weights, map_location="cpu", weights_only=False, mmap=True)["state_dict"]
        state = {k.removeprefix("model."): v for k, v in state.items()}
    else:
        state = torch.load(model.weights, map_location="cpu", weights_only=True, mmap=True)
    net.load_state_dict(state)
    if not config.tie_word_embeddings:
        net.output = _NoTokenLogits()
    return net.to(device=device, dtype=getattr(torch, dtype)).eval()


def batches(lengths: list[int], batch_tokens: int) -> list[list[int]]:
    """Sequence indices, longest first, in batches of at most batch_tokens padded tokens (at least one)."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out, current = [], []
    for i in order:
        if current and lengths[current[0]] * (len(current) + 1) > batch_tokens:
            out.append(current)
            current = []
        current.append(i)
    return out + [current] if current else out


def score(net, encoded, sequences, batch_tokens: int, device: str, desc: str) -> np.ndarray:
    """Surprisal [total frames, num_codebooks] of the utterances of all sequences, in sequence order."""
    from tqdm import tqdm

    pad_id = net.tokenizer.get_token_id("<|end_of_text|>")  # as the training collator
    results = [None] * len(sequences)
    plan = batches([t.shape[1] for t, _ in encoded], batch_tokens)
    flash = device.startswith("cuda") and next(net.parameters()).dtype in (torch.bfloat16, torch.float16)
    with torch.inference_mode(), tqdm(total=len(sequences), desc=desc, leave=False) as bar:
        for batch in plan:
            width = encoded[batch[0]][0].shape[1]
            inp = torch.zeros((len(batch), encoded[batch[0]][0].shape[0], width), dtype=torch.long)
            inp[:, 0] = pad_id
            for b, i in enumerate(batch):
                tokens = encoded[i][0]
                inp[b, :, : tokens.shape[1]] = tokens
            # Right padding: with causal attention no real token sees the padding, so the result is the same
            # without a mask. Without one, llama.py requires FlashAttention, which has no float32 kernel on CUDA
            mask = None
            if not flash:
                mask = torch.ones((len(batch), width), dtype=torch.bool)
                for b, i in enumerate(batch):
                    mask[b, : encoded[i][0].shape[1]] = False
                mask = mask.to(device)
            out = net(inp=inp.to(device), key_padding_mask=mask)
            for b, i in enumerate(batch):
                labels = encoded[i][1]
                pos = torch.nonzero(labels[1] != -100)[:, 0]
                targets = labels[1:, pos].T.to(device)  # [frames, num_codebooks]
                logp = F.log_softmax(out.codebook_logits[b, pos.to(device)].float(), dim=-1)
                results[i] = (-logp.gather(-1, targets[..., None])[..., 0]).cpu().numpy()
                expected = np.concatenate([u.codes for u in sequences[i]], axis=1).T
                if not np.array_equal(targets.cpu().numpy(), expected):
                    raise AssertionError(f"{sequences[i][0].group}: the targets are not the utterances' codes")
            del out
            bar.update(len(batch))
    return np.concatenate(results).astype(np.float32)


# ----------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------
def by_level(values: np.ndarray, offsets: np.ndarray) -> dict:
    """values [frames, C] -> {(level, codebook): 1-D array}."""
    frame = values.mean(axis=1)
    out = {("token", "all"): values.ravel(), ("frame", "all"): frame,
           ("utterance", "all"): np.add.reduceat(frame, offsets[:-1]) / np.diff(offsets)}
    for k in range(values.shape[1]):
        out["token", str(k)] = values[:, k]
    return out


def statistics(values: np.ndarray, reference: np.ndarray, reference_ranks: np.ndarray) -> dict:
    from scipy.stats import rankdata

    return {"n": len(values), "mean": float(values.mean()), "ref_mean": float(reference.mean()),
            "mean_diff": float(values.mean() - reference.mean()),
            "rmse": float(np.sqrt(np.mean((values - reference) ** 2))),
            "pearson": float(np.corrcoef(values, reference)[0, 1]),
            "spearman": float(np.corrcoef(rankdata(values), reference_ranks)[0, 1])}


def plot(rows: list[dict], run: str, reference_label: str, method: str, note: str, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_SECONDARY,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), dpi=150, sharex=True)
    style = dict(linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1)
    get = lambda m, lv: [r for r in rows if r["run"] == run and r["measure"] == m and r["level"] == lv
                         and r["codebook"] == "all"]

    for col, (measure, title) in enumerate(MEASURES.items()):
        top, bottom = axes[0, col], axes[1, col]
        points = get(measure, "token")
        top.plot([p["step"] for p in points], [p["mean"] for p in points], color=LEVEL_COLORS["token"], **style)
        reference = points[0]["ref_mean"]
        top.axhline(reference, color=TEXT_SECONDARY, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
        top.annotate(f"{reference_label}: {reference:.3f}", (1, reference), xycoords=("axes fraction", "data"),
                     xytext=(0, 4), textcoords="offset points", ha="right", va="bottom", fontsize=8,
                     color=TEXT_SECONDARY)
        if measure == "pmi":
            top.axhline(0, color=GRID, linewidth=1, zorder=0)
        for level in LEVELS:
            points = get(measure, level)
            bottom.plot([p["step"] for p in points], [p[method] for p in points], color=LEVEL_COLORS[level],
                        label=LEVEL_LABELS[level], **style)

        top.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=11)
        top.set_ylabel("Mean per codebook token (nats)" if col == 0 else "")
        bottom.set_ylabel(f"{'Pearson r' if method == 'pearson' else 'Spearman ρ'} with {reference_label}"
                          if col == 0 else "")
        bottom.set_xlabel(f"Training step of {run}")
        for ax in (top, bottom):
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k" if abs(x) >= 1000 else f"{x:g}"))
            ax.margins(x=0.05)
    axes[1, 0].legend(frameon=False, fontsize=8, loc="best")
    fig.text(0.01, 0.01, f"{note} Top: checkpoint means, dashed line: {reference_label}. "
             f"Bottom: correlation with {reference_label}.", fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_all(rows: list[dict], out: Path, reference_label: str, method: str, note: str) -> None:
    """comparison_<run>.png for every run, if matplotlib is installed."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print(f"\nNo matplotlib, the figures are left out. To draw them where matplotlib is installed:\n"
              f"    python tools/llama/checkpoint_surprisal.py --plot {out}")
        return
    for run in dict.fromkeys(r["run"] for r in rows):
        plot(rows, run, reference_label, method, note, out / f"comparison_{run}.png")
    print(f"Saved comparison_<run>.png in {out}")


def plot_folder(out: Path, method: str) -> None:
    """The figures from the comparison.csv and info.json files of an output folder."""
    path = out / "comparison.csv"
    if not path.is_file():
        raise SystemExit(f"No {path}: run the comparison first")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["step"], r["n"] = int(r["step"]), int(r["n"])
        for k in ("mean", "ref_mean", "mean_diff", "rmse", "pearson", "spearman"):
            r[k] = float(r[k])

    # The reference is the scored model without a run
    infos = [json.loads(p.read_text()) for p in out.glob("*/info.json")]
    reference = next((i for i in infos if i["run"] is None), None)
    reference_label = reference["label"] if reference else "reference"
    protos = Path(reference["settings"]["protos"]).name if reference else out.name
    first = rows[0]["label"]
    n = {r["level"]: r["n"] for r in rows if r["label"] == first and r["codebook"] == "all" and r["measure"] == "cas"}
    note = f"{n['utterance']} utterances, {n['token']} codebook tokens of {protos}."
    plot_all(rows, out, reference_label, method, note)


# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("protos", type=Path, nargs="?",
                        help="Folder with .protos files (searched recursively), or one file")
    parser.add_argument("--runs", type=Path, nargs="+", default=None,
                        help="Run folders (default: every folder in results/ with checkpoints of --kind)")
    parser.add_argument("--kind", nargs="+", default=["spaced"], choices=["spaced", "best"],
                        help="Checkpoint folders of each run to score (default: %(default)s)")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE,
                        help="Fish-Speech 1.5 folder (model.pth, config.json, tokenizer)")
    parser.add_argument("--reference-label", default="fish-speech-1.5")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output folder (default: results/surprisal/<parent>_<name> of the protos)")
    parser.add_argument("--max-utterances", type=int, default=None,
                        help="Score only this many utterances: whole groups in a random order (--seed)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pack", action="store_true",
                        help="Pack consecutive utterances of a group into sequences of --max-len, as in training")
    parser.add_argument("--max-len", type=int, default=8192, help="Maximum tokens of a sequence")
    parser.add_argument("--system-prompt", default=SYSTEM_PROMPT, help="System message, as in training")
    parser.add_argument("--batch-tokens", type=int, default=16384,
                        help="Padded tokens per forward pass; lower it if the GPU runs out of memory")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--method", default="pearson", choices=["pearson", "spearman"],
                        help="Correlation in the printed table and the figure (the CSV has both)")
    parser.add_argument("--overwrite", action="store_true", help="Rescore results with other settings")
    parser.add_argument("--check", action="store_true",
                        help="Check the checkpoints, the protos and the results in --out, and exit without "
                             "loading a model (used by checkpoint_surprisal.sh on the login node)")
    parser.add_argument("--plot", type=Path, metavar="OUT", default=None,
                        help="Only draw the figures of an output folder from its comparison.csv, "
                             "without protos or models")
    args = parser.parse_args()

    if args.plot is not None:
        plot_folder(args.plot, args.method)
        return
    if args.protos is None:
        parser.error("the protos folder is required, unless --plot is given")
    if not args.protos.exists():
        parser.error(f"{args.protos} not found")
    missing = [f for f in ("model.pth", "config.json", *TOKENIZER_FILES) if not (args.reference / f).is_file()]
    if missing:
        parser.error(f"{args.reference}: {', '.join(missing)} not found; "
                     "huggingface-cli download fishaudio/fish-speech-1.5 --local-dir checkpoints/fish-speech-1.5")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.out is None:
        protos = args.protos.resolve()
        name = f"{protos.parent.name}_{protos.name}" if protos.is_dir() else protos.stem
        args.out = DEFAULT_RESULTS / "surprisal" / name

    # Models: the reference first
    runs = args.runs
    if runs is None:
        runs = sorted(p for p in DEFAULT_RESULTS.iterdir()
                      if p.is_dir() and any((p / "checkpoints" / k).glob("*.ckpt") for k in args.kind))
    checkpoints = find_checkpoints(runs, args.kind)
    if not checkpoints:
        parser.error(f"no checkpoints in checkpoints/{{{','.join(args.kind)}}} of {[str(r) for r in runs]}")
    reference = Model(args.reference_label, None, None, args.reference / "model.pth", args.reference)
    for m in checkpoints:
        check_folder(m, args.reference)
    print(f"Reference: {args.reference}")
    print(f"{len(checkpoints)} checkpoints:")
    for m in checkpoints:
        print(f"  {m.run} step {m.step}: {m.weights}")

    # Utterances and sequences
    from fish_speech.models.text2semantic.llama import BaseModelArgs
    from fish_speech.tokenizer import FishTokenizer

    num_codebooks = BaseModelArgs.from_pretrained(str(args.reference / "config.json")).num_codebooks
    groups = select(load_groups(args.protos, num_codebooks), args.max_utterances, args.seed)
    encoder = Encoder(FishTokenizer.from_pretrained(str(args.reference)), num_codebooks, args.system_prompt)
    sequences, too_long = make_sequences(groups, encoder, args.pack, args.max_len)
    utterances = [u for s in sequences for u in s]
    if not utterances:
        raise SystemExit(f"no utterance to score in {args.protos}")
    frames = np.array([u.codes.shape[1] for u in utterances])
    offsets = np.concatenate([[0], np.cumsum(frames)])
    print(f"{len(utterances)} utterances ({offsets[-1]} frames, {offsets[-1] * 2048 / 44100 / 3600:.2f} h) "
          f"from {len(groups)} groups in {args.protos}, {len(sequences)} sequences "
          f"({'packed up to ' + str(args.max_len) + ' tokens' if args.pack else 'one utterance each'})")
    if too_long:
        print(f"  {len(too_long)} utterances longer than {args.max_len} tokens are left out")

    # Results already in --out: reused if scored with these settings, otherwise stop before scoring anything
    key = fingerprint(utterances, args)
    todo = []
    for model in [reference, *checkpoints]:
        folder = args.out / model.label
        info_path = folder / "info.json"
        if info_path.is_file() and (folder / "cas.npy").is_file() and (folder / "mas.npy").is_file():
            stored = json.loads(info_path.read_text())
            if stored["settings"]["fingerprint"] == key:
                print(f"{model.label}: already scored, reused")
                continue
            if not args.overwrite:
                raise SystemExit(f"{model.label}: {folder} was scored from other utterances or settings "
                                 f"(see {info_path}); pass --overwrite or another --out")
        todo.append(model)

    if args.check:
        print(f"Check passed: {len(todo)} of {len(checkpoints) + 1} models to score, output in {args.out}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "utterances.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["utterance", "group", "file", "index", "frames", "frame_offset", "text"])
        for i, u in enumerate(utterances):
            writer.writerow([i, u.group, u.file, u.index, frames[i], offsets[i], u.text])

    # Score the others
    encoded = {}  # skip_text -> [(tokens, labels)] per sequence, encoded on first use
    settings = {"protos": str(args.protos.resolve()), "max_utterances": args.max_utterances, "seed": args.seed,
                "pack": args.pack, "max_len": args.max_len, "system_prompt": args.system_prompt,
                "dtype": args.dtype, "fingerprint": key}
    for model in todo:
        folder = args.out / model.label
        info_path = folder / "info.json"
        print(f"{model.label}: loading {model.weights}", flush=True)
        start = time.time()
        net = load_model(model, device, args.dtype)
        values = {}
        for measure, skip_text in (("cas", False), ("mas", True)):
            if skip_text not in encoded:
                encoded[skip_text] = [encoder.encode(s, skip_text) for s in sequences]
            values[measure] = score(net, encoded[skip_text], sequences, args.batch_tokens, device,
                                    f"{model.label} {measure.upper()}")
            assert values[measure].shape == (offsets[-1], num_codebooks)
        del net
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        folder.mkdir(exist_ok=True)
        for measure in ("cas", "mas"):
            np.save(folder / f"{measure}.npy", values[measure])
        means = {m: float(v.mean()) for m, v in values.items()}
        means["pmi"] = means["mas"] - means["cas"]
        info = {"label": model.label, "run": model.run, "step": model.step, "weights": str(model.weights),
                "folder": str(model.folder), "device": device, "seconds": round(time.time() - start, 1),
                "means": means, "settings": settings}
        info_path.write_text(json.dumps(info, indent=2))
        print(f"{model.label}: CAS {means['cas']:.3f}, MAS {means['mas']:.3f}, PMI {means['pmi']:.3f} nats, "
              f"{info['seconds']:.0f} s", flush=True)

    # Compare every checkpoint with the reference
    from scipy.stats import rankdata

    def measures(label):
        cas = np.load(args.out / label / "cas.npy")
        mas = np.load(args.out / label / "mas.npy")
        return {"cas": by_level(cas, offsets), "mas": by_level(mas, offsets), "pmi": by_level(mas - cas, offsets)}

    ref = measures(reference.label)
    ref_ranks = {(m, k): rankdata(v) for m in ref for k, v in ref[m].items()}
    rows = []
    for model in checkpoints:
        values = measures(model.label)
        for m in MEASURES:
            for (level, codebook), v in values[m].items():
                rows.append({"label": model.label, "run": model.run, "step": model.step, "measure": m,
                             "level": level, "codebook": codebook}
                            | statistics(v, ref[m][level, codebook], ref_ranks[m, (level, codebook)]))
    with open(args.out / "comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    get = lambda label, m, lv: next(r for r in rows if r["label"] == label and r["measure"] == m
                                    and r["level"] == lv and r["codebook"] == "all")
    width = max(len(m.label) for m in [reference, *checkpoints]) + 2
    print(f"\n{'':<{width}}{'mean (nats)':^27}   {args.method} with {args.reference_label}, per frame")
    print(f"{'':<{width}}" + "".join(f"{m.upper():>9}" for m in MEASURES) + "   "
          + "".join(f"{m.upper():>9}" for m in MEASURES))
    first = checkpoints[0].label
    print(f"{reference.label:<{width}}" + "".join(f"{get(first, m, 'token')['ref_mean']:>9.3f}" for m in MEASURES))
    for model in checkpoints:
        print(f"{model.label:<{width}}" + "".join(f"{get(model.label, m, 'token')['mean']:>9.3f}" for m in MEASURES)
              + "   " + "".join(f"{get(model.label, m, 'frame')[args.method]:>9.3f}" for m in MEASURES))

    note = f"{len(utterances)} utterances, {offsets[-1] * num_codebooks} codebook tokens of {args.protos}."
    print(f"\nSaved {args.out / 'comparison.csv'}")
    plot_all(rows, args.out, args.reference_label, args.method, note)


if __name__ == "__main__":
    main()
