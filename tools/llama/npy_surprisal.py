"""
Token-level surprisal from Fish-Speech 1.5 with a moving context window, read
directly from a directory of VQ codes (``.npy``) and transcripts (``.lab``),
and alignment of the tokens to time.

Two subcommands:

``extract``  surprisal of every VQ frame (per codebook) and every transcript
             token (needs the model)
``align``    gives the frames and words of ``extract``'s output times from
             segment times (pandas only, no model)

Input of extract
----------------
Every directory under ``--input`` (recursively, including ``--input`` itself)
that holds ``*.npy`` files is one group / conversation, as in
``tools/llama/build_dataset.py`` (one folder per speaker). Each ``x.npy``
((n_codebooks, n_frames) codes from ``tools/vqgan/extract_vq.py``) is one turn,
with its transcript in ``x.lab`` (``--text-extension``). The transcript is
cleaned like ``build_dataset.py`` does it ({...} and <...> -> space, whitespace
runs -> one space), the same text a training run on these files would see.

Turn order and file tags:

* if every file name in a group parses as ``conv{c}_{index}_{target}_{speaker}``
  (or ``rec_{c}_..._{speaker}_{target}_{index}``), turns are sorted by
  (target, index), ``segment_index`` = the parsed index and the files are
  tagged ``{conv}_{last index}_{target}_{speaker}``;
* otherwise turns are sorted by file name (natural order: 2 before 10),
  ``segment_index`` = position in that order and the tag is the directory path
  relative to ``--input`` ('/' -> '__').

Both CSVs carry a ``file`` column (npy stem) to map rows back to the files.

Moving window
-------------
Every forward pass is a well-formed conversation: the optional system prompt,
then (if ``--keep-first`` > 0) the first turns as anchors, then a contiguous run
of complete turns; a window never starts or ends inside a turn.

* window 0 holds as many turns from the start as fit into ``--max-len`` and
  scores all of them;
* every later window scores a block of new turns of at most ``--stride`` tokens
  (at least one turn) and fills the rest of the budget with as many complete
  preceding turns as fit.

Each scored token therefore sees at least about ``max_len - stride - (one
turn)`` tokens of context (less near the start) and never more than
``max_len``. A conversation that fits into ``max_len`` gives exactly the
unwindowed result. ``--stride 0`` scores one turn per window.

Outputs of extract (per group, in ``--out``)
--------------------------------------------
``acoustic_tokens_{tag}.csv``  one row per VQ frame: codebook surprisals
                               ``cb0..cb7`` and their mean ``surprisal``
``text_tokens_{tag}.csv``      one row per user text token, with its word grouping
``windows_{tag}.json``         the windows of the group
``settings.json``              the run settings

Alignment
---------
``--metadata`` is a CSV with one row per segment: ``start`` and ``end`` (s), and
either ``file`` (npy stem) or ``segment_index``; an optional ``tag`` column
restricts rows to one output tag (needed when segment indices repeat across
groups). VQ frame j of a segment gets the time ``start + (j + onset_shift) *
2048 / 44100``. ``--words`` (optional) is a CSV of timed words ``word``,
``start``, ``end`` (e.g. a forced alignment), optionally with ``tag``; the
transcript words are matched to them within each segment's time span. Writes
``acoustic_onsets_{tag}.csv`` and ``text_words_{tag}.csv``.

Usage (fish-speech conda env, from the fish-speech root)
--------------------------------------------------------
    python tools/llama/npy_surprisal.py extract --input data/stimuli --out results/CAS
    python tools/llama/npy_surprisal.py extract --input data/stimuli --out results/MAS --skip-text
    python tools/llama/npy_surprisal.py align --in results/CAS --metadata segments.csv [--words words.csv]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import unicodedata
import warnings
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

FISH_SPEECH_ROOT = Path(__file__).resolve().parents[2]
if str(FISH_SPEECH_ROOT) not in sys.path:
    sys.path.insert(0, str(FISH_SPEECH_ROOT))

DEFAULT_CHECKPOINT = FISH_SPEECH_ROOT / "checkpoints" / "fish-speech-1.5"
SKIP_TEXT = "<|skip_text|>"  # replaces the text for MAS
# Fish-Speech's training prompt (fish_speech/datasets/semantic.py, generate.py); '' = no system message
DEFAULT_SYSTEM_PROMPT = "Speak out the provided text."

# VQ-GAN codec: 44.1 kHz, hop 512, downsampling 4 -> one VQ frame per 2048 samples
SAMPLE_RATE = 44100
HOP_LENGTH = 512
DOWNSAMPLE = 4
FRAME_SEC = HOP_LENGTH * DOWNSAMPLE / SAMPLE_RATE  # 0.04644 s

# ---------------------------------------------------------------------------
# Data: directory of .npy + .lab -> groups of turns
# ---------------------------------------------------------------------------


@dataclass
class Turn:
    name: str  # npy file stem
    conv: int
    index: int  # segment index
    target: int
    speaker: int
    text: str
    codes: np.ndarray  # (n_codebooks, n_frames) int


@dataclass
class Group:
    name: str  # directory
    turns: list[Turn]
    parsed: bool  # names parsed as conv_index_target_speaker
    rel: str = ""  # directory relative to the input root

    @property
    def tag(self) -> str:
        if self.parsed:  # file tag: conv_lastindex_target_speaker
            t = self.turns[-1]
            return f"{t.conv}_{t.index}_{t.target}_{t.speaker}"
        return re.sub(r"[\\/]+", "__", self.rel) if self.rel not in ("", ".") else Path(self.name).name


def parse_name(stem: str) -> tuple[int, int, int, int]:
    """'conv1_089_1_0' -> (1, 89, 1, 0); 'rec_004_IS_id_007_1_0' -> (4, 0, 1, 7)."""
    parts = stem.split("_")
    if parts[0] == "rec":  # rec_{conv}_..._{speaker}_{target}_{index}
        parts = [parts[1], parts[-1], parts[-2], parts[-3]]
    if len(parts) != 4:
        raise ValueError(f"cannot parse {stem!r}: expected conv_index_target_speaker")
    return tuple(int(p.replace("conv", "")) for p in parts)  # type: ignore[return-value]


def clean_text(text: str) -> str:
    """Same cleaning as tools/llama/build_dataset.py."""
    text = re.sub(r"\{.*?\}", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    return re.sub(r"\s+", " ", text)


def natural_key(s: str):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", s)]


def load_groups(root: str | Path, text_extension: str = ".lab", log=print) -> list[Group]:
    """One group per directory with .npy files; see module docstring for the turn order."""
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(root)
    by_dir: dict[Path, list[Path]] = {}
    for f in sorted(root.rglob("*.npy")):
        by_dir.setdefault(f.parent, []).append(f)

    groups = []
    for d, files in sorted(by_dir.items()):
        items = []
        for f in files:
            lab = f.with_suffix(text_extension)
            if not lab.is_file():
                log(f"  warning: {lab} not found, {f.name} skipped")
                continue
            codes = np.load(f)
            if codes.ndim != 2:
                raise ValueError(f"{f}: expected (n_codebooks, n_frames) codes, got shape {codes.shape}")
            items.append((f.stem, clean_text(lab.read_text(encoding="utf-8")), codes.astype(np.int64)))
        if not items:
            continue
        try:
            parsed = [parse_name(stem) for stem, _, _ in items]
            parsed = True
        except ValueError:
            parsed = False

        if parsed:
            turns = [Turn(stem, *p, text, codes) for (stem, text, codes), p in zip(items, parsed)]
            # (target, index): a group can span several parts of a recording (target = part)
            turns.sort(key=lambda t: (t.target, t.index))
            keys = [(t.target, t.index) for t in turns]
            if len(set(keys)) != len(keys):
                raise ValueError(f"{d}: duplicate (target, index) in the file names")
            speakers = {t.speaker for t in turns}
            if len(speakers) != 1:
                raise ValueError(f"{d}: group mixes speakers {sorted(speakers)}; use one folder per speaker")
        else:
            items.sort(key=lambda x: natural_key(x[0]))
            turns = [Turn(stem, -1, i, 0, -1, text, codes) for i, (stem, text, codes) in enumerate(items)]
        groups.append(Group(str(d), turns, parsed, str(d.relative_to(root))))

    tags = [g.tag for g in groups]
    dup = sorted({t for t in tags if tags.count(t) > 1})
    if dup:
        raise ValueError(f"several directories give the same output tag: {dup}")
    return groups


# ---------------------------------------------------------------------------
# Encoding: turns -> Fish-Speech conversation, with a per-token annotation
# ---------------------------------------------------------------------------

KIND_OTHER, KIND_TEXT, KIND_VQ = 0, 1, 2


@dataclass
class EncodedTurn:
    """Messages of one turn plus an annotation of every (unshifted) token."""

    messages: list
    kind: np.ndarray  # KIND_* per token
    pos: np.ndarray  # text token index / VQ frame index within the turn, -1 otherwise

    def __len__(self):
        return len(self.kind)


@dataclass
class Encoder:
    tokenizer: object
    num_codebooks: int = 8
    skip_text: bool = False
    system_prompt: str | None = None
    # message roles; '{speaker}' is replaced by the speaker id
    user_role: str = "user"
    assistant_role: str = "assistant"
    _len_cache: dict = field(default_factory=dict)

    def _n(self, text: str) -> int:
        if text not in self._len_cache:
            self._len_cache[text] = len(self.tokenizer.encode(text))
        return self._len_cache[text]

    def prompt(self) -> EncodedTurn:
        from fish_speech.conversation import Message, TextPart

        if not self.system_prompt:
            return EncodedTurn([], np.zeros(0, int), np.zeros(0, int))
        msg = Message(role="system", parts=[TextPart(text=self.system_prompt)], cal_loss=False)
        n = len(msg.encode(self.tokenizer).tokens)
        return EncodedTurn([msg], np.zeros(n, int), np.full(n, -1))

    def turn(self, turn: Turn) -> EncodedTurn:
        """User text message + assistant voice message."""
        import torch
        from fish_speech.conversation import Message, TextPart, VQPart

        text = SKIP_TEXT if self.skip_text else turn.text
        codes = turn.codes[: self.num_codebooks]
        user_role = self.user_role.format(speaker=turn.speaker)
        assistant_role = self.assistant_role.format(speaker=turn.speaker)
        user = Message(role=user_role, parts=[TextPart(text=text)], cal_loss=True)
        assistant = Message(
            role=assistant_role,
            parts=[TextPart(text="<|voice|>"), VQPart(codes=torch.tensor(codes).to(torch.int32))],
            cal_loss=True,
        )
        # Message.encode tokenizes each part separately: header, parts..., <|im_end|>
        n_text, n_vq, n_end = self._n(text), codes.shape[1], self._n("<|im_end|>")
        segs = [
            (KIND_OTHER, self._n(f"<|im_start|>{user_role}\n")),
            (KIND_TEXT, n_text),
            (KIND_OTHER, n_end),
            (KIND_OTHER, self._n(f"<|im_start|>{assistant_role}\n") + self._n("<|voice|>")),
            (KIND_VQ, n_vq),
            (KIND_OTHER, n_end),
        ]
        kind = np.concatenate([np.full(n, k) for k, n in segs])
        pos = np.concatenate([np.arange(n) if k != KIND_OTHER else np.full(n, -1) for k, n in segs])
        return EncodedTurn([user, assistant], kind, pos)

    def window(self, prompt: EncodedTurn, turns: list[EncodedTurn]):
        """Encode [prompt] + turns.

        Returns tokens (1+C, S), labels (1+C, S) and, per label position p (which
        predicts unshifted token p+1): local turn id (-1 = prompt), kind, pos.
        """
        import torch
        from fish_speech.conversation import CODEBOOK_PAD_TOKEN_ID, Conversation

        messages = prompt.messages + [m for t in turns for m in t.messages]
        encoded = Conversation(messages=messages).encode(tokenizer=self.tokenizer)

        tokens_raw = encoded.tokens
        C = self.num_codebooks
        tokens = torch.zeros((C + 1, len(tokens_raw)), dtype=torch.int)
        tokens[0] = tokens_raw
        vq_parts = torch.cat([p for p in encoded.vq_parts], dim=1)
        tokens[1:, encoded.vq_mask_tokens] = vq_parts
        labels = torch.full((C + 1, len(encoded.labels)), -100, dtype=torch.int)
        labels[0, :] = encoded.labels
        labels[1:, encoded.vq_mask_labels] = vq_parts
        labels[1:, -1:] = CODEBOOK_PAD_TOKEN_ID  # last position (<|im_end|>), not scored
        assert (tokens[1:, ~encoded.vq_mask_tokens] == CODEBOOK_PAD_TOKEN_ID).all()

        turn_id = np.concatenate(
            [np.full(len(prompt), -1)] + [np.full(len(t), i) for i, t in enumerate(turns)]
        )
        kind = np.concatenate([prompt.kind] + [t.kind for t in turns])
        pos = np.concatenate([prompt.pos] + [t.pos for t in turns])
        if len(kind) != tokens.shape[1] + 1:
            raise AssertionError(
                f"token bookkeeping mismatch: {len(kind)} annotated vs {tokens.shape[1] + 1} encoded"
            )
        # shift: label position p predicts token p+1
        return tokens.long(), labels.long(), turn_id[1:], kind[1:], pos[1:]


# ---------------------------------------------------------------------------
# Window planning (turn granularity)
# ---------------------------------------------------------------------------


@dataclass
class Window:
    turns: list[int]  # turn indices in the window (anchors + contiguous run)
    scored: list[int]  # turn indices scored in this window
    n_tokens: int  # model input length


def plan_windows(lengths: list[int], prompt_len: int, max_len: int, stride: int, keep_first: int = 0):
    """Split a conversation into well-formed windows (see module docstring).

    lengths: unshifted token count of each turn; the model input of a window is
    prompt_len + sum(lengths of its turns) - 1 tokens and must be <= max_len.
    """
    n = len(lengths)
    budget = max_len + 1
    csum = np.concatenate([[0], np.cumsum(lengths)])

    def size(s, e):  # tokens of anchors (first keep_first turns before s) + turns[s:e]
        a = min(keep_first, s)
        return prompt_len + csum[a] + csum[e] - csum[s]

    too_long = [i for i in range(n) if prompt_len + lengths[i] > budget]
    if too_long:
        raise ValueError(
            f"turns {too_long} alone exceed max_len={max_len} (lengths {[lengths[i] for i in too_long]})"
        )

    windows, i = [], 0
    while i < n:
        if i == 0:  # fill the first window
            e = 1
            while e < n and size(0, e + 1) <= budget:
                e += 1
        else:  # block of at most `stride` new tokens (>= 1 turn) that fits with anchors
            e = i + 1
            while e < n and csum[e + 1] - csum[i] <= stride and size(i, e + 1) <= budget:
                e += 1
        if size(i, e) > budget:
            raise ValueError(f"turn {i} does not fit next to the {keep_first} anchor turns; lower --keep-first")
        s = i
        while s > 0 and size(s - 1, e) <= budget:
            s -= 1
        turns = list(range(min(keep_first, s))) + list(range(s, e))
        windows.append(Window(turns, list(range(i, e)), int(size(s, e)) - 1))
        i = e
    return windows


# ---------------------------------------------------------------------------
# Model and surprisal
# ---------------------------------------------------------------------------


def load_model(checkpoint: Path, device: str, dtype: str, max_seq_len: int):
    import torch
    from fish_speech.models.text2semantic.llama import BaseModelArgs, DualARTransformer
    from fish_speech.tokenizer import FishTokenizer

    config = BaseModelArgs.from_pretrained(str(checkpoint / "config.json"))
    trained_len = config.max_seq_len
    if max_seq_len > trained_len:
        warnings.warn(f"max_len {max_seq_len} > training max_seq_len {trained_len} (RoPE extrapolation)")
        config.max_seq_len = max_seq_len
    tokenizer = FishTokenizer.from_pretrained(str(checkpoint))
    model = DualARTransformer(config, tokenizer)
    model.load_state_dict(torch.load(checkpoint / "model.pth", map_location="cpu", weights_only=True))
    model = model.to(device=device, dtype=getattr(torch, dtype)).eval()
    return model, tokenizer, trained_len


def word_starts(token_bytes: list[bytes]) -> np.ndarray:
    """Word index of each text token of one turn.

    A word starts at the first token, or at a token beginning with whitespace -
    unless the previous token was whitespace only (then that whitespace token
    already opened the word). Punctuation without leading whitespace stays with
    the previous word.
    """
    idx, w, prev_ws = np.zeros(len(token_bytes), int), -1, False
    for k, b in enumerate(token_bytes):
        starts_ws = b[:1].isspace()
        if k == 0 or (starts_ws and not prev_ws):
            w += 1
        idx[k] = w
        prev_ws = b.strip() == b""
    return idx


def score_group(model, enc: Encoder, group: Group, max_len: int, stride: int, keep_first: int, log=print):
    """Return (acoustic DataFrame, text DataFrame, window list) for one group."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    prompt = enc.prompt()
    enc_turns = [enc.turn(t) for t in group.turns]
    windows = plan_windows([len(t) for t in enc_turns], len(prompt), max_len, stride, keep_first)
    tok = enc.tokenizer
    C = enc.num_codebooks

    ac_rows, tx_rows, win_log = [], [], []
    for w_id, win in enumerate(windows):
        t0 = time.time()
        tokens, labels, turn_id, kind, pos = enc.window(prompt, [enc_turns[i] for i in win.turns])
        assert tokens.shape[1] == win.n_tokens, (tokens.shape, win.n_tokens)
        local_scored = np.isin(turn_id, [win.turns.index(i) for i in win.scored])
        global_turn = np.array(win.turns + [-1])[turn_id]  # turn_id -1 -> -1

        with torch.inference_mode():
            out = model(
                inp=tokens[None].to(device),
                key_padding_mask=torch.zeros(1, tokens.shape[1], dtype=torch.bool, device=device),
            )
            # --- audio: every codebook of every scored VQ frame
            p_vq = np.flatnonzero(local_scored & (kind == KIND_VQ))
            lab_vq = labels[1:, p_vq].T.to(device)  # (n, C)
            lp = F.log_softmax(out.codebook_logits[0, p_vq].float(), dim=-1)  # (n, C, V)
            s_vq = -lp.gather(-1, lab_vq[..., None])[..., 0].cpu().numpy()
            # --- text: every scored user text token
            p_tx = np.flatnonzero(local_scored & (kind == KIND_TEXT))
            lab_tx = labels[0, p_tx].to(device)
            lp = F.log_softmax(out.token_logits[0, p_tx].float(), dim=-1)
            s_tx = -lp.gather(-1, lab_tx[:, None])[:, 0].cpu().numpy()
            del out, lp

        # sanity: the scored labels are the turns' own codes
        if len(p_vq):
            own = np.stack([group.turns[global_turn[p]].codes[:C, pos[p]] for p in p_vq])
            assert (lab_vq.cpu().numpy() == own).all(), "VQ labels do not match the turn codes"

        for r, p in enumerate(p_vq):
            t = group.turns[global_turn[p]]
            ac_rows.append((t.index, pos[p], *s_vq[r], w_id, p + 1, t.target, t.name))
        tx_ids = labels[0, p_tx].numpy()
        for r, p in enumerate(p_tx):
            t = group.turns[global_turn[p]]
            tx_rows.append((t.index, pos[p], int(tx_ids[r]), s_tx[r], w_id, p + 1, t.target, t.name))

        first_ctx = int(min(p_vq.min() if len(p_vq) else 1e9, p_tx.min() if len(p_tx) else 1e9)) + 1
        win_log.append(
            dict(
                window=w_id,
                n_tokens=win.n_tokens,
                turns=[group.turns[i].index for i in win.turns],
                scored=[group.turns[i].index for i in win.scored],
                min_context_tokens=first_ctx,
                seconds=round(time.time() - t0, 2),
            )
        )
        log(
            f"  window {w_id + 1}/{len(windows)}: {win.n_tokens} tokens, turns {win.turns[0]}..{win.turns[-1]}"
            f" ({len(win.turns)}), scored {win.scored[0]}..{win.scored[-1]}, min context {first_ctx},"
            f" {time.time() - t0:.1f} s"
        )

    cb = [f"cb{c}" for c in range(C)]
    ac = pd.DataFrame(
        ac_rows, columns=["segment_index", "token_index", *cb, "window", "context_tokens", "target", "file"]
    )
    ac.insert(2, "surprisal", ac[cb].mean(axis=1))
    tx = pd.DataFrame(
        tx_rows,
        columns=["segment_index", "token_index", "token_id", "surprisal", "window", "context_tokens", "target",
                 "file"],
    )
    # word grouping and readable token strings (byte-level BPE: decode per word, not per token)
    tbytes = [tok.tkt_model.decode_single_token_bytes(int(i)) for i in tx["token_id"]]
    tx["token"] = [b.decode("utf-8", errors="replace") for b in tbytes]
    tx["word_index"] = -1
    tx["word"] = ""
    for seg, idx in tx.groupby(["target", "segment_index"]).groups.items():
        idx = np.asarray(idx)
        wi = word_starts([tbytes[i] for i in idx])
        tx.loc[idx, "word_index"] = wi
        for w in np.unique(wi):
            sel = idx[wi == w]
            tx.loc[sel, "word"] = b"".join(tbytes[i] for i in sel).decode("utf-8", errors="replace").strip()
    tx = tx[["segment_index", "token_index", "token_id", "token", "word_index", "word", "surprisal",
             "window", "context_tokens", "target", "file"]]
    return ac, tx, win_log


# ---------------------------------------------------------------------------
# Alignment (independent of the model, only needs pandas)
# ---------------------------------------------------------------------------


def align_acoustic_tokens(
    tokens: pd.DataFrame,
    metadata: pd.DataFrame,
    frame_sec: float = FRAME_SEC,
    onset_shift: float = 0.0,
    drop_after_end: bool = True,
    value_col: str = "surprisal",
    log=print,
) -> pd.DataFrame:
    """Give each acoustic (VQ) token a time.

    tokens: one row per VQ frame with 'segment_index', 'token_index' (frame index
        within the segment, 0-based) and value columns.
    metadata: one row per segment with 'segment_index', 'start', 'end' (seconds).
    onset_shift: in frames. Frame j covers [start + j*dt, start + (j+1)*dt): 0 gives
        the frame onset, 1 the frame offset.

    Returns the token rows with 'start', 'end' (segment), 'time' and 'token_value'
    (a copy of value_col), sorted by time.
    """
    meta = metadata.set_index("segment_index")[["start", "end"]]
    missing = sorted(set(tokens["segment_index"]) - set(meta.index))
    if missing:
        raise KeyError(f"segments without metadata: {missing}")
    out = tokens.join(meta, on="segment_index")
    out["time"] = out["start"] + (out["token_index"] + onset_shift) * frame_sec

    # frame count check: the codec gives floor(samples / 2048) frames
    n = out.groupby("segment_index")["token_index"].max() + 1
    expected = ((meta.loc[n.index, "end"] - meta.loc[n.index, "start"]) / frame_sec).apply(math.floor)
    bad = n[(n - expected).abs() > 1]
    if len(bad):
        log(f"  {len(bad)} segments whose frame count differs from the metadata duration by >1: "
            f"{dict(zip(bad.index[:10], zip(bad.values[:10], expected[bad.index][:10])))}")
    if drop_after_end:
        late = out["time"] >= out["end"]
        if late.any():
            log(f"  dropping {int(late.sum())} frames at/after their segment end")
        out = out[~late]
    out["token_value"] = out[value_col]
    return out.sort_values("time").reset_index(drop=True)


def normalize_word(w) -> str:
    """Lowercase, drop punctuation/brackets, keep apostrophes ('[ist]' -> 'ist', 'one,' -> 'one')."""
    if not isinstance(w, str):
        return ""
    w = unicodedata.normalize("NFC", w).lower()
    w = re.sub(r"[‘’ʼ`´]", "'", w)  # curly apostrophes -> '
    return re.sub(r"[^\w']+", "", w).strip("'")


def align_text_tokens(
    tokens: pd.DataFrame,
    metadata: pd.DataFrame | None = None,
    words: pd.DataFrame | None = None,
    tolerance: float = 0.1,
    value_col: str = "surprisal",
) -> pd.DataFrame:
    """Sum text-token surprisal into words and give the words times.

    tokens: one row per text token with 'segment_index', 'word_index', 'word' and
        value_col (as written by `extract`).
    metadata: optional, 'segment_index', 'start', 'end' -> segment times per word.
    words: optional word timings with 'word', 'start', 'end' (e.g. a forced
        alignment). Words are matched within each segment's time span by sequence
        matching of normalized words; candidates are the timed words whose
        midpoint lies in the segment's [start, end] +- tolerance s (so a
        neighbouring segment's identical word is not taken). Words still
        unmatched are then matched against unused timed words within +- 1 s.

    Returns one row per word: segment_index, word_index, word, n_tokens,
    surprisal (sum over tokens), first_token_surprisal, [segment_start,
    segment_end], [start, end, matched_word].
    """
    tokens = tokens[tokens["word_index"] >= 0]
    g = tokens.groupby(["segment_index", "word_index"], sort=True)
    out = g.agg(word=("word", "first"), n_tokens=(value_col, "size"), surprisal=(value_col, "sum"),
                first_token_surprisal=(value_col, "first")).reset_index()
    out = out[out["word"].str.strip() != ""].reset_index(drop=True)

    if metadata is None:
        if words is not None:
            raise ValueError("word timings need segment metadata (start/end) to restrict the matching")
        return out
    meta = metadata.set_index("segment_index")
    out["segment_start"] = out["segment_index"].map(meta["start"])
    out["segment_end"] = out["segment_index"].map(meta["end"])

    if words is not None:
        timed: pd.DataFrame = words.copy()
        timed["norm"] = timed["word"].map(normalize_word)
        # keep the file order: with overlapping speech, time order interleaves speakers
        timed = timed[timed["norm"] != ""].reset_index(drop=True)
        out["start"], out["end"], out["matched_word"] = np.nan, np.nan, None
        mid = (timed["start"] + timed["end"]) / 2
        used = np.zeros(len(timed), bool)
        for tol, only_unmatched in [(tolerance, False), (max(tolerance, 1.0), True)]:
            for seg, rows in out.groupby("segment_index").groups.items():
                if only_unmatched:
                    rows = rows[out.loc[rows, "start"].isna().values]
                    if not len(rows):
                        continue
                s0, s1 = meta.loc[seg, "start"], meta.loc[seg, "end"]
                cand = timed[(mid >= s0 - tol) & (mid <= s1 + tol) & (~used if only_unmatched else True)]
                a = [normalize_word(w) for w in out.loc[rows, "word"]]
                b = cand["norm"].tolist()
                for tag, i1, i2, j1, j2 in SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
                    if tag in ("equal", "replace"):
                        for k in range(min(i2 - i1, j2 - j1)):
                            r, c = rows[i1 + k], cand.index[j1 + k]
                            out.loc[r, ["start", "end"]] = cand.loc[c, ["start", "end"]].values
                            out.loc[r, "matched_word"] = cand.loc[c, "word"]
                            used[c] = True
    return out


def segment_metadata(metadata: pd.DataFrame, tokens: pd.DataFrame, tag: str) -> pd.DataFrame:
    """Rows of the --metadata table for one output tag, keyed by segment_index.

    Rows are selected by 'tag' if that column exists, and joined by 'file' (npy
    stem) if that column exists, else by 'segment_index'.
    """
    meta = metadata
    if "tag" in meta.columns:
        meta = meta[meta["tag"].astype(str) == tag]
    if "file" in meta.columns:
        per_file = tokens.drop_duplicates("file")
        if per_file["segment_index"].duplicated().any():
            raise ValueError(f"{tag}: segment_index repeats across files (several targets); "
                             "align each target separately")
        fmap = per_file.set_index("file")["segment_index"]
        meta = meta[meta["file"].astype(str).isin(fmap.index)].copy()
        meta["segment_index"] = meta["file"].astype(str).map(fmap)
    elif "segment_index" not in meta.columns:
        raise ValueError("--metadata needs a 'file' or a 'segment_index' column")
    if meta["segment_index"].duplicated().any():
        raise ValueError(f"{tag}: several metadata rows per segment; add a 'tag' or 'file' column")
    return meta


def align_tag(in_dir: Path, out_dir: Path, tag: str, metadata: pd.DataFrame, words: pd.DataFrame | None,
              onset_shift: float, tolerance: float, log=print):
    """Write acoustic_onsets_{tag}.csv and text_words_{tag}.csv for one extract output."""
    tokens = pd.read_csv(in_dir / f"acoustic_tokens_{tag}.csv", keep_default_na=False)
    meta = segment_metadata(metadata, tokens, tag)
    ac = align_acoustic_tokens(tokens, meta, onset_shift=onset_shift, log=log)
    ac.to_csv(out_dir / f"acoustic_onsets_{tag}.csv", index=False)

    f_tx = in_dir / f"text_tokens_{tag}.csv"
    if f_tx.exists():
        tx = pd.read_csv(f_tx, keep_default_na=False)
        orphan = ~tx["segment_index"].isin(meta["segment_index"])
        if orphan.any():  # text of a segment without metadata has no time
            log(f"  {int(orphan.sum())} text tokens in segments without metadata dropped")
            tx = tx[~orphan]
        if words is not None and "tag" in words.columns:
            words = words[words["tag"].astype(str) == tag]
        tx = align_text_tokens(tx, meta, words, tolerance)
        if "start" in tx:
            log(f"  words matched to timings: {tx['start'].notna().mean():.1%} of {len(tx)}")
        tx.to_csv(out_dir / f"text_words_{tag}.csv", index=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def cmd_align(args):
    in_dir, out_dir = Path(args.input), Path(args.out or args.input)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(args.metadata)
    missing = {"start", "end"} - set(metadata.columns)
    if missing:
        raise SystemExit(f"--metadata {args.metadata}: columns {sorted(missing)} missing")
    metadata = metadata.dropna(subset=["start", "end"])
    words = pd.read_csv(args.words) if args.words else None
    if words is not None and {"word", "start", "end"} - set(words.columns):
        raise SystemExit(f"--words {args.words}: needs columns word, start, end")
    tags = [f.stem.removeprefix("acoustic_tokens_") for f in sorted(in_dir.glob("acoustic_tokens_*.csv"))]
    if not tags:
        raise SystemExit(f"no acoustic_tokens_*.csv in {in_dir}")
    for tag in tags:
        print(tag)
        align_tag(in_dir, out_dir, tag, metadata, words, args.onset_shift, args.tolerance)


def cmd_extract(args):
    import torch

    missing = [f for f in ("config.json", "model.pth") if not (args.checkpoint / f).is_file()]
    if missing:
        raise SystemExit(f"checkpoint {args.checkpoint}: {', '.join(missing)} not found; pass --checkpoint <dir>")
    groups = load_groups(args.input, args.text_extension)
    if not groups:
        raise SystemExit(f"no .npy files with {args.text_extension} transcripts under {args.input}")

    if args.threads:
        torch.set_num_threads(args.threads)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, trained_len = load_model(args.checkpoint, device, args.dtype, args.max_len)
    enc = Encoder(tokenizer, model.config.num_codebooks, args.skip_text, args.system_prompt,
                  args.user_role, args.assistant_role)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    settings = dict(
        input=str(args.input), text_extension=args.text_extension, checkpoint=str(args.checkpoint),
        max_len=args.max_len, trained_max_seq_len=trained_len, stride=args.stride, keep_first=args.keep_first,
        skip_text=args.skip_text, system_prompt=args.system_prompt, user_role=args.user_role,
        assistant_role=args.assistant_role, device=device, dtype=args.dtype,
    )
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    print(json.dumps(settings, indent=2))

    for g in groups:
        n_tok = sum(len(enc.turn(t)) for t in g.turns) + len(enc.prompt())
        order = "by (target, index)" if g.parsed else "by file name"
        print(f"group {g.name} ({g.tag}): {len(g.turns)} turns sorted {order}, {n_tok} tokens")
        ac_file, tx_file = out / f"acoustic_tokens_{g.tag}.csv", out / f"text_tokens_{g.tag}.csv"
        if ac_file.exists() and tx_file.exists() and not args.overwrite:
            print("  exists, skipped")
            continue
        ac, tx, win = score_group(model, enc, g, args.max_len, args.stride, args.keep_first)
        ac.to_csv(ac_file, index=False)
        tx.to_csv(tx_file, index=False)
        (out / f"windows_{g.tag}.json").write_text(json.dumps(win, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="token surprisal with a moving context window")
    e.add_argument("--input", required=True, help="directory with .npy + transcript files (searched recursively)")
    e.add_argument("--out", required=True)
    e.add_argument("--text-extension", default=".lab")
    e.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    e.add_argument("--max-len", type=int, default=8192, help="max model input tokens per window")
    e.add_argument("--stride", type=int, default=1024, help="max new tokens scored per window (0 = one turn)")
    e.add_argument("--keep-first", type=int, default=0, help="first N turns kept in every window as anchors")
    e.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT,
                   help=f"system message before the turns (default {DEFAULT_SYSTEM_PROMPT!r}; '' = none)")
    e.add_argument("--skip-text", action="store_true", help=f"replace the text by {SKIP_TEXT} (MAS)")
    e.add_argument("--user-role", default="user", help="role of the text message, '{speaker}' = speaker id")
    e.add_argument("--assistant-role", default="assistant", help="role of the voice message")
    e.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    e.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    e.add_argument("--threads", type=int, default=0)
    e.add_argument("--overwrite", action="store_true")
    e.set_defaults(func=cmd_extract)

    a = sub.add_parser("align", help="give the tokens of an extract output times from segment times")
    a.add_argument("--in", dest="input", required=True, help="directory written by extract")
    a.add_argument("--out", default=None, help="default: same directory")
    a.add_argument("--metadata", required=True,
                   help="CSV: start, end (s) and file (npy stem) or segment_index; optional tag")
    a.add_argument("--words", default=None, help="CSV of timed words: word, start, end; optional tag")
    a.add_argument("--onset-shift", type=float, default=0.0,
                   help="frames added to the frame index (0 = frame onset, 1 = frame offset)")
    a.add_argument("--tolerance", type=float, default=0.1,
                   help="s around a segment in which timed words are matched")
    a.set_defaults(func=cmd_align)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
