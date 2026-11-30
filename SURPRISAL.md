# Token surprisal with Fish-Speech 1.5

[tools/llama/npy_surprisal.py](tools/llama/npy_surprisal.py) computes, for a set of speech segments, how surprising each token is to Fish-Speech 1.5:

- **Acoustic surprisal**: for every VQ frame, the surprisal (−log p, in nats) of each of the 8 codebooks and their mean.
- **Text surprisal**: the surprisal of every text token of the transcript, grouped into words.

It reads a folder of `.npy` codes and `.lab` transcripts directly, so you do not need to build protobuf files first. Long conversations are split into overlapping windows that fit into the model's 8192-token context.

The script has two subcommands:

- `extract` computes the surprisal. It needs the model.
- `align` gives the frames and words times, from a table of segment start and end times. It needs only pandas.

## 1. Requirements

- The `fish-speech` conda environment.
- The Fish-Speech 1.5 checkpoint in `checkpoints/fish-speech-1.5`. It contains the language model (`config.json`, `model.pth`, `tokenizer.tiktoken`, `special_tokens.json`) and the codec that encodes audio into VQ codes (`firefly-gan-vq-fsq-8x1024-21hz-generator.pth`):

  ```bash
  huggingface-cli download fishaudio/fish-speech-1.5 --local-dir checkpoints/fish-speech-1.5
  ```

Run every command below from the fish-speech root folder.

## 2. Prepare the input

Put each segment's audio next to its transcript, one folder per speaker:

```
segments/
├── 0/
│   ├── conv1_089_1_0.wav
│   ├── conv1_089_1_0.lab      <- transcript of that segment
│   ├── conv1_091_1_0.wav
│   └── conv1_091_1_0.lab
└── 1/
    └── ...
```

Encode the audio into VQ codes. This writes one `.npy` file of shape (8, n_frames) next to each audio file:

```bash
python tools/vqgan/extract_vq.py segments --num-workers 1 --batch-size 16
```

By default, `extract_vq.py` uses the codec in `checkpoints/fish-speech-1.5`.

### How the folder is read

- **Conversations.** Every folder that contains `.npy` files is one conversation, as in `tools/llama/build_dataset.py`. Each `.npy`/`.lab` pair is one turn. An `.npy` file without a transcript is skipped with a warning.
- **Transcripts** are cleaned as `build_dataset.py` does it: `{...}` and `<...>` become a space, and runs of whitespace become one space. A newline at the end of a `.lab` file therefore becomes a trailing space token. That token shows up in the text output as a word with no text, which the alignment step drops.
- **Turn order.** The order depends on the file names:

| File names | Turn order | `segment_index` | Output tag |
|---|---|---|---|
| All match `conv{c}_{index}_{target}_{speaker}` (or `rec_{c}_..._{speaker}_{target}_{index}`) | by (`target`, `index`) | the parsed `index` | `{c}_{last index}_{target}_{speaker}` |
| Anything else | by file name, with numbers in numeric order (`utt_2` before `utt_10`) | position in that order | folder path below `--input`, with `/` replaced by `__` |

With the first naming scheme, all files in a folder must belong to one speaker and no (`target`, `index`) pair may repeat; otherwise the script stops with an error.

## 3. Run

```bash
# Acoustic surprisal given the transcript (CAS)
python tools/llama/npy_surprisal.py extract --input segments --out results/CAS

# Acoustic surprisal without the transcript (MAS); the text is replaced by <|skip_text|>
python tools/llama/npy_surprisal.py extract --input segments --out results/MAS --skip-text
```

Folders whose output files already exist are skipped. Pass `--overwrite` to recompute them.

Speed: on a laptop CPU in float32, one full 8192-token window takes about 40 s, and a set of 140 segments (about 42,000 tokens) takes about 18 min per condition. A GPU (`--device cuda`, the default when one is available) is much faster. Its numbers can differ from CPU results in the last digits, so use the same device for runs you want to compare.

### Options of `extract`

| Option | Default | Meaning |
|---|---|---|
| `--input` | (required) | Folder with `.npy` + transcript files, searched recursively |
| `--out` | (required) | Output folder |
| `--text-extension` | `.lab` | Transcript file extension (e.g. `.txt`) |
| `--checkpoint` | `checkpoints/fish-speech-1.5` | Model folder |
| `--max-len` | `8192` | Maximum number of input tokens per window (the training context of Fish-Speech 1.5) |
| `--stride` | `1024` | Maximum number of new tokens scored per window after the first; `0` scores one turn per window |
| `--keep-first` | `0` | Keep the first N turns in every window as anchors |
| `--system-prompt` | `Speak out the provided text.` | System message before the turns; `''` for none |
| `--skip-text` | off | Replace every transcript by `<|skip_text|>` (MAS) |
| `--user-role`, `--assistant-role` | `user`, `assistant` | Message roles; `{speaker}` is replaced by the speaker id |
| `--device` | `cuda` if available, else `cpu` | |
| `--dtype` | `float32` | Or `bfloat16` / `float16` |
| `--threads` | `0` (PyTorch default) | CPU threads |
| `--overwrite` | off | Recompute existing outputs |

## 4. How the windows work

Each turn is encoded as in Fish-Speech training:

```
<|im_start|>system\nSpeak out the provided text.<|im_end|>     (once per window)
<|im_start|>user\n{transcript}<|im_end|>
<|im_start|>assistant\n<|voice|>{VQ frames}<|im_end|>
...
```

A conversation that fits into `--max-len` tokens is scored in one pass. A longer conversation is split into windows, like strided perplexity evaluation, but always at turn boundaries:

- **Window 0** holds as many turns from the start as fit and scores all of them.
- **Every later window** scores a block of new turns of at most `--stride` tokens (always at least one turn). It fills the rest of the budget with as many complete preceding turns as fit.

Every window is a well-formed conversation: system prompt, any anchor turns, then complete turns. Each scored token sees at least about `max_len − stride − (one turn)` tokens of context, except near the start, where there is less history. A scored token never sees more than `max_len` tokens. The `context_tokens` column and the window log show how much context each token actually had.

## 5. Output

Each conversation produces these files in `--out`, named with its tag:

**`acoustic_tokens_{tag}.csv`**: one row per VQ frame.

| Column | Meaning |
|---|---|
| `segment_index` | Segment (turn) index, see the turn-order table |
| `token_index` | Frame index within the segment (0-based) |
| `surprisal` | Mean of `cb0`..`cb7` |
| `cb0` … `cb7` | Surprisal of each codebook of this frame |
| `window` | Window in which the frame was scored |
| `context_tokens` | Number of input tokens before the frame in that window, including the system prompt |
| `target` | Third field of the file name (part of the conversation); 0 for other names |
| `file` | `.npy` file name without extension |

**`text_tokens_{tag}.csv`**: one row per transcript token.

| Column | Meaning |
|---|---|
| `segment_index`, `token_index` | Segment, and token index within its transcript |
| `token_id`, `token` | Tokenizer id and the token's text |
| `word_index`, `word` | Word the token belongs to, and that word's full text. A word starts at a token with leading whitespace; punctuation stays with the previous word |
| `surprisal` | Surprisal of the token |
| `window`, `context_tokens`, `target`, `file` | As in the acoustic file |

With `--skip-text`, the text file contains only the `<|skip_text|>` placeholder. The Fish-Speech 1.5 tokenizer has no such special token, so the placeholder is split into 8 plain-text tokens (`<`, `|`, `sk`, `ip`, `_`, `text`, `|`, `>`) per segment, all in one word. Ignore these rows.

**`windows_{tag}.json`**: one entry per window, with `n_tokens` (input length), `turns` (segment indices in the window), `scored` (segment indices scored there), `min_context_tokens` and `seconds`.

**`settings.json`**: the settings of the run.

Word surprisal is the sum of its tokens' surprisal, for example:

```python
import pandas as pd
tx = pd.read_csv("results/CAS/text_tokens_1_95_1_0.csv", keep_default_na=False)
words = tx.groupby(["segment_index", "word_index"]).agg(word=("word", "first"), surprisal=("surprisal", "sum"))
```

## 6. Timing (alignment)

The surprisal files carry no times. `align` adds them from where each segment lies in the original recording:

```bash
python tools/llama/npy_surprisal.py align --in results/CAS --metadata segments.csv --words words.csv
```

**`--metadata`** (required) is a CSV with one row per segment: `start` and `end` in seconds, and a column that says which segment the row is.

- **`file`**: the `.npy` file name without extension. This works with any naming scheme:

  ```
  file,start,end
  conv1_089_1_0,1090.634,1099.714
  conv1_091_1_0,1101.020,1105.380
  ```

- **`segment_index`** instead of `file`: matched to the `segment_index` column of the output.
- **`tag`** (optional): limits the row to the output files with that tag. You need it when the same `segment_index` appears in several conversations and you key rows by `segment_index`.

Rows for segments with no output are ignored, so one table can cover all conversations. Rows without `start` or `end` are dropped.

**`--words`** (optional) is a CSV of timed words, `word,start,end`, for example from a forced alignment. An optional `tag` column limits each word to the output files with that tag. The transcript words of each segment are matched to the timed words whose midpoint lies within the segment's span, ±`--tolerance` (default 0.1 s). Words that are still unmatched are tried again against unused timed words within ±1 s. Matching ignores case and punctuation.

`align` writes two files per tag, by default into the `--in` folder (`--out` to change it):

- **`acoustic_onsets_{tag}.csv`**: the rows of `acoustic_tokens_{tag}.csv`, sorted by time. It adds `start` and `end` (the segment's times), `time` (the frame's time) and `token_value` (a copy of `surprisal`). Frames at or after the segment end are dropped. A segment whose frame count differs from its duration by more than one frame is reported.
- **`text_words_{tag}.csv`**: one row per word, with `n_tokens`, `surprisal` (sum over the word's tokens), `first_token_surprisal`, and `segment_start`/`segment_end`. With `--words`, it also has the word's `start`, `end` and `matched_word`, left empty where no match was found.

Frame `j` of a segment gets the time `segment start + j × 2048 / 44100 s` (0.0464 s per frame), i.e. its onset. Pass `--onset-shift 1` to use frame offsets instead.
