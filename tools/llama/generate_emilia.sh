#!/bin/bash
# Generate one-shot Emilia samples on SLURM, see generate_emilia.py.
#
# Run it on the login node (do not sbatch it), it checks the paths and the clips and submits itself.
# Arguments are passed on to generate_emilia.py:
#
#     bash tools/llama/generate_emilia.sh --run results/emilia_en_9ep
#     DATASET=emilia_de bash tools/llama/generate_emilia.sh --run results/emilia_de_9ep
#     bash tools/llama/generate_emilia.sh --run results/emilia_en_9ep --num-speakers 20 \
#         -c results/emilia_en_9ep/checkpoints/best/step_000009250.ckpt
#
# Settings, in the environment:
#
#     DATASET=emilia_en   the clips: a folder in data/, or a path, with the split subfolders of .protos files.
#                         Samples of another dataset than emilia_en go to <run>/samples_<name>
#     PARTITION=gpu GRES=gpu:a100:1 TIME=04:00:00 MEM=48G CPUS=4 MAIL_USER=you@example.org
#     PYTHON=/path/to/python   (default: .venv of my-dual-ar-tts, two folders up, as train_from_scratch.sh)

set -euo pipefail

export PYTHON="${PYTHON:-}"   # default: .venv of my-dual-ar-tts, two folders up
DATASET="${DATASET:-emilia_en}"
PARTITION="${PARTITION:-gpu}"
GRES="${GRES:-gpu:a100:1}"
TIME="${TIME:-04:00:00}"      # about 5-15 s per clip and checkpoint on an A100
MEM="${MEM:-48G}"
CPUS="${CPUS:-4}"
MAIL_USER="${MAIL_USER:-}"    # default: the mail address SLURM has for your account

# ----------------------------------------------------------------------------
# In the job
# ----------------------------------------------------------------------------
if [[ -n "${GENERATE_IN_JOB:-}" ]]; then
    echo "$(date '+%F %T') job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
    export PYTHONUNBUFFERED=1
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

    status=0
    "$PYTHON" tools/llama/generate_emilia.py "$@" || status=$?
    echo "$(date '+%F %T') generation exited with $status"
    exit "$status"
fi

# ----------------------------------------------------------------------------
# On the login node: check and submit
# ----------------------------------------------------------------------------
script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
cd "$(dirname "$script")/../.."

if [[ -z "$PYTHON" ]]; then
    PYTHON="$(cd ../.. && pwd)/.venv/bin/python"
fi
if [[ ! -x "$PYTHON" ]]; then
    echo "No Python at $PYTHON, set PYTHON" >&2
    exit 1
fi

# DATASET is a folder in data/, or a path. A --data in the arguments is used instead
if [[ " $* " != *" --data "* && " $* " != *" --data="* ]]; then
    data="$DATASET"
    [[ -d "$data" ]] || data="data/$DATASET"
    if [[ ! -d "$data" ]]; then
        echo "No dataset $DATASET: neither $DATASET nor data/$DATASET is a folder" >&2
        exit 1
    fi
    set -- --data "$data" "$@"
fi

# Fails here, and not after waiting in the queue, on a wrong path or argument. Reads the protos, but loads no model
"$PYTHON" tools/llama/generate_emilia.py "$@" --check

mkdir -p logs
options=(
    --job-name=generate-emilia
    --partition="$PARTITION"
    --gres="$GRES"
    --time="$TIME"
    --mem="$MEM"
    --cpus-per-task="$CPUS"
    --chdir="$PWD"
    --output="logs/generate-emilia-%j.log"
    --mail-type=END,FAIL
    --export=ALL,GENERATE_IN_JOB=1
)
[[ -z "$MAIL_USER" ]] || options+=(--mail-user="$MAIL_USER")

job="$(sbatch --parsable "${options[@]}" "$script" "$@")"
job="${job%%;*}"  # with several clusters, sbatch prints "id;cluster"
echo "Submitted job $job, log in logs/generate-emilia-$job.log"
