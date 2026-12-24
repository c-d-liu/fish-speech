#!/bin/bash
# Audio completion in skip-text mode, training checkpoints against Fish-Speech 1.5, on SLURM, see
# checkpoint_completion.py.
#
# Run it on the login node (do not sbatch it), it checks the arguments and submits itself. Arguments are passed on
# to checkpoint_completion.py:
#
#     bash tools/llama/checkpoint_completion.sh data/emilia_en/val --runs results/emilia_en_9ep
#     bash tools/llama/checkpoint_completion.sh data/emilia_de/val --runs results/emilia_de_9ep
#     bash tools/llama/checkpoint_completion.sh data/emilia_en/val --runs results/emilia_en_9ep --target-text text
#     bash tools/llama/checkpoint_completion.sh data/emilia_en/val --kind best --num-clips 4   # a quick test first
#
# Models already generated with the same settings are skipped, so run the same command again to continue after a
# timeout or a failure. Each --target-text gets its own output folder.
#
# Settings, in the environment:
#
#     PARTITION=gpu GRES=gpu:a100:1 TIME=04:00:00 MEM=48G CPUS=4 MAIL_USER=you@example.org
#     PYTHON=/path/to/python   (default: .venv of my-dual-ar-tts, two folders up, as train_from_scratch.sh)

set -euo pipefail

export PYTHON="${PYTHON:-}"   # default: .venv of my-dual-ar-tts, two folders up
PARTITION="${PARTITION:-gpu}"
GRES="${GRES:-gpu:a100:1}"
TIME="${TIME:-04:00:00}"      # 20 clips per model, a few seconds each; 11 models for 10 spaced checkpoints
MEM="${MEM:-48G}"
CPUS="${CPUS:-4}"
MAIL_USER="${MAIL_USER:-}"    # default: the mail address SLURM has for your account

# ----------------------------------------------------------------------------
# In the job
# ----------------------------------------------------------------------------
if [[ -n "${COMPLETION_IN_JOB:-}" ]]; then
    echo "$(date '+%F %T') job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
    export PYTHONUNBUFFERED=1
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

    status=0
    "$PYTHON" tools/llama/checkpoint_completion.py "$@" || status=$?
    echo "$(date '+%F %T') checkpoint_completion.py exited with $status"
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

# Fails here, and not after waiting in the queue, on a wrong path or argument, or on results in the output folder
# that were generated with other settings. Reads the protos and the checkpoints' steps, but loads no model.
# The last line ends with the output folder
check="$("$PYTHON" tools/llama/checkpoint_completion.py "$@" --check | tee /dev/stderr | tail -n 1)"
out="${check##*output in }"

# Two jobs with the same output folder would write the same files
name="completion-$(basename "$out")"
if [[ -n "$(squeue --me --noheader --name="$name")" ]]; then
    echo "A job writing to $out is already queued or running:" >&2
    squeue --me --name="$name" >&2
    exit 1
fi

mkdir -p logs
options=(
    --job-name="$name"
    --partition="$PARTITION"
    --gres="$GRES"
    --time="$TIME"
    --mem="$MEM"
    --cpus-per-task="$CPUS"
    --chdir="$PWD"
    --output="logs/$name-%j.log"
    --mail-type=END,FAIL
    --export=ALL,COMPLETION_IN_JOB=1
)
[[ -z "$MAIL_USER" ]] || options+=(--mail-user="$MAIL_USER")

job="$(sbatch --parsable "${options[@]}" "$script" "$@")"
job="${job%%;*}"  # with several clusters, sbatch prints "id;cluster"
echo "Submitted job $job, log in logs/$name-$job.log, results in $out"
