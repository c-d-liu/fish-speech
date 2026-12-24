"""Estimate trainer.max_steps for a number of epochs of a config's training data. CPU only, no model is loaded.

A training sequence is one speaker's consecutive clips, and speakers are drawn in proportion to their number
of clips (see fish_speech/datasets/pretrain.py). Many sequences end before max_length, so the number of steps
per epoch depends on how the clips are spread over the speakers. This draws sequences with the training
dataset itself and counts their frames:

    max_steps = epochs x training frames / (sequences per step x mean frames per sequence)

rounded up to a multiple of num_checkpoints. Files are read one at a time, in parallel:

    python tools/llama/estimate_steps.py --config-name text2semantic_finetune_de
    python tools/llama/estimate_steps.py --config-name text2semantic_finetune_de --epochs 3 \
        "train_protos=[data/emilia_de/train]"
"""

import importlib.util
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import click
import hydra
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

spec = importlib.util.spec_from_file_location(
    "train_from_scratch", Path(__file__).with_name("train_from_scratch.py")
)
train_from_scratch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_from_scratch)  # also puts the fish-speech folder on the path

from fish_speech.conversation import CODEBOOK_PAD_TOKEN_ID


def measure(args: tuple[dict, str, int, int]) -> tuple[int, int, int, float, float]:
    """Clips, groups, frames, mean frames and mean positions per sequence of one file."""

    config, file, samples, seed = args
    dataset = hydra.utils.instantiate(config, proto_files=[file])
    dataset.init_mock_data_server()
    rng = random.Random(seed)

    frames = positions = 0
    for _ in range(samples):
        tokens = dataset.augment(rng)["tokens"]
        frames += int((tokens[1] != CODEBOOK_PAD_TOKEN_ID).sum())
        positions += tokens.shape[1]

    return (
        sum(len(g.sentences) for g in dataset.groups),
        len(dataset.groups),
        sum(len(s.semantics[0].values) for g in dataset.groups for s in g.sentences),
        frames / samples,
        positions / samples,
    )


@click.command(help=__doc__.split("\n")[0])
@click.option("--config-name", default="text2semantic_pretrain")
@click.option("--epochs", default=9.0)
@click.option("--gpus", default=2, help="With batch_size and accumulate_grad_batches of the config")
@click.option("--samples", default=200, help="Sequences drawn per file")
@click.option("--workers", default=min(8, os.cpu_count() or 1))
@click.argument("overrides", nargs=-1)
def main(config_name, epochs, gpus, samples, workers, overrides):
    configs = Path(__file__).parents[2] / "fish_speech/configs"
    with initialize_config_dir(str(configs.resolve()), version_base="1.3"):
        cfg = compose(config_name, overrides=list(overrides))

    files = []
    for path in cfg.train_protos:
        found = sorted(train_from_scratch.find_protos([path]))
        if len(found) == 0:
            raise click.ClickException(f"No .protos files in {path}")
        print(f"{len(found):6d} files in {path}")
        files += found

    config = OmegaConf.to_container(cfg.train_dataset, resolve=True)
    jobs = [(config, f.as_posix(), samples, i) for i, f in enumerate(sorted(set(files)))]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(measure, jobs))

    clips = sum(r[0] for r in results)
    groups = sum(r[1] for r in results)
    frames = sum(r[2] for r in results)
    # A file is drawn in proportion to its clips
    mean_frames = sum(r[0] * r[3] for r in results) / clips
    mean_positions = sum(r[0] * r[4] for r in results) / clips

    sequences = gpus * cfg.data.batch_size * cfg.trainer.accumulate_grad_batches
    steps = epochs * frames / (sequences * mean_frames)
    max_steps = math.ceil(steps / cfg.num_checkpoints) * cfg.num_checkpoints
    hours = frames * 2048 / 44100 / 3600

    print(f"{clips:,} clips, {groups:,} speakers, {frames / 1e6:,.2f}M frames ({hours:,.1f} h)")
    print(
        f"Per sequence: {mean_positions:,.0f} positions ({mean_positions / cfg.max_length:.0%} "
        f"of {cfg.max_length}), of which {mean_frames:,.0f} frames"
    )
    print(
        f"{epochs:g} x {frames / 1e6:,.2f}M / ({sequences} x {mean_frames:,.0f}) = {steps:,.0f} steps"
    )
    print(f"max_steps: {max_steps}   (num_warmup_steps at 10%: {round(max_steps / 10, -1):.0f})")


if __name__ == "__main__":
    main()
