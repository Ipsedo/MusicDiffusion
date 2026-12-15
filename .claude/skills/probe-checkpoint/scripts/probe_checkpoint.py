"""Denoising error of a checkpoint by noise level, under train rules.

Usage: probe_checkpoint.py CHECKPOINT --dataset DIR [--ema] [--chunks N]
                           [--buckets N] [--batch-size N] [--seed N]
                           [--output FILE.json] -- MODEL_ARGS
MODEL_ARGS are the options given to `music_diffusion model` at training.

Per bucket of noise level and per channel, the squared error on the velocity:
with z from a reference chunk, with the null condition, and for a prediction
of zero (the floor an untrained output sits at).
"""

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Protocol

import product_cli
import torch as th

from music_diffusion.data import AudioDataset
from music_diffusion.networks import Noiser

CHANNELS = ("magnitude", "phase")


class Predictor(Protocol):
    def encode(self, x_ref: th.Tensor) -> th.Tensor: ...

    def __call__(
        self, x_t: th.Tensor, t: th.Tensor, z: th.Tensor | None = None
    ) -> tuple[th.Tensor, th.Tensor]: ...


def buckets(steps: int, nb: int) -> list[tuple[int, int]]:
    nb = min(nb, steps)
    edges = [round(steps * i / nb) for i in range(nb + 1)]
    return list(zip(edges[:-1], edges[1:]))


def spread(length: int, nb: int) -> list[int]:
    nb = min(nb, length)
    if nb == 1:
        return [0]
    return [round(i * (length - 1) / (nb - 1)) for i in range(nb)]


def per_chunk_error(target: th.Tensor, predicted: th.Tensor) -> th.Tensor:
    # (B, 1, C, H, W) -> (B, C)
    return th.pow(target - predicted, 2.0).mean(dim=(1, 3, 4))


@th.no_grad()
def probe(
    denoiser: Predictor,
    noiser: Noiser,
    batches: list[tuple[th.Tensor, th.Tensor]],
    levels: list[tuple[int, int]],
) -> list[dict[str, Any]]:
    readings: dict[tuple[int, str, str], list[float]] = {}
    for x_ref, x_0 in batches:
        z = denoiser.encode(x_ref)
        conditioned = z.size(1) > 0
        for index, (low, high) in enumerate(levels):
            t = th.randint(low, high, (x_0.size(0), 1), device=x_0.device)
            x_t, velocity = noiser(x_0, t)
            errors = {
                "floor": per_chunk_error(velocity, th.zeros_like(velocity)),
                "with_z": per_chunk_error(velocity, denoiser(x_t, t, z)[0]),
            }
            if conditioned:
                errors["null_z"] = per_chunk_error(
                    velocity, denoiser(x_t, t, None)[0]
                )
            for reading, values in errors.items():
                for channel, name in enumerate(CHANNELS):
                    readings.setdefault((index, name, reading), []).extend(
                        values[:, channel].tolist()
                    )
    rows = []
    for index, (low, high) in enumerate(levels):
        for name in CHANNELS:
            row: dict[str, Any] = {
                "t_from": low,
                "t_to": high,
                "channel": name,
            }
            for reading in ("floor", "with_z", "null_z"):
                read = readings.get((index, name, reading))
                if read is None:
                    continue
                row["n"] = len(read)
                row[reading] = mean(read)
                row[f"{reading}_se"] = pstdev(read) / math.sqrt(len(read))
            rows.append(row)
    return rows


def load_batches(
    dataset_path: str, nb_chunks: int, batch_size: int, device: str
) -> list[tuple[th.Tensor, th.Tensor]]:
    dataset = AudioDataset(dataset_path)
    pairs = [dataset[i] for i in spread(len(dataset), nb_chunks)]
    batches = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        batches.append(
            (
                th.stack([ref for ref, _ in chunk]).to(device),
                th.stack([target for _, target in chunk]).to(device),
            )
        )
    return batches


def code_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "--short=8", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--", ":/src")),
    }


def print_rows(rows: list[dict[str, Any]]) -> None:
    def cell(row: dict[str, Any], key: str) -> str:
        if key not in row:
            return "-"
        return f"{row[key]:.4g} ± {row[key + '_se']:.2g}"

    header = ("noise level", "channel", "n", "floor", "with z", "null z")
    lines = [header] + [
        (
            f"[{row['t_from']}, {row['t_to']})",
            row["channel"],
            str(row["n"]),
            cell(row, "floor"),
            cell(row, "with_z"),
            cell(row, "null_z"),
        )
        for row in rows
    ]
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    for line in lines:
        print("  ".join(c.rjust(w) for c, w in zip(line, widths)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--chunks", type=int, default=32)
    parser.add_argument("--buckets", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output")
    own_args, model_args = product_cli.split_args(argv)
    args = parser.parse_args(own_args)

    options = product_cli.model_options(model_args)
    device = "cuda" if options.cuda else "cpu"
    denoiser = product_cli.load_denoiser(options, args.checkpoint, args.ema)
    noiser = options.new_noiser().to(device)

    th.manual_seed(args.seed)
    batches = load_batches(args.dataset, args.chunks, args.batch_size, device)
    rows = probe(
        denoiser, noiser, batches, buckets(options.steps, args.buckets)
    )

    print_rows(rows)
    if args.output:
        report = {
            "instrument": "probe_checkpoint",
            "date": datetime.now().isoformat(timespec="seconds"),
            "code": code_state(),
            "checkpoint": args.checkpoint,
            "weights": "ema" if args.ema else "online",
            "dataset": args.dataset,
            "chunks": sum(x_0.size(0) for _, x_0 in batches),
            "seed": args.seed,
            "model_args": model_args,
            "unit": "mean squared error on the velocity, ± standard error",
            "rows": rows,
        }
        Path(args.output).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
