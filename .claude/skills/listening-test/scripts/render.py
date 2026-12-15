"""Generation under the product's rules, from a fixed seed.

Usage: render.py --seed N -- model [MODEL_ARGS] generate CHECKPOINT OUT_DIR
                 --frames N --musics N [--ema] [--fast-sample N]
Everything after `--` is the product command line, unchanged. Two checkpoints
rendered with the same seed and the same options start from the same noise.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch as th

import music_diffusion.__main__ as cli
from music_diffusion.options import GenerateOptions, ModelOptions

MANIFEST = "listening_test.json"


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


def render(seed: int, product_args: list[str]) -> Path:
    if product_args[:1] != ["model"] or "generate" not in product_args:
        raise SystemExit("expected: -- model [MODEL_ARGS] generate ...")
    generate = cli.generate
    seen: list[tuple[ModelOptions, GenerateOptions]] = []

    def seeded(model: ModelOptions, options: GenerateOptions) -> None:
        seen.append((model, options))
        th.manual_seed(seed)
        generate(model, options)

    with (
        patch.object(cli, "generate", seeded),
        patch.object(sys, "argv", ["music_diffusion", *product_args]),
    ):
        cli.main()

    model, options = seen[0]
    out_dir = Path(options.output_dir)
    manifest = {
        "instrument": "listening_test",
        "date": datetime.now().isoformat(timespec="seconds"),
        "code": code_state(),
        "seed": seed,
        "command": product_args,
        "checkpoint": options.denoiser_dict_state,
        "weights": "ema" if options.ema_denoiser else "online",
        "chain": (
            f"{options.fast_sample} sub-sampled steps"
            if options.fast_sample is not None
            else f"{model.steps} steps"
        ),
        "frames": options.frames,
        "device": "cuda" if model.cuda else "cpu",
        "files": sorted(p.name for p in out_dir.glob("sound_*.wav")),
    }
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=1))
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    words = sys.argv[1:] if argv is None else argv
    cut = words.index("--") if "--" in words else len(words)
    args = parser.parse_args(words[:cut])
    product_args = words[cut + 1 :]
    print(render(args.seed, product_args) / MANIFEST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
