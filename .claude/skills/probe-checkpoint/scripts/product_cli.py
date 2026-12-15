"""The product's own command line, read without running it."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch as th

import music_diffusion.__main__ as cli
from music_diffusion.networks import Denoiser
from music_diffusion.options import GenerateOptions, ModelOptions

EMA_PREFIX = "ema_model."


def split_args(argv: list[str] | None) -> tuple[list[str], list[str]]:
    # the instrument's own arguments, then the product's after `--`
    words = sys.argv[1:] if argv is None else argv
    if "--" not in words:
        return words, []
    cut = words.index("--")
    return words[:cut], words[cut + 1 :]


def model_options(model_args: list[str]) -> ModelOptions:
    # the options of `music_diffusion model`, with the product's defaults
    captured: list[ModelOptions] = []

    def capture(options: ModelOptions, _: GenerateOptions) -> None:
        captured.append(options)

    argv = ["music_diffusion", "model", *model_args, "generate", "-", "-"]
    argv += ["--frames", "1", "--musics", "1"]
    with (
        patch.object(cli, "generate", capture),
        patch.object(sys, "argv", argv),
    ):
        cli.main()
    return captured[0]


def load_denoiser(
    options: ModelOptions, checkpoint: Path | str, ema: bool
) -> Denoiser:
    device = "cuda" if options.cuda else "cpu"
    state = th.load(checkpoint, map_location=device)
    if ema:
        state = {
            key[len(EMA_PREFIX) :]: value
            for key, value in state.items()
            if key.startswith(EMA_PREFIX)
        }
    denoiser = options.new_denoiser()
    denoiser.load_state_dict(state)
    denoiser.eval()
    return denoiser.to(device)
