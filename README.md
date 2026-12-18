<div align="center">

# MusicDiffusion

[![CI](https://github.com/Ipsedo/MusicDiffusion/actions/workflows/ci.yml/badge.svg)](https://github.com/Ipsedo/MusicDiffusion/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Ipsedo/MusicDiffusion?label=release)](https://github.com/Ipsedo/MusicDiffusion/releases)
![Python](https://img.shields.io/badge/python-3.14-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
[![uv](https://img.shields.io/badge/packaging-uv-de5fe9)](https://docs.astral.sh/uv/)
[![MLflow](https://img.shields.io/badge/tracking-MLflow-0194e2)](https://mlflow.org/)

</div>

PyTorch **diffusion model that synthesises music in Fourier space**: a U-Net denoises the STFT
magnitude and instantaneous frequency of an audio chunk, conditioned on a global vector `z`
encoded from another chunk of the same piece. `create_data` / `train` / `generate` command-line
interface, MLflow experiment tracking.

## How it works

```mermaid
flowchart LR
    W["audio<br/>16 kHz mono"] --> S["STFT<br/>magnitude + inst. frequency<br/>2 × 512 × 512 (4.1 s)"]
    R["another chunk<br/>of the same piece"] --> E["chunk encoder<br/>z (32)"]
    S -->|"noise x_t"| U["U-Net<br/>predicts v and variance"]
    E -->|"FiLM"| U
    U -->|"sampler"| O["x_0 → inverse STFT<br/>→ wav"]
```

A chunk $x_0 \in \mathbb{R}^{2 \times 512 \times 512}$ (frequency bins × STFT frames) is noised by a
cosine schedule over $T = 4096$ steps:

$$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)$$

The U-Net predicts the velocity $v = \sqrt{\bar\alpha_t}\,\varepsilon - \sqrt{1 - \bar\alpha_t}\, x_0$
and interpolates the variance of the reverse step between $\beta_t$ and $\tilde\beta_t$, trained
with an MSE on $v$ plus a KL term. Since `z` is encoded from another chunk of the piece, it can
only carry what the whole piece shares: instruments, register, tempo, texture.

At generation, one chunk per piece is sampled without condition, encoded into `z`, then the whole
piece is sampled conditioned on it, in one pass: every layer of the U-Net is local along time, so
weights trained on 4.1 s chunks denoise a piece of any number of chunks.

## Features

- Magnitude (dB) and instantaneous-frequency representation, after GANSynth; any audio format
  `torchaudio` reads.
- Velocity prediction with learned variance (hybrid MSE + KL loss), cosine noise schedule.
- Ancestral sampler over the $T$ steps, or respaced sampler with any number of steps.
- Global condition `z` from a chunk encoder trained end-to-end, condition dropout for
  classifier-free guidance; `--z-size 0` gives an unconditional model.
- EMA weights, periodic checkpoints with audio samples and spectrograms, MLflow tracking of
  losses and gradient norm.
- Typed code base (mypy), pylint, pytest and pre-commit, checked in CI.

## Installation

Requires Python ≥ 3.14 and FFmpeg (for `torchcodec`).

From [PyPI](https://pypi.org/project/music_diffusion/), with pip:

```bash
pip install music_diffusion
```

or with [uv](https://docs.astral.sh/uv/), as a project dependency or as a standalone CLI:

```bash
uv add music_diffusion
uv tool install music_diffusion
```

From source (on Linux and Windows, PyTorch comes by default from the CUDA 13.0 wheel index):

```bash
git clone https://github.com/Ipsedo/MusicDiffusion.git
cd MusicDiffusion
uv sync
```

For a machine without a GPU, the CPU-only build of PyTorch is much smaller to download:

```bash
uv sync --group cpu --no-group cuda
```

The commands below run from a source checkout (`uv run music_diffusion …`); once installed from
PyPI, call `music_diffusion …` directly.

## Quick start

### Command line

Build the dataset from a folder of audio files (chunks of 4.1 s saved as tensors):

```bash
uv run music_diffusion create_data "/data/music/**/*.flac" /data/music_dataset
```

Train (model options come before the mode); point MLflow to a tracking server with
`MLFLOW_TRACKING_URI`, or let it write to its local store:

```bash
uv run music_diffusion model --cuda train piano_z32 \
    -i /data/music_dataset -o ./outputs/piano_z32
```

Generate 3 pieces of 10 chunks (≈ 41 s) from the EMA weights of save 10, with 128 sampling steps
and the model options of the training run:

```bash
uv run music_diffusion model --cuda generate \
    ./outputs/piano_z32/denoiser_ema_10.pt ./outputs/piano_z32/gen_10 \
    --ema --fast-sample 128 --frames 10 --musics 3
```

Full CLI help:

```bash
uv run music_diffusion --help
```

### Python

```python
from music_diffusion import GenerateOptions, ModelOptions, generate

model_options = ModelOptions(
    steps=4096,
    unet_channels=[(2, 16), (16, 32), (32, 48), (48, 64), (64, 96), (96, 128)],
    unet_group_norm_nums=[2, 4, 4, 8, 8, 16],
    time_size=32,
    z_size=32,
    cuda=True,
)

generate(
    model_options,
    GenerateOptions(
        denoiser_dict_state="./outputs/piano_z32/denoiser_ema_10.pt",
        ema_denoiser=True,
        output_dir="./outputs/piano_z32/gen_10",
        fast_sample=128,
        frames=10,
        musics=3,
    ),
)
```

The noiser and the denoiser are plain `torch.nn.Module`s; a training loop on random data:

```python
import torch as th

from music_diffusion.networks import Denoiser, Noiser, mse, normal_kl_div

steps = 4096
noiser = Noiser(steps)
denoiser = Denoiser(
    steps,
    time_size=32,
    unet_channels=[(2, 8), (8, 16), (16, 32)],
    unet_group_norm_nums=[2, 4, 8],
    z_size=8,
)
optim = th.optim.Adam(denoiser.parameters(), lr=1e-4)

# batch × (magnitude, inst. frequency) × frequency bins × STFT frames
x_0 = th.randn(4, 2, 64, 64)  # chunk to denoise
x_ref = th.randn(4, 2, 64, 64)  # another chunk of the same piece

for _ in range(10):
    z = denoiser.encode(x_ref)
    t = th.randint(0, steps, (4, 1))

    x_t, v = noiser(x_0, t)
    v_theta, var_interp = denoiser(x_t, t, z)

    q_mu, q_var = noiser.posterior(x_t, x_0, t)
    p_mu, p_var = denoiser.prior(x_t, t, v_theta.detach(), var_interp)
    loss = (mse(v, v_theta) + normal_kl_div(q_mu, q_var, p_mu, p_var)).mean()

    optim.zero_grad()
    loss.backward()
    optim.step()
```

## Documentation

| document | content |
|---|---|
| [`docs/USAGE.md`](https://github.com/Ipsedo/MusicDiffusion/blob/master/docs/USAGE.md) | every command, option and default, output files, logged metrics |
| [`docs/ARCHITECTURE.md`](https://github.com/Ipsedo/MusicDiffusion/blob/master/docs/ARCHITECTURE.md) | modules, classes, training and generation flows |
| [`docs/neural_architecture.md`](https://github.com/Ipsedo/MusicDiffusion/blob/master/docs/neural_architecture.md) | U-Net, chunk encoder, conditioning, tensor sizes |
| [`docs/diffusion_formulation.md`](https://github.com/Ipsedo/MusicDiffusion/blob/master/docs/diffusion_formulation.md) | representation, noise schedule, prediction, loss, samplers |
| [`docs/decisions.md`](https://github.com/Ipsedo/MusicDiffusion/blob/master/docs/decisions.md) | register of design decisions |

The notebooks in [`notebooks/`](https://github.com/Ipsedo/MusicDiffusion/tree/master/notebooks)
show the preprocessing, the noising process and the spectrograms.

## Development

```bash
uv sync
uv run pre-commit install
uv run pre-commit run --all-files   # black, isort, pycln, mypy, pylint, pytest
```

Contributions are welcome. Please open a pull request with a shape test for any new network.

## References

[1] [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), Jonathan Ho,
Ajay Jain, Pieter Abbeel — 2020

[2] [GANSynth: Adversarial Neural Audio Synthesis](https://arxiv.org/abs/1902.08710), Jesse Engel,
Kumar Krishna Agrawal, Shuo Chen, Ishaan Gulrajani, Chris Donahue, Adam Roberts — 2019

[3] [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672), Alex
Nichol, Prafulla Dhariwal — 2021

[4] [Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512),
Tim Salimans, Jonathan Ho — 2022
