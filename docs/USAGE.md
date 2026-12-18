# Usage

Code layout: [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Install

```shell
git clone https://github.com/Ipsedo/MusicDiffusion.git
cd MusicDiffusion
uv sync
```

Python ≥ 3.14. On Linux and Windows, `torch`, `torchaudio`, `torchvision` and `torchcodec` come
from a PyTorch index chosen by a dependency group of `pyproject.toml`: `cuda` (CUDA 13.0, the
default) or `cpu`, the CPU-only build, much smaller to download:

```shell
uv sync --group cpu --no-group cuda
```

The entry point is
`python -m music_diffusion` or the `music_diffusion` script, inside the `uv` environment
(`uv run …` or `.venv/bin/…`).

## Tracking

`train` logs to MLflow, experiment `music_diffusion`, run name = `run_name`. Without
`MLFLOW_TRACKING_URI`, MLflow writes to its local default store.

## Create the dataset

```shell
uv run python -m music_diffusion create_data "/path/to/music/**/*.flac" /path/to/dataset
```

| argument | description |
|---|---|
| `music_glob_path` | glob of the audio files (recursive `**` allowed); any format `torchaudio` reads |
| `output_dir` | created if missing; receives `magn_phase_{song}_{chunk}.pt` |

A file shorter than 512 STFT frames (≈ 4.1 s) is skipped.

## Train

```shell
uv run python -m music_diffusion model [model options] train <run_name> \
    -i /path/to/dataset -o /path/to/train_output [train options]
```

Model options come before `train`. Example:

```shell
uv run python -m music_diffusion model --cuda train piano_z32 \
    -i /data/piano_dataset -o outputs/piano_z32
```

Resuming: pass the four state dicts of the same save (`--denoiser-state-dict`,
`--ema-state-dict`, `--noiser-state-dict`, `--optim-state-dict`). Save numbering restarts at
0: in the same output directory, the earlier saves are overwritten.

## Generate

```shell
uv run python -m music_diffusion model [model options] generate <checkpoint> <output_dir> \
    --frames F --musics M [--ema] [--fast-sample N]
```

Example: 3 pieces of 10 chunks (≈ 41 s), EMA weights of save 10, 128 sampling steps:

```shell
uv run python -m music_diffusion model --cuda generate \
    outputs/piano_z32/denoiser_ema_10.pt outputs/piano_z32/gen_10 \
    --ema --fast-sample 128 --frames 10 --musics 3
```

The model options must be those of the training run. `--ema` expects a `denoiser_ema_K.pt`
file; without it, a `denoiser_K.pt`.

## Model options

| option | default | description |
|---|---|---|
| `--steps` | `4096` | diffusion steps $T$ |
| `--unet-channels` | `[(2, 16), (16, 32), (32, 48), (48, 64), (64, 96), (96, 128)]` | `(in, out)` channels per U-Net stage, chained; first `in` = 2 (magnitude, instantaneous frequency) |
| `--unet-group-norm-nums` | `[2, 4, 4, 8, 8, 16]` | groups of `RowGroupNorm` per stage, one per `--unet-channels` entry |
| `--time-size` | `32` | size of the noise-level embedding |
| `--z-size` | `32` | size of the global condition `z`; `0` removes the chunk encoder |
| `--cuda` | off | run on CUDA |

## Train options

| option | default | description |
|---|---|---|
| `run_name` | required | MLflow run name |
| `-i`, `--input-dataset` | required | folder written by `create_data` |
| `-o`, `--output-dir` | required | checkpoints and samples, created if missing |
| `--batch-size` | `12` | chunks per batch (`drop_last`) |
| `--step-batch-size` | `1` | noise levels drawn per chunk |
| `--epochs` | `1000` | epochs |
| `--learning-rate` | `1e-4` | Adam learning rate |
| `--cond-dropout` | `0.1` | probability to replace `z` by zeros, per chunk |
| `--metric-window` | `64` | window of the smoothed metrics shown in the progress bar |
| `--save-every` | `16384` | checkpoint period, in optimiser steps |
| `--nb-samples` | `2` | samples drawn at each save |
| `--denoiser-state-dict` | none | resume: `denoiser_K.pt` |
| `--ema-state-dict` | none | resume: `denoiser_ema_K.pt` |
| `--noiser-state-dict` | none | resume: `noiser_K.pt` |
| `--optim-state-dict` | none | resume: `denoiser_optim_K.pt` |

DataLoader workers: 6, fixed.

## Generate options

| option | default | description |
|---|---|---|
| `denoiser_dict_state` | required | checkpoint `denoiser_K.pt` or `denoiser_ema_K.pt` |
| `output_dir` | required | created if missing; receives `sound_{i}.wav` |
| `--frames` | required | length of each piece, in chunks of 512 STFT frames (4.1 s) |
| `--musics` | required | number of pieces |
| `--ema` | off | load the `ema_model.*` weights of a `denoiser_ema_K.pt` |
| `--fast-sample` | none | respaced sampler with this number of steps; full $T$-step sampler otherwise |

## Outputs

Training output directory, save `K` (from 0), every `--save-every` steps:

| file | content |
|---|---|
| `noiser.txt`, `denoiser.txt` | module repr, written once |
| `denoiser_K.pt` | denoiser state dict (U-Net + chunk encoder) |
| `denoiser_ema_K.pt` | `ema_pytorch.EMA` state dict: `ema_model.*` and `online_model.*` |
| `denoiser_optim_K.pt` | Adam state dict |
| `noiser_K.pt` | noise schedule buffers |
| `magn_phase_K.pt` | the samples, destandardized, `(nb_samples, 2, 512, 512)` |
| `magn_phase_K_ID{i}.png` | magnitude and instantaneous frequency of sample `i` |
| `sample_K_ID{i}.wav` | sample `i`, 16 kHz mono |

Save samples: one chunk each, EMA weights, full $T$-step sampler, no condition.

## Logged metrics

Every optimiser step, value of the last batch:

| metric | description |
|---|---|
| `loss` | `loss_mse + loss_kl` |
| `loss_mse` | mean squared error on the velocity, mean over elements |
| `loss_kl` | KL between the true posterior and the model's Gaussian, mean over elements; trains the variance only |
| `grad_norm` | mean over parameters of the gradient norm (no clipping) |

Params: `batch_size`, `step_batch_size`, `learning_rate`, `epochs`, `steps`, `time_size`,
`z_size`, `cond_dropout`, `unet_channels`, `input_dataset`.

## Checks

```shell
uv run pre-commit run --all-files
```

Whitespace and file checks, black, pycln, isort, mypy, pylint, pytest.
