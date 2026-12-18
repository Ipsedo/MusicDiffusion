# Architecture

Package `music_diffusion` (`src/music_diffusion/`): a diffusion model that synthesises music as
an STFT magnitude and instantaneous-frequency image, a CLI with three modes (`create_data`,
`model train`, `model generate`), MLflow tracking. Formulation: [`diffusion_formulation.md`](diffusion_formulation.md).
Network: [`neural_architecture.md`](neural_architecture.md). Commands: [`USAGE.md`](USAGE.md).

## Module graph

Dependencies point downwards only.

```mermaid
flowchart TD
    main["__main__ (CLI)"] --> train
    main --> generate
    main --> options
    main --> data
    train --> saver
    train --> metrics
    train --> options
    train --> data
    generate --> options
    generate --> data
    saver --> networks
    saver --> data
    options --> networks
    networks --> data
```

| module | content |
|---|---|
| `data/constants` | STFT and representation constants: `N_FFT` 1024, `STFT_STRIDE` 128, `N_VEC` 512, `SAMPLE_RATE` 16 kHz, `OUTPUT_SIZES` (512, 512), `TOP_DB` 80, magnitude statistics `MAGN_MEAN`, `MAGN_STD` and bounds `MAGN_MIN`, `MAGN_MAX`, `BIN_SIZE` $2^{-16}$ |
| `data/audio` | audio ↔ representation: `wav_to_stft`, `stft_to_magnitude_phase`, `magnitude_phase_to_wav`, `standardize_magnitude` / `destandardize_magnitude`, `create_dataset` |
| `data/primitive` | `simpson`, `trapezoid`: cumulative integration along one dimension (phase reconstruction) |
| `data/transform` | image transforms for the sample plots: `RangeChange`, `InverseRangeChange`, `ChangeType`, `ChannelMinMaxNorm` |
| `data/datasets` | `AudioDataset`: item = (reference chunk, target chunk) of the same piece |
| `networks/diffusion` | `AbstractDiffuser`: cosine noise schedule buffers, posterior mean $\tilde\mu$ |
| `networks/noiser` | `Noiser`: forward process $q(x_t \mid x_0)$, velocity target, posterior $q(x_{t-1} \mid x_t, x_0)$ |
| `networks/denoiser` | `Denoiser`: U-Net + chunk encoder, prior $p_\theta(x_{t-1} \mid x_t)$, samplers `sample` and `fast_sample` |
| `networks/unet` | `TimeUNet`: the denoising U-Net, outputs velocity and variance interpolation |
| `networks/encoder` | `ChunkEncoder`: chunk → global vector `z` |
| `networks/convolutions` | `TimeConvBlock` (conditioned residual-free block), `StrideConvBlock` (down / up), `OutChannelProj` |
| `networks/time` | `SinusoidTimeEmbedding`, `TimeToScaleShift` (FiLM), `TimeBypass` (folds the noise-level axis into the batch) |
| `networks/normalization` | `RowGroupNorm` (per-STFT-frame group norm); `PixelNorm`, `LayerNorm2d` unused |
| `networks/init` | `weights_init` |
| `networks/functions` | `select_time_scheduler`, `normal_kl_div`, `mse`, `drop_condition` |
| `networks/liquid` | `LiquidRecurrent`, `LiquidCell`: not used by the model (tests only) |
| `options` | `ModelOptions`, `TrainOptions`, `GenerateOptions` (pydantic); `ModelOptions` builds `Denoiser` and `Noiser` |
| `metrics` | `Metric`: last value and sliding-window mean of a scalar |
| `saver` | `Saver`: checkpoints and EMA samples every `save_every` steps |
| `train`, `generate` | training loop, generation procedure |

## Networks

```mermaid
classDiagram
    class AbstractDiffuser {
        <<abstract>>
        _betas, _alphas, _alphas_cum_prod, _betas_tiddle ...
        #_mu_tiddle(x_t, x_0, t) mu
    }
    class Noiser {
        forward(x_0, t) x_t, v
        posterior(x_t, x_0, t) mu, var
    }
    class Denoiser {
        encode(x_ref) z
        null_condition(batch, device) z
        forward(x_t, t, z) v_theta, var_interp
        prior(x_t, t, v_theta, var_interp) mu, var
        sample(x_T, z, guidance_scale) x_0
        fast_sample(x_T, n_steps, z, guidance_scale) x_0
    }
    class TimeUNet {
        forward(x_t, t, z) v_theta, var_interp
    }
    class ChunkEncoder {
        forward(x) z
    }
    AbstractDiffuser <|-- Noiser
    AbstractDiffuser <|-- Denoiser
    Denoiser *-- TimeUNet
    Denoiser *-- ChunkEncoder : if z_size > 0
```

Legend: `<|--` inherits, `*--` owns.

Training tensors carry a noise-level axis: `x_0` is `(B, 2, H, W)`, `t` is `(B, S)`, `x_t`,
`v` and the network outputs are `(B, S, 2, H, W)`, $S$ = `--step-batch-size` noise levels drawn
per chunk. The samplers take `(B, 2, H, W)` and add $S = 1$ themselves. `z` is `(B, z_size)`;
`z = None` means the null condition (zeros).

## Data

`create_data` turns every audio file matched by the glob into chunks
`magn_phase_{song}_{chunk}.pt`, each a `float` tensor `(2, 512, 512)`: channel 0 the magnitude,
channel 1 the instantaneous frequency, 512 frequency bins × 512 STFT frames (4.1 s). Detail of
the representation: [`diffusion_formulation.md`](diffusion_formulation.md#representation).

`AudioDataset` lists the chunk files of a folder, sorted by (song, chunk). Item `i` is
`(x_ref, x_target)`: `x_target` the chunk `i`, `x_ref` another chunk of the same song drawn
uniformly at each access (the chunk itself when the song has one chunk). Both are standardized on
load (`standardize_magnitude`).

## Flows

### Train

```mermaid
sequenceDiagram
    participant CLI as __main__
    participant T as train
    participant D as Denoiser
    participant N as Noiser
    participant S as Saver
    participant F as MLflow
    CLI->>T: ModelOptions, TrainOptions
    T->>F: set_experiment(music_diffusion), start_run(run_name), log_params
    loop epoch
        loop batch (shuffle, drop_last)
            T->>D: z = encode(x_ref), drop_condition(z, cond_dropout)
            T->>T: t ~ U{0, steps-1}, shape (B, S)
            T->>N: x_t, v = forward(x_0, t)
            T->>D: v_theta, var_interp = forward(x_t, t, z)
            T->>N: q_mu, q_var = posterior(x_t, x_0, t)
            T->>D: p_mu, p_var = prior(x_t, t, v_theta.detach(), var_interp)
            T->>T: loss = mean(mse(v, v_theta) + KL(q || p)), Adam step, EMA update
            T->>F: loss, loss_mse, loss_kl, grad_norm (step)
            T->>S: save()
        end
    end
```

Every `save_every` steps, `Saver` writes the checkpoints of save `K` and draws `--nb-samples`
single-chunk samples from the EMA denoiser with the full ancestral sampler, without condition.
Files: [`USAGE.md`](USAGE.md#outputs).

### Generate

```mermaid
sequenceDiagram
    participant CLI as __main__
    participant G as generate
    participant D as Denoiser (or its EMA copy)
    CLI->>G: ModelOptions, GenerateOptions
    G->>D: load_state_dict (ema_model.* keys when --ema)
    G->>D: x_first = sample(noise (M, 2, 512, 512), null condition)
    G->>D: z = encode(x_first)
    G->>D: x_0 = sample(noise (M, 2, 512, 512 × frames), z)
    G->>G: destandardize, magnitude_phase_to_wav → sound_i.wav
```

The second pass samples the whole piece at once: the width of the noise is `frames` chunks and
every layer of the U-Net is local along time (see [`neural_architecture.md`](neural_architecture.md)).
`sample` is the full ancestral sampler; `fast_sample` (`--fast-sample N`) the respaced one.
`guidance_scale` is not exposed by the CLI: generation runs at scale 1 (conditional only).
