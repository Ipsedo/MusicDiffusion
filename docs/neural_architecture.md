# Neural architecture

The `Denoiser` owns two networks: `TimeUNet`, which predicts the velocity and the variance
interpolation of a noisy chunk, and `ChunkEncoder`, which maps a clean chunk to the global
condition `z`. What they predict and how it is used: [`diffusion_formulation.md`](diffusion_formulation.md).

Sizes below are the defaults of [`USAGE.md`](USAGE.md#model-options). Tensors are
`(channels, frequency, time)`; frequency = 512 STFT bins, time = 512 STFT frames per chunk.
$B$ is the batch size, $S$ the number of noise levels per chunk.

| network | parameters (defaults) |
|---|---|
| `TimeUNet` | 2 831 620 |
| `ChunkEncoder` | 382 304 |
| `Denoiser` | 3 213 924 |

## Inputs

| input | tensor | content |
|---|---|---|
| $x_t$ | `(B, S, 2, 512, W)` | noisy chunk: magnitude (standardized), instantaneous frequency in $[-1, 1]$; $W = 512$ at training, $512 \times$ `frames` at generation |
| $t$ | `(B, S)` long | noise level index in $[0, T-1]$ |
| $z$ | `(B, 32)` | global condition; zeros for the null condition |

The noise-level axis $S$ is folded into the batch for every convolution (`TimeBypass`,
`TimeConvBlock`): the U-Net sees $B \cdot S$ independent images.

## U-Net

```mermaid
flowchart TB
    IN["x_t<br/>2 × 512 × 512"]
    subgraph ENC["Encoder"]
        E1["TimeConvBlock 2 → 16<br/>16 × 512 × 512"] --> D1["down<br/>16 × 256 × 256"]
        D1 --> E2["TimeConvBlock 16 → 32<br/>32 × 256 × 256"] --> D2["down<br/>32 × 128 × 128"]
        D2 --> E3["TimeConvBlock 32 → 48<br/>48 × 128 × 128"] --> D3["down<br/>48 × 64 × 64"]
        D3 --> E4["TimeConvBlock 48 → 64<br/>64 × 64 × 64"] --> D4["down<br/>64 × 32 × 32"]
        D4 --> E5["TimeConvBlock 64 → 96<br/>96 × 32 × 32"] --> D5["down<br/>96 × 16 × 16"]
        D5 --> E6["TimeConvBlock 96 → 128<br/>128 × 16 × 16"] --> D6["down<br/>128 × 8 × 8"]
    end
    MID["TimeConvBlock 128 → 128<br/>128 × 8 × 8"]
    subgraph DEC["Decoder"]
        U1["up 128 × 16 × 16 ‖ E6"] --> B1["TimeConvBlock 256 → 96<br/>96 × 16 × 16"]
        B1 --> U2["up 96 × 32 × 32 ‖ E5"] --> B2["TimeConvBlock 192 → 64<br/>64 × 32 × 32"]
        B2 --> U3["up 64 × 64 × 64 ‖ E4"] --> B3["TimeConvBlock 128 → 48<br/>48 × 64 × 64"]
        B3 --> U4["up 48 × 128 × 128 ‖ E3"] --> B4["TimeConvBlock 96 → 32<br/>32 × 128 × 128"]
        B4 --> U5["up 32 × 256 × 256 ‖ E2"] --> B5["TimeConvBlock 64 → 16<br/>16 × 256 × 256"]
        B5 --> U6["up 16 × 512 × 512 ‖ E1"] --> B6["TimeConvBlock 32 → 16<br/>16 × 512 × 512"]
    end
    V["Conv 1×1 16 → 2<br/>v_θ"]
    VAR["Conv 1×1 16 → 2<br/>var_interp"]
    IN --> E1
    D6 --> MID --> U1
    B6 --> V
    B6 --> VAR
```

`‖` is a channel concatenation with the skip connection of the same resolution. Every
`TimeConvBlock` receives the condition vector $c$ (below). The last decoder stage keeps 16
channels; the two heads are unbounded linear projections.

| block | layers |
|---|---|
| `TimeConvBlock` $C_i \to C_o$ | Conv 3×3 (no bias) · RowGroupNorm · SiLU · Conv 3×3 (no bias) · RowGroupNorm · FiLM $h \leftarrow h \odot (1 + \gamma) + \beta$ · SiLU; no residual |
| down | Conv 4×4, stride 2, pad 1 (no bias) · RowGroupNorm · SiLU |
| up | ConvTranspose 4×4, stride 2, pad 1 (no bias) · RowGroupNorm · SiLU |

Groups of `RowGroupNorm` per encoder stage (block and down): 2, 4, 4, 8, 8, 16; middle block 16;
decoder stages (up and block) the same list reversed.

## Conditioning

```mermaid
flowchart LR
    T["t"] --> EMB["SinusoidTimeEmbedding<br/>table T × 32, fixed"]
    Z["z (32)"] --> CAT
    EMB --> CAT["concat<br/>c (64)"]
    CAT --> F["per TimeConvBlock:<br/>Linear 64 → 2C_o (no bias) · LayerNorm · SiLU · Linear 2C_o → 2C_o"]
    F --> G["γ, β (C_o each)<br/>broadcast over frequency × time"]
```

The noise level and `z` enter only through FiLM: one scale and one shift per channel, constant
over the whole chunk. The last `Linear` of each FiLM is zero-initialised: at initialisation every
block ignores $t$ and `z`.

## Chunk encoder

```mermaid
flowchart LR
    X["x_ref<br/>2 × 512 × 512"] --> C["6 × down<br/>2→16→32→48→64→96→128<br/>128 × 8 × 8"]
    C --> P["mean over<br/>frequency × time<br/>128"]
    P --> L["Linear 128 → 32 · LayerNorm"]
    L --> Z["z (32)"]
```

Same channels and groups as the U-Net encoder, its own weights. It reads a clean, standardized
chunk. `z` is not detached: the encoder is trained only by the denoiser's loss, through both heads.
With `--z-size 0` the encoder does not exist and `z` has size 0.

## Normalisation along time

`RowGroupNorm` normalises per STFT frame: for each group of channels and each time column, mean
and variance over the group's channels and the 512 (or fewer, after downsampling) frequency bins,
averaged with the two neighbouring columns (window 3), then a per-channel affine. No statistic
spans the whole chunk. With the convolutions, every layer of the U-Net is local along time, which
is what lets `generate` denoise a width of `frames` × 512 in one pass with weights trained on 512.
The FiLM condition, constant along time, is the only global input.

## Initialisation

| parameters | init |
|---|---|
| Conv, ConvTranspose | Kaiming normal (fan in), bias 0 |
| RowGroupNorm, LayerNorm | weight 1, bias 0 |
| FiLM first `Linear` | Xavier normal |
| FiLM last `Linear` | 0 (weight and bias) |
| other `Linear` | PyTorch default |
