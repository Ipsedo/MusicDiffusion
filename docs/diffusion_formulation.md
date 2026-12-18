# Diffusion formulation

What the model generates, how it is noised, what it predicts, what it is trained on and how it
samples, read in the code (`data/audio.py`, `networks/diffusion.py`, `noiser.py`, `denoiser.py`,
`train.py`, `generate.py`). Network: [`neural_architecture.md`](neural_architecture.md).
References: [1] [Ho et al. 2020](https://arxiv.org/abs/2006.11239) (DDPM),
[2] [Engel et al. 2019](https://arxiv.org/abs/1902.08710) (GANSynth),
[3] [Nichol & Dhariwal 2021](https://arxiv.org/abs/2102.09672) (Improved DDPM),
[4] [Salimans & Ho 2022](https://arxiv.org/abs/2202.00512) (velocity prediction).

## Representation

A chunk $x_0 \in \mathbb{R}^{2 \times 512 \times 512}$: channel 0 the magnitude, channel 1 the
instantaneous frequency (IF), 512 frequency bins × 512 frames.

| step | operation |
|---|---|
| audio | resampled to 16 kHz, mean of the channels (mono), min-max of the file to $[-1, 1]$ |
| STFT | Hann window 1024, hop 128 (8 ms), `normalized=True`; Nyquist bin dropped → 512 bins of 15.6 Hz, 0 to 7.98 kHz |
| magnitude | one zero frame prepended; $m_{dB} = \mathrm{clip}\big(20 \log_{10}(\lvert X \rvert / \max_{file} \lvert X \rvert + 10^{-8}),\,-80,\,0\big)$; $m = 2(m_{dB} + 80)/80 - 1 \in [-1, 1]$ |
| IF | phase $\varphi = \arg X$ unwrapped along time, one zero frame prepended, $\partial_t \varphi$ by `torch.gradient` (central differences), min-max of the file to $[-1, 1]$ |
| chunks | the first $n \bmod 512$ frames dropped, the rest split into chunks of 512 frames (4.1 s) |
| on load | $m \leftarrow (m - \mu_m)/\sigma_m$, $\mu_m = -0.5064$, $\sigma_m = 0.4303$ (constants of the training set) ⟹ $m \in [-1.147, 3.501]$; IF unchanged |

Reconstruction (`magnitude_phase_to_wav`), chunks concatenated along time: $m$ back to dB then to
linear (relative to the maximum); IF mapped from $[-1, 1]$ to $[-\pi, \pi]$, integrated along time
by Simpson's rule from 0, taken modulo $2\pi$; zero Nyquist bin restored; inverse STFT; waveform
divided by its peak.

## Forward process

Cosine schedule with offset $s = 2^{-16}$, $T$ = `--steps` (4096), indices $t \in \{0, \dots, T-1\}$:

$$f(u) = \cos^2\Big(\frac{\pi}{2} \cdot \frac{u + s}{1 + s}\Big), \qquad \beta_t = \min\Big(1 - \frac{f((t+1)/T)}{f(t/T)},\ 0.999\Big), \qquad \bar\alpha_t = \prod_{i \le t} (1 - \beta_i)$$

$$q(x_t \mid x_0) = \mathcal{N}\big(\sqrt{\bar\alpha_t}\, x_0,\ (1 - \bar\alpha_t) I\big)$$

Index 0 is already a noisy level ($\bar\alpha_0 < 1$), index $T-1$ the pure-noise one.

| index $t$ | $\bar\alpha_t$ | $\beta_t$ | $\mathrm{SNR} = \bar\alpha_t / (1 - \bar\alpha_t)$ |
|---|---|---|---|
| 0 | $1 - 1.2 \cdot 10^{-7}$ | $1.19 \cdot 10^{-7}$ | $8.4 \cdot 10^{6}$ |
| 2047 | 0.50 | $7.7 \cdot 10^{-4}$ | 1.0 |
| 4094 | $1.5 \cdot 10^{-7}$ | 0.75 | $1.5 \cdot 10^{-7}$ |
| 4095 | $1.5 \cdot 10^{-10}$ | 0.999 (clamped) | $1.5 \cdot 10^{-10}$ |

Posterior, used as the training target of the variance and as the sampler's mean:

$$q(x_{t-1} \mid x_t, x_0) = \mathcal{N}\big(\tilde\mu_t,\ \tilde\beta_t I\big), \quad \tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1 - \bar\alpha_t}\, x_0 + \frac{\sqrt{\alpha_t}\,(1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t}\, x_t, \quad \tilde\beta_t = \max\Big(\beta_t \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t},\ \tilde\beta_1\Big)$$

with $\alpha_t = 1 - \beta_t$, $\bar\alpha_{-1} = 1$. The floor $\tilde\beta_1$ replaces $\tilde\beta_0 = 0$.

## Prediction

The U-Net outputs the velocity $v_\theta$ and a variance interpolation $u_\theta$, both
$2 \times 512 \times W$:

$$v = \sqrt{\bar\alpha_t}\,\varepsilon - \sqrt{1 - \bar\alpha_t}\, x_0, \qquad \hat x_0 = \sqrt{\bar\alpha_t}\, x_t - \sqrt{1 - \bar\alpha_t}\, v_\theta$$

$$p_\theta(x_{t-1} \mid x_t, z) = \mathcal{N}\big(\tilde\mu_t(x_t, \hat x_0),\ \Sigma_\theta\big), \qquad \Sigma_\theta = \exp\big(u_\theta \log \beta_t + (1 - u_\theta) \log \tilde\beta_t\big)$$

$\hat x_0$ is clipped to $[-1.147, 3.501]$ (magnitude) and $[-1, 1]$ (IF) in the samplers only.

## Loss

Per chunk, $S$ = `--step-batch-size` levels $t \sim \mathcal{U}\{0, \dots, T-1\}$, one
$\varepsilon \sim \mathcal{N}(0, I)$ per level:

$$\mathcal{L} = \operatorname{mean}_{b, s, c, h, w}\Big[(v - v_\theta)^2 + \mathrm{KL}\big(\mathcal{N}(\tilde\mu_t, \tilde\beta_t)\ \big\|\ \mathcal{N}(\tilde\mu_t(x_t, \hat x_0(\mathrm{sg}(v_\theta))),\ \Sigma_\theta)\big)\Big]$$

$\mathrm{sg}$ = stop-gradient: the mean is trained by the first term only, the variance by the
second only. Elementwise KL of two Gaussians, in nats. No weight per noise level.

## Conditioning

$z = E_\phi(x_{ref})$, $x_{ref}$ another chunk of the same file, drawn at each access. With
probability $p$ = `--cond-dropout`, $z \leftarrow 0$ for the whole chunk. The null condition is
$z = 0$. $z$ and the embedding of $t$ modulate every U-Net block by FiLM
([`neural_architecture.md`](neural_architecture.md#conditioning)).

Classifier-free guidance, scale $w$: $v_\theta = v_\theta(x_t, t, 0) + w\,\big(v_\theta(x_t, t, z) - v_\theta(x_t, t, 0)\big)$,
$u_\theta$ from the conditional pass; $w = 1$ is a single conditional pass.

## Samplers

Ancestral (`sample`): $x \sim \mathcal{N}(0, I)$, then for $t = T-1, \dots, 0$:
$x \leftarrow \tilde\mu_t(x, \mathrm{clip}(\hat x_0)) + \sqrt{\Sigma_\theta}\,\varepsilon$, without
noise at $t = 0$.

Respaced (`fast_sample`, $N$ steps): indices $t_k$ = `linspace(0, T-1, N)` truncated to
integers; $\beta$ recomputed on the subsequence, $\beta_k = \min(1 - \bar\alpha_{t_k}/\bar\alpha_{t_{k-1}}, 0.999)$,
$\tilde\beta_k$ floored at $\tilde\beta_{k=1}$; the network receives the original index $t_k$.
Same update as the ancestral sampler.

## Generation

1. $M$ chunks $512 \times 512$ sampled with $z = 0$.
2. $z = E_\phi(\hat x_0)$ of each chunk.
3. $M$ pieces $512 \times 512F$ ($F$ = `--frames`) sampled from fresh noise, conditioned on their
   $z$, in one pass; the chunks of step 1 are not part of the output.

Samples drawn at each save during training: step 1 only.

## Deviations from the references (facts, not remedies)

- **Prediction target**: velocity [4]; [1] predicts $\varepsilon$, [3] $\varepsilon$ with a learned
  variance.
- **Schedule offset**: $s = 2^{-16}$ (one 16-bit quantisation step) instead of $0.008$ [3]. The
  first $\beta_t$ sit at float32 resolution ($2^{-23} \approx 1.19 \cdot 10^{-7}$).
- **Hybrid loss**: weight 1 on the KL term, in nats, mean over elements; [3] weights it
  $\lambda = 0.001$, uses a discretised decoder likelihood at the first step and can sample $t$
  by importance. Here the KL is used at every index, $t = 0$ included, uniform $t$.
- **Variance interpolation**: $u_\theta$ is the raw head output, not bounded; [3]'s code maps its
  output from $[-1, 1]$ to $[0, 1]$.
- **Clipping**: $\hat x_0$ clipped at sampling, not in the training loss.
- **IF scale**: [2] divides the phase difference by $\pi$; here min-max per file. The file's
  minimum and maximum are not stored: reconstruction assumes the IF spans $[-\pi, \pi]$.
- **Level**: magnitude in dB relative to the file's maximum and waveform peak-normalised at both
  ends: the absolute loudness of a file is not represented.
- **Frequency scale**: linear STFT bins, 0 to 8 kHz; [2] also uses a mel scale (IF-Mel).
- **Guidance**: `guidance_scale` is not exposed by the CLI; `generate` runs at $w = 1$.
