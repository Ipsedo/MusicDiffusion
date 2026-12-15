# Premises

Audience: Claude. A **premise** names a part of the code a piece of evidence was produced under;
`stale_evidence.py` reads this table (backticked git pathspecs, glob allowed, `*` crosses `/`).
Paths are current paths; a glob is kept wide enough to also match the old names of renamed files.
`owner` has no path: the entry rests on the developer's preference, never on a measurement.

| premise | paths | covers |
|---|---|---|
| representation | `src/music_diffusion/data/audio.py` `src/music_diffusion/data/constants.py` `src/music_diffusion/data/primitive.py` `src/music_diffusion/data/transform.py` | STFT, magnitude scaling and standardisation, phase derivative, chunk size, inverse transform to audio |
| dataset | `src/music_diffusion/data/datasets.py` `src/music_diffusion/data/audio.py` | chunk files, song grouping, choice of the reference chunk |
| schedule | `src/music_diffusion/networks/diffusion.py` `src/music_diffusion/networks/noiser.py` `src/music_diffusion/networks/functions.py` | noise schedule, forward process, posterior, prediction target |
| network | `src/music_diffusion/networks/unet.py` `src/music_diffusion/networks/convolutions.py` `src/music_diffusion/networks/normalization.py` `src/music_diffusion/networks/time.py` `src/music_diffusion/networks/liquid.py` `src/music_diffusion/networks/init.py` | U-Net, blocks, normalisation, time embedding, initialisation |
| conditioning | `src/music_diffusion/networks/encoder.py` `src/music_diffusion/networks/unet.py` `src/music_diffusion/networks/functions.py` `src/music_diffusion/networks/denoiser.py` | `z` encoder, injection into the U-Net, condition dropout, null condition, guidance |
| loss | `src/music_diffusion/train.py` `src/music_diffusion/networks/functions.py` `src/music_diffusion/networks/denoiser.py` | objective terms, learned variance, optimiser, EMA, update loop |
| sampler | `src/music_diffusion/networks/denoiser.py` `src/music_diffusion/generate.py` | reverse process, clipping, sub-sampled chain, generation procedure |
| hyperparams | `src/music_diffusion/__main__.py` `src/music_diffusion/options.py` | CLI options and their defaults |
| saver | `src/music_diffusion/saver.py` | checkpoints and samples written at each save |
| probe | `.claude/skills/probe-checkpoint/scripts` | the probe instrument and its exports |
| listening | `.claude/skills/listening-test/scripts` | the listening-test instrument |
| owner | | the developer's preference or principle: never stale |
