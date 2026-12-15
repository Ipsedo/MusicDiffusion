---
name: probe-checkpoint
description: A checkpoint (denoiser_K.pt / denoiser_ema_K.pt) must be measured under train rules without training — where along the noise levels the model fails, on which channel, whether it uses the condition z, how it moved across saves. « sonde le checkpoint », « à quels niveaux de bruit il se trompe », « est-ce qu'il utilise z », « magnitude ou phase », « compare les saves 10 et 20 », and when a flat loss must be opened up.
---

# Checkpoint probe — the denoising error, by noise level

## Doctrine

- The probe reads train rules: an indicator. It can refute a cause; it does not say a checkpoint
  sounds good (`.claude/skills/diffusion-hypothesis/method.md`).
- A reading is its conditions: checkpoint, weights, chunks, seed, code.
- The floor first: an error is read against the untrained floor of the same row, never alone.
- Same chunks, same seed, or no comparison.

## The instrument

`scripts/probe_checkpoint.py` loads a checkpoint with the product's own classes and, on chunks
spread over the whole dataset, noises each real chunk at one level per bucket and compares the
predicted velocity to the true one. Per bucket of noise level and per channel (magnitude, phase),
the mean squared error ± its standard error over chunks:

| column | prediction | reads |
|---|---|---|
| `floor` | zero | the untrained floor: what an output that says nothing costs at that level |
| `with z` | the model, `z` from another chunk of the same piece | the model under train rules |
| `null z` | the model, null condition | what the model does without the identity; `null z − with z` is what `z` buys |

Low noise levels are the first buckets (fine detail), high ones the last (global structure). The
levels are drawn uniformly inside a bucket, as in training.

## 1. Checkpoint ↔ code ↔ options

A checkpoint carries neither its architecture nor its code.

- **Model options**: those of the run's launch command (`<kdir>/run.md`), passed after `--`
  exactly as they were given to `music_diffusion model`; an option absent from the command takes
  the default of the checked-out code. No command recorded ⟹ ask the developer for it; a
  `load_state_dict` error is the proof of a wrong option, a silent success is not the proof of a
  right one.
- **Code**: the probe runs the working tree's `music_diffusion`. A run whose effective commit
  differs from it on `networks/` or `data/` is probed in a git worktree at that commit
  (`PYTHONPATH=<worktree>/src`), removed afterwards.
- **Dataset**: the run's own (`input_dataset`), regenerated if its format is older than the code;
  another dataset is another population, said as such.

## 2. Launch

```shell
.venv/bin/python .claude/skills/probe-checkpoint/scripts/probe_checkpoint.py <checkpoint> \
    --dataset <dir> [--ema] [--chunks 32] [--buckets 8] [--batch-size 2] [--seed 0] \
    --output <dir>/probe_save_K.json -- [--cuda] [<model options>]
```

- `--ema` for a `denoiser_ema_K.pt`, nothing for a `denoiser_K.pt`: generation uses the former,
  the loss was computed on the latter.
- Cost: one U-Net pass per chunk, bucket and column. Time 2 chunks × 2 buckets first and scale:
  that figure is the launch gate's (`CLAUDE.md` § Gates) and the launch line's
  (`.claude/rules/answers.md`). `--cuda` shares the GPU with whatever runs on it.
- Raw output (`--output`) goes beside the checkpoint or under `outputs/`, never in the archive.

A new or changed reading first returns its known answer: the untrained checkpoint, or a prediction
of zero, sits on the floor.

## 3. Read

- Row by row against `floor`: `with z / floor` near 1 at a level means nothing is learned there;
  the ratio is compared across levels and channels, not the raw error (the floor itself moves with
  the level).
- A gap smaller than 2 standard errors of its row is within noise: more chunks, or no claim.
- `null z` against `with z`: equal within noise at every level ⟹ the condition is not used under
  train rules; the gap is expected where global structure is decided. What `z` does at generation
  is another question (`method.md`, § Rule gap).
- EMA against online weights of the same save, magnitude against phase, one save against another:
  each is one comparison, same chunks and seed, one variable.
- Across saves: the same command per save, one table per channel (rows = buckets, columns =
  saves); a level that stopped moving while others still fall is a finding.
- The probe says where the one-step error sits. Whether it is heard is the listening test's.

## 4. Write

`<kdir>/probes/save_K.md` (`<kdir>`: `analyze-run`), English: the command, the code state and
conditions from the JSON report, the table, then established / within noise / undecided. A fact
that refutes, establishes or rules out something goes to `<kdir>/run.md` with its evidence tag
(`on=…,probe`; skill `knowledge-audit`) and to the run's line of `.claude/knowledge/INDEX.md`.

Rationale: φstrong-inference, φexperiment-memory
