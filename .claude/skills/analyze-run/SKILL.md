---
name: analyze-run
description: A training run (an MLflow run of experiment music_diffusion) or its metrics must be read — where the run stands, what happened in it, or any question answered from its loss curves (a turn, a break, a trend). « analyse le run X », « où en est le run », « regarde les courbes », « qu'est-ce qui s'est passé dans ce run », « la loss remonte », « ça correspond à quand le grad norm… », « regarde à la fin ».
---

# Run analysis

## Doctrine

- Only the ear judges: MLflow holds train-rule indicators; « bon / meilleur à l'écoute » belongs
  to skill `listening-test`.
- Establish facts, expose options; the developer decides.
- A run is read against its own code: the effective commit, not the working tree.
- All metrics are read together; a signal or a co-movement is a lead, a cause goes through
  `diffusion-hypothesis`.
- Every number carries its run and its step.

Vocabulary, noise floor, reading discipline: `.claude/skills/diffusion-hypothesis/method.md`.

## Input, output

Input: the run's name (the one given to `train`) or its MLflow id; its output directory when the
saves matter.
Output: `<kdir>/analysis.md`, a short chat summary linking the file.
`<kdir>` = the run's folder of the archive, created and printed by
`.venv/bin/python .claude/skills/analyze-run/scripts/run_identity.py <run>` on the machine that
trains, while the run is in progress: the launch command (read from the process table) and the
uncommitted diff are only capturable then. Afterwards the command is given with `--command`, and
from another machine the host with `--host`.

The MLflow store is the one of the directory the training was launched from (`mlflow.db` there);
from elsewhere every script takes `--tracking-uri sqlite:///<path>/mlflow.db`. A store that is not
on this machine is not read: ask for it, or for the script's output run over there.

## Numeric summary

From the directory holding the store:

```shell
.venv/bin/python .claude/skills/analyze-run/scripts/analyze_run.py <run> [--prev <reference_run>] [--output-dir <dir> --save-every <n>] [--json]
```

Prints: launch and last write, running or stopped, throughput in steps/h, commit at launch (the
commit MLflow tagged) and commits made during the run, the logged parameters, per metric 10 step
windows (mean, sd, n), its lowest window and the direction of its last third, automatic signals
(non-finite values, spikes over 10 × the median, a rising last third), the saves with their step,
and against `--prev` the differing parameters and the code diff **excluding comments and
whitespace**. Reading the whole history of a long run takes time: time it once and say so.

## The run's code

1. **Effective commit.** A run launched from a dirty tree runs code that is committed later: the
   script flags commits ≤ 90 min after launch as "may hold the run's code" and derives an
   estimated effective commit. Confirm it against `<kdir>/run.md` (commit at launch, `launch.patch`,
   notes). Note and git disagreeing is a finding: state it.
2. **What MLflow does not hold.** The logged parameters are a subset of the command line: the
   launch command of `<kdir>/run.md` is the reference, and an option absent from it has the
   default of `src/music_diffusion/__main__.py` at the effective commit
   (`git show <hash>:<path>`). Without the command, `save_every` and the model options are
   unknown: say so, the save ↔ step mapping and any probe rest on them.
3. **Code at the effective commit** for everything the parameters do not say: the loss and the
   update loop (`train.py`), the noise schedule and the prediction target (`networks/diffusion.py`,
   `noiser.py`), the network and the conditioning (`networks/`), the representation
   (`data/audio.py`, `data/constants.py`), what a save writes (`saver.py`).
4. **What differs from the reference run**: the real diff of the files the script lists
   (`git diff <from> <to> -- <file>`), not commit messages; the dataset path, and whether that
   dataset was regenerated. Name the change(s) under test. Several ⟹ **confounded**: say it,
   attribute nothing.

## Metrics

One point per optimiser step; step `s` has seen `(s + 1) × batch_size` chunks, each at
`step_batch_size` noise levels. Save `K` is written at step `(K + 1) × save_every − 1`. Metrics
change between commits: trust the `log_metrics` call at the effective commit.

| metric | meaning |
|---|---|
| `loss_mse` | squared error on the prediction target, mean over the batch and over noise levels drawn uniformly: the term that trains what is denoised |
| `loss_kl` | KL between the true posterior and the model's reverse step; read at the effective commit which outputs it trains |
| `loss` | their sum, the optimised quantity |
| `grad_norm` | mean over parameter tensors of each tensor's gradient norm, not the global norm |

Each point is one batch at random noise levels, unsmoothed: a single point says nothing, a window
does.

## Cross-reading

Every time the metrics are read, full analysis or ad hoc question. **Break** = a change of level
or slope of any metric beyond its window sd.

1. Overview: the window tables of the summary; list every break with its approximate step, per
   metric.
2. Each break: `… analyze_run.py <run> --at <step> [--half-width <n>]` (every metric, mean ± sd
   in five windows around the step); state which metrics co-move, which lead, which stay flat.
3. A break is dated against the saves: the samples written before and after it
   (`sample_K_ID*.wav`, `magn_phase_K_ID*.png`) are the first thing to look at and to hand to the
   developer.

## Interpreting

- Compare at equal step, and only between runs with the same `batch_size`, `step_batch_size` and
  dataset; otherwise at equal chunks seen, said as such.
- The level of a loss belongs to its definition: it does not compare across runs that change the
  schedule, the prediction target, the weighting, the number of steps or the representation.
- A flat loss is not a converged model: the mean over noise levels hides which levels still move.
  The question needs it ⟹ ask to run the probe (`probe-checkpoint`; launch gate).
- The samples of a save are generated under their own rules (`method.md`, § Save samples): they
  inform on one unconditioned frame, not on a generated piece.
- Regimes to recognise: divergence (non-finite values, `grad_norm` spikes then a loss step),
  a loss rising after a resume (optimiser or EMA state not reloaded with the weights), `loss_kl`
  dominating `loss`, a periodic pattern at the epoch length.
- Already measured, refused or ruled out on another run? Sub-agent `archivist`; options hold only
  levers it does not report refused, causes it does not report ruled out.

## Writing `<kdir>/analysis.md`

English, no filler, LaTeX for any formula:

1. **Header**: run, launch → last point, running/stopped, last step, throughput, effective commit
   (with confidence), launch command.
2. **What this run tests**: parameter + code + dataset diff against the reference run, hypothesis
   (`run.md`), confounded changes, any typed imposition by the developer.
3. **Metrics reading**: trajectory by phase, breaks, key numbers at equal step against the
   reference runs named in `run.md`.
4. **Diagnosis**: mechanisms with their evidence; separate established / within noise /
   undecided.
5. **Options** (no decision), each with its fast evaluator, and **markers**: what to watch, at
   which step, which save to probe or to listen to.

A newly established fact updates `<kdir>/run.md` (« Established facts ») and the run's line in
`.claude/knowledge/INDEX.md`.

Rationale: φstrong-inference, φexperiment-memory, φcontext-economics
