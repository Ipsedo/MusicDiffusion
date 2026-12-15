# Experimental method — vocabulary, instruments, reading

Reference of skill `diffusion-hypothesis` and of the instrument skills (`analyze-run`,
`probe-checkpoint`, `listening-test`, `compare-runs`).

## Vocabulary

- **Symptom**: an observed behaviour of a metric (MLflow metric, probe reading) with its run and
  step, or of a sample (heard, or seen on its spectrogram) with its save and sampler settings.
- **Cause**: a mechanism in the code or in the formulation that produces the symptom, named as a
  causal chain whose every link is measured. Until then it is a **lead** (« piste »), and the
  unmeasured link is named.
- **Hypothesis**: `cause ⟹ symptom`, stated so that a measurement can contradict it.
- **Evaluator**: the measurement that decides a hypothesis or a remedy: metric, population (which
  chunks, noise levels, checkpoints, seeds), prediction if true, prediction if false, noise floor,
  cost.
- **Fast evaluator**: an evaluator that needs no training.
- **Remedy**: a change that removes the cause, established by the removal test. A change that only
  moves the symptom is a compensation (rule `compensation`).
- **Removal test**: the remedy's fast evaluator, read on every population where the symptom is
  observed, beyond a noise floor written before the reading:
  1. at the **limit value** — the change pushed to its extreme (a weight at 0 or $\infty$, the
     whole chain instead of a sub-sampled one, the oracle version of the piece: the true $x_0$,
     the `z` of a real chunk, the dataset's own audio through the representation) — the symptom is
     gone;
  2. at the **proposed value**, wherever the evaluator can be computed there, the effect holds.

  The limit failing means the knob is not the cause: the cause is what remains at the limit, and
  the next step is its measurement.
- **Tactical training**: a training launched to decide a remedy, whatever its length (training
  gate).
- **Confound**: two or more differences between the compared conditions: several code changes,
  code and parameters, another dataset or the same one regenerated, another model size, a resumed
  run, uncommitted code, a redefined metric, a reused run name; for samples, other weights, chain
  length, frames or seed (confound gate).
- **Noise floor**: variability between identical configurations — between two trainings (one seed
  per run), and for anything read on samples, between two seeds of one checkpoint. None is
  recorded yet: a gap is read against a floor measured for it, on the same instrument, and that
  floor goes to the archive with the reading.
- **Untrained floor**: the reading of a prediction that says nothing — a velocity of zero for the
  probe, the checkpoint before training for a sample; the reference for "has it learned".
- **Structural effect**: imposed mechanically by the code, established by reading the code.
  Everything else must beat the noise floor.
- **Train rules**: what the loss sees (`train.py`). A real chunk of the training width, one noise
  level drawn uniformly, a single denoising prediction from the true noised chunk, `z` encoded
  from another real chunk of the same piece and dropped with probability `cond_dropout`, the
  online weights.
- **Generation rules**: what `generate` does. The given weights (EMA with `--ema`), the whole
  chain from pure noise where every step starts from the model's own previous output — every step,
  or `--fast-sample n` of them — with $x_0$ clipped at each step; `z` encoded from a first frame
  the model itself generated without condition; a width of `frames` training widths denoised at
  once; then the inverse of the representation down to a peak-normalised wav.
- **Save samples**: what `Saver` writes at each save — EMA weights, the whole chain, one frame, no
  condition. A third rule set: it exercises neither `z` nor a width beyond the training one.
- **Rule gap**: whatever generation rules ask of the model that train rules never showed it — its
  own errors as input along the chain, a sub-sampled chain, a `z` from a generated frame, a wider
  input. A model can be good under train rules and bad through any of these; each is measured by
  changing that one rule.
- **Listening test**: the measurement under generation rules, from fixed seeds (skill
  `listening-test`).
- **Listening criteria**: what the developer listens for, in their words and their order, at the
  head of `.claude/knowledge/listening_labels.md` from the day they state them.
- **Listening label**: the developer's verdict after listening to a checkpoint, the ground truth,
  recorded in `listening_labels.md` the day it is given. Any automatic reading of generated audio
  must rank the labelled checkpoints as the developer did; a label it misranks means the
  instrument is wrong, and the instrument is fixed before any further verdict.
- **Indicator**: a gap on a train-rule metric (MLflow losses, the probe's error by noise level) or
  on an intermediate quantity (a statistic of generated tensors, a distance to the dataset).
  Reported as « indicateur, effet à l'écoute non mesuré ».

## The loops, cheapest first

```
 algebra on tensors already saved         seconds     free
 offline reading of MLflow and exports    < 1 min     free
 probe on a checkpoint                    minutes     launch gate
 listening test (a generation)            minutes+    launch gate
 disposable smoke run (does it run)       minutes     free, scratchpad, never a result
 tactical training                        hours+      training gate, the developer launches
 the developer listening                  —           the verdict
```

A hypothesis is sent to the cheapest loop whose outcome can refute it. A scope limit of a fast
evaluator (one checkpoint, a few chunks, a model not retrained) is stated with its verdict.

## Instruments

- error by noise level and by channel (magnitude, phase), against the untrained floor: a global
  mean hides where the model fails (`probe-checkpoint`);
- use of the condition: the same error with `z` and with the null condition, by noise level;
- one-step reading: $\hat{x}_0$ predicted in one step from a real chunk noised at a chosen level,
  heard or seen — the model's error without the chain's;
- one rule changed at generation, checkpoint and seed fixed: whole chain against sub-sampled, EMA
  against online weights, `z` of a real chunk against `z` of the generated first frame, one frame
  against several;
- ceiling of the representation: a dataset chunk taken back to audio by the inverse transform
  alone — what a perfect model would give to hear;
- statistics of generated tensors against the dataset's: level per frequency band, distribution
  of the phase channel, share of values at the clip bounds;
- an intervention at inference (a channel replaced by the real one, a clamp, an ablation, a
  weight swap) separates two causes named beforehand: announced as « diagnostic jetable, pas un
  remède », with the cause each outcome supports;
- trajectory across saves.

Measurement code lives with the skills' scripts (`.claude/skills/*/scripts/`), outside the
package; an instrument that needs a member the package does not expose is a shared-surface gate.

## Reading discipline

- Compare at equal step between runs whose step is the same amount of data; within the step
  reached by the least advanced run.
- A loss is compared only within one definition of it: not across schedules, prediction targets,
  weightings, numbers of steps or representations. Across them, the probe's error is compared to
  its own floor, and the samples are listened to.
- A gap read on samples holds over several seeds and several saves; one sample proves nothing.
- The code that matters is the code of the run (effective commit). A checkpoint does not carry
  its architecture: it is loaded with the model options of its launch command.
- Every quantitative statement carries its run and step; every statement about a sample its save,
  weights, chain length, frames and seed.
- Artefacts ruled out first: a metric redefined between commits; a single unsmoothed point; EMA
  weights lagging the online ones early in a run; a save sample taken for a generated piece; peak
  normalisation hiding the level; a defect of the representation's inverse taken for a model
  error; a checkpoint loaded with other model options than its own.
- A reading of a listening test is a prediction of the developer's verdict, stated as such,
  against a reference checkpoint rendered the same way. Anything worse than the reference opens
  the report.

Rationale: φstrong-inference, φsystems-of-compensations
