---
name: compare-runs
description: Several training runs (MLflow runs of experiment music_diffusion) must be compared, or the effect of a change between runs read from their metrics. « compare A et B », « A vs B », « est-ce que le changement X a servi », « lequel est le meilleur ».
---

# Run comparison

## Doctrine

- Only the ear judges: the tables hold train-rule indicators; « bon / meilleur à l'écoute »
  belongs to skill `listening-test`.
- A comparison is worth exactly what is known about what differs.
- One variable: more than one difference is a confound, the gap goes to none of them.
- Establish facts, expose options; the developer decides.
- Run by sub-agent `comparator` in a fresh context: the caller receives the verdict and the path
  of the written comparison; the working tables stay here.

Vocabulary (confound, noise floor, structural effect):
`.claude/skills/diffusion-hypothesis/method.md`.

## Input, output

Input: two or more runs (names or MLflow ids), **reference first**, optionally the question asked
(« le conditionnement par z a-t-il servi ? »).
Output: `.claude/knowledge/comparisons/<YYYY-MM-DD>_<a>_vs_<b>[_vs_…].md`.

## One up-to-date analysis per run

A run whose `<kdir>/analysis.md` is missing or older than its last metric (the comparison script
reports it) goes through `analyze-run` first. Then read every `analysis.md`: they hold the
confirmed effective commit, the launch command, what each run tests, and known traps.

## Comparative tables

From the directory holding the MLflow store (or with `--tracking-uri`):

```shell
.venv/bin/python .claude/skills/compare-runs/scripts/compare_runs.py <ref> <run2> [<run3> …] [--points 8] [--half-width 2000] [--metrics loss_mse,loss_kl]
```

Reuses `analyze-run/scripts/md_run.py`. Prints: state and throughput of each run, estimated
effective commit, state of each `analysis.md`, signals, differing logged parameters, commits and
code diff excluding comments between the reference and each run, missing metrics, a warning when
a step is not the same amount of data, and per metric the means **at equal step** (mean ± sd, n,
in a window around each common step, up to the step reached by the least advanced run).

## Inventory of differences

For each pair:

- **parameters**: every differing logged parameter, and every differing option of the two launch
  commands (`<kdir>/run.md`) that MLflow does not log;
- **code**: the real diff between effective commits (`git diff <a> <b> -- <file>`); loss,
  schedule, network, conditioning, representation first;
- **data**: another dataset path, or the same path regenerated under another representation;
- **outside git**: uncommitted code at launch (`launch.patch`), a resumed run (state dicts given
  at launch), a reused run name or output directory;
- **metrics**: a metric whose definition changed between the commits
  (`git log -S'"<name>"' <a>..<b>`) is not comparable as is — say it.

Attribution of a confounded gap needs the isolating control run: a tactical training (training
gate, `CLAUDE.md` § Gates).

## Comparing

- **Equal step first**, when a step is the same amount of data; equal chunks seen otherwise. Stop
  at the step reached by the least advanced run; flag running runs.
- **Noise floor** (one seed per configuration): the window sd printed beside each mean bounds the
  step-to-step noise, not the run-to-run one. A gap is read only where it holds over several
  consecutive windows, and is called established only beyond a run-to-run floor that was measured
  (`method.md`).
- **Structural vs noise**: an effect mechanically imposed by the code is established by reading
  the code; a level gap between losses is established only beyond the noise floor, and only
  between runs sharing the loss definition.
- Already measured or refused on a run outside the comparison? Sub-agent `archivist`; options
  hold only levers it does not report refused.
- The metrics cannot decide and a probe can ⟹ ask to run it (`probe-checkpoint` on the matching
  saves of each run, same chunks, same seed; launch gate). What is asked is « meilleur » ⟹ the
  answer is a listening test on matching saves, and the report says so.

## Writing the comparison

English:

1. **Runs**: state, step reached, effective commit, launch command, throughput.
2. **Differences**: parameters, code (summary of the real diff), data, outside git, metrics;
   confounds.
3. **Table at equal step** of the metrics that answer the question (not every metric).
4. **Trajectories**: breaks and drifts (where each run breaks away); each break cross-read on
   every metric (`analyze-run` § Cross-reading).
5. **Verdict** per question: established / within noise / undecided, with numbers.
6. **To decide**: what it would take (step to reach, probe, listening test, control run isolating
   one variable).

Rationale: φstrong-inference, φexperiment-memory, φcontext-economics
