---
name: diffusion-hypothesis
description: A generative problem of the model, a cause to find, an idea of a fix to test — the samples hiss, the phase sounds wrong, the piece loses its identity, a loss is flat, a regression after a good save. « pourquoi ça sonne comme ça », « quel est le vrai problème », « quelle piste », « comment vérifier que X marche », « teste mon idée », « et si on… », and before any change to the representation, network, conditioning, loss, weighting, noise schedule, prediction target, sampler, dataset or hyperparameter.
---

# Hypothesis, refuting test, the ear judges

## Doctrine

- Every claim is a hypothesis; it is worth the measurement that could refute it.
- Several rival hypotheses, and the test whose outcome differs between them (Chamberlin, Platt).
- The cheapest loop that can refute goes first.
- A remedy removes the cause: pushed to its limit, the symptom vanishes.
- One variable against a clean reference.
- Only the ear judges.
- The state of the art is a prior, not evidence: a published result holds for its data, its
  representation and its scale until measured here.
- The developer holds the idea of the solution; Claude holds its test. "Refuted" and "nothing
  found" are results, said first.

Vocabulary, loops, instruments, reading discipline: `method.md`, beside this file, read first.

## Finding the cause

1. **Pin the symptom**: what is heard or measured, on which run, save, sampler settings and seed;
   the untrained floor; the reference checkpoint under the same settings. The latest facts come
   from `analyze-run`, `probe-checkpoint`, `listening-test`, their written outputs when up to
   date. Every symptom recorded on the model is listed, not the one at hand alone.
2. **Ask the archivist**, per symptom: where it was already seen, what was measured on it, what
   was varied without moving it. A symptom present on several runs is a circle to name before any
   measurement: what was removed and never restored, which runs varied only what was left.
3. **Rival causes**, in one table: each candidate chain, the recorded symptoms it reaches, and the
   measurement whose outcome differs from its rivals'. One candidate per place the symptom can be
   born: the data, the representation and its inverse, the model under train rules, each rule gap
   (`method.md`). The boring ones are candidates too: bug, metric artefact, a checkpoint loaded
   with the wrong options, code/checkpoint mismatch. A cause that reaches every symptom outranks
   one cause per symptom.
4. **Budget**, in chat before the first launch: every launch the plan needs, summed, with its
   clock end time; the verdict that ends the investigation and the budget after which it stops
   undecided; per evaluator, the predicted effect against the standard error of the planned n —
   an evaluator whose predicted effect is under 2 standard errors is resized or replaced.
5. **Run the tests**, cheapest loop first, every free one in the same turn, the rivals side by
   side. A new or patched instrument first returns a known answer on a short case (a prediction of
   zero, an untrained model, a real chunk in place of a generated one, a placebo); that
   known-answer run is the first item of the launch question, with « stop if not met ». A probe or
   a generation shares the GPU with whatever runs on it: cost stated.
6. **Report**: per candidate, established / within noise / undecided, with counts. A refuted
   candidate leaves the next ones standing. While no chain has every link measured, the report
   ends on the next measurement of the problem.

## Testing a remedy

The remedy is the developer's: their idea, or the candidate they picked and reworded from
`idea-scout`. Claude carries it as stated.

1. **Ask the archivist** whether it, or something close, was tried: conditions, result, why it was
   dropped, whether that evidence still holds in the current code.
2. **State it whole**: the full formula or structure after the change, what it replaces, what it
   removes. A piece that touches the formulation is drawn where it plugs in, with its gradient
   path.
3. **Removal test** (`method.md`), on every recorded symptom and every population where each is
   observed: limit value, proposed value. One table.
4. **Verdict first.** Passed: the gates below. Failed: « ne supprime pas la cause », with the
   failing cells and what remains at the limit; a remedy that failed is reported, not offered as
   an option of a question. The developer decides what comes next.

| situation | gate |
|---|---|
| the remedy changes the formulation | formulation gate: the detail first, one question per piece |
| it changes a default, an option, a hyperparameter default, a dependency | behaviour gate |
| it changes a shared surface | skill `design-gate` |
| only a training can decide a remedy that passed its removal test | training gate |
| the test cannot isolate one variable | confound gate; a typed imposition is recorded in the run's `analysis.md` with the attribution lost |

## Ideas on command

The developer asks for ideas (« je sèche », « des idées », « propose des solutions »): dispatch
agent `idea-scout`. Its brief holds the musical objective (the developer's listening criteria),
every recorded symptom in the music's words, and the rules of the world (the audio, the data, the
compute, how a piece is generated and judged); it holds neither the current solution nor what was
tried. Each candidate it returns then goes to the archivist. The developer sees one figure per
candidate, with what the archivist found, picks, and says it in their own words: that statement
is the remedy to test.

## After the answer

- Build the validated pieces, and those only.
- Before a tactical training: the tree differs from the reference by the tested variable only
  (`git diff <reference effective commit> -- src`), the dataset is the reference's; name the saves
  and steps where the decision rule will be read, and hand the developer the branch and the
  command.
- When the run has data: `analyze-run`, `probe-checkpoint`, `listening-test`; apply the decision
  rule as written beforehand; the verdict, refutation included, goes into the run's folder with
  its evidence tag (skill `knowledge-audit`).

Rationale: φstrong-inference, φsystems-of-compensations, φtransmission-belt, φexperiment-memory
