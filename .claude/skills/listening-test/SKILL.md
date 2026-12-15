---
name: listening-test
description: A run or checkpoint must be judged, ranked or declared improved, or the developer is about to be handed audio to listen to — generation under the product's rules from fixed seeds, the same for every checkpoint compared. « est-ce que ce run est bon », « ça donne quoi à l'écoute », « lequel sonne le mieux », « génère-moi des extraits », « évalue le run », and when the developer gives a verdict on what they heard.
---

# Listening test — the verdict instrument

## Doctrine

- Only the ear judges: "good / better" rests on what generation gives to hear, and the verdict is
  the developer's (`.claude/skills/diffusion-hypothesis/method.md`).
- The test renders; the developer listens. Claude does not grade audio.
- Same seeds, same settings, one variable: two checkpoints are compared on the same noise.
- A verdict is recorded in the developer's words, the day it is given.
- Bad news first.

## The instrument

`scripts/render.py --seed N -- <product command>` runs the product's `generate` unchanged — the
generation rules of `method.md` — after seeding the generator, and writes `listening_test.json`
beside the audio: seed, command, checkpoint, weights, chain, frames, device, code state, files.
Same seed, same options and same device ⟹ the same starting noise for every checkpoint.

`<kdir>` = the run's folder in the archive, printed by
`.venv/bin/python .claude/skills/analyze-run/scripts/run_identity.py <run>`. Read that folder and
`listening_labels.md` only; anything heard on another run ⟹ sub-agent `archivist`.

## 1. Checkpoint ↔ code ↔ options

As `probe-checkpoint` §1: the model options of the run's launch command, the code of its
effective commit (a git worktree when `networks/`, `data/` or `generate.py` differ from the
working tree), `--ema` with a `denoiser_ema_K.pt`.

## 2. Render

```shell
.venv/bin/python .claude/skills/listening-test/scripts/render.py --seed <n> -- \
    model [--cuda] [<model options>] generate <checkpoint> outputs/listening/<run>_save_K_seed<n> \
    --ema --frames <f> --musics <m> [--fast-sample <steps>]
```

- One test = one settings line (weights, chain, frames, seeds) written before rendering and kept
  for every checkpoint compared. The settings the developer listens with are theirs: ask once,
  then reuse those of the last label on that run.
- A reference checkpoint is rendered with the same line: the last labelled one of the run or of
  its reference run.
- Cost grows with chain length × frames × musics, and a wide generation may not fit the GPU:
  time one frame over a short `--fast-sample` chain first and scale. That figure is the launch
  gate's and the launch line's; a render the developer asked for themself is already authorised.
- A changed chain length, weights or frame count is another test: it answers a rule-gap question
  (`method.md`), not « is this checkpoint better ».

## 3. Hand over

The chat gives the folders, one line per checkpoint, reference first, with the settings line and
nothing about what to expect. What may be reported before the developer listens is only what
needs no ear: a render that failed, a silent or clipped file, a duration that is not the one
asked.

## 4. Record

When the developer says what they heard:

- one row in `.claude/knowledge/listening_labels.md`: date, checkpoint (run, save, weights),
  code commit, settings line, their words verbatim, context — appended, never reworded, never
  deleted;
- a criterion they state (« ce que j'écoute d'abord, c'est… ») goes to the head of that file, in
  their order;
- `<kdir>/listening/save_K.md`: the manifest's conditions and the verdict; a fact that
  establishes or refutes something goes to `<kdir>/run.md` with its evidence tag
  (`on=…,listening`; skill `knowledge-audit`) and to the run's line of
  `.claude/knowledge/INDEX.md`.

An indicator that ranked the labelled checkpoints otherwise than the developer did is reported
with the label: it is the indicator that is wrong.

Rationale: φstrong-inference, φtransmission-belt, φexperiment-memory
