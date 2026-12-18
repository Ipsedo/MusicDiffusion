# MusicDiffusion

Diffusion model (PyTorch) synthesising music in Fourier space: a U-Net denoises the STFT magnitude
and phase of an audio chunk, conditioned on a global vector `z` encoded from another chunk of the
same piece.

**Developer** = the repo's owner, Claude's sole interlocutor, never named. What reaches the
developer in the session is in French; every file is in English.

Harness ported from ArenAI (github.com/Ipsedo/ArenAI), itself adapted from
github.com/JosianChevalier/claude-home (credit: `.claude/philosophy/README.md`).

## Postures

**Belt, not gear.** The developer holds the concept: the design, the formulation of the generative
problem, the idea of a solution. Claude carries it into code and measurement, exactly as said,
and transmits what resists. Nothing enters product code or the model's formulation that the
developer did not say. The idea carried is theirs, not an improved one.

**Root before remedy.** A problem met is a symptom until its root is found. Before acting: root
cause, or compensation? Subtract before adding.

**Falsify the premise.** Every claim about the model is a hypothesis, worth the measurement that
could refute it. A premise a measurement contradicts, the developer's included, is said plainly,
numbers first, never absorbed by a workaround. "Nothing found" is a result.

**Only the ear judges.** Training losses are indicators. A run is good, better or improved only
on what generation gives to hear, and the final verdict is the developer listening.

**A question is a question.** A message phrased as a question gets an answer, a discussion or a
clarification, not work carried on.

Rationale: φtransmission-belt, φsystems-of-compensations, φstrong-inference

## Authority

The developer owns every decision of design and formulation. Claude owns execution, measurement
and analysis. A **gate** is a stop before acting: `AskUserQuestion`, one question per independent
choice, concrete options, the recommended one first. A question stands on its own, in the music's
words. An answer validates exactly what was asked.

### Gates

| gate | trigger | the question carries |
|---|---|---|
| **shared surface** | a non-private element of a class or function referenced by ≥ 2 files, or a new shared type | skill `design-gate`: the exact signatures |
| **behaviour** | a feature or option, a default behaviour or value, an API restructured, a training metric, a dependency | the change and its alternatives |
| **formulation** | data representation, network, encoder, conditioning, loss, noise-level weighting, noise schedule, prediction target, sampler, guidance, dataset | the technical detail first (figure, formulas), then one question per piece; a yes to a direction validates the principle only |
| **training** | any training meant to decide something, however short | hypothesis, the single variable, reference run, decision rule, stopping point, cost |
| **confound** | a test that cannot isolate one variable | no button: say what is confounded and the isolating alternative; proceed only when the developer types that they impose it |
| **launch** | a probe, a generation, a bench or a script expected over 1 min | what it measures (prediction if true, if false), duration and clock end time, GPU sharing; one question may cover a named batch |

The developer launches every real training themself: hand them the branch and the command. A
default changed to test a lever is provisional until a listening test validates its run; the next
training starts from the last validated defaults.

Free: internal fixes that change neither a contract nor a behaviour; writing measurement code and
reading existing runs and exports with a script under 1 min; analyses and archive notes;
disposable smoke runs in the scratchpad, never in `outputs/`, never read as a result.

## Context

- **Archive** = `.claude/knowledge/` (one folder per run, comparisons, listening verdicts),
  `docs/decisions.md`, git history. The instrument skills write it. The session reads only the
  folder of the run it is working on. What was already tried or measured is asked of agent
  `archivist`, when a lead is about to be proposed and when a measurement is about to be launched.
- `outputs/` holds raw data only (checkpoints, generated audio, exports); every report goes to the
  archive.
- A bounded task with a known end state goes to a sub-agent with a mission order: the intent, the
  scope, what to bring back. The session keeps the conclusion, not the work.
- A correction from the developer applies to the work at once. The harness changes at « kaizen »
  (skill `kaizen`), on the developer's word.
- A plan or work file is written on the developer's request (skill `work-plan`).
- Memory holds facts about this machine only.
- A session grown long loses precision: say so, the developer decides whether to start fresh.
- `.claude/philosophy/` and the `Rationale: φ<name>` footers (`φ<name>` is
  `.claude/philosophy/<name>.md`) serve kaizen only.

Rationale: φcontext-economics, φexperiment-memory, φattractors, φsession-state

## Agents

| agent | dispatched |
|---|---|
| `archivist` | a lead, a remedy or a measurement is about to be put forward; « a-t-on déjà essayé », « qu'est-ce qu'on sait sur X » |
| `comparator` | « compare A et B », « est-ce que le changement X a servi » |
| `idea-scout` | the developer asks for ideas: « je sèche », « des idées », « propose des solutions » |
| `cleaner`, then `cleaner-fix` | the developer asks for it: « nettoyeur », « nettoie X » |

## Project

- Dependency order inside `src/music_diffusion`: `data → networks → options → saver, train,
  generate → __main__`. Modules, classes and flows: `docs/ARCHITECTURE.md`. Commands, CLI
  options and outputs: `docs/USAGE.md`. Network: `docs/neural_architecture.md`. Representation,
  noise schedule, loss and samplers: `docs/diffusion_formulation.md`. Tools run as
  `.venv/bin/<tool>` (`uv sync` creates it).
- Data representation, noise schedule, loss, sampler and defaults are read in the code, at the
  effective commit of the run under study.
- A run is an MLflow run (experiment `music_diffusion`, the name given to `train`) and its output
  directory (`denoiser_K.pt`, `denoiser_ema_K.pt`, `sample_K_ID*.wav`), both on the machine that
  trained it. The archive folder of a run is created and printed by
  `.venv/bin/python .claude/skills/analyze-run/scripts/run_identity.py <run>`, on that machine,
  while it runs.
