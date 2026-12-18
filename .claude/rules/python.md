---
paths:
  - "src/**"
  - "tests/**"
  - "notebooks/**"
  - "pyproject.toml"
  - ".pre-commit-config.yaml"
  - ".github/**"
---

# Product code

Find the best design, not the smallest diff. The four invariants of skill `design-gate` hold in
every line: tell, don't ask; constructor injection; no usage leak; minimal signatures.

- A getter, a setter, a flag or one more parameter coming to mind is the moment for skill
  `design-gate`.
- Package boundaries: `data` knows nothing of `networks`; a network carries no training-only,
  probe-only or plotting-only member; measurement code lives under `.claude/skills/*/scripts/`,
  outside the package.
- A change to a module, a command, a CLI option or one of its defaults, the dataset format, the
  conditioning, the network, the loss, the sampler or the generation procedure updates
  `docs/ARCHITECTURE.md`, `USAGE.md`, `neural_architecture.md` or `diffusion_formulation.md` in
  the same commit, diagrams included, and `README.md` where its quick start shows it.
- Comments: one line, for what the code cannot say (tensor shape, unit, formula) or to title a
  step. No docstring. A comment a change makes false is deleted.
- Python ≥ 3.14, every function fully annotated (mypy `disallow_untyped_defs`). Classes
  `PascalCase`, functions and variables `snake_case`, constants `SCREAMING_CASE` typed `Final` in
  `data/constants.py`, private members `__name`, `torch` imported as `th`.
- Tests mirror the package: `tests/tests_<subpackage>/test_<module>.py`, on CPU, on the smallest
  model that exercises the shape.
- Formatting is black and isort at 79 columns (a hook runs them on each edited file).
- A training metric is added through the behaviour gate.
- Python edits end with skill `final-check`.

Rationale: φtransmission-belt, φsystems-of-compensations
