---
name: final-check
description: Final verification of code modifications through the project's pre-commit pipeline — whitespace, black, pycln, isort, mypy, pylint, pytest. ALWAYS the last step after modifying Python code, before declaring the work done or committing (« vérifie », « final check », « lance le check », « assure-toi que tout passe »).
---

# Final check

`.pre-commit-config.yaml`, in order, stops at the first failure: end of file and trailing
whitespace, black, pycln, isort, then `mypy src/music_diffusion tests`,
`pylint src/music_diffusion tests`, `python -m pytest tests`. CI runs the last three; the git
pre-commit hook runs all of it at each commit.

## 0. Self-review first

The pipeline checks that the code is typed, linted and passes; it does not check that it is
right. Before running it, re-read the diff against `CLAUDE.md` and `.claude/rules/python.md`:

- no shared surface changed without a validated question (`design-gate` § Self-review: getters,
  threaded parameters, usage leaks, flags/defaults);
- no docstring, no comment longer than one line, none that paraphrases or justifies;
- nothing unrequested: no extra option, default, feature, refactor;
- every changed module has its mirror test, and `docs/` and `README.md` follow a changed command,
  option, network or formulation.

## 1. Run

From the repo root (`.venv` absent ⟹ `uv sync` first):

```shell
PATH="$PWD/.venv/bin:$PATH" pre-commit run --files $(git ls-files -co --exclude-standard)
```

The file list holds tracked and new files alike, without touching the index. The `PATH` prefix is
what the local hooks (`mypy`, `pylint`, `python`) resolve against. About 1 min 10: announce the
duration first (`.claude/rules/answers.md`).

## 2. Read failures

- **Formatting hooks** (whitespace, black, pycln, isort): they fix the files in place and report
  `Failed — files were modified`; their fixes are part of the change. Run again: a second failure
  is a real one.
- **pycln** removes an import it sees unused: an import that vanished is restored with its use,
  not re-added alone.
- **mypy / pylint**: fix the cause. `# type: ignore`, `# pylint: disable` and a new entry in the
  `disable` list of `pyproject.toml` are compensations (rule `compensation`): named to the
  developer before being written.
- **pytest**: a real failure. Read the assertion, fix the cause, re-run from step 1. A failure
  that exists without the change is said so, with the proof (`git stash` run).

## 3. Done criterion

Every hook `Passed` in one full run. Otherwise the work is not done: quote the failing hook's
output and say what remains.

## In a worktree

A worktree has no `.venv`, and the environment's `music_diffusion` points at the main checkout.
From the worktree root, with `M` the main checkout:

```shell
PYTHONPATH=src PATH="$M/.venv/bin:$PATH" pre-commit run --files $(git ls-files -co --exclude-standard)
```
