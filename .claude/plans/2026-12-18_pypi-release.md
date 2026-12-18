# PyPI release of music_diffusion 1.2.0

## Goal

`music_diffusion` 1.2.0 is on PyPI and GitHub Releases, published by `release.yml` from tag
`v1.2.0` on `master`, and every commit it contains passes the `final-check` pipeline.

## Decided

- License MIT, same fields as LiquidNetworks (license question): commit 52e6b53.
- Console script `music_diffusion.__main__:main` (commit question): commit 5031237.
- 5031237 and 52e6b53 committed with `--no-verify` on the laptop, whose `.venv` was never synced
  (developer's order: « commit en mode crade »). The CI verifies them.

## Open

- `README.md`, still uncommitted on the laptop: commit question.
- Push of this plan's commit: push question.
- Tag `v1.2.0`: the developer's.

## Steps left

1. ▶ Workflow CI green on 779d335 (`gh run list`): it runs the whole pre-commit pipeline on the
   commits the hook skipped. A failure is fixed at its cause in a new commit, on a synced
   machine (`uv sync`, skill `final-check`).
2. Commit `README.md`, uncommitted on the laptop only, after its commit question; reach it
   through RustDesk.
3. On pypi.org, the developer adds a pending trusted publisher: project `music-diffusion`, owner
   `Ipsedo`, repository `MusicDiffusion`, workflow `release.yml`, environment `pypi`. Verified:
   it is listed under « Your publishing ».
4. Push `master`, after the push question. Verified: workflow CI green.
5. The developer tags `v1.2.0` on `master` and pushes it. Verified: workflow Release green,
   `https://pypi.org/pypi/music-diffusion/json` returns 200 with version 1.2.0.
6. Delete this file in the last commit of the work.

## Tests

- `uv build` produces a wheel whose METADATA has `License-Expression: MIT` and whose
  `entry_points.txt` reads `music_diffusion = music_diffusion.__main__:main` (both held on the
  laptop, 2026-12-18).
- In a fresh venv, `pip install music-diffusion==1.2.0` then `music_diffusion --help` exits 0.
