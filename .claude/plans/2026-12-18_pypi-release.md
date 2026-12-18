# PyPI release of music_diffusion 1.2.0

## Goal

`music_diffusion` 1.2.0 is on PyPI and GitHub Releases, published by `release.yml` from tag
`v1.2.0` on `master`, and every commit it contains passes the `final-check` pipeline.

## Decided

- Every commit up to dff54f4 is pushed and green on CI.
- The tag waits for adjustments the developer wants first (developer, 2026-12-18).

## Open

- The adjustments before the tag: their content is the developer's to give.
- Tag `v1.2.0`: the developer's.

## Steps left

1. ▶ The developer's adjustments, each through its own gate, then pushed. Verified: workflow CI
   green on the last commit.
2. On pypi.org, the developer adds a pending trusted publisher: project `music-diffusion`,
   owner `Ipsedo`, repository `MusicDiffusion`, workflow `release.yml`, environment `pypi`.
   Verified: it is listed under « Your publishing ».
3. The developer tags `v1.2.0` on `master` and pushes it. Verified: workflow Release green,
   `https://pypi.org/pypi/music-diffusion/json` returns 200 with version 1.2.0.
4. Delete this file in the last commit of the work.

## Tests

- `uv build` produces a wheel whose METADATA has `License-Expression: MIT` and whose
  `entry_points.txt` reads `music_diffusion = music_diffusion.__main__:main` (both held on the
  laptop, 2026-12-18).
- In a fresh venv, `pip install music-diffusion==1.2.0` then `music_diffusion --help` exits 0.
