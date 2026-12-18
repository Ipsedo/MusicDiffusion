# PyPI release of music_diffusion 1.2.0

## Goal

`music_diffusion` 1.2.0 is on PyPI and GitHub Releases, published by `release.yml` from tag
`v1.2.0` on `master`, and every commit it contains passes the `final-check` pipeline.

## Decided

- The packaging commits 5031237 and 52e6b53 are verified by CI on ffaa573: mypy, pylint, pytest
  green; its « Formatting » failure came from the README patch file alone, removed since.

## Open

- Push of `master`: push question.
- Tag `v1.2.0`: the developer's.

## Steps left

1. ▶ On pypi.org, the developer adds a pending trusted publisher: project `music-diffusion`,
   owner `Ipsedo`, repository `MusicDiffusion`, workflow `release.yml`, environment `pypi`.
   Verified: it is listed under « Your publishing ».
2. Push `master`, after the push question. Verified: workflow CI green, the README on GitHub
   opens on the centred title and badges.
3. The developer tags `v1.2.0` on `master` and pushes it. Verified: workflow Release green,
   `https://pypi.org/pypi/music-diffusion/json` returns 200 with version 1.2.0.
4. Delete this file in the last commit of the work.

## Tests

- `uv build` produces a wheel whose METADATA has `License-Expression: MIT` and whose
  `entry_points.txt` reads `music_diffusion = music_diffusion.__main__:main` (both held on the
  laptop, 2026-12-18).
- In a fresh venv, `pip install music-diffusion==1.2.0` then `music_diffusion --help` exits 0.
