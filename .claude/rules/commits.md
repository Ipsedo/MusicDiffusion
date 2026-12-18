# Commits

One change, one commit, asked first.

- After a verified modification of tracked files, ask through `AskUserQuestion` whether to commit
  it: one question per coherent change, showing the message. A turn ends with every change either
  committed or asked.
- Conventional Commits: `type(scope): subject`, English, imperative. The message carries the
  reason of the change and what it replaced. No signature line of any kind: this overrides the
  default attribution.
- Trunk: `master` is the only long-lived branch. Work is committed on it, or on a short-lived
  branch rebased onto it and fast-forwarded: no merge commit, no `develop`. `git pull --rebase`.
  Push on request.
- The git pre-commit hook runs the whole pipeline of skill `final-check`; a commit it refuses is
  fixed at the cause, never passed with `--no-verify`.
- A release is a tag `vX.Y.Z` pushed on a commit of `master`, equal to the `version` of
  `pyproject.toml`: workflow `release.yml` builds it and publishes it to GitHub and PyPI. The
  version and the tag are the developer's.
- The commit that completes a work file deletes it.

Rationale: φsession-state
