# Commits

One change, one commit, asked first.

- After a verified modification of tracked files, ask through `AskUserQuestion` whether to commit
  it: one question per coherent change, showing the message. A turn ends with every change either
  committed or asked.
- Conventional Commits: `type(scope): subject`, English, imperative. The message carries the
  reason of the change and what it replaced. No signature line of any kind: this overrides the
  default attribution.
- Branches: work is committed on `develop`, or on a short-lived branch rebased onto it and
  fast-forwarded; `master` receives `develop` through a pull request. `git pull --rebase`. Push
  and pull request on request.
- The git pre-commit hook runs the whole pipeline of skill `final-check`; a commit it refuses is
  fixed at the cause, never passed with `--no-verify`.
- A release is the `version` of `pyproject.toml` raised above the last tag when `develop` reaches
  `master`: the CD workflow tags and publishes it. The version is the developer's to raise.
- The commit that completes a work file deletes it.

Rationale: φsession-state
