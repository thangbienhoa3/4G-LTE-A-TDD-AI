---
name: git
description: Choose purpose-based branch names when creating a branch in this repository.
---

# Project git skill

Paths in the preserved lessons below are relative to the repository root.

## Git branch naming

User preference: new branches in this repository must use a purpose-based prefix
instead of `codex/`.

- Use `<type>/<short-description>` with lowercase ASCII letters, digits, and
  hyphens in the description.
- Choose the type by the work: `feat/` for features, `fix/` for bug fixes,
  `refactor/` for restructuring, `perf/` for performance improvements,
  `docs/` for documentation, `test/` for tests, and `chore/` for maintenance.
- Examples: `feat/srs-channel-estimation`, `fix/checkpoint-selection`,
  `docs/update-training-guide`.
- Follow an exact branch name explicitly requested by the user.
- Apply this convention when creating branches; do not rename existing branches
  unless the user requests it.
