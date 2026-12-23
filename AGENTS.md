# AI Work Entry

Start with the active outcome in [docs/GOAL.md](docs/GOAL.md) and follow its single ready Work in [docs/MILESTONES.md](docs/MILESTONES.md). Use [ORDER.md](ORDER.md) for short-term priorities, [PURPOSE.md](PURPOSE.md) for the project purpose, [EVAL.md](EVAL.md) for acceptance methods, and [docs/DOT.md](docs/DOT.md) for worker procedure.

## Shared mechanism

Use the [TAS repository standard catalog](https://github.com/jinno0/tas-repository-standard/blob/main/registry/standards.yaml) and its [repository-standard-maintenance skill](https://github.com/jinno0/tas-repository-standard/blob/main/skills/repository-standard-maintenance/SKILL.md) for shared rules. Keep this repository's project choices in its own purpose, plan, and work files.

This repository is a Python library, not a self-running driver. Do not add a scheduler or daemon. For code or document changes, use the configured TAS publisher route to open a non-draft PR against the upstream default branch and hand it to the existing TAS merge scope. Do not push to the default branch or merge from the worker.
