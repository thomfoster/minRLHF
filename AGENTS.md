# Agent instructions

## Start here

Read [PURPOSE.md](PURPOSE.md), [GOAL.md](GOAL.md), [MILESTONES.md](MILESTONES.md), and [worker instructions](docs/DOT.md). Work only on the unique `Status: ready` item linked from `GOAL.md` and keep changes within its Acceptance.

The local plan entry is [ORDER.md](ORDER.md); work state and acceptance are in [MILESTONES.md](MILESTONES.md). The package's documented install entry is in [README.md](README.md).

## Shared mechanism connection

- Shared standard catalog: [tas-repository-standard registry/standards.yaml](https://github.com/jinno0/tas-repository-standard/blob/main/registry/standards.yaml).
- Required shared skill: [repository-standard-maintenance](https://github.com/jinno0/tas-repository-standard/blob/main/skills/repository-standard-maintenance/SKILL.md).

Use those references for shared rules; keep minRLHF-specific purpose, work, and constraints in this repository.

## Change and handoff

Preserve the existing PPO training behavior and public API unless the active Work explicitly changes them. Use verification commands already present in the project; do not download pretrained weights as a routine check. For repository changes, publish a non-draft PR through the configured TAS route and hand it to the existing merge scope. Do not merge it from this worker.
