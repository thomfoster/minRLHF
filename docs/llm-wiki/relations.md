# Repository relations
Repository: minRLHF

## tas-repository-standard
- Status: confirmed
- Relationship: consumer of shared repository-standard guidance and commit-guard assets
- Responsibility: minRLHF owns its purpose, work plan, worker guidance, and local guard rules; tas-repository-standard owns the shared standard catalog and pinned guard implementation.
- Canonical sources: tas-repository-standard:registry/standards.yaml; tas-repository-standard:skills/repository-standard-maintenance/SKILL.md
- Change rule: when the shared repository-standard bundle or applicability changes, inspect this repository's AGENTS.md, GOAL.md, MILESTONES.md, docs/DOT.md, COMMIT_GUARD.json, and tools/commit_guard.py; source: the pinned repository-standard-maintenance skill.
- Evidence: tas-repository-standard:skills/repository-standard-maintenance/SKILL.md sha256:a74791d3546e22fe64d318a1799b581a39f9695da17199f9d269da772bd43b7e
- Evidence: minRLHF:AGENTS.md sha256:15cbd860180971ef714f1fb0a7005df97b21dca1dd186858c9562901a2d0bdbb
- Evidence: minRLHF:COMMIT_GUARD.json sha256:1cec5cdfd129803b67e5e68cdadb16680c859c15e2735f8e5a0931d8b026da23
- Evidence: minRLHF:tools/commit_guard.py sha256:6500dd9caaecc17fcde89e5e433167c8645f0e13fd98c88f68a4e4da9c2e16ce
- Observation: the pinned skill snapshot blob is 588f113388aca0e2b2bced806e11af399a87a9bb; AGENTS.md links the shared catalog and skill, while the guard files come from the verified run snapshot.
