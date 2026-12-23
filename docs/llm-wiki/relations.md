# Repository relations
Repository: minRLHF

## tas-repository-standard
- Status: confirmed
- Relationship: standard provider and repository consumer
- Responsibility: tas-repository-standard owns shared rollout rules and the pinned maintenance skill; minRLHF owns its purpose, goals, Work, and local guard configuration.
- Canonical sources: tas-repository-standard:registry/standards.yaml; tas-repository-standard:skills/repository-standard-maintenance/SKILL.md; minRLHF:AGENTS.md; minRLHF:COMMIT_GUARD.json
- Change rule: On a shared-standard revision change or missing readiness files, apply the pinned repository-standard-maintenance skill to this repository and verify its entry wiring and plans.
- Evidence: tas-repository-standard:skills/repository-standard-maintenance/SKILL.md sha256:cd27afdabf682383ce97c9ffd86a9cb17c2b4537c2ea733c798145d76700f7d8
- Evidence: minRLHF:AGENTS.md sha256:45555b1d0677ff6c7c90fe33155a71842a87f88f407f34c0400ff13152855baa
- Evidence: minRLHF:COMMIT_GUARD.json sha256:1cec5cdfd129803b67e5e68cdadb16680c859c15e2735f8e5a0931d8b026da23
