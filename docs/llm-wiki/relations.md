# Repository relations
Repository: minRLHF

## tas_autopilot
- Status: confirmed
- Relationship: operator/operated
- Responsibility: minRLHF owns its code, purpose, plan, and work acceptance; tas_autopilot owns registration, dispatch gates, and the existing PR/merge route.
- Canonical sources: minRLHF: `README.md`, `PLAN.md`, `GOAL.md`, `MILESTONES.md`, `docs/DOT.md`; tas_autopilot: `AUTOMATION.md`; contracts: `registry/principles/tas-fleet-scope.yaml`.
- Change rule: When GOAL or MILESTONES changes, validate the linked ready Work at one commit; preserve registration, pause, host, and budget gates and hand published PRs to the configured TAS merge scope. Sources: `tas_autopilot/AUTOMATION.md`, `contracts/registry/principles/tas-fleet-scope.yaml`.
- Evidence: minRLHF:PLAN.md sha256:11332c8c320ae8739bf8d54aae02efa0cb92e906b8a36f7ccb474869b1a965a4
- Evidence: minRLHF:GOAL.md sha256:b61caad1a6e5df0fcf59dc05ca8e4a937b47418de75b73e552bb07f48e333cbf
- Evidence: minRLHF:MILESTONES.md sha256:706d1a47feae8c3934c12656b7a4d93a9c5ddd59449c31c356c8a8370caccc96
- Evidence: minRLHF:docs/DOT.md sha256:d04d5612b1313502d8ba0eb13d2a85c16dc7ab49b1eb6811a9e92651d636025c
- Evidence: tas_autopilot:AUTOMATION.md sha256:859992f5a823d6bacd640584621ebb075aed2fda1d778fa83f317f9766713114
- Evidence: contracts:registry/principles/tas-fleet-scope.yaml sha256:318d3daaf9a118c7fe89a008e72e6103405c87dbdec242bb5beaa8a6a0427cb3
