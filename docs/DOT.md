# Worker Guidance

## Entry points

Read [PURPOSE.md](../PURPOSE.md), [README.md](../README.md), [the active goal](GOAL.md), [milestones](MILESTONES.md), [the durable plan](GOAL_LONG_TERM.md), and [ORDER.md](../ORDER.md) before editing. Keep one active goal and preserve the ready Work ID until its acceptance evidence is recorded.

## Current work procedure

For `MINRLHF-EXAMPLE-DEPENDENCIES`, compare direct imports under [`minRLHF/`](../minRLHF/) and [`examples/huggingface_example_script.py`](../examples/huggingface_example_script.py) with [`setup.py`](../setup.py) and [`requirements.txt`](../requirements.txt). Make the smallest dependency and getting-started changes that make the existing install command accurate. Keep pretrained-weight downloads and CUDA use out of package installation.

Do not add a second training driver, assume an unsupported Python version, or broaden the project beyond its educational PPO/RLHF purpose. There is no repository test or lint entry point in the current checkout; use the Work's clean-environment import acceptance and any focused checks required by the changed files.

## Commit guard and handoff

Use the tracked [`COMMIT_GUARD.json`](../COMMIT_GUARD.json) with [`tools/commit_guard.py`](../tools/commit_guard.py). Run the installer only when the effective Git hooks path delegates to this repository's common hooks directory. If an external `core.hooksPath` does not delegate, leave hook files untouched and report the required integration. For code or document changes, publish a non-draft PR through the configured TAS route and leave merge to its existing scope.
