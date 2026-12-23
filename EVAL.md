# Acceptance

Judge the active Work against its `Acceptance` line in [docs/MILESTONES.md](docs/MILESTONES.md). Code work must include focused automated checks and a runnable example that do not require pretrained model downloads for the minimal path. Report the exact checks and results.

The current default commit has no test suite or declared test command. Do not claim a test pass without adding and running a concrete check. For standard provisioning, verify the GOAL-to-Work pointer and run the task-provided `check_agents_wiring.py --plans` checker. Documentation-only changes do not require the model example to run.
