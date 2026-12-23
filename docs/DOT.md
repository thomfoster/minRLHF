# Worker Instructions

## Start with the assigned outcome

Read [docs/GOAL.md](GOAL.md), follow its one ready item in [docs/MILESTONES.md](MILESTONES.md), and check its priority in [ORDER.md](../ORDER.md). Keep the minimal educational purpose in [PURPOSE.md](../PURPOSE.md). The durable outcomes and their evidence are in [docs/GOAL_LONG_TERM.md](GOAL_LONG_TERM.md).

## Work in the existing package

The PPO training path is in [minRLHF/ppo_trainer.py](../minRLHF/ppo_trainer.py), its rollout and advantage storage is in [minRLHF/buffer.py](../minRLHF/buffer.py), and the user supplied environment contract is in [minRLHF/environment.py](../minRLHF/environment.py). The existing [Hugging Face example](../examples/huggingface_example_script.py) downloads pretrained models and selects CUDA; use it only when the assigned Work requires that path and its runtime resources are available.

## Verify and hand off

The default commit contains no test suite or declared test command. A code Work must add focused checks and a minimal runnable example, then record the exact test command and result under its acceptance evidence. After staging changes, run `python3 tools/commit_guard.py` to check the candidate index. Submit code or document changes through the configured TAS publisher as a non-draft PR; leave merging to the existing TAS merge scope.
