# Milestones

Plan Ref: [MINRLHF-EDU-01](GOAL_LONG_TERM.md#minrlhf-edu-01)

## Work ID mapping

The active Work ID is `MINRLHF-EXAMPLE-DEPENDENCIES`.

### Work MINRLHF-EXAMPLE-DEPENDENCIES
Status: ready
Task: Align the package dependency declaration with the direct imports used by the library and Hugging Face example, then state the supported Python version and separate full-run model-download and CUDA requirements in the getting-started guidance.
Acceptance: In a clean environment using the declared Python version, `pip install .` succeeds and imports `minRLHF.ppo_trainer.PPOTrainer`, `torch`, `torch_discounted_cumsum`, and `transformers` without downloading model weights; the README clearly states the model-download and CUDA requirements for running the full example.
