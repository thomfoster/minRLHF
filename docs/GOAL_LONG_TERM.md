# Long-Term Goal

## Purpose

Keep `minRLHF` a minimal educational library for fine-tuning language models with PPO on human feedback, as described in [README.md](../README.md) and [PURPOSE.md](../PURPOSE.md).

## Outcomes

### MINRLHF-EDU-01

Outcome: make the existing example path usable so a reader can install the package and use the Hugging Face example with its Python dependencies and run-time requirements stated accurately.

Evidence and current gap: [README.md](../README.md) tells readers to run `pip install .` and use the Hugging Face example. [setup.py](../setup.py) reads dependencies from [requirements.txt](../requirements.txt), which is empty. The library imports `torch` and `torch_discounted_cumsum`; its trainer and the Hugging Face script also import `transformers`. The script downloads pretrained models and moves them to CUDA, which are run-time requirements separate from package installation.

Dependencies: determine and declare a tested Python version and direct package dependencies from the existing imports. Keep pretrained model downloads and accelerator use out of the install smoke check.

Acceptance: in a clean environment using the declared Python version, `pip install .` succeeds and imports the package's PPO trainer and direct runtime dependencies without downloading model weights; the README explains the model-download and CUDA requirements for a full run.

Revision criteria: revisit this outcome when the README's purpose or examples change, the library's direct imports change, or dependency support changes. Close it only after the clean-environment acceptance evidence is recorded.

## Explicit README directions not yet scoped

The README also names a JAX version and a dependency-free minGPT demo as future work. It gives neither acceptance criteria nor ordering, so these remain unprioritized and have no ready Work ID.
