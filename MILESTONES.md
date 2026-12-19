# Milestones

## Goal context

The README lists a minGPT demonstration for "dependency free RLHF" as future work. The tracked `examples/minGPT_example.ipynb` is empty. The package imports PyTorch across its training path, `ppo_trainer.py` imports `transformers`, and `buffer.py` imports `torch_discounted_cumsum`; `requirements.txt` is empty while `setup.py` reads it for `install_requires`.

### Decision context

- Option A: define "dependency free" as a demonstration without the Hugging Face model and pipeline integration, while retaining the repository's PyTorch training foundation and naming every remaining runtime dependency.
- Option B: define it as no third-party runtime dependencies, which would require replacing the current PyTorch-based tensor, model, and PPO path.
- Recommendation: evaluate Option A first. It fits the existing minGPT/PyTorch direction and bounds the example, but the current `transformers.get_scheduler` import and `torch_discounted_cumsum` dependency must be accounted for before claiming that the demo runs without those packages.

### Work mingpt-dependency-scope
Status: ready
Task: Resolve what the README's "dependency free RLHF" means for the planned minGPT demonstration by tracing the checked-in example, package imports, and declared dependencies; record a bounded dependency contract before implementation.
Acceptance: MILESTONES.md records the source-level dependency evidence, compares Options A and B, selects one with a reason, and specifies a reproducible smoke check for the resulting example without changing the existing public API.
