# Development log

## 13 December 2026
- Environment: Ubuntu 24.04, Python 3.13, 2 CPU cores, about 8 GB RAM, no GPU. Installed
  PyTorch 2.15.0 from PyPI.
- The official dataset hosts were blocked from the development shell. A third-party GitHub
  mirror was proposed and not approved. No real data has been loaded.
- Implemented loaders, preprocessing, two split protocols, baselines, four deep models plus
  attention ablations, training, evaluation, inference, experiments and notebooks.
- 33 unit and integration tests passed on synthetic arrays.
- Smoke test: all scripts and notebooks ran on a fake Indian Pines-shaped scene with 2 epochs in
  a temporary folder. Its numbers are meaningless and are not kept.

## Open items
- Obtain data, run `check_dataset.py`, confirm the Pavia array size if used.
- Run experiments; fill in README "Results" and report sections 15, 16 and 18.
