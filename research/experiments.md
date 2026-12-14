# Experiments

Run: `python scripts/run_experiments.py`. Output: `results/metrics/summary.md`.

| ID | Comparison | Rows in the summary |
|---|---|---|
| A | classical vs spectral CNN | `main`: svm, random_forest, knn, spectral |
| - | spatially enhanced classical | `main`: svm_spatial_mean (spectrum + 7x7 mean) |
| B | spectral vs spatial | `main`: spectral, spatial |
| C | fusion | `main`: fusion vs the two above |
| D | attention ablation | `main`: fusion, attention_spectral, attention_spatial, attention |
| E | dimensionality | `pc3`: spatial and fusion with 3 PCs; `main`: svm_pca30 vs svm |
| F | limited labels | `frac2`, `frac5`, `frac10` |
| G | generalisation | `pixel` vs `spatial` protocol rows |

Notes
- Three seeds. Under protocol B each seed also changes the block layout, so its spread includes
  which regions were tested.
- In F under protocol B the labels `frac2/5/10` mean 20%, 50% and 100% of the spatial training
  region, not percentages of the whole scene. Validation labels stay fixed, so the true labelled
  budget is larger than the training fraction.
- Cross-dataset generalisation is **not** implemented: the scenes differ in sensor, band count
  and class definitions.

## Status on real data
Not run. No failed or successful real-data experiments exist yet.
