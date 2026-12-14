# Spectral-Spatial Hyperspectral Image Classification

Does adding spatial context to each pixel's spectrum improve land-cover classification, and does
the improvement hold on regions the model has not seen?

**Owner:** Laiba Aamir

> **Status:** code complete and tested on synthetic arrays. **No experiments on real data have
> been run yet**, so this README reports no accuracy figures or classification maps.

## Why hyperspectral?
An RGB camera records three broad colour channels. A hyperspectral imager records many narrow
bands, so every pixel has a spectral signature that can separate materials which look alike.
Neighbouring pixels add context. More: [research background](research/research_background.md).

## Objectives
Compare spectral, spatial and fused models (with and without attention) against classical
baselines, with limited training data, under two evaluation protocols.
See [research questions](research/research_questions.md).

## Architecture
![architecture](research/architecture.png)

Details: [model architecture](research/model_architecture.md).

## Data
Primary scene: Indian Pines (145 x 145 x 200, 16 classes). Pavia University and Salinas loaders
are included. Download from the [UPV/EHU scenes page](https://ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes)
into `data/raw/`; see [data/README.md](data/README.md).

## Install
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
A GPU is used automatically if PyTorch finds one; otherwise the CPU is used.

## Run
```bash
python scripts/check_dataset.py      # verify the download
python scripts/eda.py                # exploratory figures
python scripts/prepare_data.py       # save and visualise both splits
python scripts/run_experiments.py --quick    # one seed, main comparison
python scripts/run_experiments.py            # everything (A-G, three seeds)
```
Single models: `train_spectral.py`, `train_spatial.py`, `train_spectral_spatial.py`,
`train_attention.py` with `--protocol pixel|spatial --seed N`. Add `--epochs 2` to debug.

```bash
python scripts/evaluate.py results/checkpoints/<name>.pt        # test metrics
python scripts/classify_image.py results/checkpoints/<name>.pt  # classification maps
pytest -q                                                       # tests (synthetic data only)
```
Settings live in `configs/`. To switch scene, set `dataset:` in `configs/dataset_config.yaml`.

## Validation and metrics
Validation data selects the epoch and baseline settings; test data is only for reporting.
Metrics: overall and average accuracy, per-class accuracy, precision, recall, F1, kappa,
confusion matrix. Two protocols, reported separately:

- **Pixel split:** common in the literature but optimistic, because neighbouring pixels and
  overlapping patches cross the split.
- **Spatially disjoint split:** separate blocks with a buffer. Harder and more honest.

## Results
Not yet available. `run_experiments.py` writes `results/metrics/summary.md` and figures to
`results/figures/`; copy actual values and maps here afterwards.

## Limitations
Single small scene, uncalibrated sensor values, CPU-sized models, one patch size, no
cross-dataset test. Some classes have very few pixels, and a disjoint split may leave a class
out of training (this is recorded per run).

## Future work
Pavia University runs, patch-size and component sweeps, 3-D CNNs, self-supervised pretraining,
calibrated reflectance with wavelength labels.

## Repository
`configs/` settings · `src/` library · `scripts/` commands · `notebooks/` analysis ·
`tests/` · `research/` documents, [report](research/technical_report.md) and
[log](research/development_log.md) · `results/` outputs.

## References and acknowledgements
[research/references.md](research/references.md). Data courtesy of Purdue University (Indian
Pines) and the sources credited on the UPV/EHU page. Built with PyTorch, scikit-learn, NumPy,
SciPy and Matplotlib. Developed with AI assistance (Claude).

MIT licence (code only; datasets have their own terms).
