<div align="center">

# Spectral-Spatial Hyperspectral Image Classification

**Can a model recognise materials better when it looks at a pixel's neighbours as well as its spectrum?**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-baselines-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/tests-33%20passing-brightgreen)
![Results](https://img.shields.io/badge/real--data%20results-pending-yellow)
![License](https://img.shields.io/badge/code-MIT-blue)

**Laiba Aamir**

[Overview](#overview) · [Demo](#visual-demo) · [Models](#models) · [Method](#method) · [Quick start](#quick-start) · [Status](#project-status)

<img src="images/hsi_cube_band_scan.gif" alt="Animated scan through the bands of a simulated hyperspectral cube" width="90%">

</div>

> [!IMPORTANT]
> All scene images and animations here come from a **simulated** hyperspectral scene. They are not
> Indian Pines, not measured data and not research results. Experiments on real data have not been run yet.

---

## Overview

An ordinary camera records three colours. A **hyperspectral** camera records many narrow wavelength
bands, so every pixel carries a *spectral signature* that helps tell materials apart, even ones that
look the same to the eye.

This project builds and compares models that read:

- **the spectrum** of one pixel,
- **the neighbourhood** around it, or
- **both together**, with and without attention.

<div align="center">
<img src="images/2_data_cube.png" alt="Schematic of a hyperspectral data cube and one spectral signature" width="75%">
</div>

## Visual demo

### From cube to classes

<table>
<tr>
<td width="35%" align="center"><img src="images/01_data_cube.png" alt="Simulated data cube"><br><sub><b>Data cube</b>: two spatial axes and one spectral axis</sub></td>
<td width="65%" align="center"><img src="images/02_scene_and_ground_truth.png" alt="Simulated scene and ground truth"><br><sub><b>Scene</b>: natural colour, infrared false colour, class labels</sub></td>
</tr>
</table>

### What the model learns from

<div align="center">
<img src="images/hsi_patch_window.gif" alt="A 7 by 7 window sliding over the simulated scene" width="90%">
<br><sub>A 7 × 7 window moves across the scene. Each patch is labelled by its centre pixel.</sub>
</div>

<br>

<table>
<tr>
<td width="35%" align="center"><img src="images/06_training_patches.png" alt="Training patches by class"><br><sub><b>Training patches</b>, grouped by class</sub></td>
<td width="65%" align="center"><img src="images/07_one_training_sample.png" alt="One training sample"><br><sub><b>One sample</b>: the patch, its spatial input and its centre spectrum</sub></td>
</tr>
</table>

### Classification maps

<div align="center">
<img src="images/hsi_classification_maps.gif" alt="Animated classification maps on the simulated scene" width="90%">
<br><br>
<img src="images/08_classification_maps_comparison.png" alt="Ground truth next to predictions from six models" width="100%">
<br><sub>Ground truth and model predictions on the simulated scene (training pixels included).
How hard the scene is depends on the simulator, so these maps do not rank the models.</sub>
</div>

## Models

| Model | What it sees | Parameters¹ |
|---|---|---:|
| SVM, Random Forest, k-NN | one pixel's spectrum | n/a |
| Spectral CNN (1-D) | one pixel's spectrum | 43,024 |
| Spatial CNN (2-D) | 7 × 7 patch of the first principal component | 94,032 |
| **Spectral-spatial (proposed)** | both | 144,528 |
| Attention spectral-spatial | both, with spectral and spatial attention | 144,562 |

<sub>¹ For 200 bands and 16 classes (Indian Pines shape).</sub>

```mermaid
flowchart LR
  X["7x7 patch"] --> C["centre spectrum"]
  X --> P["PC1 patch"]
  C --> S["Spectral encoder<br/>3 x Conv1d"]
  P --> T["Spatial encoder<br/>3 x Conv2d"]
  S --> F["Fusion<br/>concatenate"]
  T --> F
  F --> H["Class"]
```

<details>
<summary><b>Model diagrams</b> (click to open)</summary>
<br>

**SVM baseline**
<img src="images/svm.png" alt="SVM pipeline">

**Spectral CNN**
<img src="images/spectral_cnn.png" alt="Spectral CNN layers">

**Spatial CNN**
<img src="images/spatial_cnn.png" alt="Spatial CNN layers">

**Attention modules**
<img src="images/attention_modules.png" alt="Spectral and spatial attention">

</details>

## Method

<div align="center">
<img src="images/3_project_workflow.png" alt="Project workflow" width="100%">
<br><br>
<img src="images/5_experimental_methodology.png" alt="Experimental methodology" width="85%">
</div>

**Two ways of testing, reported separately:**

| Protocol | How pixels are split | What to expect |
|---|---|---|
| Random pixel | 10% train, 10% validation, 80% test per class | Optimistic: neighbours cross the split |
| Spatially disjoint | Separate image blocks with a buffer | Harder and more honest |

Scaling and PCA are fitted on training pixels only. Validation data picks the settings; test data is
only used for reporting. Metrics: overall and average accuracy, precision, recall, F1, Cohen's kappa
and confusion matrices.

## Dataset

The primary real dataset is **Indian Pines** (145 × 145 pixels, 200 bands, 16 classes). Loaders for
Pavia University and Salinas are included. Data is not stored in this repository: download it from the
[UPV/EHU scenes page](https://ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) into
`data/raw/` ([instructions](data/README.md)).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

```bash
python scripts/check_dataset.py               # verify the download
python scripts/run_experiments.py --quick     # one seed, main comparison
python scripts/run_experiments.py             # all experiments, three seeds
python generate_all_visualizations.py         # figures from your runs
```

No data yet? These work without it:

```bash
python scripts/make_synthetic_gallery.py      # simulated scene images
pytest -q                                     # tests on synthetic arrays
```

## Project structure

```text
configs/     settings
src/         data, preprocessing, models, training, evaluation, inference
scripts/     command-line tools
notebooks/   analysis notebooks
tests/       unit tests
research/    background, methodology, report and references
results/     outputs
images/      figures used in this README
```

## Project status

| Item | State |
|---|---|
| Data pipeline, models, training and evaluation code | Done |
| Tests on synthetic arrays | 33 passing |
| Synthetic visual gallery | Done |
| Experiments on real data | **Pending** |

**Limitations:** single small scene, uncalibrated sensor values, small CPU-sized models, one patch
size and no cross-dataset test.

**Next:** run Indian Pines, then Pavia University, patch-size sweeps and 3-D CNNs.

## Documentation and references

[Research background](research/research_background.md) · [Research questions](research/research_questions.md) ·
[Model architecture](research/model_architecture.md) · [Technical report](research/technical_report.md) ·
[References](research/references.md)

## Acknowledgements and licence

Built with PyTorch, scikit-learn, NumPy, SciPy and Matplotlib. Developed with AI assistance (Claude).
Code is under the MIT licence; datasets have their own terms.
