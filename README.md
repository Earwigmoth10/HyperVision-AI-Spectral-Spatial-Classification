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

<img width="800" height="420" alt="hsi_cube_band_scan" src="https://github.com/user-attachments/assets/edc9bd5f-3c22-4c7d-884d-2dcd9492b6bc" />

</div>

> [!IMPORTANT]
> All scene images and animations here come from a **simulated** hyperspectral scene.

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
<img width="2171" height="1088" alt="2_data_cube" src="https://github.com/user-attachments/assets/c74e4096-9cec-44d6-a349-6ca04d84d663" />
</div>

## Visual demo

### From cube to classes

<table>
<tr>
<td width="35%" align="center"><img width="1276" height="1348" alt="01_data_cube" src="https://github.com/user-attachments/assets/99271447-5abd-47c4-b6c2-247d0c450a25" />
<br><sub><b>Data cube</b>: two spatial axes and one spectral axis</sub></td>
<td width="65%" align="center"><img width="2479" height="1220" alt="02_scene_and_ground_truth" src="https://github.com/user-attachments/assets/d6f4791e-8b3b-4255-9eab-356274890b5e" /><br><sub><b>Scene</b>: natural colour, infrared false colour, class labels</sub></td>
</tr>
</table>

### What the model learns from

<div align="center">
<img width="820" height="414" alt="hsi_patch_window" src="https://github.com/user-attachments/assets/1a837e3e-c79a-4042-831b-d65863287ca1" />
<br><sub>A 7 × 7 window moves across the scene. Each patch is labelled by its centre pixel.</sub>
</div>

<br>

<table>
<tr>
<td width="35%" align="center"><img width="2269" height="3708" alt="06_training_patches" src="https://github.com/user-attachments/assets/54573ee5-744c-48e9-97b4-1154c9dbdee1" /><br><sub><b>Training patches</b>, grouped by class</sub></td>
<td width="65%" align="center"><img width="3144" height="820" alt="07_one_training_sample" src="https://github.com/user-attachments/assets/fdef91f9-2628-4185-be11-a234bdac6ee3" /><br><sub><b>One sample</b>: the patch, its spatial input and its centre spectrum</sub></td>
</tr>
</table>

### Classification maps

<div align="center">
<img width="780" height="490" alt="hsi_classification_maps" src="https://github.com/user-attachments/assets/38e0d5ed-b48c-468a-9d32-9a411eb016b7" />
<br><br>
<img width="2685" height="1918" alt="08_classification_maps_comparison" src="https://github.com/user-attachments/assets/3cb485c4-0f3d-479a-bcbb-7bc3ee1c431b" />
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
<img width="2478" height="402" alt="svm" src="https://github.com/user-attachments/assets/9fe754b2-c9a7-45ea-80f6-1b0cbf6acc19" />

**Spectral CNN**
<img width="3687" height="429" alt="spectral_cnn" src="https://github.com/user-attachments/assets/72060d11-7d75-4126-9376-cce00923181f" />

**Spatial CNN**
<img width="3687" height="407" alt="spatial_cnn" src="https://github.com/user-attachments/assets/99266c1c-a0a8-4364-b1e8-a179ddbeeed8" />

**Attention modules**
<img width="2850" height="1196" alt="attention_modules" src="https://github.com/user-attachments/assets/74b68533-b5bc-4f2e-be57-a4cb5c58e71f" />

</details>

## Method

<div align="center">
<img width="3687" height="396" alt="3_project_workflow" src="https://github.com/user-attachments/assets/f4957f48-187e-4e60-9eab-1e21da7b8ce2" />
<br><br>
<img width="3082" height="907" alt="5_experimental_methodology" src="https://github.com/user-attachments/assets/bd1f0b2e-b04f-4b6a-a58b-93e3f8f9e824" />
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

Built with PyTorch, scikit-learn, NumPy, SciPy and Matplotlib.
Code is under the MIT licence; datasets have their own terms.
