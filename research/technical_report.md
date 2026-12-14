# Spectral-Spatial Deep Learning for Hyperspectral Image Classification
**Technical report (pre-results draft)** · Laiba Aamir

## 1. Abstract
This project builds a reproducible pipeline to test whether spatial context improves
hyperspectral pixel classification over spectra alone, under both random-pixel and spatially
disjoint evaluation. The implementation is complete and tested on synthetic arrays.
**Experiments on real data have not been run, so this report makes no findings.**

## 2. Introduction
Hyperspectral images record a spectrum at every pixel, supporting material and land-cover
recognition. Neighbouring pixels carry context that a per-pixel classifier ignores.

## 3. Hyperspectral imaging background
See [research_background.md](research_background.md).

## 4. Problem statement
See [problem_statement.md](problem_statement.md).

## 5. Research objectives
See [research_objectives.md](research_objectives.md).

## 6. Related work
SVMs were shown to handle high-dimensional hyperspectral data well (Melgani & Bruzzone, 2004).
Deep approaches followed with stacked autoencoders (Chen et al., 2014), 1-D spectral CNNs (Hu et
al., 2015) and 3-D CNNs (Chen et al., 2016), then spectral-spatial residual and hybrid networks
(Zhong et al., 2018; Roy et al., 2020). Reviews are given by Li et al. (2019) and Audebert et al.
(2019). Nalepa et al. (2019) showed that patch-based evaluation on a single scene can leak test
information and inflate accuracy. Full list: [references.md](references.md).

## 7. Dataset description
| | Indian Pines | Pavia University | Salinas |
|---|---|---|---|
| Sensor | AVIRIS | ROSIS | AVIRIS |
| Size (pixels) | 145 x 145 | 610 x 340 ¹ | 512 x 217 |
| Bands used | 200 | 103 | 204 |
| Pixel size | 20 m ² | 1.3 m | 3.7 m |
| Wavelengths | 0.4-2.5 µm | not stated on source page | AVIRIS range |
| Classes | 16 | 9 | 16 |
| Labelled pixels | 10,249 | 42,776 | 54,129 |
| Format | MATLAB | MATLAB | MATLAB |
| Licence | none stated (original release CC0) | none stated | none stated |

¹ The source page says 610 x 610 with empty samples discarded; 610 x 340 is the size commonly
reported for the file and will be verified on loading. ² From the Purdue record.

**Primary choice: Indian Pines.** It is the smallest, so it trains on a CPU, and its imbalance
and similar crop classes make it a demanding test. Its weaknesses: very few pixels for some
classes, coarse resolution with mixed pixels, and a small area that makes disjoint splits hard.
Pavia University has finer resolution and may suit spatial learning better.

## 8. Data preprocessing
## 9. Spectral feature extraction
## 10. Spatial feature extraction
## 11. Proposed architecture
## 12. Training methodology
Sections 8-12: see [methodology.md](methodology.md), [model_architecture.md](model_architecture.md)
and [attention_design.md](attention_design.md). Spectral features are learned by a 1-D CNN from
the centre spectrum (classical models use the standardised spectrum directly); spatial features
by a 2-D CNN from a 7x7 patch of the first principal component.

## 13. Experimental setup
See [experiments.md](experiments.md). Development machine: 2 CPU cores, about 8 GB RAM, no GPU.

## 14. Evaluation metrics
OA, AA, kappa, per-class accuracy, precision, recall, F1 and confusion matrices.

## 15. Results
Not available: the dataset files have not been supplied to the development environment.

## 16. Discussion
To be written from actual results. Questions to answer: does fusion beat the single branches
under both protocols; is any gap larger than seed spread; which classes are confused; how much
does accuracy drop under protocol B; does the simple `svm_spatial_mean` baseline match the CNNs?

## 17. Limitations
Single scene; small spatial extent; uncalibrated digital values; one patch size; spatial branch
sees few components; baselines and networks are selected on different criteria (macro-F1 vs
loss); validation labels add to the labelling budget; no cross-dataset test; no GPU-scale tuning.

## 18. Conclusion
The pipeline is ready. The research question is open.

## 19. References
See [references.md](references.md).
