# Methodology

## Data flow
1. Load and verify the cube (shape, class counts); repair non-finite values (none expected).
2. Split labelled pixels (below).
3. Fit per-band mean/std on **training pixels only**; apply to the whole cube.
4. Fit PCA (spatial branch input) on **training pixels only**.
5. Cut 7x7 patches lazily; image borders are reflected.
6. Train, choose the checkpoint on validation loss, test once.

No bands are removed beyond those already absent from the "corrected" files.

## Protocol A: stratified pixel split
10% train, 10% validation, 80% test per class, fixed seed. Test pixels sit next to training
pixels and appear inside training patches, so results are optimistic. `leakage_report` records
how often.

## Protocol B: spatially disjoint split
The image is cut into 20x20 blocks, each assigned to one set. Pixels closer than the patch size
to a higher-priority set (test > validation > train) are discarded, so no two patches from
different sets share a pixel. 500 random assignments are tried and the one with best class
coverage is kept (this uses labels to design the split, never model outputs). The resulting
proportions differ from A, and some classes may be absent from training or testing; both are
recorded in each run file. **A and B test different pixels and must not be ranked together.**

## Losses
Cross-entropy for true class y with logits z: `L = -log( exp(z_y) / Σ_k exp(z_k) )`. It is large
when the model gives the true class low probability. Default is plain cross-entropy, so that all
models are treated alike. Alternatives in the config: class weights `w_k ∝ 1/sqrt(n_k)` computed
from training labels (helps rare classes, may cost overall accuracy) and label smoothing.

## Optimisation
AdamW (lr 1e-3, weight decay 1e-4), batch 64, dropout 0.3, learning rate halved after 6 epochs
without validation improvement, early stopping after 15, at most 100 epochs.

## Training, validation, testing
Training data fits weights. Validation data picks the epoch and baseline hyperparameters.
Test data is used once, to report. If you change the design after seeing test numbers, say so.

## Metrics
- **OA:** fraction of test pixels correct; dominated by big classes.
- **AA:** mean of per-class accuracies; treats rare classes equally.
- **Per-class accuracy** (equals recall) and **precision** (how often a predicted label is right).
- **F1:** harmonic mean of precision and recall; macro-F1 averages over classes.
- **Cohen's kappa:** agreement beyond what the class proportions would give by chance.
- **Confusion matrix:** which classes are mistaken for which.
Classes with no test pixels are reported as null and excluded from averages.
