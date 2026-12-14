# Model architecture

![architecture](architecture.png)

```mermaid
flowchart LR
  X["7x7 patch, B standardised bands"] --> C["centre pixel spectrum (B)"]
  X --> P["PC1 of patch (1x7x7)"]
  C --> S["Spectral encoder: 3 x Conv1d, pool to 8, linear (64)"]
  P --> T["Spatial encoder: 3 x Conv2d, pool to 3x3, linear (64)"]
  S --> F["Fusion: LayerNorm each, concat (128), linear (64)"]
  T --> F
  F --> H["Linear head (16 classes)"]
```

| Model | Input it sees | Parameters (200 bands, 16 classes) |
|---|---|---|
| Spectral | one pixel's 200 values | 43,024 |
| Spatial | 7x7 patch of PC1 (no spectral shape) | 94,032 |
| Fusion | both of the above | 144,528 |
| Attention | same as fusion | 144,562 |

**Shapes (spectral):** (1, 200) → (16, 100) → (32, 50) → (64, 25) → pool (64, 8) → 512 → 64.
**Shapes (spatial):** (1, 7, 7) → (32, 7, 7) → (64, 7, 7) → (64, 7, 7) → pool (64, 3, 3) → 576 → 64.

The fused vectors are both 64-dimensional learned features, normalised before joining.
A dual-branch design was chosen over a 3-D CNN because it is cheaper on a CPU and because each
branch can be trained alone, which makes the ablation direct. The spatial branch gets exactly
the input of the spatial-only baseline.

**How the spectral branch learns signatures:** each filter responds to a local shape along the
band axis (a slope or dip); deeper layers combine them; pooling into 8 bins keeps coarse
position along the spectrum.
