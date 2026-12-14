# Attention design

Attention multiplies features by learned weights in (0, 1) that depend on the input.

- **Spectral attention:** weights the 25 positions along the downsampled spectral axis. Purpose:
  emphasise informative wavelength regions. Weights are per region, not per original band.
- **Spatial attention** (as in CBAM): weights the 49 positions of the 7x7 feature map. Purpose:
  down-weight neighbours that probably belong to another field.
- **Channel / feature attention** (squeeze-and-excitation): not implemented, to keep the
  comparison focused. The optional `gated` fusion is a separate feature-weighting mechanism.

For each: average and max over channels → one small convolution → sigmoid → multiply
(`src/models/attention_modules.py`). Tests confirm the output equals input x weights.

Ablation: none (`fusion`), spectral only, spatial only, both (`attention`), on identical splits.
The attention modules add only 15 (spectral), 19 (spatial) or 34 (both) parameters, so a large gain would be surprising; compare
differences with the spread across seeds before claiming an effect.
