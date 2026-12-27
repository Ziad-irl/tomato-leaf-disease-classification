# Distillation results, round 2

- teacher: PlantDoc 82.73%, 91.73M parameters, 22.33 GMACs.
- baseline: PlantDoc 71.12%, 5.07M parameters, 1.25 GMACs.
- logits: PlantDoc 69.50%, 5.07M parameters, 1.25 GMACs.
- features: PlantDoc 69.77%, 5.07M parameters, 1.25 GMACs.
- Round 1, EfficientNet-B0 (4.02M): distilled 78.41%, baseline 78.27%.
- Probability loss (logits vs baseline): -1.62 points, not statistically clear (could be chance), p = 0.088.
- Feature loss (features vs logits): +0.27 points, not statistically clear (could be chance), p = 0.892.
- Full distillation (features vs baseline): -1.35 points, not statistically clear (could be chance), p = 0.193.
- Gap to the teacher (features vs teacher): -12.96 points, statistically clear, p = 0.000.
- Target of 80% on PlantDoc: not reached (69.77%).
- Classes with the largest F1 gap to the teacher: bacterial_spot (+0.361), mosaic_virus (+0.232), yellow_leaf_curl (+0.149).
