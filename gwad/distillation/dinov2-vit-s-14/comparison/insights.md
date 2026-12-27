# Distillation results, round 3

- teacher: PlantDoc 82.73%, 91.73M parameters, 22.33 GMACs.
- baseline: PlantDoc 78.54%, 21.63M parameters, 5.51 GMACs.
- logits: PlantDoc 77.06%, 21.63M parameters, 5.51 GMACs.
- features: PlantDoc 77.33%, 21.63M parameters, 5.51 GMACs.
- Round 1, EfficientNet-B0 (4.02M): distilled 78.41%, baseline 78.27%.
- Probability loss (logits vs baseline): -1.48 points, not statistically clear (could be chance), p = 0.117.
- Feature loss (features vs logits): +0.27 points, not statistically clear (could be chance), p = 0.851.
- Full distillation (features vs baseline): -1.21 points, not statistically clear (could be chance), p = 0.211.
- Gap to the teacher (features vs teacher): -5.40 points, statistically clear, p = 0.000.
- Target of 80% on PlantDoc: not reached (77.33%).
- Classes with the largest F1 gap to the teacher: bacterial_spot (+0.142), mosaic_virus (+0.106), early_blight (+0.070).
