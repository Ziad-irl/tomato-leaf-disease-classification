# Final Training and Evaluation Report

This report summarizes the supplied EfficientNet-B0 + DINOv2, ConvNeXt V2-L + DINOv2-L, Swin-B, and ViT-L runs and the provided ensemble comparisons. The external PlantDoc evaluation set has **741 images across 8 classes**; `spider_mites` was excluded.

## Results overview

| Run | Configuration / selected setting | Validation accuracy | PlantDoc accuracy | PlantDoc macro F1 |
|---|---|---:|---:|---:|
| EfficientNet-B0 + DINOv2 ViT-B/14 | 6 + 34 epochs; EMA, no TTA | 99.93% | **82.73%** (613/741; 95% CI 79.84–85.28) | 0.8207 |
| ConvNeXt V2-L + DINOv2 ViT-L/14 | `WiSE 0.5 + TTA (PRIMARY)`, 308 px | not supplied in result table | **81.65%** (95% CI 78.7–84.3) | 0.8115 |
| Swin-B | 6 + 34 epochs; EMA, no TTA | 99.84% | **81.78%** (606/741; 95% CI 78.84–84.39) | 0.8118 |
| EfficientNet-B0 + ViT-L/16 | 5 + 45 epochs; best EMA, no TTA | 99.84% | **81.78%** (606/741; 95% CI 78.56–84.14) | 0.8082 |
| EfficientNet-B0 + DINOv2 + Swin-B | Equal 50/50 softmax probabilities | — | **82.86%** (614/741) | 0.8228 |
| EfficientNet-B0 + DINOv2 + Swin-B + ViT-L | Equal softmax probabilities | — | **83.13%** (616/741) | 0.8259 |

Validation figures are in-domain and should not be compared directly with PlantDoc results. Also, the EfficientNet-B0 + DINOv2 configuration has `USE_PLANTDOC_TRAIN=true` and `FIELD_FRAC=0.1`; the other listed model configurations have PlantDoc training disabled. This training difference matters when comparing cross-domain performance.

## ConvNeXt V2-L resolution and TTA results

| Setting | Top-1 | 95% CI | Top-2 | Macro F1 |
|---|---:|---:|---:|---:|
| Old 224 (sanity) | 82.73% | 79.8–85.3 | 90.55% | 0.8208 |
| Old 224 + TTA | 82.73% | 79.8–85.3 | 89.88% | 0.8195 |
| Old 308 + TTA | 81.65% | 78.7–84.3 | 90.01% | 0.8098 |
| New 308 | 81.78% | 78.8–84.4 | 89.61% | 0.8091 |
| New 308 + TTA | 81.92% | 79.0–84.5 | 90.01% | 0.8133 |
| WiSE 0.5 + TTA (primary) | 81.65% | 78.7–84.3 | 89.88% | 0.8115 |

## Ensemble comparisons

The supplied ensemble table reports 82.86% for `Swin + Old` and 83.13% for `ViTL + Swin + Old`. The latter is the highest listed PlantDoc accuracy. Pairwise McNemar p-values from the supplied comparison are 1.0000 for `Swin + Old` vs Old and 0.7011 for `ViTL + Swin + Old` vs Old; neither comparison is statistically significant at 0.05. These p-values do not establish that the ensembles are equivalent.

Generated blended confusion matrices use the aligned 741-row label/logit arrays in the supplied folders and average softmax probabilities. Their calculated correct counts (614/741 and 616/741) match the supplied ensemble table. See [`SwinB/confusion_blended.png`](SwinB/confusion_blended.png) and [`ViTL/confusion_blended.png`](ViTL/confusion_blended.png), with count tables alongside.

## Training configurations

### EfficientNet-B0 + DINOv2 ViT-B/14
- 91.7M parameters; input 224; 6 + 34 epochs; batch 48/GPU; 4,000 samples/class/epoch; seed 42.
- Phase learning rates: head 0.0004, CNN 0.0002, ViT 0.00006; layer decay 0.8; weight decay 0.05.
- MixStyle p=0.5, alpha=0.1; MixUp 0.2; CutMix 1.0; EMA 0.999; label smoothing 0.1.
- PlantDoc training enabled for 10% field fraction; spider mites excluded.

### ConvNeXt V2-L + DINOv2 ViT-L/14
- Input 224; phases 3 + 12; 2,000 samples/class/epoch; spider mites excluded; PlantDoc training disabled; seed 42.
- Training notebook variants: `AgriSense_v7...` uses batch 12/GPU and accumulation 4; `AgriSense_v7b...` uses batch 8/GPU and accumulation 6.
- Phase learning rates: head 0.0003, CNN 0.00005, ViT 0.00003; layer decay 0.85; weight decay 0.05; EMA 0.998.

### Swin-B
- 86.8M parameters; input 224; 6 + 34 epochs; batch 48/GPU; 4,000 samples/class/epoch; seed 42.
- Head LR 0.0003, backbone LR 0, ViT LR 0.00005; layer decay 0.85; weight decay 0.05; EMA 0.999.
- PlantDoc training disabled; spider mites excluded.

### EfficientNet-B0 + ViT-L/16
- 309.6M parameters; input 224; 5 + 45 epochs; batch 24/GPU; 2,000 samples/class/epoch; seed 42.
- Phase learning rates: head 0.0003, CNN 0.0001, ViT 0.00003; layer decay 0.8; weight decay 0.05; EMA 0.998.
- PlantDoc training disabled; spider mites excluded.

## Audit status

The supplied PlantDoc audit sheet contains 741 rows and all verdict/corrected-label fields are empty. It does not establish that the blended evaluation data is label-clean. See [`PlantDoc_Audit/AUDIT_REPORT.md`](PlantDoc_Audit/AUDIT_REPORT.md) and the included audit pages.

## Files

- [`EffB0_DINOv2/`](EffB0_DINOv2/) — two training notebooks, config, history, curves, confusion matrix, and results text.
- [`ConvNeXtV2L_DINOv2L/`](ConvNeXtV2L_DINOv2L/) — the three ConvNeXt V2-L training notebooks and `results.csv`.
- [`SwinB/`](SwinB/) — both Swin notebooks, history, curves, individual and blended confusion matrices, and results text.
- [`ViTL/`](ViTL/) — training notebook, history, curves, original confusion matrix, ensemble results, wrong predictions, and blended confusion matrix.
- [`PlantDoc_Audit/`](PlantDoc_Audit/) — audit sheet, all 24 supplied pages, and the audit report.
