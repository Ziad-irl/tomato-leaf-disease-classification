# Member Report — Abdallah

## Overview / Role
Abdallah designed, trained, and exhaustively evaluated **AgriNet-V2**, a compact hybrid CNN–Transformer architecture with **taxonomy-routed Mixture-of-Experts (MoE)** for 9-class tomato leaf disease classification, and also contributed a second-generation hybrid checkpoint (`hybrid_model_v1/last_ema.pth`) used as the **teacher model** in Gwad's knowledge distillation pipeline.

## Work Done

### 1. AgriNet-V2 (`hybrid_model_v0/`)
- **Architecture:** EfficientNet-B0 backbone (strides 8/16/32, 3.60M params) → 1×1 lateral + top-down merge + depthwise-separable fusion + convolutional positional encoding → 14×14×384 (196 tokens + CLS) → 4 Transformer blocks (`Block 0/2` dense ConvFFN, `Block 1/3` 5-expert top-2 taxonomy-routed MoE FFN) → concat CLS + mean token (768-d) → 9-class head + 5-group auxiliary head (`bacterial`, `fungal`, `healthy`, `pest`, `viral`).
- **Domain generalization:** MixStyle perturbation (`p = 0.5, α = 0.1`) in early CNN stages.
- **Data & Training:** Balanced 9-class dataset (`balanced-classifier-plantdoc`), 224×224 input, 43-epoch checkpoint (`hybrid_model_v0/best.pt`, 52 MB). An earlier Colab training notebook (`AgriNet_v2_Kaggle_9cls.ipynb`, 25-epoch schedule) is also kept at the top level.
- **Full Evaluation Suite (`hybrid_model_v0/`):** Evaluated zero-shot on PlantDoc (9 classes, `n = 743`) with 1,000-sample bootstrap CIs, view/TTA/precision ablations, calibration + temperature scaling, complexity/latency profiling (Tesla T4 & CPU), taxonomy-group analysis, MoE expert routing telemetry, and 4-method XAI faithfulness (`Grad-CAM`, `Grad-CAM++`, `Rollout`, `Fused` vs. random on 100 stratified images).

### 2. Hybrid Model v1 (`hybrid_model_v1/last_ema.pth`) & `hybrid_model_final.pth`
- `hybrid_model_v1/last_ema.pth` (351 MB / 367,300,897 bytes): larger hybrid checkpoint corresponding in size (~350 MiB fp32) to the 91.73M EfficientNet-B0 + DINOv2 ViT-B/14 fusion teacher referenced as `last-ema-pth` in Gwad's distillation experiments (82.73% on 8-class PlantDoc, `n = 741`).
- `hybrid_model_final.pth` (126 MB, timestamp June 2026): standalone checkpoint with no accompanying metrics or notebook in this directory.

## Results Summary — AgriNet-V2 on PlantDoc (`n = 743`, 9 classes)

Source: [hybrid_model_v0/metrics/metrics.json](hybrid_model_v0/metrics/metrics.json), [hybrid_model_v0/complexity/complexity.json](hybrid_model_v0/complexity/complexity.json), [hybrid_model_v0/complexity/latency.json](hybrid_model_v0/complexity/latency.json), [AgriNetV2_Report.pdf](AgriNetV2_Report.pdf).

| Metric | Value |
|---|---|
| In-domain best validation accuracy (from PDF) | 99.86% |
| **PlantDoc Top-1 Accuracy (95% CI)** | **80.89%** (77.93%–83.45%) |
| Balanced Accuracy | 72.13% |
| Macro F1 (95% CI) | **0.7132** (0.6841–0.7366) |
| Macro F1 (excl. 2-image `spider_mites`, from PDF) | 0.802 |
| Weighted F1 / Weighted Precision | 0.8033 / 0.8154 |
| MCC / Cohen's κ | 0.7812 / 0.7788 |
| Top-2 / Top-3 Accuracy | 87.21% / 90.44% |
| Macro AUC (OvR) / Macro AP | 0.8859 / 0.7322 |
| Taxonomy Group Acc (class pred / group head / router L0 / router L1) | 87.08% / 87.21% / 87.35% / 87.21% |
| Wrong class but right taxonomy group | 32.39% |
| ECE / NLL / Brier (raw) | 0.0837 / 0.8419 / 0.3260 |
| ECE / NLL (after temperature scaling, `T = 1.19`) | 0.0348 / 0.8152 |
| Selective accuracy @ 90% / 80% / 70% / 50% coverage | 85.35% / 88.72% / 89.23% / 89.52% |
| Total / Active Parameters | 13.50M / 9.91M |
| Compute (224×224) | 3.42 GFLOPs (1.71 GMACs) |
| Model Size (fp32 / fp16 / est. int8) | 54.0 MB / 27.0 MB / 13.5 MB |
| Tesla T4 Latency (bs=1 fp32 / bs=32 fp16 / bs=64 fp16) | 13.96 ms (72 img/s) / 1.26 ms (793 img/s) / 1.24 ms (808 img/s) |
| CPU Latency (bs=1 fp32 / bs=8 fp32) | 48.76 ms (20.5 img/s) / 38.51 ms (26.0 img/s) |

### Per-Class PlantDoc Metrics

| Class | Support | Precision | Recall | F1 | AUC (OvR) |
|---|---:|---:|---:|---:|---:|
| `bacterial_spot` | 110 | 0.8243 | 0.5545 | 0.6630 | 0.8513 |
| `early_blight` | 88 | 0.7843 | 0.9091 | 0.8421 | 0.9826 |
| `healthy` | 63 | 0.7143 | 0.9524 | 0.8163 | 0.9716 |
| `late_blight` | 111 | 0.8217 | 0.9550 | 0.8833 | 0.9797 |
| `leaf_mold` | 91 | 0.9452 | 0.7582 | 0.8415 | 0.9070 |
| `mosaic_virus` | 54 | 0.7544 | 0.7963 | 0.7748 | 0.9707 |
| `septoria_leaf_spot` | 149 | 0.8075 | 0.8725 | 0.8387 | 0.9424 |
| `spider_mites` | 2 | 0.0000 | 0.0000 | 0.0000 | 0.4399 |
| `yellow_leaf_curl` | 75 | 0.8387 | 0.6933 | 0.7591 | 0.9279 |

### View / TTA / Precision Ablation (`variants_view_tta_precision.csv`)

| View | Flip TTA | Precision | Acc | Macro F1 | ECE |
|---|---|---|---:|---:|---:|
| squash | False | fp32 | 80.89% | 0.7132 | 0.0837 |
| squash | True | fp32 | 80.89% | 0.7148 | 0.0781 |
| center | False | fp32 | 80.35% | 0.7096 | 0.0815 |
| center | True | fp32 | 79.95% | 0.7058 | 0.0802 |
| squash | False | fp16 autocast | 80.89% | 0.7133 | 0.0841 |

### Key Strengths & Limitations
- **Best PlantDoc accuracy & efficiency** among the 9-class team benchmark models (80.89%, 13.50M params, 3.42 GFLOPs).
- **Main errors:** `bacterial_spot` recall 55.45% (22 confused with `septoria_leaf_spot`, 8 `early_blight`, 8 `late_blight`, 7 `healthy`); `yellow_leaf_curl` confused with `mosaic_virus` (10) and `healthy` (7).
- **Dead expert:** the `pest` expert receives only **0.0015** mean gate weight in both MoE layers (flagged dead) due to scarcity of pest classes in training; `spider_mites` (n=2) scores 0.0000.
- **Overconfidence:** mean confidence on errors is 0.837 vs. 0.905 on correct predictions (`ECE = 0.0837`, reducible to `0.0348` via temperature scaling `T = 1.19`).

## Key Artifacts
- [AgriNetV2_Report.pdf](AgriNetV2_Report.pdf) — 5-page publication-style evaluation report
- [hybrid_model_v0/REPORT.md](hybrid_model_v0/REPORT.md) — auto-generated summary table
- [hybrid_model_v0/metrics/metrics.json](hybrid_model_v0/metrics/metrics.json) & [hybrid_model_v0/metrics/classification_report.txt](hybrid_model_v0/metrics/classification_report.txt)
- [hybrid_model_v0/metrics/variants_view_tta_precision.csv](hybrid_model_v0/metrics/variants_view_tta_precision.csv)
- [hybrid_model_v0/complexity/complexity.json](hybrid_model_v0/complexity/complexity.json) & [hybrid_model_v0/complexity/latency.json](hybrid_model_v0/complexity/latency.json)
- [hybrid_model_v0/best.pt](hybrid_model_v0/best.pt) (52 MB) — AgriNet-V2 checkpoint
- [hybrid_model_v1/last_ema.pth](hybrid_model_v1/last_ema.pth) (351 MB) — hybrid v1 EMA checkpoint
- [hybrid_model_final.pth](hybrid_model_final.pth) (126 MB) — undocumented checkpoint
- [AgriNet_v2_Kaggle_9cls.ipynb](AgriNet_v2_Kaggle_9cls.ipynb), [hybrid_model_v0/agrinet-v2-1.ipynb](hybrid_model_v0/agrinet-v2-1.ipynb), [hybrid_model_v0/agrinet-v2-full-evaluation.ipynb](hybrid_model_v0/agrinet-v2-full-evaluation.ipynb)

## Folder Map
```text
Abdallah/
├── REPORT.md                           (this report)
├── AgriNetV2_Report.pdf                (duplicate of hybrid_model_v0/AgriNetV2_Report.pdf)
├── agrinet-v2-full-evaluation.ipynb    (duplicate of hybrid_model_v0/agrinet-v2-full-evaluation.ipynb)
├── AgriNet_v2_Kaggle_9cls.ipynb        (earlier Colab 25-epoch training notebook)
├── hybrid_model_final.pth              (126 MB, undocumented checkpoint)
├── hybrid_model_v0/                    (AgriNet-V2: best.pt, metrics/, complexity/, plots/, xai/, notebooks, PDF)
└── hybrid_model_v1/
    └── last_ema.pth                    (351 MB, hybrid v1 EMA checkpoint)
```

## Issues & Cleanup Suggestions (Not Modified)
1. **Verified byte-identical duplicates (`cmp`):**
   - `AgriNetV2_Report.pdf` ≡ `hybrid_model_v0/AgriNetV2_Report.pdf` — keep one copy.
   - `agrinet-v2-full-evaluation.ipynb` ≡ `hybrid_model_v0/agrinet-v2-full-evaluation.ipynb` — keep one copy.
2. **Missing documentation:** `hybrid_model_v1/` contains only `last_ema.pth` (no eval JSON, notebook, or training script), and `hybrid_model_final.pth` has no metadata describing which architecture/dataset/accuracy it corresponds to.
3. **Evaluation note:** `agrinet-v2-1.ipynb` noted **5 flagged near-duplicates** inside PlantDoc (where AgriNet-V2 scored 100%); duplicate-free accuracy on `n = 738` is **80.35%** (`center` crop). Consider documenting the exact deduplication list in future reports.
4. **Possible future folder tweak:** rename `hybrid_model_v0/` → `agrinet_v2/` and add a README to `hybrid_model_v1/` documenting its architecture (EfficientNet-B0 + DINOv2 ViT-B/14 fusion) and metrics.
