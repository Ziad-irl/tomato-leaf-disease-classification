# Member Report — Shaker

## Overview / Role
Shaker built a rigorously controlled, reproducible **paired transfer-learning benchmark** comparing **ImageNet-pretrained ViT-B/16** (proposed) against **ImageNet-pretrained ResNet50** (baseline) on the balanced 9-class tomato training corpus, with a strict external-test firewall evaluating on **PlantDoc (`n = 743`, 9 classes)** using seed 42, statistical significance testing, calibration, and explainability maps.

## Work Done
- **Dataset & Protocol (`04_Dataset_and_Protocol/`):**
  - Training pool: `balanced-classifier-plantdoc` — **160,793 images** across 9 tomato classes (`train` = 160,793, `val` = 0; ~17,722–17,995 images per class).
  - External test set (strict firewall): **PlantDoc**, 743 images across 9 matching classes (`bacterial_spot` 110, `early_blight` 88, `healthy` 63, `late_blight` 111, `leaf_mold` 91, `septoria_leaf_spot` 149, `spider_mites` 2, `mosaic_virus` 54, `yellow_leaf_curl` 75).
  - Both models use official `IMAGENET1K_V1` weights, 224×224 resize, identical normalization, splits, and training budget (12 epochs: epoch 1 head warmup at `lr = 1e-3`, epochs 2–12 full fine-tuning with cosine decay from `1e-4` head / `1e-5` backbone down to `5e-6`).
  - Training executed on Kaggle (`05_Reproducibility/training_kaggle.ipynb`); matched inference & evaluation executed on local CUDA (`05_Reproducibility/testing_local_cuda.ipynb`).
- **Models:**
  1. **ViT-B/16 (Proposed):** 85.81M params, 343.3 MB checkpoint, head-warmup trainable params 6,921.
  2. **ResNet50 (Baseline):** 23.53M params, 94.4 MB checkpoint, head-warmup trainable params 18,441.
- **Analysis & Explainability:** Paired exact McNemar test, 1,000-sample paired bootstrap CIs, ROC/PR curves, calibration (ECE, Brier), confusion matrices, t-SNE embeddings, and raw + visualized XAI maps (Attention Rollout for ViT-B/16, Grad-CAM for ResNet50) on 4 deterministic examples.

## Results Summary (PlantDoc External Test, `n = 743`, Seed 42)

Sources: [experiment_summary.csv](Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/experiment_summary.csv), [efficiency_comparison.csv](Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/03_Model_Comparison/tables/efficiency_comparison.csv), [statistical_model_comparison.csv](Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/03_Model_Comparison/tables/statistical_model_comparison.csv).

| Metric | ViT-B/16 (Proposed) | ResNet50 (Baseline) | Difference (ViT − ResNet) |
|---|---:|---:|---:|
| Best Epoch (train acc at ep 12) | 12 (99.998%) | 12 (99.999%) | — |
| **PlantDoc Accuracy** | **79.68%** | 72.68% | **+7.00 pp** (95% CI: +4.57 to +9.42 pp) |
| Macro Precision | 0.7120 | 0.6447 | +0.0673 |
| Macro Recall | 0.7054 | 0.6407 | +0.0647 |
| **Macro F1** | **0.7017** | 0.6292 | **+0.0724** (95% CI: +0.0467 to +0.0966) |
| Weighted F1 | 0.7894 | 0.7137 | +0.0758 |
| Top-3 Accuracy | **91.92%** | 90.58% | +1.35 pp |
| Macro ROC-AUC / Macro AP | **0.9522 / 0.8458** | 0.9399 / 0.7933 | +0.0123 / +0.0525 |
| ECE | 0.0398 | **0.0384** | +0.0014 |
| Brier Score | **0.3112** | 0.3894 | -0.0782 |
| Total Parameters | 85.81M | **23.53M** | 3.65× larger |
| Checkpoint Size | 343.3 MB | **94.4 MB** | 3.64× larger |
| Training Time | 11,100 s (~3.08 h) | **5,876 s (~1.63 h)** | 1.89× longer |
| Inference Latency (CUDA FP16, batch) | 90.34 ms | **32.76 ms** | 2.76× slower |
| Throughput (images/sec) | 354.2 img/s | **976.8 img/s** | 2.76× lower |
| Peak GPU Memory Allocated | 693.6 MiB | **326.3 MiB** | 2.13× higher |

**Statistical Test (McNemar exact, seed 42):**
- Both correct: `519` | ViT right / ResNet wrong: `73` | ResNet right / ViT wrong: `21` | Both wrong: `130`
- Exact two-sided p-value: **`6.654 × 10⁻⁸`** (Holm-adjusted: `6.654 × 10⁻⁸`) — ViT-B/16 significantly outperforms ResNet50.

### Per-Class PlantDoc Metrics

Sources: [01_ViT_B16_Proposed/results/per_class.csv](Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/01_ViT_B16_Proposed/results/per_class.csv), [02_ResNet50_Baseline/results/per_class.csv](Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/02_ResNet50_Baseline/results/per_class.csv).

| Class | Support | ViT-B/16 Prec | ViT-B/16 Rec | ViT-B/16 F1 | ResNet50 Prec | ResNet50 Rec | ResNet50 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bacterial spot` | 110 | 0.7349 | 0.5545 | **0.6321** | 0.6000 | 0.3818 | 0.4667 |
| `Early blight` | 88 | 0.7732 | 0.8523 | **0.8108** | 0.7157 | 0.8295 | 0.7684 |
| `Healthy` | 63 | 0.8219 | 0.9524 | **0.8824** | 0.7000 | 0.8889 | 0.7832 |
| `Late blight` | 111 | 0.7910 | 0.9550 | **0.8653** | 0.8145 | 0.9099 | 0.8596 |
| `Leaf mold` | 91 | 0.8800 | 0.7253 | **0.7952** | 0.8158 | 0.6813 | 0.7425 |
| `Septoria leaf spot` | 149 | 0.8000 | 0.9128 | **0.8527** | 0.7293 | 0.8859 | 0.8000 |
| `Spider mites` | 2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `Mosaic virus` | 54 | 0.7414 | 0.7963 | **0.7679** | 0.5735 | 0.7222 | 0.6393 |
| `Yellow leaf curl virus` | 75 | 0.8654 | 0.6000 | **0.7087** | 0.8537 | 0.4667 | 0.6034 |

## Key Artifacts
- [Pretrained ViT-B16 for Tomato Disease Classification.pdf](Pretrained%20ViT-B16%20for%20Tomato%20Disease%20Classification.pdf) — full written report
- [experiment_summary.csv](Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/experiment_summary.csv)
- [final_model_comparison.csv](Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/03_Model_Comparison/tables/final_model_comparison.csv), [efficiency_comparison.csv](Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/03_Model_Comparison/tables/efficiency_comparison.csv), [statistical_model_comparison.csv](Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/03_Model_Comparison/tables/statistical_model_comparison.csv)
- Checkpoints: [ViT-B/16 best_model.pt](Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/01_ViT_B16_Proposed/checkpoint/best_model.pt), [ResNet50 best_model.pt](Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/02_ResNet50_Baseline/checkpoint/best_model.pt)
- Reproducibility notebooks: [training_kaggle.ipynb](Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/05_Reproducibility/training_kaggle.ipynb), [testing_local_cuda.ipynb](Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/05_Reproducibility/testing_local_cuda.ipynb)

## Folder Map
```text
shaker/
├── REPORT.md                                                (this report)
├── Pretrained ViT-B16 for Tomato Disease Classification.pdf (duplicate of 06_Report_PDF/)
└── Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/
    ├── experiment_summary.csv
    ├── 01_ViT_B16_Proposed/        (checkpoint, training history, results, figures, XAI raw maps)
    ├── 02_ResNet50_Baseline/       (checkpoint, training history, results, figures, XAI raw maps)
    ├── 03_Model_Comparison/        (comparison tables, paired bootstrap data, PDF/PNG figures)
    ├── 04_Dataset_and_Protocol/    (data_splits.csv, class_support.csv, distribution figures)
    ├── 05_Reproducibility/         (training_kaggle.ipynb, testing_local_cuda.ipynb)
    └── 06_Report_PDF/              (PDF report)
```

## Issues & Cleanup Suggestions (Not Modified)
1. **Verified byte-identical duplicate (`cmp`):** `Pretrained ViT-B16 for Tomato Disease Classification.pdf` at top level ≡ copy in `06_Report_PDF/` — keep one copy.
2. **Single seed only:** Although the notebook header mentions seeds `42, 43, 44`, only **seed 42** is present in this directory (`n_completed = 1`, `SD N/A`). Adding seeds 43 & 44 would complete the planned multi-seed study.
3. **Validation split = 0:** In `class_support.csv`, all 160,793 images are in `train` with `val = 0`, so epoch 12 (`best_epoch = 12`) is simply the last epoch rather than an independent validation-selected checkpoint.
4. **Missing FLOPs / GFLOPs:** Efficiency CSV reports params, latency, throughput, and peak VRAM, but not GFLOPs (left as `N/R` in the team benchmark report).
5. **Very strong folder hygiene otherwise** — numbered subfolders, paired CSVs, raw `.npz` XAI maps, and PDF vector figures make this the cleanest-structured experiment package in the repo.
