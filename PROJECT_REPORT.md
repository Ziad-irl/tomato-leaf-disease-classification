# Graduation Project Report — Cross-Domain Tomato Leaf Disease Classification

> **Status snapshot:** As of December 27, 2026 (`grad-2`).
> This report consolidates the work of all four team members — **Abdallah**, **Shaker**, **Ziad**, and **Gwad** — together with shared datasets, literature, and presentations.

## 1. Project Goal
Build and rigorously evaluate **generalizable, edge-deployable tomato leaf disease classifiers** that transfer from controlled training corpora to **unseen real-world field images** (PlantDoc and multi-continent field benchmarks), while addressing:
1. **Cross-domain generalization** (lab → field gap, background shortcuts, domain shift).
2. **Data leakage detection & removal** (internal split leakage and hidden perceptual/semantic duplicates).
3. **Architecture & efficiency trade-offs** (CNNs, ViTs, hybrid CNN–Transformers, MambaVision SSM, Mixture-of-Experts, YOLO26, and biological foundation models).
4. **Edge deployment & safety** (knowledge distillation, calibration, selective prediction, and OOD rejection for greenhouse robots).

## 2. Workstream Overview

```mermaid
flowchart LR
    D["Shared Data & Literature (data/plantDoc, papers/, documents/)"]
    A["Abdallah: AgriNet-V2 Hybrid MoE + v1 Teacher"]
    S["Shaker: Paired ViT-B/16 vs ResNet50 Benchmark"]
    G["Gwad: ViT-MoE Audits, MambaVision-MoE, YOLO26, Distillation"]
    Z["Ziad: Zero-Leakage Multi-Continent DG (v2.0) + Egypt RGB-D"]
    O["Consolidated Project Outcomes & Edge Candidates"]

    D --> A
    D --> S
    D --> G
    D --> Z
    A -->|"last_ema.pth teacher"| G
    A --> O
    S --> O
    G --> O
    Z --> O
```

## 3. Team & Responsibilities

| Member | Primary Contributions | Folder | Individual Report |
|---|---|---|---|
| **Abdallah** | **AgriNet-V2** (EfficientNet-B0 + MixStyle + 4-block Transformer + 5-expert Taxonomy MoE) with full eval/XAI/complexity suite; `hybrid_model_v1/last_ema.pth` (larger teacher checkpoint) | [Abdallah/](Abdallah/) | [Abdallah/REPORT.md](Abdallah/REPORT.md) |
| **Shaker** | Reproducible **paired transfer-learning benchmark** of pretrained **ViT-B/16 vs. ResNet50** (seed 42), McNemar & bootstrap tests, calibration, t-SNE, and XAI maps | [shaker/](shaker/) | [shaker/REPORT.md](shaker/REPORT.md) |
| **Ziad** | **Zero-leakage multi-continent DG (`v2.0`)**: 3-layer `MD5+dHash+DINOv2` leakage shield, 10 global datasets, Native-224px law, `DINOv2-B/14` + `BioCLIP` champions, `MEMO` TTA, Conformal/OOD, and Egyptian RGB-D greenhouse robot test | [ziad/](ziad/) | [ziad/REPORT.md](ziad/REPORT.md) |
| **Gwad** | **ViT-MoE verification & leak-free ablations** (8 experiments + full 10-exp DDP retrain), **MambaVision-T-MoE v1 & v2**, **YOLO26-cls** benchmark, **3-round knowledge distillation** for edge, and **Green-Anchored Leaf Focus Regularization** spec | [gwad/](gwad/) | [gwad/REPORT.md](gwad/REPORT.md) |

## 4. Datasets

- **Custom balanced 9-class corpus (`balanced-classifier-plantdoc`):** **160,793 images** (~17,722–17,995 per class; 70/15/15 split = `112,555 / 24,119 / 24,119` in most runs). Cleaned of **484 / 743** dHash/pHash overlaps against PlantDoc (`t ≤ 10`) from the earlier 234k `Balanced_Classifier_64` pool (see [documents/grad_2_presentation.pdf](documents/grad_2_presentation.pdf)).
- **PlantVillage:** Lab-background benchmark (used in Gwad's baseline retrain and Salman et al. 2025 paper checkpoints).
- **PlantDoc external tomato test (`data/plantDoc/`):** **743 field images, 9 matching classes** (`target_spot` absent in PlantDoc):

| Class | Count | Class | Count | Class | Count |
|---|---:|---|---:|---|---:|
| `septoria_leaf_spot` | 149 | `early_blight` | 88 | `mosaic_virus` | 54 |
| `late_blight` | 111 | `yellow_leaf_curl` | 75 | `spider_mites` | **2** |
| `bacterial_spot` | 110 | `healthy` | 63 | **Total** | **743** |
| `leaf_mold` | 91 | | | | |

- **Additional global datasets (Ziad `v2.0`):** `FieldPlant` (Cameroon), `PlantWild` (Global), `Eng-2026 E2` (South Asia), `Taiwan`, `Tomato-Village` (India), plus **25 live Egyptian RGB-D greenhouse captures** (`Test_2/3/4.mp4`).

## 5. Consolidated Model Results

> **Compare protocols carefully:**
> - **Group A (Raw `plan-doc` / PlantDoc, 9 classes, `n = 743`)** is the shared benchmark across Abdallah, Shaker, Gwad, and Ziad Phases I–II.
> - **Group B (Distillation, 8 classes, `n = 741`)** excludes `spider_mites` (only 2 PlantDoc images).
> - **Group C (Strict Zero-Leakage Multi-Continent, `v2.0`)** applies Ziad's extra frozen `DINOv2-B/14` cosine `≥ 0.96` shield, removing **188 additional hidden semantic leaks** in `plan-doc` (so Group C numbers are lower but strictly leak-free).

### Group A — External PlantDoc Tomato Benchmark (`n = 743`, 9 classes)

| Model | Owner | Params (M) | GFLOPs | In-Domain Test / Val | PlantDoc Acc | Macro F1 | W-F1 | ECE | Source |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 3-Family Native-224px Ens (`ViT-S + Swin-B + ConvNeXt-B`, 42-view) | Ziad | ~196 | n/a | n/a | **83.98%** | **0.7434** | **0.8349** | **0.0333** | [experiments.csv](ziad/tomato-leaf-disease-classification/results/experiments.csv) |
| `Swin-B-224` (`TTA10`) | Ziad | n/a | n/a | 99.89% val | **82.64%** | 0.7301 | 0.8213 | 0.0469 | [experiments.csv](ziad/tomato-leaf-disease-classification/results/experiments.csv) |
| `ConvNeXt-B-224` (`TTA8`) | Ziad | n/a | n/a | 99.87% val | 82.50% | 0.7282 | 0.8207 | 0.0617 | [experiments.csv](ziad/tomato-leaf-disease-classification/results/experiments.csv) |
| `ViT-S/16-224` (`TTA6`) | Ziad | n/a | n/a | n/a | 82.23% | 0.7267 | 0.8166 | 0.0484 | [experiments.csv](ziad/tomato-leaf-disease-classification/results/experiments.csv) |
| **AgriNet-V2** (1-view, Taxonomy MoE) | Abdallah | **13.50** (9.91 act) | **3.42** | 99.86% val | **80.89%** | **0.7132** | **0.8033** | 0.0837 | [metrics.json](Abdallah/hybrid_model_v0/metrics/metrics.json) |
| `ViT-B/16` (IN-1K, linear head, seed 42) | Shaker | 85.81 | n/a | n/a | 79.68% | 0.7017 | 0.7894 | 0.0398 | [experiment_summary.csv](shaker/Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/experiment_summary.csv) |
| **MambaVision-T-MoE v2** (Reg + MixStyle + EMA) | Gwad | 57.46 | 10.58 | 99.84% test | 79.54% | 0.7007 | 0.7876 | 0.0738 | [vim-moe-reg/test.ipynb](gwad/training/vim-moe-reg/test.ipynb) |
| Paper ViT-MoE FULL (10-exp top-3 DDP) | Gwad | 90.08 | 35.13 | 99.70% test | 79.14% | 0.6944 | 0.7851 | 0.1747 | [metrics_summary.csv](gwad/training/vit-moe-paper-full-kaggle-ddp/vit_moe_paper_full/metrics_summary.csv) |
| MambaVision-T-MoE v1 (4-exp balanced) | Gwad | 91.15 | 12.99 | 99.82% test | 78.73% | 0.6943 | 0.7803 | n/a | [vim-moe/test.ipynb](gwad/training/vim-moe/test.ipynb) |
| ViT-MoE custom 9-cls (leak-free best val)* | Gwad | 88.28 | 35.13 | n/a | 78.20% | 0.6907 | 0.7737 | n/a | [experiments/README.md](gwad/training/experiments/README.md) |
| ViT-MoE custom 9-cls (leak-free v2, Nov 21) | Gwad | 88.28 | 35.13 | n/a | 76.04% | 0.6707 | 0.7530 | n/a | [experiments/README.md](gwad/training/experiments/README.md) |
| `yolo26m-cls` / `yolo26l-cls` (squash) | Gwad | 10.35 / 12.83 | 4.81 / 6.05 | 99.52% / 99.58% | 75.50% / 75.50% | 0.6637 / 0.6646 | 0.7467 / 0.7501 | 0.129 / 0.126 | [final_summary.json](gwad/training/yolo-cls-vs-agrinet-kaggle/_output_/yolo_cls_compare/final_summary.json) |
| `ResNet50` (IN-1K, linear head, seed 42) | Shaker | 23.53 | n/a | n/a | 72.68% | 0.6292 | 0.7137 | 0.0384 | [experiment_summary.csv](shaker/Tomato_ViT_B16_vs_ResNet50_External_PlantDoc_Seed42/experiment_summary.csv) |
| ViT-MoE PlantVillage 9-cls retrain | Gwad | 88.28 | 35.13 | n/a | 32.03% | 0.2045 | 0.2544 | n/a | [experiments/README.md](gwad/training/experiments/README.md) |
| Paper `MOE_REG_PV200` / `MOE_NOREG_PV200` (9-masked) | Gwad | 90.82 | n/a | n/a | 28.26% / 24.76% | 0.1222 / 0.1070 | 0.1632 / 0.1539 | n/a | [experiments/README.md](gwad/training/experiments/README.md) |

\* Earlier post-augmentation (leaky) ViT-MoE runs hit 81.70% (10-cls) and 79.27% (9-cls); see [gwad/training/experiments/README.md](gwad/training/experiments/README.md).

### Group B — Knowledge Distillation for Edge (`n = 741`, 8 classes, Gwad)

| Model | Params (M) | GMACs | fp16 MB | PlantDoc Acc | Macro F1 | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Teacher: EffNet-B0 + DINOv2 ViT-B/14 | 91.73 | 22.33 | 175.0 | **82.73%** | **0.8208** | 0.0374 |
| **Round 1: `EfficientNet-B0` (distilled)** | **4.02** | **0.38** | **7.7** | **78.41%** (vs 78.27% base) | 0.7721 | 0.0454 |
| Round 2: `TinyViT-5M` (base / features KD) | 5.07 | 1.25 | 9.7 | 71.12% / 69.77% | 0.6888 / 0.6741 | 0.0653 / 0.0782 |
| Round 3: `DINOv2 ViT-S/14` (base / features KD) | 21.63 | 5.51 | 41.3 | 78.54% / 77.33% | 0.7721 / 0.7617 | 0.0476 / 0.0669 |

### Group C — Zero-Leakage Multi-Continent Holdouts (`v2.0`, 0.00% Overlap, Ziad)

| Model / Ensemble | 5R Mean Top-1 | 5R Top-2 | 5R MF1 | 5R ECE | `plan-doc` (0% leak) | `FieldPlant` CM | `PlantWild` | `Eng-2026 E2` | `Taiwan` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1_Swin` | 63.81% | 79.64% | 0.6093 | 0.1649 | 61.78% | 47.94% | 53.2% | 63.4% | 92.7% |
| `M2_Swin` (Mix+SupCon+SWAD) | 63.96% | 79.61% | 0.6084 | 0.2171 | 62.58% | 47.70% | 51.5% | 64.4% | 93.6% |
| `M3_DINOv2` | 63.84% | 82.85% | 0.6089 | 0.1419 | 61.24% | **61.02%** | 50.4% | 63.4% | 83.1% |
| `M3b_BioCLIP` | 68.32% | 82.58% | 0.6514 | 0.1604 | **69.31%** | 48.43% | 53.5% | **73.2%** | **97.1%** |
| **`Ens2_DINOv2_BioCLIP` (50/50)** | **69.55%** | **84.88%** | **0.6622** | 0.1009 | 67.83% | 57.14% | 54.5% | 72.0% | 96.2% |
| **`Ens3_3Paradigm` (`M1+M3+M3b`)** | 68.28% | 84.36% | 0.6455 | **0.0995** | 66.08% | 55.45% | **56.1%** | 68.6% | 95.2% |

## 6. Key Findings Across the Entire Project
1. **Severe lab-to-field domain gap:** Pure PlantVillage models collapse to **24.8%–32.0%** on PlantDoc tomato images, and Salman et al. paper checkpoints falsely label **~28%** of images as absent `target_spot`.
2. **Multi-layer leakage discovery was essential:**
   - Splitting before vs. after augmentation changed PlantDoc accuracy by only **~1–3 pp**, showing custom-dataset diversity drove the main gain.
   - `dHash/pHash` scanning flagged **484/743 (65.1%)** PlantDoc overlaps in the earlier 234k pool (yielding the 160,793-image corpus).
   - Ziad's `DINOv2-B/14` cosine shield caught **408 additional hidden semantic leaks** (incl. **188 `plan-doc`** and **879 `Taiwan`** photos), explaining why strictly zero-leak `plan-doc` accuracy sits near **61%–69%** vs. **76%–84%** on raw `plan-doc`.
3. **Best single-model efficiency/accuracy frontier (Group A):** **AgriNet-V2** (Abdallah) achieves **80.89%** at **13.50M params / 3.42 GFLOPs** (up to 808 img/s fp16 on T4), beating Paper ViT-MoE by +4.85 pp while using 6.5× fewer params and 10.3× fewer FLOPs.
4. **Best edge-tiny candidate (Group B):** **Distilled `EfficientNet-B0`** (4.02M, 0.38 GMACs, 7.7 MB fp16) retains **94.8%** of the 91.73M teacher's accuracy (**78.41%** vs. 82.73% on 8-class PlantDoc), though KD alone did not statistically beat its non-KD baseline on lab-only data.
5. **Cross-paradigm foundation models dominate multi-continent generalization (Group C):** `BioCLIP + DINOv2-B/14` reaches **69.55%** 5-region mean (96.2% Taiwan, 72.0% South Asia, 57.1% Cameroon) with **−53.5%** lower ECE than Swin M2.
6. **Consistent failure modes across every model:**
   - `spider_mites` has only **2** PlantDoc samples and scores **0.0000 F1** everywhere, pulling Macro F1 down by ~8–9 pp.
   - `bacterial_spot` ↔ `septoria_leaf_spot` and `yellow_leaf_curl` ↔ `mosaic_virus` are the dominant biological confusions across all architectures.
   - Taxonomy MoE `pest` experts die (`0.0015` gate weight) in both AgriNet-V2 and MambaVision-T-MoE v2 due to pest data scarcity.
7. **Deployment framing matters:** On multi-leaf Cameroon field frames, leaf-box detection before classification lifted accuracy from **24.2% → 55.5% (+31.3 pts)**, and the Egyptian RGB-D depth+OOD gate rejected **100%** of greenhouse background false positives.

## 7. Shared Resources

### `documents/`
- [documents/Comparative_Benchmark_Report.pdf](documents/Comparative_Benchmark_Report.pdf) — 3-page comparative study across Paper ViT-MoE, AgriNet-V2, ViT-B/16, ResNet50, and MambaVision-T-MoE.
- [documents/grad_2_presentation.pdf](documents/grad_2_presentation.pdf) — 11-slide team presentation covering Stages 1–4 (paper verification, custom retrains, dHash/pHash leakage fix, and 5-model benchmark).

### `papers/`
- [fpls-16-1522985.pdf](papers/fpls-16-1522985.pdf) — *Frontiers in Plant Science* (2025), DOI `10.3389/fpls.2025.1522985` (7.44 MB).
- [nature.pdf](papers/nature.pdf) — Suguna & Sheshappa, *EURASIP J. Adv. Signal Process.* (2026:82), adaptive tomato leaf disease classification (2.68 MB).
- [nature_leaked.pdf](papers/nature_leaked.pdf) — Rajendran et al., *J. Plant Dis. Prot.* (2026, 133:91), ViT-CGA tomato disease classification (2.91 MB).
- [ISWAV8P1.pdf](papers/ISWAV8P1.pdf) — Abdellah et al., *Information Sciences with Applications* (Vol. 8, 2025), EfficientNetB3 multi-source tomato classification (1.31 MB).
- [Deep_Learning_for_Tomato_Leaf_Disease_Classificati.pdf](papers/Deep_Learning_for_Tomato_Leaf_Disease_Classificati.pdf) — *Trends in Computer Science and Information Technology* (2026, 2.07 MB).

## 8. Repository Map
```text
grad-2/
├── PROJECT_REPORT.md                  (this report)
├── data/
│   └── plantDoc/                      (9 tomato classes, 743 images)
├── documents/                         (Comparative_Benchmark_Report.pdf, grad_2_presentation.pdf)
├── papers/                            (5 reference PDFs)
├── Abdallah/                          (REPORT.md, AgriNet-V2, hybrid_model_v1, 633 MB)
├── shaker/                            (REPORT.md, ViT-B/16 vs ResNet50 seed 42, 567 MB)
├── ziad/                              (REPORT.md, tomato-leaf-disease-classification v2.0, 101 MB)
└── gwad/                              (REPORT.md, training/ + reorganized experiments/, distillation/, opt/, ~8.2 GB)
```

## 9. Open Issues & Recommended Next Steps
1. **Unify the evaluation protocol:** Evaluate **AgriNet-V2**, **ViT-B/16**, **MambaVision-T-MoE v2**, and **Distilled EfficientNet-B0** under Ziad's strict `stage_d2_d3` zero-leakage manifest (`plan-doc` + 4 other unseen regions) so every thesis claim is apples-to-apples.
2. **Resolve label/metric discrepancies:**
   - Reconcile `epoch 15` vs `best epoch 12` labels in `gwad/training/experiments/00_summary/results_log.txt` & `vit_moe_experiments.pdf` (noted in [experiments/README.md](gwad/training/experiments/README.md)).
   - Reconcile minor decimal differences between `ziad/tomato-leaf-disease-classification/README.md` (`69.31%` BioCLIP `plan-doc`) and `results/experiments.csv` (`68.91%`).
3. **Complete missing artifacts & runs:**
   - Add documentation/eval metrics for `Abdallah/hybrid_model_v1/last_ema.pth` and `Abdallah/hybrid_model_final.pth`.
   - Run seeds `43` & `44` for Shaker's ViT-B/16 vs ResNet50 comparison (plus a proper validation split and GFLOPs measurement).
   - Expand `spider_mites` and `bacterial_spot` field samples (and test Green-Anchored Leaf Focus Regularization in training to reduce background shortcuts).
4. **Disk cleanup (optional, ~2+ GB recoverable outside `experiments/`):**
   - Verified byte-identical duplicate PDFs/notebooks in `Abdallah/` and `shaker/`.
   - Duplicate `best_MambaVision*.pt` checkpoints in `gwad/training/vim-moe/` and `vim-moe-reg/` (~568 MB).
   - `gwad/training/vit-moe-paper-full-kaggle-ddp/vit_moe_paper_full/last.pt` (1.0 GB optimizer resume checkpoint).
   - Leftover `yolo_data` cache (12 MB) and 5 `__pycache__/` directories inside `gwad/`.
