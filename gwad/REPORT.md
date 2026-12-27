# Member Report — Gwad

## Overview / Role
Gwad led **four major workstreams** (largest folder in the repo, ~8.9 GB):
1. **ViT-MoE baseline verification & cross-dataset leakage studies** ([training/experiments/](training/experiments/)) + **full-paper ViT-MoE DDP retrain** ([training/vit-moe-paper-full-kaggle-ddp/](training/vit-moe-paper-full-kaggle-ddp/)).
2. **Hierarchical MambaVision-T-MoE** hybrid CNN/SSM/MHSA architectures v1 & v2 regularized ([training/vim-moe/](training/vim-moe/), [training/vim-moe-reg/](training/vim-moe-reg/)).
3. **YOLO26 classification benchmark** comparing `yolo26m-cls` and `yolo26l-cls` against AgriNet-V2 and team models ([training/yolo-cls-vs-agrinet-kaggle/](training/yolo-cls-vs-agrinet-kaggle/)).
4. **Knowledge distillation for edge deployment** (3 student architectures distilled from a 91.73M EfficientNet-B0 + DINOv2 ViT-B/14 teacher, [distillation/](distillation/)) and **Green-Anchored Leaf Focus Regularization** technical spec ([opt/](opt/)).

---

## Work Done & Results

### 1. ViT-MoE Cross-Dataset Verification & Leak-Free Ablation (`training/experiments/`)
Reorganized into numbered folders `00_summary/`–`08_vitmoe_paper_pv38_noreg/` — see [training/experiments/README.md](training/experiments/README.md) for the full mapping and notes. All evaluated on **PlantDoc tomato (`n = 743`, 9 matching classes)**.

| Folder | Training Data & Split | PlantDoc Acc | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| `01_vitmoe_ours10cls_leaky` | Custom (10 cls by mistake), split after aug | **81.70%** | **0.7238** | **0.8105** |
| `02_vitmoe_ours9cls_leaky` | Custom (9 cls), split after aug | 79.27% | 0.6978 | 0.7834 |
| `03_vitmoe_ours9cls_leakfree_last-ep15` | Custom (9 cls), leak-free, epoch 15* | 77.79% | 0.6852 | 0.7709 |
| `04_vitmoe_ours9cls_leakfree_best` | Custom (9 cls), leak-free, best val ckpt* | 78.20% | 0.6907 | 0.7737 |
| `05_vitmoe_ours9cls_leakfree_v2` | Custom (9 cls), leak-free retrain (Nov 21) | 76.04% | 0.6707 | 0.7530 |
| `06_vitmoe_plantvillage9cls` | PlantVillage (9 matching tomato classes) | 32.03% | 0.2045 | 0.2544 |
| `07_vitmoe_paper_pv38_reg` | Paper weights `PV_200` (38 cls, w/ REG) | 28.26% (9-masked) / 24.90% (10-cls) / 20.46% (38-cls) | 0.1222 | 0.1632 |
| `08_vitmoe_paper_pv38_noreg` | Paper weights `PV_200` (38 cls, no REG) | 24.76% (9-masked) / 19.52% (10-cls) / 13.19% (38-cls) | 0.1070 | 0.1539 |

\* Discrepancy noted in `experiments/README.md`: `results_log.txt` and `vit_moe_experiments.pdf` swap the epoch-15 vs. best-epoch-12 labels relative to the actual saved notebook `CHECKPOINT_PATH` → output pairs.
- Key takeaway: official paper weights predict absent `target_spot` on **~28%** of PlantDoc tomato images (208–209/743) and collapse to 0.00 F1 on 6 of 9 classes.

### 2. Full-Paper ViT-MoE DDP Retrain (`training/vit-moe-paper-full-kaggle-ddp/`)
- Backbone: `google/vit-base-patch16-224-in21k` with **10 experts, top-3 routing** (`EXPERT_HIDDEN = 512`), entropy + orthogonality + usage regularization (`λ = 0.1` each), 12 epochs on Kaggle 2× T4 DDP (140 min), clean 9-class split (`112,555 / 24,119 / 24,119`).
- Complexity: **90.08M total / 87.29M active params**, **35.13 GFLOPs**, 343.6 MB fp32.
- Latency: T4 fp32 bs=1 `15.53 ms` (64.4 img/s), T4 fp16 bs=32 `3.14 ms/img` (318.6 img/s), CPU bs=1 `197.1 ms`.
- **In-domain test (`n = 24,119`):** **99.70% Acc**, `0.9970` Macro F1, `0.0021` ECE.
- **PlantDoc (`n = 743`):** **79.14% Acc** (95% CI: 76.45%–81.83%), **0.6944 Macro F1** (`0.7811` excl. `spider_mites`), `0.7851` W-F1, `0.8614` group acc, `0.1747` raw ECE (`0.1465` after T-scaling from val).
- Note: gate telemetry shows experts 1 and 3 absorbed ~99.7% of traffic (`[0.0, 0.33, 0.0, 0.667, ...]`), indicating partial routing collapse despite regularization.

### 3. Hierarchical MambaVision-T-MoE v1 & v2 (`training/vim-moe/`, `training/vim-moe-reg/`)
Reference architecture blueprint: [training/mamba_vision.pdf](training/mamba_vision.pdf). Both trained 12 epochs on Kaggle 2× T4 on the clean 9-class split (`112,555 / 24,119 / 24,119`).

| Metric | MambaVision-T-MoE v1 (`vim-moe`) | MambaVision-T-MoE v2 Reg (`vim-moe-reg`) |
|---|---|---|
| Backbone / Upgrades | `nvidia/MambaVision-T-1K` + 12 MoE blocks + 4-exp Stage-5 MoE | V2 + MixStyle + Multi-Scale Fusion + 5-exp Taxonomy MoE + EMA |
| Total Params / Compute (224×224) | 91.15M / 12.991 GFLOPs | **57.46M / 10.579 GFLOPs** |
| In-domain Test Acc / Macro F1 (`n = 24,119`) | 99.82% / 0.9982 (best val ep 11) | **99.84% / 0.9984** (best EMA val ep 12) |
| **PlantDoc Acc (`n = 743`)** | 78.73% | **79.54%** (+0.81 pp) |
| **PlantDoc Macro F1 / Weighted F1** | 0.6943 / 0.7803 | **0.7007 / 0.7876** |
| PlantDoc ECE / Brier | n/a | 0.0738 / 0.3373 |
| Taxonomy Router / Group Acc | n/a | 86.94% / 86.81% (`35.53%` wrong cls / right grp) |
| Stage-5 Gate Usage | `[0.2486, 0.2503, 0.2494, 0.2517]` (balanced) | `[0.0898, 0.6441, 0.0933, 0.0015, 0.1712]` (`pest` dead) |
| `bacterial_spot` F1 / `yellow_leaf_curl` F1 | 0.5989 / 0.7914 | 0.5989 / **0.7939** |

### 4. YOLO26 Classification Benchmark (`training/yolo-cls-vs-agrinet-kaggle/`)
Trained `yolo26m-cls` (83.2 min) and `yolo26l-cls` (158.0 min) for 12 epochs, 224×224, AdamW, cosine LR, Kaggle 2× T4 DDP on the clean 9-class split (`112,555 / 24,119 / 24,119`). Source: [final_summary.json](training/yolo-cls-vs-agrinet-kaggle/_output_/yolo_cls_compare/final_summary.json), [latency.csv](training/yolo-cls-vs-agrinet-kaggle/_output_/yolo_cls_compare/latency.csv), [paired_tests.csv](training/yolo-cls-vs-agrinet-kaggle/_output_/yolo_cls_compare/paired_tests.csv).

| Metric | `yolo26m-cls` | `yolo26l-cls` |
|---|---:|---:|
| Params (fused) / GFLOPs / fp32 MB | **10.35M / 4.81 / 39.5 MB** | 12.83M / 6.05 / 48.9 MB |
| In-domain Test Acc (`n = 24,119`) | 99.52% | **99.58%** |
| **PlantDoc Acc — squash (95% CI)** | 75.50% (72.68%–78.33%) | 75.50% (72.54%–78.47%) |
| PlantDoc Acc — crop | **76.58%** | 75.91% |
| Macro F1 (9 cls / excl. `spider_mites`) | 0.6637 / 0.7467 | **0.6646 / 0.7476** |
| Weighted F1 / Top-3 / Group Acc | 0.7467 / **91.92%** / **83.18%** | **0.7501** / 90.58% / 82.91% |
| ECE (raw / T-scaled) / NLL | 0.1290 / 0.1180 / 1.2522 | **0.1258 / 0.1135 / 1.2112** |
| T4 Latency fp32 bs=1 / fp16 bs=32 | **5.30 ms / 0.72 ms/img (1,397 img/s)** | 7.91 ms / 0.94 ms/img (1,061 img/s) |
| CPU (4 thr) Latency bs=1 | **43.90 ms** | 58.68 ms |
| McNemar `l` vs `m` | 37 vs 37 discordant, **`p = 1.0`** (tie) | — |

### 5. Knowledge Distillation for Edge Deployment (`distillation/`)
All 3 rounds distill from the same **91.73M EfficientNet-B0 + DINOv2 ViT-B/14 fusion teacher** (`last-ema-pth`, 22.33 GMACs, 349.9 MB fp32, **82.73% PlantDoc**, `0.8208` Macro F1) on **8 classes (`spider_mites` excluded, `n = 741` PlantDoc)**. All students trained 30 epochs (32k images/epoch, `T = 2.0`, `ALPHA = 0.7`, MixUp/CutMix, EMA) and exported to FP32/FP16 `.pth` + `.onnx`.

| Round / Student | Variant | Params (M) | GMACs | fp16 MB | CPU ms | T4 fp32 ms | PlantDoc Acc (`n=741`) | Macro F1 | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher (all rounds) | EffNet-B0 + DINOv2-B/14 | 91.73 | 22.33 | 175.0 | ~283–349 | ~25.0–25.9 | **82.73%** | **0.8208** | **0.0374** |
| **Round 1: `efficientnet_b0`** | Baseline (no KD) | 4.02 | 0.38 | 7.7 | 28.6 | 8.51 | 78.27% | 0.7734 | 0.0666 |
| **Round 1: `efficientnet_b0`** | **Distilled (logits KD)** | **4.02** | **0.38** | **7.7** | **27.6** | **7.93** | **78.41%** (`p=1.0` vs base) | 0.7721 | 0.0454 |
| Round 2: `tiny_vit_5m_224` | Baseline | 5.07 | 1.25 | 9.7 | 48.6 | 9.38 | 71.12% | 0.6888 | 0.0653 |
| Round 2: `tiny_vit_5m_224` | Logits KD | 5.07 | 1.25 | 9.7 | 50.4 | 9.50 | 69.50% | 0.6708 | 0.0790 |
| Round 2: `tiny_vit_5m_224` | Features + Logits KD | 5.07 | 1.25 | 9.7 | 51.3 | 9.52 | 69.77% | 0.6741 | 0.0782 |
| Round 3: `dinov2-vit-s-14` | Baseline | 21.63 | 5.51 | 41.3 | 85.7 | 9.65 | **78.54%** | 0.7721 | 0.0476 |
| Round 3: `dinov2-vit-s-14` | Logits KD | 21.63 | 5.51 | 41.3 | 89.8 | 6.61 | 77.06% | 0.7622 | 0.0759 |
| Round 3: `dinov2-vit-s-14` | Features + Logits KD | 21.63 | 5.51 | 41.3 | 89.6 | 7.07 | 77.33% | 0.7617 | 0.0669 |

- **Key distillation insight:** None of the KD runs beat their own non-KD baseline with statistical significance (`p = 0.117–1.0`). Because distillation was performed only on lab-style source images, the teacher's field-domain advantage did not transfer fully. **Round 1 `EfficientNet-B0` (4.02M, 0.38 GMACs, 7.7 MB fp16)** is the clear edge winner, retaining **94.8%** of the teacher's accuracy at **22.8× fewer parameters** and **58× fewer MACs**.

### 6. Optimization / Regularization Design (`opt/`)
- [opt/Green_Anchored_Leaf_Focus_Regularization_Report.pdf](opt/Green_Anchored_Leaf_Focus_Regularization_Report.pdf) (Nov 21, 2026): technical spec for a model-agnostic, zero-inference-overhead training regularizer using Excess Green anchoring (`2G − R − B > 0.05 ∧ G > B`) + morphological closing (`k = 21`) + severe-necrosis fallback (`τ = 0.05`) to suppress background shortcut activations (`L_total = L_task + λ L_focus`, `λ = 0.05–0.10`).

## Key Artifacts
- [training/experiments/README.md](training/experiments/README.md) & [00_summary/vit_moe_experiments.pdf](training/experiments/00_summary/vit_moe_experiments.pdf)
- [training/vit-moe-paper-full-kaggle-ddp/vit_moe_paper_full/metrics_summary.csv](training/vit-moe-paper-full-kaggle-ddp/vit_moe_paper_full/metrics_summary.csv) & [best.pt](training/vit-moe-paper-full-kaggle-ddp/vit_moe_paper_full/best.pt)
- [training/vim-moe/test.ipynb](training/vim-moe/test.ipynb) & [training/vim-moe-reg/test.ipynb](training/vim-moe-reg/test.ipynb)
- [training/yolo-cls-vs-agrinet-kaggle/_output_/yolo_cls_compare/final_summary.json](training/yolo-cls-vs-agrinet-kaggle/_output_/yolo_cls_compare/final_summary.json)
- [distillation/effnet-b0-dinov2-vit-b-14-to-effnet-b0-student/distillation_report.md](distillation/effnet-b0-dinov2-vit-b-14-to-effnet-b0-student/distillation_report.md)
- [distillation/tinyvit-5m/final_model/comparison/insights.md](distillation/tinyvit-5m/final_model/comparison/insights.md)
- [distillation/dinov2-vit-s-14/final_model/comparison/insights.md](distillation/dinov2-vit-s-14/final_model/comparison/insights.md)
- [opt/Green_Anchored_Leaf_Focus_Regularization_Report.pdf](opt/Green_Anchored_Leaf_Focus_Regularization_Report.pdf)
- [training/mamba_vision.pdf](training/mamba_vision.pdf) (architecture blueprint)

## Folder Map
```text
gwad/
├── REPORT.md                                    (this report)
├── opt/
│   └── Green_Anchored_Leaf_Focus_Regularization_Report.pdf
├── training/
│   ├── mamba_vision.pdf
│   ├── experiments/                             (reorganized: README.md, 00_summary/, 01_..08_/)
│   ├── vit-moe-paper-full-kaggle-ddp/           (10-expert top-3 ViT-MoE DDP run)
│   ├── vim-moe/                                 (MambaVision-T-MoE v1)
│   ├── vim-moe-reg/                             (MambaVision-T-MoE v2 regularized)
│   └── yolo-cls-vs-agrinet-kaggle/              (yolo26m-cls & yolo26l-cls benchmark)
└── distillation/
    ├── effnet-b0-dinov2-vit-b-14-to-effnet-b0-student/   (Round 1: 4.02M EfficientNet-B0)
    ├── tinyvit-5m/                                       (Round 2: 5.07M TinyViT-5M)
    └── dinov2-vit-s-14/                                  (Round 3: 21.63M DINOv2 ViT-S/14)
```

## Cleanup Suggestions (Outside `experiments/`, Not Modified)
1. **Verified byte-identical duplicate checkpoints (~568 MB recoverable):**
   - `training/vim-moe/best_MambaVision_T_MoE_Tomato9_Kaggle.pt` ≡ `training/vim-moe/checkpoints/best_MambaVision_T_MoE_Tomato9_Kaggle.pt` (348 MB each).
   - `training/vim-moe-reg/best_MambaVision_T_MoE_V2_Tomato9_Kaggle.pt` ≡ `training/vim-moe-reg/checkpoints/best_MambaVision_T_MoE_V2_Tomato9_Kaggle.pt` (219 MB each).
2. **Large resume checkpoint:** `training/vit-moe-paper-full-kaggle-ddp/vit_moe_paper_full/last.pt` is **1.0 GB** (includes optimizer state); safe to drop if training is complete and `best.pt`/`final_weights.pth` are kept.
3. **Leftover cache folder:** `training/yolo-cls-vs-agrinet-kaggle/_output_/yolo_data/` is 12 MB containing empty class directories plus `train.cache` and `val.cache` (no images).
4. **Python bytecode caches:** 5 `__pycache__/` directories exist inside `gwad/training/` and `gwad/distillation/`.
5. **Duplicate student weights inside `distillation/*/final_model/`:** `run_baseline.pth`, `run_features.pth`, `run_logits.pth` mirror `baseline/student.pth`, `features/student.pth`, `logits/student.pth`; `.zip` archives also sit alongside unzipped folders.
6. **Already completed in this task:** Removed 2 byte-identical MambaVision duplicate checkpoints from `training/experiments/checkpoints/` and reorganized all 8 ViT-MoE experiment folders + notebooks.
