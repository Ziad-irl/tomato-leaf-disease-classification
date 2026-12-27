# Member Report — Ziad

## Overview / Role
Ziad built an end-to-end, publication-grade Git repository ([tomato-leaf-disease-classification/](tomato-leaf-disease-classification/)) investigating **true zero-leakage multi-continent tomato leaf disease generalization** across **10 global datasets**, **3 vision foundation paradigms** (Supervised `Swin-Base-224`, Self-Supervised `DINOv2-B/14`, and Biological Vision-Language `BioCLIP TreeOfLife-10M`), **19 executed Kaggle GPU notebooks**, **OOD / Split Conformal safety**, and a **live Egyptian RGB-D greenhouse robot stress test**.

## Work Done (4 Phases, Stages 0 → M4)

1. **Phase I — Baseline, TTA, Resolution & Framing Audits (Stages 0–4):**
   - `Stage 0`: Baseline `ViT-S/16-224` (`80.48%` Top-1 on raw `plan-doc`).
   - `Stage 1`: Multi-scale/multi-view TTA + calibration audit (`TTA6` **82.23%**, `TTA18` ECE `0.0300`).
   - `Stage 2/2b` (reverted): `DINOv2-B/14` at 280/252px dropped sharply (`61.51%`/`64.20%`) due to tail-split dropping `_v64_` originals, CutMix hurting `YLCV`/`bacterial_spot`, and early stopping on unsmoothed `val_loss`.
   - `Stage 3/4a/4b`: `ConvNeXt-S-288` (`80.89%` 1-view), `ConvNeXt-S-384` (reverted standalone at `63.12%` due to PlantWild web-label noise), `ViT-B/16-384` (`79.54%`, hit `100%` on Indian `Tomato-Village/test`, `n = 164`).
2. **Phase II — Native-224px Law & LOCO Domain Generalization (Stages 5–8):**
   - `Stage 5a`: Excess-Green (`ExG`) leaf-ROI cropping lifted `ViT-S/16` 1-view-like 2-view to `81.83%` and `YLCV` recall to `70.67%`.
   - `Stage 5b`: `Swin-B-224` reached **82.64%** Top-1 / **90.31%** Top-2 / **0.6722** NLL (single-model `plan-doc` record).
   - `Stage 6`: `ConvNeXt-B-224` hit **82.50%** Top-1 (+2.42 pts over 288px), confirming the **Native-224px Resolution Law**.
   - **3-Family Native-224px Ensemble (`ViT-S/16 + Swin-B + ConvNeXt-B`):** **83.98% Top-1 / 90.71% Top-2 / 0.8349 W-F1 / 0.0333 ECE** on raw `plan-doc`.
   - `Stage 8`: Leave-One-Continent-Out (`LOCO`) `Swin-B-224 + CosineMSD` lifted unseen Cameroon `FieldPlant` crop accuracy from `14.77% → 56.90%` (**+42.1 pts**).
3. **Phase III — 3-Layer Zero-Leakage Shield & Forensic Audit (Stages D2–D3):**
   - Built exact `MD5` + `dHash ≤ 2` + frozen `DINOv2-B/14` cosine `≥ 0.96` shield → caught **408 hidden semantic leaks** missed by MD5/dHash (including **188 letterboxed/rotated `plan-doc` photos**, **879 `Taiwan` photos**, **88 `PlantWild` photos**), rejected 9 trap datasets, and visually quarantined 30 mislabeled real-field photos.
   - Froze `clean_multidomain_manifest_v1.json.gz` (0.00% overlap across all 5 strict unseen regional holdouts).
4. **Phase IV — Zero-Leakage Multi-Continent Champions, `MEMO` TTA & Egypt RGB-D Test (Stages M1–M4):**
   - Trained `M1_Swin`, `M2_Swin` (MixStyle + SupCon + SWAD), `M3_DINOv2-B/14` (Freeze6 + SupCon + SoftViral), and `M3b_BioCLIP` (`TreeOfLife-10M` + TextProtoInit + Freeze6 + SupCon + SoftViral).
   - **Framing Ablation (Stage M4):** on multi-leaf Cameroon full frames (`FieldPlant_CM_Full`), raw full-frame (`24.18%`) and `ExG` (`24.18%`) fail, whereas an oracle 1-class leaf-box jumps to **55.45% (+31.3 pts, 2.3×)** and cuts ECE 70% (`0.355 → 0.108`).
   - **Zero-label `MEMO` TTA:** pushed `BioCLIP` to **69.45%** on zero-leak `plan-doc` and **52.06%** (+3.63 pts) on Cameroon crops.
   - **Egyptian RGB-D Greenhouse Robot Test (`Test_2/3/4.mp4`, 25 captures):** Depth Gate (`Z ≤ 45 cm`) + OOD Gate rejected **100% of greenhouse-tunnel/ceiling false positives** (`MahZ = -10.3σ to -12.9σ`).

## Results Summary

### A. Zero-Leakage Multi-Continent Holdouts (`v2.0`, 0.00% Overlap Across All 5 Regions)

Source: [README.md](tomato-leaf-disease-classification/README.md) & [results/experiments.csv](tomato-leaf-disease-classification/results/experiments.csv).

| Model / Ensemble | 5R Mean Top-1 | 5R Top-2 | 5R MF1 | 5R ECE | 5R Sel@80 | `plan-doc` (0% leak) | `FieldPlant` Cameroon (+Bl) | `PlantWild` Global | `Eng-2026 E2` (S. Asia) | `Taiwan` (0% leak) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1_Swin` (IN22k, Partial+CP) | 63.81% | 79.64% | 0.6093 | 0.1649 | 69.72% | 61.78% | 47.94% (65.0%) | 53.2% | 63.4% | 92.7% |
| `M2_Swin` (IN22k, Mix+SupCon+SWAD) | 63.96% | 79.61% | 0.6084 | 0.2171 | 69.03% | 62.58% | 47.70% (65.2%) | 51.5% | 64.4% | 93.6% |
| `M3_DINOv2` (LVD-142M, Freeze6) | 63.84% | 82.85% | 0.6089 | 0.1419 | 70.20% | 61.24% | **61.02% (72.2%)** | 50.4% | 63.4% | 83.1% |
| `M3b_BioCLIP` (TreeOfLife-10M) | 68.32% | 82.58% | 0.6514 | 0.1604 | 74.31% | **69.31%** | 48.43% (64.5%) | 53.5% | **73.2%** | **97.1%** |
| **`Ens2_DINOv2_BioCLIP` (50/50)** | **69.55%** | **84.88%** | **0.6622** | 0.1009 | **75.04%** | 67.83% | 57.14% (70.4%) | 54.5% | 72.0% | 96.2% |
| **`Ens3_3Paradigm` (`M1+M3+M3b`)** | 68.28% | 84.36% | 0.6455 | **0.0995** | 74.52% | 66.08% | 55.45% (69.2%) | **56.1%** | 68.6% | 95.2% |

### B. Selected Raw `plan-doc` Phase I–II Results (Pre-Semantic-Shield, Comparable to Team Benchmark)

Source: [results/experiments.csv](tomato-leaf-disease-classification/results/experiments.csv).

| Stage / Model | Views | `plan-doc` Top-1 | `plan-doc` Top-2 | Macro F1 (9 cls) | Weighted F1 | ECE |
|---|---:|---:|---:|---:|---:|---:|
| `Stage 0` `ViT-S/16-224` (baseline) | 1 | 80.48% | 88.69% | 0.7135 | 0.8002 | 0.0632 |
| `Stage 1` `ViT-S/16-224` (`TTA6`) | 6 | 82.23% | 89.37% | 0.7267 | 0.8166 | 0.0484 |
| `Stage 3` `ConvNeXt-S-288` | 1 | 80.89% | 88.56% | 0.7111 | 0.8000 | 0.0790 |
| `Stage 4b` `ViT-B/16-384` (`TTA8`) | 8 | 79.54% | 87.89% | 0.7041 | 0.7903 | 0.0569 |
| `Stage 5b` `Swin-B-224` | 1 | 82.23% | 90.04% | 0.7262 | 0.8172 | 0.0427 |
| `Stage 5b` `Swin-B-224` (`TTA10`) | 10 | 82.64% | 90.31% | 0.7301 | 0.8213 | 0.0469 |
| `Stage 6` `ConvNeXt-B-224` (`TTA8`) | 8 | 82.50% | 89.91% | 0.7282 | 0.8207 | 0.0617 |
| **`Stage 6` 3-Family Ensemble (`ViT-S + Swin-B + ConvNeXt-B`)** | 42 | **83.98%** | **90.71%** | **0.7434** | **0.8349** | **0.0333** |
| `Stage 8` `DG_Cosine_SwinB224` (`LOCO`, Lab+Ghana+BD) | 10 | 69.58% | 85.06% | 0.6006 | 0.6743 | 0.1050 |

> **Important protocol note:** Ziad's `v2.0` (`M1–M4`) numbers on `plan-doc` are **strictly zero-leakage** (removing 188 DINOv2-detected near-duplicates missed by MD5/dHash), so they are lower but **more honest** than raw `plan-doc` numbers across the team (69.31% zero-leak `BioCLIP` vs. 76–84% raw `plan-doc`). Always compare models under the same leakage shield.

## Key Artifacts
- [tomato-leaf-disease-classification/README.md](tomato-leaf-disease-classification/README.md)
- [docs/TIMELINE_AND_METHODOLOGY.md](tomato-leaf-disease-classification/docs/TIMELINE_AND_METHODOLOGY.md)
- [report/general_field_tomato_dg_report.pdf](tomato-leaf-disease-classification/report/general_field_tomato_dg_report.pdf) — 8-page v2.0 Master Thesis Report
- [report/vit_s16_plantdoc_report.pdf](tomato-leaf-disease-classification/report/vit_s16_plantdoc_report.pdf) — v1.0 Stage 0 baseline report
- [results/experiments.csv](tomato-leaf-disease-classification/results/experiments.csv) — master ledger (30+ runs)
- [datasets/README.md](tomato-leaf-disease-classification/datasets/README.md), [datasets/class_mapping.json](tomato-leaf-disease-classification/datasets/class_mapping.json), [datasets/egypt_farm_clean_shortlist.csv](tomato-leaf-disease-classification/datasets/egypt_farm_clean_shortlist.csv)
- `notebooks/` (19 executed Kaggle notebooks) & `scripts/` (training, auditing, local ensemble scripts)

## Folder Map
```text
ziad/
├── REPORT.md                                    (this report)
└── tomato-leaf-disease-classification/          (git repo, v2.0)
    ├── README.md, requirements.txt, .gitignore
    ├── docs/TIMELINE_AND_METHODOLOGY.md
    ├── datasets/                                (manifests, class mapping, Egypt shortlist)
    ├── notebooks/                               (19 executed Stage 1 → M4 notebooks)
    ├── scripts/                                 (exact Kaggle scripts + local ensemble evaluator)
    ├── results/                                 (experiments.csv, stage1..8, stage_d2_d3, stage_m1..m4)
    └── report/                                  (LaTeX sources + compiled PDFs v1.0 & v2.0)
```

## Issues & Cleanup Suggestions (Not Modified)
1. **No local `.pth` checkpoints** — intentionally excluded via `.gitignore` and hosted on GitHub Releases (`v1.0`, `v2.0`). Make sure team members archive offline copies before final defense.
2. **Protocol alignment across team:** Ziad's `stage_d2_d3` DINOv2-cosine shield uncovered **188 additional semantic leaks** inside `plan-doc` compared to the earlier dHash/pHash scan. Re-evaluating **Abdallah's AgriNet-V2**, **Shaker's ViT-B/16**, and **Gwad's MambaVision-T-MoE** on Ziad's zero-leakage manifest + 5 unseen continents is the single highest-value next step for an apples-to-apples thesis table.
3. **Minor metric wording inconsistency:** `README.md` reports `M3b_BioCLIP` `plan-doc` = `69.31%` and 5R Mean = `68.32%`, whereas `experiments.csv` lists `68.91%` and `68.26%` (likely 8-view vs. summary variant). Worth reconciling before thesis submission.
4. **Excellent repository hygiene** — clean Git history, LaTeX report sources, complete experiment CSV, and zero redundant checkpoints.
