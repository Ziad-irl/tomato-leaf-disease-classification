# Zero-Leakage Multi-Continent Tomato Leaf Disease Generalization (`v2.0`)

Graduation project repository (E-JUST) investigating truly general real-world field tomato leaf disease diagnosis across **10 global datasets**, **3 distinct vision foundation paradigms** (**Supervised `Swin-Base-224`**, **Self-Supervised `DINOv2-B/14`**, and **Biological Vision-Language `BioCLIP TreeOfLife-10M`**), **19 executed Kaggle GPU notebooks**, **Out-of-Distribution (OOD) / Split Conformal safety**, and **live Egyptian RGB-D greenhouse robot captures**.

---

## Headline Results (`v2.0` — 100% Zero-Leakage Multi-Continent Generalization)

All Phase III–IV models (`Stages M1–M4`) were trained strictly on `clean_multidomain_manifest_v1.json.gz` (**0.00% overlap** via exact `MD5` + tight `dHash <= 2` + frozen `DINOv2-B/14` cosine `>= 0.96` across all 5 strict unseen holdouts, after catching and removing **408 hidden semantic leaks** including **188 letterboxed/rotated `plan-doc` photos** and **879 Taiwan photos**). All ensembles use equal uniform weights (`1/K`) with **zero holdout tuning**.

| Model / Zero-Leakage Ensemble | 5-Region Mean Top-1 | 5-Region Top-2 | 5-Region MF1 | 5-Region ECE | 5-Region Sel@80 | `plan-doc` (0% leak) | `FieldPlant` Cameroon (+Bl) | `PlantWild` Global | `Eng-2026 E2` (S. Asia) | `Taiwan` (0% leak) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1_Swin` (IN22k, Partial+CP) | 63.81% | 79.64% | 0.6093 | 0.1649 | 69.72% | 61.78% | 47.94% (65.0%) | 53.2% | 63.4% | 92.7% |
| `M2_Swin` (IN22k, Mix+SupCon+SWAD) | 63.96% | 79.61% | 0.6084 | 0.2171 | 69.03% | 62.58% | 47.70% (65.2%) | 51.5% | 64.4% | 93.6% |
| `M3_DINOv2` (LVD-142M, Freeze6) | 63.84% | 82.85% | 0.6089 | 0.1419 | 70.20% | 61.24% | **61.02% (72.2%)** | 50.4% | 63.4% | 83.1% |
| `M3b_BioCLIP` (TreeOfLife-10M) | 68.32% | 82.58% | 0.6514 | 0.1604 | 74.31% | **69.31%** | 48.43% (64.5%) | 53.5% | **73.2%** | **97.1%** |
| **`Ens2_DINOv2_BioCLIP` (50/50)** | **69.55%** | **84.88%** | **0.6622** | 0.1009 | **75.04%** | 67.83% | 57.14% (70.4%) | 54.5% | 72.0% | 96.2% |
| **`Ens3_3Paradigm` (`M1+M3+M3b`)** | 68.28% | 84.36% | 0.6455 | **0.0995** | 74.52% | 66.08% | 55.45% (69.2%) | **56.1%** | 68.6% | 95.2% |

### Key Scientific Discoveries Across All 4 Phases
1. **Hidden Semantic Leakage Shield (Stages D1–D3):** Frozen `DINOv2-B/14` (`cosine >= 0.96`) caught **408 hidden cropped/rotated/letterboxed leaks** inside `balanced-classifier-plantdoc` missed by `MD5`/`dHash` (`188` `plan-doc`, `879` `Taiwan`, `88` `PlantWild`), rejected 9 trap datasets, and visually quarantined 30 mislabeled real-field photos.
2. **Native-224px Resolution Law (Stages 0–6):** Upscaling 256px training images to 288–384px degraded real-world transfer monotonically (`ViT-B/16-384` ranked dead last across all 4 continents at `27.80%`), while our 3-Family Native-224px Dream Ensemble (`ViT-S/16 + Swin-B + ConvNeXt-B`) reached **83.98% Top-1 / 90.71% Top-2 / 0.0333 ECE** on raw `plan-doc`.
3. **Biological Foundation Breakthrough (`BioCLIP TreeOfLife-10M`, Stage M3b):** Botanical text-prompt prototype initialization + partial-freeze adaptation shattered 4/5 unseen regions (**97.13% Taiwan / 100% Top-2 / 100% Sel@80**, **73.19% South Asia**, **69.31% zero-leak `plan-doc`**, `yellow_leaf_curl` `12.0% -> 53.3%`).
4. **Cross-Paradigm Synergy & OOD Safety (`DINOv2 + BioCLIP`, Stages M3–M4):** `DINOv2-B/14` dominated unseen Africa (`61.02% / 72.2% +Blight`, `0.7631` Cameroon OOD), while 50/50 `DINOv2 + BioCLIP` set the **69.55% 5-Region Mean** and cut ECE by **-53.5%**; the 3-Paradigm ensemble achieved **0.0995 Mean ECE** and **0.7774** Unseen Taiwan Mahalanobis OOD AUROC.
5. **Detection vs. Classification & `MEMO` TTA (Stage M4 Exp. B & C):** On multi-leaf Cameroon full frames (`FieldPlant_CM_Full`), raw full-frame (`24.18%`) and `ExG` (`24.18%`) fail to isolate individual leaves, whereas an oracle 1-class leaf-box front-end jumps to **55.45% (+31.3 pts, 2.3x)** and slashes ECE by 70% (`0.355 -> 0.108`). Zero-label single-image `MEMO` LayerNorm TTA pushed `BioCLIP` to **69.45%** on `plan-doc` and **+3.63 pts** (`52.06%`) on Cameroon crops.
6. **Live Egyptian RGB-D Greenhouse Stress Test (Stage M4 Exp. D):** On 25 real captures from our team's RealSense RGB-D greenhouse robot (`Test_2/3/4.mp4`), the Depth Gate (`Z <= 45 cm`) + OOD Gate rejected **100% of greenhouse-tunnel/ceiling false positives** (`MSP 0.258–0.317`, `MahZ = -10.3σ to -12.9σ`).

<p align="center">
  <img src="results/stage_m3/stage_m3_confusion_matrix.png" alt="Stage M3 DINOv2-B/14 Confusion Matrix" width="49%" />
  <img src="results/stage_m3b/stage_m3b_confusion_matrix.png" alt="Stage M3b BioCLIP Confusion Matrix" width="49%" />
</p>
<p align="center">
  <img src="results/stage_m4/stage_m4_egypt_farm_contact_sheet.png" alt="Stage M4 Real Egyptian RGB-D Greenhouse Stress Test" width="96%" />
</p>

---

## Documentation & Technical Reports

- **Complete Chronological Timeline & Thinking Process (`Stages 0 → M4`):** [`docs/TIMELINE_AND_METHODOLOGY.md`](docs/TIMELINE_AND_METHODOLOGY.md)
- **Full 10-Dataset Audit, Rejected Trap Datasets & Egyptian RGB-D Shortlist:** [`datasets/README.md`](datasets/README.md)
- **Master Thesis Report (`v2.0`, Stages 0–M4):** [`report/general_field_tomato_dg_report.pdf`](report/general_field_tomato_dg_report.pdf) (source: [`report/general_field_tomato_dg_report.tex`](report/general_field_tomato_dg_report.tex))
- **Stage 0 Baseline Report (`v1.0`, `ViT-S/16` & Research Gaps):** [`report/vit_s16_plantdoc_report.pdf`](report/vit_s16_plantdoc_report.pdf) (source: [`report/vit_s16_plantdoc_report.tex`](report/vit_s16_plantdoc_report.tex))

---

## Repository Structure

```text
├── docs/
│   └── TIMELINE_AND_METHODOLOGY.md        # Full Stage 0 -> M4 chronological timeline & scientific reasoning
├── notebooks/                             # 19 self-contained, executed Kaggle GPU notebooks (Stage 1 -> M4)
├── scripts/                               # Exact Kaggle training, auditing & evaluation scripts + metadata
│   ├── stage1_tta_calibration/ ... stage8_dg_swin_b224/
│   ├── stage_d2_d3_data_integrity/        # 3-layer MD5 + dHash + DINOv2 zero-leakage shield & label audit
│   ├── stage_m1_deconfounded_dg_swin/ ... stage_m4_framing_memo_eval/
│   ├── build_stage_notebooks.py           # Rebuilds all 19 executed notebooks from scripts + Kaggle logs + PNGs
│   └── eval_m1_m2_m3_ensemble_local.py    # Pure-stdlib zero-GPU 3-paradigm ensemble & Conformal auditor
├── results/
│   ├── experiments.csv                    # Complete master ledger across all 30+ experiments
│   ├── stage1/ ... stage8/                # Phase I–II summaries, confusion matrices, histories, logits
│   ├── stage_d2_d3/                       # Frozen zero-leakage manifest (v1) + forensic contact sheets
│   └── stage_m1/ ... stage_m4/            # Phase III–IV zero-leakage metrics, OOD, MEMO & Egypt RGB-D sheet
├── report/                                # Publication-grade LaTeX sources & compiled PDFs (v1.0 & v2.0)
├── datasets/                              # Dataset manifests, class mappings & Kaggle CLI downloader
└── .gitignore                             # Excludes .pth checkpoints (hosted on Releases) & local scratch/
```

---

## Pretrained Checkpoints (`v1.0` & `v2.0` Releases)

Trained `.pth` checkpoints are distributed via GitHub Releases to keep Git cloning fast:
- **GitHub Release [`v2.0`](https://github.com/Ziad-irl/tomato-leaf-disease-classification/releases/tag/v2.0) (All Phase I–IV Champions + Thesis PDF):**
  - Zero-Leakage Multi-Continent Champions: `best_stage_m3b_dg_bioclip.pth`, `best_stage_m3_dg_dinov2_b14.pth`, `best_stage_m1_deconfounded_dg_swin.pth`, `best_stage_m2_mixstyle_supcon_swad_swin.pth`
  - Phase I–II Native-224px & LOCO Champions: `best_stage5b_swin_b_224.pth`, `best_stage6_convnext_b_224.pth`, `best_stage8_dg_swin_b_224.pth`
  - Compiled 8-page Master Report: `general_field_tomato_dg_report.pdf`
- **GitHub Release [`v1.0`](https://github.com/Ziad-irl/tomato-leaf-disease-classification/releases/tag/v1.0) (Stage 0 Baseline):** `best_vit_s16.pth`.
